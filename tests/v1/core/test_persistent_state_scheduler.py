# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler behaviour for requests that hold state their tokens cannot rebuild.

A state group is a KV cache group whose manager config is not recomputable. The
scheduler fixtures below hold one state group, or one attention group and one
state group for a hybrid model.

`STATE_FACTS` declares the turn stream mode, so the barrier, park, fold and
compaction tests here describe turn streams. `INPUT_DRIVEN_FACTS` and the row
helpers below serve the input-driven stream tests in the sibling
`test_persistent_state_input_driven_*` files.
"""

import logging
import math

import numpy as np
import pytest
import torch

from vllm.config import LoRAConfig, ModelConfig
from vllm.exceptions import GenerationError
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import PlaceholderRange
from vllm.outputs import RequestError
from vllm.sampling_params import (
    RepetitionDetectionParams,
    RequestOutputKind,
    SamplingParams,
    StructuredOutputsParams,
)
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig, MambaSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output.request import StructuredOutputRequest

from .utils import EOS_TOKEN_ID, create_requests, create_scheduler, full_layer

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16
MAX_MODEL_LEN = 64
EOS = EOS_TOKEN_ID
TOKEN = 5
STOP_TOKEN = 7
REPEATS = RepetitionDetectionParams(max_pattern_size=1, min_count=2)
"""Ends a turn once one token is sampled twice in a row."""


def state_layer(max_model_len: int = MAX_MODEL_LEN) -> KVCacheLayerConfig:
    """One page holds a request for its whole length (PSTATE-DECL-015)."""
    spec = MambaSpec(
        block_size=max_model_len,
        shapes=((1,),),
        dtypes=(torch.int64,),
        mamba_type=MambaAttentionBackendEnum.PERSISTENT_STATE,
    )
    return MambaManager.layer_config(spec, recomputable=False)


def attention_layer() -> KVCacheLayerConfig:
    return full_layer(
        AttentionSpec(
            block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
    )


STATE_FACTS = {
    "has_persistent_state": True,
    "persistent_state_reads_positions": True,
    "persistent_state_accepts_synthetic_warmup": True,
    "persistent_state_resumable_stops": frozenset({"eos"}),
    "persistent_state_chunked_prefill": False,
    "persistent_state_stream_mode": "turn",
    "persistent_state_max_row_output_tokens": None,
}
"""The `SupportsPersistentState` defaults, as `ModelConfig` exposes them."""

ROW_BOUND = 3
INPUT_DRIVEN_FACTS = {
    "persistent_state_stream_mode": "input_driven",
    "persistent_state_max_row_output_tokens": ROW_BOUND,
}
"""A model whose rows each return 0 to `ROW_BOUND` tokens (PSTATE-DECL-019)."""

INPUT_COMPLETE = 5
"""The wire value of `FinishReason.INPUT_COMPLETE` (PSTATE-REPORT-001)."""


def declare_state_facts(monkeypatch: pytest.MonkeyPatch, **facts: object) -> None:
    """Make `ModelConfig` describe a state model, with `facts` overriding the
    protocol defaults."""
    for name, value in {**STATE_FACTS, **facts}.items():
        monkeypatch.setattr(ModelConfig, name, value, raising=False)


def make_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    *,
    hybrid: bool = False,
    max_num_seqs: int = 2,
    max_model_len: int = MAX_MODEL_LEN,
    facts: dict[str, object] | None = None,
    **kwargs,
):
    """A state-model scheduler; `kwargs` go to `create_scheduler`, for example
    `async_scheduling` or the token budget `max_num_scheduled_tokens`."""
    facts = {**STATE_FACTS, **(facts or {})}
    declare_state_facts(monkeypatch, **facts)
    # @spec PSTATE-DECL-016: chunked prefill only under the declaration.
    kwargs.setdefault(
        "enable_chunked_prefill", bool(facts["persistent_state_chunked_prefill"])
    )
    if hybrid:
        kwargs["kv_cache_layer_config"] = attention_layer()
        kwargs["mamba_layer_config"] = state_layer(max_model_len)
    else:
        kwargs["kv_cache_layer_config"] = state_layer(max_model_len)
    return create_scheduler(
        max_num_seqs=max_num_seqs,
        max_model_len=max_model_len,
        block_size=math.lcm(BLOCK_SIZE, max_model_len),
        **kwargs,
    )


def stream_input(
    req_id: str,
    prompt: int | list[int],
    *,
    resumable: bool = True,
    continuation: bool = False,
    max_tokens: int = 100,
    stop_token_ids: list[int] | None = None,
    repetition_detection: RepetitionDetectionParams | None = None,
    **kwargs,
) -> Request:
    """An input of the stream `req_id`: `prompt` is its token ids, or its length
    for that many zeros."""
    params = SamplingParams(
        max_tokens=max_tokens,
        stop_token_ids=stop_token_ids,
        repetition_detection=repetition_detection,
        output_kind=RequestOutputKind.DELTA,
    )
    if not isinstance(prompt, int):
        kwargs["prompt_token_ids_list"] = [list(prompt)]
        prompt = len(prompt)
    (request,) = create_requests(
        num_requests=1,
        num_tokens=prompt,
        req_ids=[req_id],
        block_size=BLOCK_SIZE,
        sampling_params=params,
        **kwargs,
    )
    request.resumable = resumable
    request.continuation = continuation
    return request


def update(req_id: str, prompt: int | list[int], **kwargs) -> Request:
    """An input that continues the stream `req_id`."""
    return stream_input(req_id, prompt, continuation=True, **kwargs)


def close(req_id: str) -> Request:
    """The close signal of the stream `req_id`."""
    return stream_input(req_id, 4, resumable=False, continuation=True)


def admission_request(req_id: str) -> Request:
    return stream_input(req_id, 0)


def step(scheduler, sampled: dict[str, int] | None = None, **runner_kwargs):
    """Schedule one step and report one sampled token per scheduled request."""
    sampled = sampled or {}
    output = scheduler.schedule()
    req_ids = list(output.num_scheduled_tokens)
    outputs = scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[sampled.get(r, TOKEN)] for r in req_ids],
            **runner_kwargs,
        ),
    )
    return output, outputs


def run_turn(scheduler, req_id: str, tokens: list[int]) -> None:
    for token in tokens:
        step(scheduler, {req_id: token})


def open_stream(
    scheduler, req_id: str, num_tokens: int, tokens: list[int], **kwargs
) -> Request:
    request = stream_input(req_id, num_tokens, **kwargs)
    scheduler.add_request(request)
    run_turn(scheduler, req_id, tokens)
    return request


def park_after_two_turns(scheduler) -> Request:
    """A stream whose first turn took 20 tokens and second turn 10 more."""
    request = open_stream(scheduler, "s", 20, [EOS])
    scheduler.add_request(update("s", 10))
    run_turn(scheduler, "s", [EOS])
    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    return request


def free_blocks(scheduler) -> int:
    return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()


def num_rows(scheduler) -> int:
    return (
        len(scheduler.running)
        + scheduler.num_waiting_for_streaming_input
        + len(scheduler.resumed_streaming_sessions)
    )


def finished_output(outputs, req_id: str):
    """The finished output that one step's `outputs` carry for `req_id`."""
    [output] = [
        o
        for eco in outputs.values()
        for o in eco.outputs
        if o.request_id == req_id and o.finish_reason is not None
    ]
    return output


def new_request_data(output, req_id: str):
    [data] = [r for r in output.scheduled_new_reqs if r.req_id == req_id]
    return data


# Input-driven streams


def open_input_driven(
    scheduler,
    req_id: str,
    *inputs: int | list[int] | Request,
    admitted: bool = True,
) -> Request:
    """Open the stream `req_id` with its first input and queue the rest.

    Args:
        scheduler: A scheduler made with `INPUT_DRIVEN_FACTS`.
        req_id: The stream's request id.
        *inputs: Each input as a `Request`, its token ids or its length.
        admitted: Admit the stream with `admit_stream` and send the first input
            as a continuation; otherwise open it with the first input.

    Returns:
        The request the scheduler holds for the stream.

    """
    assert inputs
    if admitted:
        assert scheduler.admit_stream(admission_request(req_id)) is None
    for i, data in enumerate(inputs):
        if isinstance(data, Request):
            scheduler.add_request(data)
        elif i == 0 and not admitted:
            scheduler.add_request(stream_input(req_id, data))
        else:
            scheduler.add_request(update(req_id, data))
    return scheduler.requests[req_id]


def rows_runner_output(
    output,
    rows: dict[str, list[int]],
    *,
    failed: set[str] | None = None,
    overflow: set[str] | None = None,
) -> ModelRunnerOutput:
    """The runner's output for the scheduled step `output`: each scheduled
    request's row returns the tokens `rows` gives it, none if absent.

    Args:
        output: The `SchedulerOutput` the rows ran.
        rows: Row tokens by request id, 0 to `ROW_BOUND` of them.
        failed: The ids of `failed_req_ids`.
        overflow: The ids of `row_bound_exceeded_req_ids`; pass it only to a
            build whose `ModelRunnerOutput` has the field.

    """
    req_ids = list(output.num_scheduled_tokens)
    kwargs = {} if overflow is None else {"row_bound_exceeded_req_ids": overflow}
    return ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[list(rows.get(r, [])) for r in req_ids],
        failed_req_ids=failed,
        **kwargs,
    )


def rows_step(
    scheduler,
    rows: dict[str, list[int]] | None = None,
    *,
    failed: set[str] | None = None,
    overflow: set[str] | None = None,
):
    """Schedule one step and collect its rows (`rows_runner_output`).

    Returns:
        The `SchedulerOutput` and the outputs `update_from_output` published.

    """
    output = scheduler.schedule()
    outputs = scheduler.update_from_output(
        output,
        rows_runner_output(output, rows or {}, failed=failed, overflow=overflow),
    )
    return output, outputs


def reports(outputs, req_id: str) -> list[EngineCoreOutput]:
    """The completion reports that one step's `outputs` carry for `req_id`, in
    order: non-terminal outputs whose finish reason is `INPUT_COMPLETE`."""
    return [
        o
        for eco in outputs.values()
        for o in eco.outputs
        if o.request_id == req_id
        and o.finish_reason == INPUT_COMPLETE
        and not o.terminal
    ]


def terminal_output(outputs, req_id: str) -> EngineCoreOutput:
    """The one terminal output that one step's `outputs` carry for `req_id`."""
    [output] = [
        o
        for eco in outputs.values()
        for o in eco.outputs
        if o.request_id == req_id and o.terminal
    ]
    return output


def fail_allocation(monkeypatch: pytest.MonkeyPatch, scheduler, *req_ids: str):
    """Make the KV cache manager refuse every slot allocation for `req_ids`, a
    failure that PF-7 rules out and only a broken invariant causes.

    Returns:
        The ids whose allocations fail; clear it to let them allocate again.

    """
    failing = set(req_ids)
    allocate = scheduler.kv_cache_manager.allocate_slots

    def allocate_slots(request, *args, **kwargs):
        if request.request_id in failing:
            return None
        return allocate(request, *args, **kwargs)

    monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", allocate_slots)
    return failing


WHISPER = "openai/whisper-large-v3-turbo"
"""An encoder-decoder model: its prompt does not count its encoder tokens."""
ENCODER_BUDGET = 2048
"""An input budget at least the encoder tokens of the model's largest item, so
that the encoder compute budget equals it."""


def encoder_decoder(monkeypatch: pytest.MonkeyPatch, **kwargs):
    """A scheduler for an input-driven encoder-decoder model whose encoder
    cache holds more than twice its encoder compute budget, which is the input
    budget (`ENCODER_BUDGET`); `kwargs` go to `make_scheduler`."""
    scheduler = make_scheduler(
        monkeypatch,
        facts=INPUT_DRIVEN_FACTS,
        model=WHISPER,
        max_num_batched_tokens=ENCODER_BUDGET,
        encoder_cache_size=4 * ENCODER_BUDGET,
        **kwargs,
    )
    assert scheduler.is_encoder_decoder
    assert scheduler.max_num_encoder_input_tokens == ENCODER_BUDGET
    return scheduler


def over_the_encoder_compute_budget(scheduler, req_id: str, **kwargs) -> Request:
    """An input of four tokens with two audio items at position 0, each within
    the encoder compute budget and together over it; `kwargs` go to
    `stream_input`."""
    length = ENCODER_BUDGET // 2 + 1
    request = stream_input(
        req_id,
        4,
        mm_hashes_list=[[f"{req_id}-first", f"{req_id}-second"]],
        mm_positions=[[PlaceholderRange(offset=0, length=length)] * 2],
        **kwargs,
    )
    for feature in request.mm_features:
        feature.modality = "audio"
    return request


def with_audio(req_id: str, identifier: str, num_embeds: int, **kwargs) -> Request:
    """`stream_input` of four tokens for an encoder-decoder model whose one audio
    item, at position 0, takes `num_embeds` encoder-cache slots."""
    request = stream_input(
        req_id,
        4,
        mm_hashes_list=[[identifier]],
        mm_positions=[[PlaceholderRange(offset=0, length=num_embeds)]],
        **kwargs,
    )
    for feature in request.mm_features:
        feature.modality = "audio"
    return request


LLAVA = "llava-hf/llava-1.5-7b-hf"
LARGE = {"max_model_len": 1024, "max_num_batched_tokens": 2048}
"""Room for inputs whose images exceed the smallest llava encoder cache."""
ENCODER_CACHE = 600
"""An encoder cache just above one llava image, below the input budget."""
CACHED_IMAGE = "cached-image"
"""An image that `hold_cached_image` has a request reference in a step, with
`CACHED_EMBEDS` embeddings."""
CACHED_EMBEDS = 350
REUSED_EMBEDS = 200
"""The embedding count that `reusing_cached_image` gives `CACHED_IMAGE`."""


def with_images(
    req_id: str, prompt: int | list[int], *images: tuple[str, int, int], **kwargs
) -> Request:
    """`stream_input` whose prompt holds `images`, each an identifier, an offset
    and a length."""
    return stream_input(
        req_id,
        prompt,
        mm_hashes_list=[[identifier for identifier, _, _ in images]],
        mm_positions=[[PlaceholderRange(offset=o, length=n) for _, o, n in images]],
        **kwargs,
    )


def hold_cached_image(scheduler, after: int = 0) -> None:
    """Have a request reference `CACHED_IMAGE` with `CACHED_EMBEDS` embeddings
    in a step, ahead of the inputs added after this call. The encoder cache of
    an input-driven model keeps no entry that no request references, so a
    reused identifier meets the entry only in the step that holds it.

    Args:
        scheduler: The scheduler of an input-driven llava model.
        after: The number of steps before the one that holds the image. With
            0 a plain request holds it in the next step; otherwise the stream
            `holder`, opened now and closed after the image, runs a one-token
            input in each of those steps, which keeps it ahead of the streams
            opened after it in `running`.

    """
    image = (CACHED_IMAGE, 5, CACHED_EMBEDS)
    if not after:
        scheduler.add_request(
            with_images("holder", CACHED_EMBEDS + 10, image, resumable=False)
        )
        return
    open_input_driven(
        scheduler,
        "holder",
        *([1] * after),
        with_images("holder", CACHED_EMBEDS + 10, image, continuation=True),
    )
    scheduler.add_request(close("holder"))


def image_scheduler(monkeypatch: pytest.MonkeyPatch, **kwargs):
    """A scheduler of an input-driven llava model whose encoder cache holds
    `ENCODER_CACHE` embeddings; `kwargs` go to `make_scheduler`."""
    return make_scheduler(
        monkeypatch,
        facts=INPUT_DRIVEN_FACTS,
        model=LLAVA,
        encoder_cache_size=ENCODER_CACHE,
        **{**LARGE, **kwargs},
    )


def reusing_cached_image(req_id: str, **kwargs) -> Request:
    """An input whose one image, at offset 5 of a prompt 10 tokens longer,
    reuses `CACHED_IMAGE` with `REUSED_EMBEDS` embeddings, a count that
    differs from the encoder-cache entry's; `kwargs` go to `stream_input`."""
    return with_images(
        req_id, REUSED_EMBEDS + 10, (CACHED_IMAGE, 5, REUSED_EMBEDS), **kwargs
    )


# Preservation


# @spec PSTATE-PRES-001
def test_allocation_failure_does_not_preempt_state_request(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", 4, [TOKEN])
    monkeypatch.setattr(
        scheduler.kv_cache_manager, "allocate_slots", lambda *args, **kwargs: None
    )

    output = scheduler.schedule()

    assert request.status == RequestStatus.RUNNING
    assert not output.preempted_req_ids


# @spec PSTATE-PRES-004
@pytest.mark.parametrize(
    ("tokens", "resumable"),
    [([TOKEN], True), ([EOS], True), ([TOKEN], False)],
    ids=["running_stream", "parked_stream", "single_request"],
)
def test_reset_running_requests_refused_while_state_request_held(
    monkeypatch, tokens, resumable
):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "held-1", 4, tokens, resumable=resumable)

    with pytest.raises(RuntimeError, match="held-1"):
        scheduler.reset_prefix_cache(reset_running_requests=True)

    assert scheduler.requests["held-1"] is request
    assert request.status in (
        RequestStatus.RUNNING,
        RequestStatus.WAITING_FOR_STREAMING_REQ,
    )


# @spec PSTATE-PRES-004 PSTATE-DECL-013
def test_reset_running_requests_still_preempts_ordinary_stream():
    scheduler = create_scheduler(max_num_seqs=1)
    request = open_stream(scheduler, "s", 4, [TOKEN])

    assert scheduler.reset_prefix_cache(reset_running_requests=True)

    assert request.status == RequestStatus.PREEMPTED


# Page initialization and reuse


# @spec PSTATE-PAGE-004 PSTATE-TURN-002
@pytest.mark.parametrize(
    ("request_kwargs", "tokens", "ending"),
    [
        ({}, [TOKEN], "abort"),
        ({}, [EOS], "abort"),
        ({}, [EOS], "close"),
        ({"stop_token_ids": [STOP_TOKEN]}, [TOKEN, STOP_TOKEN], None),
        ({"max_tokens": 2}, [TOKEN, TOKEN], None),
    ],
    ids=["abort_running", "abort_parked", "close_parked", "stop_token", "length"],
)
def test_terminal_finish_returns_state_page_and_row(
    monkeypatch, request_kwargs, tokens, ending
):
    scheduler = make_scheduler(monkeypatch)
    free_before = free_blocks(scheduler)
    open_stream(scheduler, "s", 4, tokens, **request_kwargs)
    assert free_blocks(scheduler) == free_before - (ending is not None)

    if ending == "abort":
        scheduler.finish_requests("s", RequestStatus.FINISHED_ABORTED)
    elif ending == "close":
        scheduler.add_request(close("s"))

    assert "s" not in scheduler.requests
    assert free_blocks(scheduler) == free_before
    assert num_rows(scheduler) == 0


# @spec PSTATE-PAGE-004 PSTATE-ADMIT-002
def test_aborted_admission_releases_its_row(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    free_before = free_blocks(scheduler)
    scheduler.admit_stream(admission_request("a"))

    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)

    assert "a" not in scheduler.requests
    assert num_rows(scheduler) == 0
    assert free_blocks(scheduler) == free_before


# @spec PSTATE-PAGE-007
@pytest.mark.parametrize("admitted", [False, True], ids=["opened", "admitted"])
def test_first_schedule_of_a_stream_carries_no_computed_tokens(monkeypatch, admitted):
    scheduler = make_scheduler(monkeypatch)
    if admitted:
        scheduler.admit_stream(admission_request("s"))
        idle, _ = step(scheduler)
        assert not idle.num_scheduled_tokens
        scheduler.add_request(update("s", 6))
    else:
        scheduler.add_request(stream_input("s", 6))

    first, _ = step(scheduler)

    assert new_request_data(first, "s").num_computed_tokens == 0


# @spec PSTATE-PAGE-007 PSTATE-HIST-001
@pytest.mark.parametrize(
    ("hybrid", "num_computed_tokens"), [(False, 1), (True, 5)], ids=["state", "hybrid"]
)
def test_resumed_turn_carries_its_computed_frontier(
    monkeypatch, hybrid, num_computed_tokens
):
    scheduler = make_scheduler(monkeypatch, hybrid=hybrid)
    open_stream(scheduler, "s", 4, [TOKEN, EOS])
    scheduler.add_request(update("s", 4))

    resumed, _ = step(scheduler)

    assert new_request_data(resumed, "s").num_computed_tokens == num_computed_tokens


# @spec PSTATE-PAGE-007
def test_reused_page_is_fresh_for_its_new_owner(monkeypatch):
    scheduler = make_scheduler(monkeypatch, max_num_seqs=1, num_blocks=2)
    open_stream(scheduler, "old", 4, [TOKEN])
    old_blocks = scheduler.kv_cache_manager.get_block_ids("old")
    scheduler.finish_requests("old", RequestStatus.FINISHED_ABORTED)
    scheduler.add_request(stream_input("new", 4))

    output, _ = step(scheduler)

    assert scheduler.kv_cache_manager.get_block_ids("new") == old_blocks
    assert new_request_data(output, "new").num_computed_tokens == 0


# Fixed page address


def state_pages(scheduler, req_id: str) -> list[list[int]]:
    """The block ids `req_id` holds in each state group."""
    block_ids = scheduler.kv_cache_manager.get_block_ids(req_id)
    return [
        list(block_ids[group_id])
        for group_id, group in enumerate(scheduler.kv_cache_config.kv_cache_groups)
        if not group.manager_config.recomputable
    ]


def sent_state_pages(scheduler, output, req_id: str) -> list[list[int]] | None:
    """The state-group block ids one step sends the worker for `req_id`: all
    of them for a newly scheduled row, the appended ones for a running row."""
    groups = [
        group_id
        for group_id, group in enumerate(scheduler.kv_cache_config.kv_cache_groups)
        if not group.manager_config.recomputable
    ]
    if any(r.req_id == req_id for r in output.scheduled_new_reqs):
        block_ids = new_request_data(output, req_id).block_ids
        return [list(block_ids[g]) for g in groups]
    cached = output.scheduled_cached_reqs
    if req_id not in cached.req_ids:
        return None
    new_block_ids = cached.new_block_ids[cached.req_ids.index(req_id)]
    if new_block_ids is None:
        return [[] for _ in groups]
    return [list(new_block_ids[g]) for g in groups]


# @spec PSTATE-PRES-009 PSTATE-ACC-008
@pytest.mark.parametrize("hybrid", [False, True], ids=["state", "hybrid"])
def test_state_page_keeps_its_block_id_across_turns_parks_folds_and_compaction(
    monkeypatch, hybrid
):
    """The worker never sees another page for a held stream: each resumed turn
    carries the first turn's state block ids, and no step appends one."""
    scheduler = make_scheduler(monkeypatch, hybrid=hybrid)
    request = stream_input("s", 20)
    scheduler.add_request(request)
    first, _ = step(scheduler, {"s": TOKEN})
    pages = state_pages(scheduler, "s")
    assert sent_state_pages(scheduler, first, "s") == pages
    assert all(len(group_pages) == 1 for group_pages in pages)

    def check(output) -> None:
        sent = sent_state_pages(scheduler, output, "s")
        assert sent in (None, pages, [[] for _ in pages])
        assert state_pages(scheduler, "s") == pages

    # A park, idle steps while parked, then a resume that compacts.
    check(step(scheduler, {"s": EOS})[0])
    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    for _ in range(2):
        check(step(scheduler)[0])
    scheduler.add_request(update("s", 10))
    resumed, _ = step(scheduler, {"s": TOKEN})
    assert sent_state_pages(scheduler, resumed, "s") == pages
    check(resumed)

    # A fold of an input queued before the stop, then a second fold.
    for num_tokens in (5, 3):
        scheduler.add_request(update("s", num_tokens))
        check(step(scheduler, {"s": EOS})[0])
        folded, _ = step(scheduler, {"s": TOKEN})
        assert sent_state_pages(scheduler, folded, "s") == pages
        check(folded)
    assert request.status == RequestStatus.RUNNING
    if not hybrid:
        assert request.position_offset > 0


# @spec PSTATE-PRES-009 PSTATE-ACC-008
@pytest.mark.parametrize("ending", ["close", "abort"])
def test_state_page_goes_to_another_request_only_after_terminal_finish(
    monkeypatch, ending
):
    """With one page in the pool, a waiting request gets it neither while the
    stream runs nor while it is parked or folds, only once the stream ends."""
    scheduler = make_scheduler(monkeypatch, max_num_seqs=1, num_blocks=2)
    open_stream(scheduler, "s", 4, [TOKEN])
    pages = state_pages(scheduler, "s")
    scheduler.add_request(stream_input("other", 4, resumable=False))

    def assert_not_handed_over(output) -> None:
        assert "other" not in output.num_scheduled_tokens
        assert scheduler.kv_cache_manager.get_block_ids("other") == ([],)
        assert state_pages(scheduler, "s") == pages

    assert_not_handed_over(step(scheduler, {"s": EOS})[0])
    assert_not_handed_over(step(scheduler)[0])
    scheduler.add_request(update("s", 2))
    assert_not_handed_over(step(scheduler, {"s": TOKEN})[0])
    scheduler.add_request(update("s", 3))
    assert_not_handed_over(step(scheduler, {"s": EOS})[0])
    assert_not_handed_over(step(scheduler, {"s": EOS})[0])
    assert scheduler.requests["s"].status == RequestStatus.WAITING_FOR_STREAMING_REQ

    if ending == "close":
        scheduler.add_request(close("s"))
    else:
        scheduler.finish_requests("s", RequestStatus.FINISHED_ABORTED)
    assert "s" not in scheduler.requests

    output, _ = step(scheduler)
    assert "other" in output.num_scheduled_tokens
    assert state_pages(scheduler, "other") == pages


# Chunked prefill of a state request


# @spec PSTATE-DECL-017
@pytest.mark.parametrize("hybrid", [False, True], ids=["state", "hybrid"])
def test_chunked_first_input_runs_on_one_page_initialized_once(monkeypatch, hybrid):
    """For a model that declares `persistent_state_chunked_prefill`, a first
    input longer than the step's token budget is prefilled in chunks. Every
    chunk runs on the page the first chunk allocated, and core initializes
    that page only in the first chunk's step, so a later chunk continues from
    the state the earlier chunks wrote. Whether the model's output equals an
    unchunked run is the stub model's GPU test."""
    scheduler = make_scheduler(
        monkeypatch,
        hybrid=hybrid,
        facts={"persistent_state_chunked_prefill": True},
        max_num_batched_tokens=8,
    )
    state_groups = [
        group_id
        for group_id, group in enumerate(scheduler.kv_cache_config.kv_cache_groups)
        if not group.manager_config.recomputable
    ]
    request = stream_input("s", 20)
    scheduler.add_request(request)

    chunks, initialized = [], []
    pages = None
    for _ in range(8):
        if request.num_output_tokens:
            break
        output = scheduler.schedule()
        chunks.append(output.num_scheduled_tokens.get("s", 0))
        initialized.append(output.new_state_block_ids)
        if pages is None:
            pages = state_pages(scheduler, "s")
            assert new_request_data(output, "s").num_computed_tokens == 0
        else:
            assert "s" in output.scheduled_cached_reqs.req_ids
            assert sent_state_pages(scheduler, output, "s") in (
                None,
                [[] for _ in pages],
            )
        assert state_pages(scheduler, "s") == pages
        # A partial prefill samples nothing.
        sampled = [[] if request.is_prefill_chunk else [TOKEN]]
        scheduler.update_from_output(
            output, ModelRunnerOutput(req_ids=["s"], sampled_token_ids=sampled)
        )
    else:
        raise AssertionError(f"no output after chunks {chunks}")

    assert chunks == [8, 8, 4]
    assert pages is not None and all(len(group) == 1 for group in pages)
    assert initialized[0] == {
        group_id: group for group_id, group in zip(state_groups, pages, strict=True)
    }
    assert initialized[1:] == [None, None]
    assert list(request.output_token_ids) == [TOKEN]


# Per-request barrier of turn streams


# @spec PSTATE-ASYNC-001
def test_barrier_holds_state_request_while_its_step_is_in_flight(monkeypatch):
    scheduler = make_scheduler(monkeypatch, async_scheduling=True)
    scheduler.add_request(stream_input("s", 4))
    first = scheduler.schedule()
    assert scheduler.requests["s"].num_in_flight_tokens > 0

    second = scheduler.schedule()
    assert "s" not in second.num_scheduled_tokens

    scheduler.update_from_output(
        first, ModelRunnerOutput(req_ids=["s"], sampled_token_ids=[[TOKEN]])
    )
    assert "s" in scheduler.schedule().num_scheduled_tokens


# @spec PSTATE-ASYNC-001
def test_waiting_loop_holds_state_request_with_a_step_in_flight(monkeypatch):
    """The running-loop barrier keeps a parked or resumed turn stream from
    having a step in flight; the waiting loop checks the same predicate in case
    another path ever lets one through, so the count is set directly."""
    scheduler = make_scheduler(monkeypatch, async_scheduling=True)
    request = open_stream(scheduler, "s", 4, [EOS])
    scheduler.add_request(update("s", 4))
    # A resumed request still holds its pages, so it waits in the queue the
    # waiting loop drains first.
    assert request in scheduler.kv_holding_waiting
    request.num_in_flight_tokens = 1

    assert "s" not in scheduler.schedule().num_scheduled_tokens

    request.num_in_flight_tokens = 0
    assert "s" in scheduler.schedule().num_scheduled_tokens


# @spec PSTATE-ASYNC-002
def test_barrier_leaves_other_requests_schedulable(monkeypatch):
    scheduler = make_scheduler(monkeypatch, async_scheduling=True)
    scheduler.add_request(stream_input("held", 4))
    scheduler.schedule()
    scheduler.add_request(stream_input("other", 4))

    output = scheduler.schedule()

    assert set(output.num_scheduled_tokens) == {"other"}


# @spec PSTATE-ASYNC-002 PSTATE-DECL-013
def test_ordinary_model_keeps_async_overlap():
    scheduler = create_scheduler(async_scheduling=True)
    scheduler.add_request(stream_input("s", 4))
    scheduler.schedule()

    assert "s" in scheduler.schedule().num_scheduled_tokens


# Turn boundary and position limit


# @spec PSTATE-TURN-001
def test_eos_parks_state_stream_with_empty_queue(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", 4, [EOS])

    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert scheduler.num_waiting_for_streaming_input == 1
    assert any(scheduler.kv_cache_manager.get_block_ids("s"))


# @spec PSTATE-TURN-001
def test_eos_folds_queued_input_into_state_stream(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", 4, [TOKEN])
    scheduler.add_request(update("s", 4))

    run_turn(scheduler, "s", [EOS])

    assert request.status == RequestStatus.WAITING
    assert request in scheduler.resumed_streaming_sessions
    assert scheduler.num_waiting_for_streaming_input == 0


# @spec PSTATE-TURN-001
def test_eos_before_close_finishes_state_stream_with_stop(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", 4, [TOKEN])
    scheduler.add_request(close("s"))

    run_turn(scheduler, "s", [EOS])

    assert request.status == RequestStatus.FINISHED_STOPPED
    assert "s" not in scheduler.requests


# @spec PSTATE-TURN-015
def test_inputs_accepted_before_close_run_in_order(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", 4, [TOKEN])
    scheduler.add_request(update("s", 5))
    scheduler.add_request(update("s", 6))
    scheduler.add_request(close("s"))

    run_turn(scheduler, "s", [EOS])
    assert len(request.prompt_token_ids) == 1 + 5
    run_turn(scheduler, "s", [EOS])
    assert len(request.prompt_token_ids) == 1 + 6
    run_turn(scheduler, "s", [EOS])

    assert request.status == RequestStatus.FINISHED_STOPPED
    assert "s" not in scheduler.requests


# @spec PSTATE-TURN-015 PSTATE-TURN-002
@pytest.mark.parametrize("admitted", [False, True], ids=["parked", "never_fed"])
def test_close_reaching_parked_stream_finishes_it_stopped(monkeypatch, admitted):
    scheduler = make_scheduler(monkeypatch)
    free_before = free_blocks(scheduler)
    if admitted:
        request = admission_request("s")
        scheduler.admit_stream(request)
    else:
        request = open_stream(scheduler, "s", 4, [EOS])

    scheduler.add_request(close("s"))

    assert request.status == RequestStatus.FINISHED_STOPPED
    assert "s" not in scheduler.requests
    assert num_rows(scheduler) == 0
    assert free_blocks(scheduler) == free_before


# @spec PSTATE-TURN-003 PSTATE-FAIL-002
@pytest.mark.parametrize(
    ("opening", "then", "sampled", "finish_reason", "terminal"),
    [
        ({}, None, EOS, FinishReason.STOP, False),
        ({}, "update", EOS, FinishReason.STOP, False),
        ({}, "close", EOS, FinishReason.STOP, True),
        ({}, "fold_past_limit", EOS, FinishReason.LENGTH, True),
        ({"max_tokens": 1}, None, TOKEN, FinishReason.LENGTH, True),
        ({"num_tokens": MAX_MODEL_LEN - 1}, None, TOKEN, FinishReason.LENGTH, True),
        ({"stop_token_ids": [STOP_TOKEN]}, None, STOP_TOKEN, FinishReason.STOP, True),
        (
            {"repetition_detection": REPEATS},
            "repeat",
            TOKEN,
            FinishReason.REPETITION,
            True,
        ),
        ({}, "model_failure", TOKEN, FinishReason.ERROR, True),
    ],
    ids=[
        "eos_parks",
        "eos_folds",
        "eos_before_close",
        "rejected_fold",
        "max_tokens",
        "max_model_len",
        "stop_token",
        "repetition",
        "model_failure",
    ],
)
def test_finished_output_marks_whether_it_ends_the_stream(
    monkeypatch, opening, then, sampled, finish_reason, terminal
):
    scheduler = make_scheduler(monkeypatch)
    opening = dict(opening)
    num_tokens = opening.pop("num_tokens", 4)
    if then == "fold_past_limit":
        open_stream(scheduler, "s", 20, [EOS])
        scheduler.add_request(update("s", 10))
        scheduler.add_request(update("s", 40))
    else:
        scheduler.add_request(stream_input("s", num_tokens, **opening))
        if then == "update":
            scheduler.add_request(update("s", 4))
        elif then == "close":
            scheduler.add_request(close("s"))
        elif then == "repeat":
            step(scheduler, {"s": sampled})
    runner_kwargs = {"failed_req_ids": {"s"}} if then == "model_failure" else {}

    _, outputs = step(scheduler, {"s": sampled}, **runner_kwargs)

    output = finished_output(outputs, "s")
    assert output.finish_reason == finish_reason
    assert output.terminal is terminal
    assert ("s" in scheduler.requests) is not terminal


# @spec PSTATE-TURN-002
@pytest.mark.parametrize(
    ("num_tokens", "request_kwargs", "tokens", "status"),
    [
        (4, {"max_tokens": 2}, [TOKEN, TOKEN], RequestStatus.FINISHED_LENGTH_CAPPED),
        (
            MAX_MODEL_LEN - 2,
            {},
            [TOKEN, TOKEN],
            RequestStatus.FINISHED_LENGTH_CAPPED,
        ),
        (
            4,
            {"stop_token_ids": [STOP_TOKEN]},
            [TOKEN, STOP_TOKEN],
            RequestStatus.FINISHED_STOPPED,
        ),
        (
            4,
            {"repetition_detection": REPEATS},
            [TOKEN, TOKEN],
            RequestStatus.FINISHED_REPETITION,
        ),
    ],
    ids=["max_tokens", "max_model_len", "stop_token", "repetition"],
)
def test_non_resumable_stop_finishes_state_stream_despite_queued_input(
    monkeypatch, num_tokens, request_kwargs, tokens, status
):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", num_tokens, tokens[:-1], **request_kwargs)
    scheduler.add_request(update("s", 4))

    run_turn(scheduler, "s", tokens[-1:])

    assert request.status == status
    assert "s" not in scheduler.requests


# @spec PSTATE-TURN-002
@pytest.mark.parametrize("tokens", [[TOKEN], [EOS]], ids=["running", "parked"])
def test_abort_finishes_state_stream(monkeypatch, tokens):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", 4, tokens)

    scheduler.finish_requests("s", RequestStatus.FINISHED_ABORTED)

    assert request.status == RequestStatus.FINISHED_ABORTED
    assert "s" not in scheduler.requests


# @spec PSTATE-TURN-008 PSTATE-TURN-009 PSTATE-HIST-003
def test_update_past_position_limit_finishes_state_stream_length_capped(
    monkeypatch,
):
    scheduler = make_scheduler(monkeypatch)
    free_before = free_blocks(scheduler)
    request = park_after_two_turns(scheduler)
    assert free_blocks(scheduler) < free_before

    scheduler.add_request(update("s", 40))

    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert "s" not in scheduler.requests
    assert request not in scheduler.dropped_streaming_updates
    assert free_blocks(scheduler) == free_before


# @spec PSTATE-TURN-008 PSTATE-HIST-003
def test_refused_update_leaves_request_unchanged(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = park_after_two_turns(scheduler)
    prompt = list(request.prompt_token_ids)
    offset = request.position_offset

    scheduler.add_request(update("s", 40))

    assert list(request.prompt_token_ids) == prompt
    assert request.position_offset == offset
    assert request.num_computed_tokens == len(prompt)


# @spec PSTATE-TURN-009 PSTATE-HIST-003 PSTATE-HIST-001
def test_position_limit_uses_compacted_length_for_model_without_positions(
    monkeypatch,
):
    scheduler = make_scheduler(
        monkeypatch, facts={"persistent_state_reads_positions": False}
    )
    request = park_after_two_turns(scheduler)
    assert request.position_offset == 0

    scheduler.add_request(update("s", 40))

    assert request.status == RequestStatus.WAITING
    assert len(request.prompt_token_ids) == 1 + 40
    assert request.position_offset == 0


# @spec PSTATE-TURN-009
def test_position_limit_counts_full_length_for_hybrid_request(monkeypatch):
    scheduler = make_scheduler(monkeypatch, hybrid=True)
    request = park_after_two_turns(scheduler)
    assert request.position_offset == 0

    scheduler.add_request(update("s", 40))

    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert "s" not in scheduler.requests


# @spec PSTATE-TURN-010 PSTATE-TURN-009
@pytest.mark.parametrize(
    ("reads_positions", "position_offset", "final_num_tokens"),
    [(True, 19, MAX_MODEL_LEN - 19), (False, 0, MAX_MODEL_LEN)],
    ids=["reads_positions", "ignores_positions"],
)
def test_decode_stops_at_position_limit(
    monkeypatch, reads_positions, position_offset, final_num_tokens
):
    scheduler = make_scheduler(
        monkeypatch, facts={"persistent_state_reads_positions": reads_positions}
    )
    open_stream(scheduler, "s", 20, [EOS])
    request = scheduler.requests["s"]
    scheduler.add_request(update("s", 10))
    assert request.position_offset == position_offset

    for _ in range(MAX_MODEL_LEN):
        if request.is_finished():
            break
        step(scheduler)

    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert request.num_tokens == final_num_tokens


# @spec PSTATE-TURN-010
def test_running_loop_clamps_a_multi_token_step_to_the_position_length(monkeypatch):
    """A chunked prefill, of a model that declares chunked prefill,
    continuing in the running loop: with 52 dropped positions, 8 computed
    tokens and one sampled token a step, only 3 more fit below the position
    limit, although the budget allows 8. Compaction leaves no request this
    close to the limit mid-prefill, so the offset is set directly."""
    scheduler = make_scheduler(
        monkeypatch,
        facts={"persistent_state_chunked_prefill": True},
        max_num_batched_tokens=8,
    )
    request = stream_input("s", 20)
    scheduler.add_request(request)
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {"s": 8}
    # A partial prefill samples nothing.
    scheduler.update_from_output(
        first, ModelRunnerOutput(req_ids=["s"], sampled_token_ids=[[]])
    )
    request.position_offset = MAX_MODEL_LEN - 8 - 1 - 3

    second = scheduler.schedule()

    assert second.num_scheduled_tokens == {"s": 3}


# @spec PSTATE-TURN-011 PSTATE-TURN-008
@pytest.mark.parametrize(
    ("hybrid", "reads_positions", "continues"),
    [(False, True, False), (False, False, True), (True, True, False)],
    ids=["reads_positions", "ignores_positions", "hybrid"],
)
def test_eos_at_position_limit_parks_and_next_update_meets_the_limit(
    monkeypatch, hybrid, reads_positions, continues
):
    scheduler = make_scheduler(
        monkeypatch,
        hybrid=hybrid,
        facts={"persistent_state_reads_positions": reads_positions},
    )
    request = open_stream(scheduler, "s", MAX_MODEL_LEN - 1, [EOS])
    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ

    scheduler.add_request(update("s", 4))

    if continues:
        assert request.status == RequestStatus.WAITING
        assert len(request.prompt_token_ids) == 1 + 4
    else:
        assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert "s" not in scheduler.requests


# @spec PSTATE-TURN-011
def test_eos_at_turn_budget_parks_state_stream(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", 4, [EOS], max_tokens=1)

    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ


# @spec PSTATE-TURN-011
def test_eos_at_position_limit_keeps_upstream_order_for_single_request(
    monkeypatch,
):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", MAX_MODEL_LEN - 1, [EOS], resumable=False)

    assert request.status == RequestStatus.FINISHED_STOPPED


DUPLEX_FACTS = {"persistent_state_resumable_stops": frozenset({"eos", "max_tokens"})}
"""A model that also declares its per-turn `max_tokens` stop resumable."""


# @spec PSTATE-TURN-012 PSTATE-TURN-001 PSTATE-TURN-003
def test_declared_max_tokens_stop_parks_state_stream(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=DUPLEX_FACTS)
    request = stream_input("s", 4, max_tokens=1)
    scheduler.add_request(request)

    _, outputs = step(scheduler, {"s": TOKEN})

    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert any(scheduler.kv_cache_manager.get_block_ids("s"))
    output = finished_output(outputs, "s")
    assert (output.finish_reason, output.terminal) == (FinishReason.LENGTH, False)


# @spec PSTATE-TURN-012 PSTATE-TURN-001 PSTATE-HIST-001
def test_declared_max_tokens_stop_folds_one_frame_per_turn(monkeypatch):
    """One token per frame: each input folds at the previous frame's stop, and
    history stays one frontier token plus the frame."""
    scheduler = make_scheduler(monkeypatch, facts=DUPLEX_FACTS)
    request = open_stream(scheduler, "s", 2, [], max_tokens=1)
    for _ in range(3):
        scheduler.add_request(update("s", 2, max_tokens=1))

    for _ in range(3):
        run_turn(scheduler, "s", [TOKEN])
        assert request.status == RequestStatus.WAITING
        assert len(request.prompt_token_ids) == 1 + 2
    run_turn(scheduler, "s", [TOKEN])

    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ


# @spec PSTATE-TURN-012 PSTATE-TURN-002
def test_undeclared_max_tokens_stop_ends_state_stream(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", 4, [TOKEN], max_tokens=1)

    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert "s" not in scheduler.requests


# @spec PSTATE-TURN-012 PSTATE-TURN-002
def test_max_tokens_stop_at_the_position_limit_ends_state_stream(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=DUPLEX_FACTS)
    request = open_stream(scheduler, "s", MAX_MODEL_LEN - 1, [TOKEN], max_tokens=1)

    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert "s" not in scheduler.requests


# @spec PSTATE-TURN-012
def test_model_declaring_only_max_tokens_ends_on_eos(monkeypatch):
    scheduler = make_scheduler(
        monkeypatch,
        facts={"persistent_state_resumable_stops": frozenset({"max_tokens"})},
    )
    request = open_stream(scheduler, "s", 4, [EOS])

    assert request.status == RequestStatus.FINISHED_STOPPED
    assert "s" not in scheduler.requests


# @spec PSTATE-TURN-015 PSTATE-TURN-012
@pytest.mark.parametrize(
    ("parked", "status"),
    [
        (False, RequestStatus.FINISHED_LENGTH_CAPPED),
        (True, RequestStatus.FINISHED_STOPPED),
    ],
    ids=["queued_close", "parked_close"],
)
def test_close_after_max_tokens_stop_takes_its_status_from_where_it_waits(
    monkeypatch, parked, status
):
    scheduler = make_scheduler(monkeypatch, facts=DUPLEX_FACTS)
    request = stream_input("s", 4, max_tokens=1)
    scheduler.add_request(request)
    if not parked:
        scheduler.add_request(close("s"))

    _, outputs = step(scheduler, {"s": TOKEN})
    turn_end = finished_output(outputs, "s")
    if parked:
        assert turn_end.terminal is False
        scheduler.add_request(close("s"))
        # The engine core publishes this stream's terminal output.
        assert scheduler.ended_state_streams == [(request, None)]
    else:
        assert (turn_end.finish_reason, turn_end.terminal) == (
            FinishReason.LENGTH,
            True,
        )

    assert request.status == status
    assert "s" not in scheduler.requests


class _ReadyGrammar:
    """Stands for a compiled grammar that accepts every token."""

    def accept_tokens(self, request_id, tokens):
        return True

    def is_terminated(self):
        return False


# @spec PSTATE-TURN-020
@pytest.mark.parametrize("compiled", ["ready", "failed"])
def test_first_input_of_an_admitted_stream_waits_for_its_grammar(monkeypatch, compiled):
    scheduler = make_scheduler(monkeypatch)
    admission = stream_input("s", 0)
    admission.sampling_params = SamplingParams(
        max_tokens=100,
        output_kind=RequestOutputKind.DELTA,
        structured_outputs=StructuredOutputsParams(regex="a+"),
    )
    admission.structured_output_request = StructuredOutputRequest.from_sampling_params(
        admission.sampling_params
    )
    scheduler.admit_stream(admission)
    first = update("s", 4)
    first.sampling_params = admission.sampling_params

    scheduler.add_request(first)

    assert admission.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    assert "s" not in scheduler.schedule().num_scheduled_tokens

    if compiled == "ready":
        admission.structured_output_request.grammar = _ReadyGrammar()
        assert "s" in scheduler.schedule().num_scheduled_tokens
    else:
        admission.structured_output_request.grammar = ValueError("bad schema")
        _, outputs = step(scheduler)
        output = finished_output(outputs, "s")
        assert (output.finish_reason, output.terminal) == (FinishReason.ERROR, True)
        assert output.error is not None and output.error.code == "validation_error"
        assert "s" not in scheduler.requests


def structured_stream_input(req_id: str, num_tokens: int, **kwargs) -> Request:
    request = stream_input(req_id, num_tokens, **kwargs)
    request.sampling_params = SamplingParams(
        max_tokens=100,
        output_kind=RequestOutputKind.DELTA,
        structured_outputs=StructuredOutputsParams(regex="a+"),
    )
    request.structured_output_request = StructuredOutputRequest.from_sampling_params(
        request.sampling_params
    )
    return request


# @spec PSTATE-TURN-015 PSTATE-TURN-020
@pytest.mark.parametrize("compiled", ["ready", "failed"])
def test_close_of_a_stream_whose_grammar_failed_ends_it_with_an_error(
    monkeypatch, compiled
):
    scheduler = make_scheduler(monkeypatch)
    admission = structured_stream_input("s", 0)
    assert scheduler.admit_stream(admission) is None
    admission.structured_output_request.grammar = (
        ValueError("bad schema") if compiled == "failed" else _ReadyGrammar()
    )

    scheduler.add_request(close("s"))

    [(ended, error)] = scheduler.ended_state_streams
    assert ended is admission
    if compiled == "failed":
        assert admission.status == RequestStatus.FINISHED_ERROR
        assert error is not None and error.code == "validation_error"
        assert "bad schema" in error.message
    else:
        assert admission.status == RequestStatus.FINISHED_STOPPED
        assert error is None
    assert "s" not in scheduler.requests


# @spec PSTATE-TURN-020
@pytest.mark.parametrize("state_stream", [True, False], ids=["stream", "single"])
def test_grammar_rejection_ends_a_state_stream_terminally(monkeypatch, state_stream):
    scheduler = make_scheduler(monkeypatch)
    request = stream_input("s", 4, resumable=state_stream)
    scheduler.add_request(request)
    monkeypatch.setattr(
        scheduler.structured_output_manager,
        "accept_tokens",
        lambda request, tokens: False,
    )

    _, outputs = step(scheduler)

    output = finished_output(outputs, "s")
    assert request.status == RequestStatus.FINISHED_ERROR
    assert output.finish_reason == FinishReason.ERROR
    # Only a stream's output ends it for the frontend; a single request ends
    # with its finish reason alone.
    assert output.terminal is state_stream
    assert "s" not in scheduler.requests


# @spec PSTATE-TURN-014
def test_hybrid_request_keeps_full_history_on_fold(monkeypatch):
    scheduler = make_scheduler(monkeypatch, hybrid=True)
    request = open_stream(scheduler, "s", 20, [TOKEN, EOS])

    scheduler.add_request(update("s", 10))

    assert list(request.prompt_token_ids) == [0] * 20 + [TOKEN] + [0] * 10
    assert request.num_computed_tokens == 21
    assert request.position_offset == 0
    assert len(request.block_hashes) == 1


# Bounded history


# @spec PSTATE-HIST-001
@pytest.mark.parametrize("queued", [False, True], ids=["parked", "queued"])
def test_fold_compacts_history_to_frontier_and_new_input(monkeypatch, queued):
    scheduler = make_scheduler(monkeypatch)
    request = stream_input("s", 20)
    scheduler.add_request(request)
    step(scheduler, {"s": TOKEN})
    assert len(request.block_hashes) == 1

    if queued:
        scheduler.add_request(update("s", 10))
    step(scheduler, {"s": EOS})
    if not queued:
        scheduler.add_request(update("s", 10))

    assert list(request.prompt_token_ids) == [TOKEN] + [0] * 10
    assert list(request.all_token_ids) == [TOKEN] + [0] * 10
    assert request.num_prompt_tokens == 11
    assert request.num_computed_tokens == 1
    assert request.block_hashes == []
    assert request.position_offset == 20


# @spec PSTATE-HIST-001
def test_second_fold_adds_dropped_tokens_to_position_offset(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = park_after_two_turns(scheduler)

    assert request.position_offset == 19

    scheduler.add_request(update("s", 5))

    assert request.position_offset == 19 + 10
    assert request.num_computed_tokens == 1
    assert len(request.prompt_token_ids) == 1 + 5


# @spec PSTATE-HIST-002
def test_fold_keeps_only_updates_features_relative_to_compacted_prompt(
    monkeypatch,
):
    scheduler = make_scheduler(monkeypatch, model="llava-hf/llava-1.5-7b-hf")
    request = stream_input(
        "s",
        20,
        mm_hashes_list=[["opening-image"]],
        mm_positions=[[PlaceholderRange(offset=2, length=5)]],
    )
    scheduler.add_request(request)
    run_turn(scheduler, "s", [EOS])
    assert [f.identifier for f in request.mm_features] == ["opening-image"]

    scheduler.add_request(
        update(
            "s",
            10,
            mm_hashes_list=[["update-image"]],
            mm_positions=[[PlaceholderRange(offset=2, length=3)]],
        )
    )

    assert [f.identifier for f in request.mm_features] == ["update-image"]
    assert request.mm_features[0].mm_position.offset == 1 + 2

    # The scheduler drops a request's reference to an encoder input in the same
    # `schedule()` that covers its placeholder, so record what it allocates.
    encoder_cache = scheduler.encoder_cache_manager
    allocated: list[tuple[str, int, str, set[int], set[str], set[str]]] = []
    allocate = encoder_cache.allocate

    def recording_allocate(alloc_request, input_id):
        allocate(alloc_request, input_id)
        allocated.append(
            (
                alloc_request.request_id,
                input_id,
                alloc_request.mm_features[input_id].identifier,
                set(encoder_cache.get_cached_input_ids(alloc_request)),
                set(encoder_cache.request_hash_refs[alloc_request.request_id]),
                set(encoder_cache.cached["update-image"]),
            )
        )

    monkeypatch.setattr(encoder_cache, "allocate", recording_allocate)

    output = scheduler.schedule()

    # The update's image is the request's only encoder input, at its rebased
    # offset inside the compacted prompt.
    assert output.num_scheduled_tokens == {"s": 1 + 10 - 1}
    assert output.scheduled_encoder_inputs == {"s": [0]}
    assert allocated == [("s", 0, "update-image", {0}, {"update-image"}, {"s"})]
    assert "s" not in encoder_cache.cached.get("opening-image", set())
    assert "opening-image" not in encoder_cache.request_hash_refs.get("s", {})


# @spec PSTATE-HIST-006
def test_scheduler_queues_stream_inputs_beyond_the_pending_bound(monkeypatch):
    """`AsyncLLM` bounds pending inputs by backpressure; the scheduler ends no
    stream for the length of its queue."""
    scheduler = make_scheduler(monkeypatch)
    request = open_stream(scheduler, "s", 4, [TOKEN])
    bound = scheduler.scheduler_config.max_pending_stream_inputs

    for _ in range(bound + 2):
        scheduler.add_request(update("s", 4))
    scheduler.add_request(close("s"))

    assert len(request.streaming_queue) == bound + 3
    assert not request.is_finished()


# Admission


# @spec PSTATE-ADMIT-002
def test_admitted_stream_is_a_parked_request_with_an_empty_prompt(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = admission_request("a")

    assert scheduler.admit_stream(request) is None

    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert scheduler.requests["a"] is request
    assert request in scheduler.waiting
    assert scheduler.num_waiting_for_streaming_input == 1
    assert len(request.prompt_token_ids) == 0


# @spec PSTATE-ADMIT-002
def test_first_input_becomes_prompt_and_moves_reservation_without_a_gap(
    monkeypatch,
):
    scheduler = make_scheduler(monkeypatch)
    request = admission_request("a")
    scheduler.admit_stream(request)
    assert num_rows(scheduler) == 1

    scheduler.add_request(update("a", 6))

    assert list(request.prompt_token_ids) == [0] * 6
    assert request.num_prompt_tokens == 6
    assert request.num_computed_tokens == 0
    assert request.position_offset == 0
    assert request.status == RequestStatus.WAITING
    assert scheduler.num_waiting_for_streaming_input == 0
    assert request in scheduler.resumed_streaming_sessions
    assert num_rows(scheduler) == 1

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"a": 6}
    assert not scheduler.resumed_streaming_sessions
    assert num_rows(scheduler) == 1


def _hold_row(scheduler, kind: str, req_id: str) -> None:
    """Make `req_id` a row holder of `kind`, or, for `"single"`, a single
    request that waits for an active row."""
    if kind == "admitted":
        scheduler.admit_stream(admission_request(req_id))
    elif kind == "resumed":
        scheduler.admit_stream(admission_request(req_id))
        scheduler.add_request(update(req_id, 4))
    elif kind == "single":
        scheduler.add_request(stream_input(req_id, 4, resumable=False))
    else:
        open_stream(scheduler, req_id, 4, [EOS if kind == "parked" else TOKEN])


# @spec PSTATE-ADMIT-004
@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("running", "admitted"),
        ("running", "resumed"),
        ("parked", "admitted"),
        ("parked", "resumed"),
        ("admitted", "resumed"),
        ("running", "single"),
        ("single", "admitted"),
    ],
)
@pytest.mark.parametrize("policy", ["fcfs", "priority"])
def test_admission_counts_row_holders_and_waiting_single_requests(
    monkeypatch, first, second, policy
):
    """A single request that waits for an active row counts as a row
    holder does."""
    scheduler = make_scheduler(monkeypatch, max_num_seqs=2, scheduling_policy=policy)
    _hold_row(scheduler, first, "a")
    _hold_row(scheduler, second, "b")

    assert scheduler.admit_stream(admission_request("c")) == "active_limit"
    assert "c" not in scheduler.requests

    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)

    assert scheduler.admit_stream(admission_request("c")) is None


def _open(
    scheduler,
    opener: str,
    req_id: str,
    priority: int = 0,
    arrival_time: float = 0.0,
) -> str | None:
    """Ask core to admit the stream `req_id` of `priority` and `arrival_time`
    through `admit_stream` or an ADD that opens it with a 4-token input."""
    admitted = opener == "admit_stream"
    stream = admission_request(req_id) if admitted else stream_input(req_id, 4)
    stream.priority = priority
    stream.arrival_time = arrival_time
    return (scheduler.admit_stream if admitted else scheduler.open_stream)(stream)


def _wait_for_the_row_b_frees(scheduler) -> Request:
    """Admit `a` and `b`, which hold both active rows, add the single request
    `x` of priority 1 and arrival time 1, which waits for a row, and free
    `b`'s row.

    Returns:
        `x`, which finishes in the step that runs it.

    """
    for req_id in ("a", "b"):
        assert scheduler.admit_stream(admission_request(req_id)) is None
    single = stream_input("x", 4, resumable=False, max_tokens=1)
    single.priority = 1
    single.arrival_time = 1.0
    scheduler.add_request(single)
    output, _ = step(scheduler)
    assert "x" not in output.num_scheduled_tokens
    scheduler.finish_requests("b", RequestStatus.FINISHED_ABORTED)
    return single


# @spec PSTATE-ADMIT-004 PSTATE-ADMIT-018 PSTATE-INPUT-015
@pytest.mark.parametrize(
    ("policy", "priority"),
    [("fcfs", 0), ("priority", 1), ("priority", 2)],
    ids=["fcfs", "equal_priority", "lower_priority"],
)
@pytest.mark.parametrize("opener", ["admit_stream", "opening_add"])
@pytest.mark.parametrize("mode", ["turn", "input_driven"])
def test_stream_is_refused_the_row_a_waiting_single_request_takes_next(
    monkeypatch, mode, opener, policy, priority
):
    """The row that `b` frees is `x`'s: `c`, which arrives before `x`, is
    refused while `x` waits for it and admitted once `x` has run and finished.
    Under first-come-first-served every waiting single request counts. Under
    the priority policy `x` counts when its priority is at most `c`'s: an
    equal priority counts it whatever the arrival order, and so does a
    higher one."""
    facts = INPUT_DRIVEN_FACTS if mode == "input_driven" else None
    scheduler = make_scheduler(
        monkeypatch, max_num_seqs=2, facts=facts, scheduling_policy=policy
    )
    single = _wait_for_the_row_b_frees(scheduler)

    assert _open(scheduler, opener, "c", priority) == "active_limit"
    assert "c" not in scheduler.requests

    output, _ = step(scheduler)
    assert output.num_scheduled_tokens == {"x": 4}
    assert single.is_finished()
    assert _open(scheduler, opener, "c", priority) is None


# @spec PSTATE-ADMIT-004 PSTATE-ADMIT-018
@pytest.mark.parametrize("opener", ["admit_stream", "opening_add"])
@pytest.mark.parametrize("mode", ["turn", "input_driven"])
def test_stream_that_outranks_a_waiting_single_request_is_admitted_past_it(
    monkeypatch, mode, opener
):
    """Under the priority policy `c`, of priority 0, precedes `x`, of priority
    1, in the waiting queue's order, so `x` does not count against `c`'s
    admission to the row that `b` frees."""
    facts = INPUT_DRIVEN_FACTS if mode == "input_driven" else None
    scheduler = make_scheduler(
        monkeypatch, max_num_seqs=2, facts=facts, scheduling_policy="priority"
    )
    _wait_for_the_row_b_frees(scheduler)

    assert _open(scheduler, opener, "c", priority=0, arrival_time=2.0) is None
    assert "c" in scheduler.requests


# @spec PSTATE-ADMIT-004 PSTATE-ADMIT-018
@pytest.mark.parametrize("opener", ["admit_stream", "opening_add"])
@pytest.mark.parametrize("mode", ["turn", "input_driven"])
def test_row_holders_of_any_priority_count_against_a_stream(monkeypatch, mode, opener):
    """Guard: passes on the base. Under the priority policy `a` and `b`, of
    priority 5, hold both active rows, and `c`, of priority 0, is refused."""
    facts = INPUT_DRIVEN_FACTS if mode == "input_driven" else None
    scheduler = make_scheduler(
        monkeypatch, max_num_seqs=2, facts=facts, scheduling_policy="priority"
    )
    for req_id in ("a", "b"):
        assert _open(scheduler, opener, req_id, priority=5) is None

    assert _open(scheduler, opener, "c", priority=0) == "active_limit"
    assert "c" not in scheduler.requests


def _single_with_grammar(req_id: str) -> Request:
    """A single request whose regex grammar has not compiled."""
    params = SamplingParams(
        max_tokens=100,
        output_kind=RequestOutputKind.DELTA,
        structured_outputs=StructuredOutputsParams(regex="a+"),
    )
    (request,) = create_requests(
        num_requests=1, num_tokens=4, req_ids=[req_id], sampling_params=params
    )
    return request


# @spec PSTATE-ADMIT-033 PSTATE-ADMIT-004
def test_turn_single_request_passes_one_whose_grammar_is_not_ready(monkeypatch):
    """`a` holds one of two active rows. `x`, whose grammar has not compiled,
    waits for the other and so counts against a stream's admission; the free
    row goes to `y`, the first single request behind `x` that a step can run,
    and `z` waits."""
    scheduler = make_scheduler(monkeypatch, max_num_seqs=2)
    assert scheduler.admit_stream(admission_request("a")) is None
    pending = _single_with_grammar("x")
    scheduler.add_request(pending)
    assert pending.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    assert scheduler.admit_stream(admission_request("c")) == "active_limit"
    for req_id in ("y", "z"):
        scheduler.add_request(stream_input(req_id, 4, resumable=False))

    output, _ = step(scheduler)

    assert output.num_scheduled_tokens == {"y": 4}


# @spec PSTATE-ADMIT-033
def test_turn_free_row_goes_to_waiting_single_requests_in_priority_order(
    monkeypatch,
):
    """`a` holds one of two active rows. Under the priority policy `y`, which
    arrived after `x` and outranks it, takes the free row."""
    scheduler = make_scheduler(
        monkeypatch, max_num_seqs=2, scheduling_policy="priority"
    )
    assert scheduler.admit_stream(admission_request("a")) is None
    for req_id, priority in (("x", 1), ("y", 0)):
        single = stream_input(req_id, 4, resumable=False)
        single.priority = priority
        scheduler.add_request(single)

    output, _ = step(scheduler)

    assert output.num_scheduled_tokens == {"y": 4}


# @spec PSTATE-ADMIT-033
@pytest.mark.parametrize("cause", ["max_loras", "encoder_compute", "encoder_cache"])
def test_turn_single_request_passes_one_the_step_holds_back(monkeypatch, cause):
    """`a` holds an active row. The step holds `x` back, because the adapter
    limit holds it back or because its multimodal features, which fit an empty
    step, do not fit what `w`'s leave of the encoder compute budget or the
    encoder cache, and the last free row goes to `y`, behind `x`."""
    if cause == "max_loras":
        scheduler = make_scheduler(
            monkeypatch, max_num_seqs=2, lora_config=LoRAConfig(max_loras=1)
        )
        running = stream_input("a", 4, resumable=False)
        running.lora_request = LoRARequest("a-adapter", 1, "/path/a")
        scheduler.add_request(running)
        step(scheduler)
        held_back = stream_input("x", 4, resumable=False)
        held_back.lora_request = LoRARequest("x-adapter", 2, "/path/x")
        expected = {"a": 1, "y": 4}
    else:
        if cause == "encoder_compute":
            scheduler = make_scheduler(
                monkeypatch,
                max_num_seqs=3,
                model=WHISPER,
                max_num_batched_tokens=ENCODER_BUDGET,
                encoder_cache_size=4 * ENCODER_BUDGET,
            )
            # Each item fits the encoder compute budget alone, not both.
            num_embeds = ENCODER_BUDGET // 2 + 1
            ahead = with_audio("w", "w-audio", num_embeds, resumable=False)
            held_back = with_audio("x", "x-audio", num_embeds, resumable=False)
        else:
            scheduler = make_scheduler(
                monkeypatch,
                max_num_seqs=3,
                model="llava-hf/llava-1.5-7b-hf",
                max_model_len=1024,
                max_num_batched_tokens=2048,
                encoder_cache_size=600,
            )
            # Each image fits the encoder cache alone, not both.
            ahead, held_back = (
                stream_input(
                    req_id,
                    num_embeds + 10,
                    resumable=False,
                    mm_hashes_list=[[f"{req_id}-image"]],
                    mm_positions=[[PlaceholderRange(offset=5, length=num_embeds)]],
                )
                for req_id, num_embeds in (("w", 350), ("x", 300))
            )
        assert scheduler.admit_stream(admission_request("a")) is None
        scheduler.add_request(ahead)
        expected = {"w": ahead.num_tokens, "y": 4}
    scheduler.add_request(held_back)
    scheduler.add_request(stream_input("y", 4, resumable=False))

    output, _ = step(scheduler)

    assert output.num_scheduled_tokens == expected
    assert held_back.status == RequestStatus.WAITING


def _first_inputs_behind_a_single_request(scheduler, opener: str) -> Request:
    """Under the priority policy, give the streams `s1` and `s2`, of priority
    1, both active rows and first inputs, through `admit_stream` and an input
    each or through opening ADDs, and add the single request `x`, of priority
    0, which waits for a row ahead of both first inputs.

    Returns:
        `x`.

    """
    for req_id in ("s1", "s2"):
        stream = stream_input(req_id, 0 if opener == "admit_stream" else 4)
        stream.priority = 1
        if opener == "admit_stream":
            assert scheduler.admit_stream(stream) is None
        else:
            assert scheduler.open_stream(stream) is None
    single = stream_input("x", 4, resumable=False)
    single.priority = 0
    scheduler.add_request(single)
    if opener == "admit_stream":
        for req_id in ("s1", "s2"):
            scheduler.add_request(update(req_id, 4))
    return single


# @spec PSTATE-ADMIT-033
@pytest.mark.parametrize("opener", ["admit_stream", "opening_add"])
def test_turn_single_request_waiting_for_a_row_passes_for_first_inputs(
    monkeypatch, opener
):
    """`x` outranks the streams that hold both active rows and waits for one.
    The step passes over `x` and runs both first inputs behind it; `x` keeps
    its place and takes the row that `s1` frees."""
    scheduler = make_scheduler(
        monkeypatch, max_num_seqs=2, scheduling_policy="priority"
    )
    single = _first_inputs_behind_a_single_request(scheduler, opener)

    output, _ = step(scheduler)

    assert output.num_scheduled_tokens == {"s1": 4, "s2": 4}
    assert single.status == RequestStatus.WAITING
    scheduler.finish_requests("s1", RequestStatus.FINISHED_ABORTED)
    output, _ = step(scheduler)
    assert output.num_scheduled_tokens == {"s2": 1, "x": 4}


# @spec PSTATE-ADMIT-033
def test_turn_single_request_whose_grammar_compiled_passes_for_a_first_input(
    monkeypatch,
):
    """`x`'s grammar is compiling, so `y` takes the last free row ahead of it.
    Once the grammar is ready `x` waits for a row, and the step passes over it
    to run the first input of `s`, which was admitted after `x`. `x` then counts
    as waiting, not skipped. `x` keeps its place ahead of `z`, which arrived
    after `y` ran, and takes the row that `y` frees."""
    scheduler = make_scheduler(monkeypatch, max_num_seqs=2)
    pending = _single_with_grammar("x")
    scheduler.add_request(pending)
    assert pending.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    assert scheduler.admit_stream(admission_request("s")) is None
    scheduler.add_request(stream_input("y", 4, resumable=False))
    output, _ = step(scheduler)
    assert output.num_scheduled_tokens == {"y": 4}
    scheduler.add_request(stream_input("z", 4, resumable=False))

    pending.structured_output_request.grammar = _ReadyGrammar()
    scheduler.add_request(update("s", 4))
    output, _ = step(scheduler)

    assert output.num_scheduled_tokens == {"y": 1, "s": 4}
    assert pending.status == RequestStatus.WAITING
    stats = scheduler.make_stats()
    assert pending not in scheduler.deferred_waiting
    assert (stats.num_waiting_reqs, stats.num_skipped_waiting_reqs) == (2, 0)
    scheduler.finish_requests("y", RequestStatus.FINISHED_ABORTED)
    output, _ = step(scheduler)
    assert "x" in output.num_scheduled_tokens
    assert "z" not in output.num_scheduled_tokens


# @spec PSTATE-ADMIT-033
def test_turn_first_input_keeps_the_priority_order_of_the_waiting_queue(
    monkeypatch,
):
    """At one priority the streams `a`, `s` and `w` are admitted, the single
    requests `x`, `y` and `z` then wait, and one active row is free. `s` sits
    above `x` in the priority queue when its first input arrives, the latest of
    all; `x`, the earliest single request, still takes the free row."""
    scheduler = make_scheduler(
        monkeypatch, max_num_seqs=4, scheduling_policy="priority"
    )
    for arrival, req_id in enumerate(("a", "s", "w")):
        stream = admission_request(req_id)
        stream.arrival_time = float(arrival)
        assert scheduler.admit_stream(stream) is None
    for arrival, req_id in enumerate(("x", "y", "z"), start=3):
        single = stream_input(req_id, 4, resumable=False)
        single.arrival_time = float(arrival)
        scheduler.add_request(single)
    first_input = update("s", 4)
    first_input.arrival_time = 6.0
    scheduler.add_request(first_input)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"x": 4, "s": 4}


# @spec PSTATE-ADMIT-033
def test_turn_parked_streams_take_rows_in_the_arrival_order_of_their_inputs(
    monkeypatch,
):
    """Under the priority policy the streams `a`, `b` and `c` park after a turn,
    holding their pages. Their next inputs arrive with reversed arrival times,
    `c`'s earliest. The queue of parked streams then yields `c` first, and the
    step runs all three in the arrival order of their inputs."""
    scheduler = make_scheduler(
        monkeypatch, max_num_seqs=4, scheduling_policy="priority"
    )
    streams = [open_stream(scheduler, req_id, 4, [EOS]) for req_id in "abc"]
    for stream in streams:
        assert stream.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        assert stream in scheduler.kv_holding_waiting
    for req_id, arrival in zip("abc", (300.0, 200.0, 100.0)):
        next_input = update(req_id, 2)
        next_input.arrival_time = arrival
        scheduler.add_request(next_input)

    assert scheduler.kv_holding_waiting.peek_request() is streams[2]
    output, _ = step(scheduler)
    assert set(output.num_scheduled_tokens) == {"a", "b", "c"}
    assert [request.request_id for request in scheduler.running] == ["c", "b", "a"]


# @spec PSTATE-ADMIT-033
@pytest.mark.parametrize("opener", ["admit_stream", "opening_add"])
def test_turn_first_inputs_behind_a_single_request_wait_under_paused_new(
    monkeypatch, opener
):
    """Guard: passes on the base. Under `PAUSED_NEW` a step takes nothing from
    the waiting queue, so no first input runs."""
    scheduler = make_scheduler(
        monkeypatch, max_num_seqs=2, scheduling_policy="priority"
    )
    _first_inputs_behind_a_single_request(scheduler, opener)
    scheduler.set_pause_state(PauseState.PAUSED_NEW)

    output, _ = step(scheduler)

    assert not output.num_scheduled_tokens


# @spec PSTATE-ADMIT-033 PSTATE-TURN-020
def test_turn_scan_stops_at_a_single_request_behind_the_last_first_input(
    monkeypatch,
):
    """Guard: passes on the base. Under the priority policy `r` and the stream
    `s` hold both active rows; `x`, `s`'s first input, `y` and `z` wait in
    that order. `s`'s grammar is compiling, so its first input does not run
    and the rows stay full; `z`'s grammar has compiled since `z` was last
    visited, so a visit would set `z` waiting. Whether the step stops at `x`
    or passes over it and stops at `y`, `y` stays in the waiting queue and is
    not skipped, and `z` is not visited."""
    scheduler = make_scheduler(
        monkeypatch, max_num_seqs=2, scheduling_policy="priority"
    )
    scheduler.add_request(stream_input("r", 4, resumable=False))
    step(scheduler)
    admission = structured_stream_input("s", 0)
    admission.priority = 1
    assert scheduler.admit_stream(admission) is None
    single = stream_input("y", 4, resumable=False)
    unvisited = _single_with_grammar("z")
    for priority, request in enumerate(
        (stream_input("x", 4, resumable=False), single, unvisited)
    ):
        request.priority = 2 * priority
        scheduler.add_request(request)
    unvisited.structured_output_request.grammar = _ReadyGrammar()
    first = update("s", 4)
    first.sampling_params = admission.sampling_params
    scheduler.add_request(first)
    assert admission.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR

    output, _ = step(scheduler)

    assert output.num_scheduled_tokens == {"r": 1}
    assert single in scheduler.waiting
    assert single not in scheduler.deferred_waiting
    assert unvisited.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR


# @spec PSTATE-ADMIT-033
def test_turn_single_request_waiting_for_a_row_counts_as_waiting_not_skipped(
    monkeypatch,
):
    """Guard: passes on the base. Whether the step passes over `x` or stops at
    it, `x` counts among the waiting requests and not the skipped ones. The
    streams open with ADDs, so that no admitted stream is skipped."""
    scheduler = make_scheduler(
        monkeypatch, max_num_seqs=2, scheduling_policy="priority"
    )
    single = _first_inputs_behind_a_single_request(scheduler, "opening_add")

    step(scheduler)

    stats = scheduler.make_stats()
    assert single in scheduler.waiting
    assert single not in scheduler.deferred_waiting
    assert stats.num_skipped_waiting_reqs == 0
    assert stats.num_waiting_reqs == len(scheduler.waiting)


# @spec PSTATE-ADMIT-024
@pytest.mark.parametrize(
    "pause_state",
    [PauseState.UNPAUSED, PauseState.PAUSED_NEW],
    ids=["unpaused", "paused_new"],
)
def test_unfinished_count_subtracts_only_the_awaiting_streams_each_queue_holds(
    monkeypatch, pause_state
):
    """Of a running, a parked and an admitted stream without input, only the
    running one is unfinished. Under `PAUSED_NEW` the count reads
    `kv_holding_waiting`, which holds the parked stream but not the admitted
    one, so the admitted stream is not subtracted from it."""
    scheduler = make_scheduler(monkeypatch, max_num_seqs=3)
    for kind in ("running", "parked", "admitted"):
        _hold_row(scheduler, kind, kind)
    assert scheduler.requests["parked"] in scheduler.kv_holding_waiting
    assert scheduler.requests["admitted"] not in scheduler.kv_holding_waiting
    scheduler.set_pause_state(pause_state)

    assert scheduler.get_num_unfinished_requests() == len(scheduler.running) == 1


# Per-request failure and terminal precedence


# @spec PSTATE-FAIL-002 PSTATE-ADMIT-014
def test_reported_failure_finishes_only_its_request_before_its_tokens_and_stop(
    monkeypatch,
):
    scheduler = make_scheduler(monkeypatch)
    failed = stream_input("failed", 4)
    healthy = stream_input("healthy", 4)
    scheduler.add_request(failed)
    scheduler.add_request(healthy)

    _, outputs = step(
        scheduler,
        {"failed": EOS, "healthy": TOKEN},
        failed_req_ids={"failed"},
    )

    assert failed.status == RequestStatus.FINISHED_ERROR
    assert list(failed.output_token_ids) == []
    assert "failed" not in scheduler.requests
    assert healthy.status == RequestStatus.RUNNING
    assert list(healthy.output_token_ids) == [TOKEN]
    emitted = {o.request_id: o for o in outputs[0].outputs}
    assert emitted["failed"].finish_reason == FinishReason.ERROR
    assert emitted["failed"].new_token_ids == []
    assert emitted["healthy"].new_token_ids == [TOKEN]


# @spec PSTATE-FAIL-002 PSTATE-FAIL-013 PSTATE-REPORT-006
@pytest.mark.parametrize(
    ("stream_mode", "end"),
    [
        ("turn", "failed"),
        ("turn", "aborted"),
        ("input_driven", "failed"),
        ("input_driven", "overflow"),
        ("input_driven", "aborted"),
    ],
)
def test_ended_row_delivers_no_token_values(monkeypatch, stream_mode, end):
    """The `token_values` rows of a row that failed, overflowed the row bound
    or was aborted in flight are discarded with its tokens; every output
    carries exactly the rows of its own tokens."""
    input_driven = stream_mode == "input_driven"
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS if input_driven else None
    )
    scheduler.num_token_values = 2
    for req_id in ("ended", "healthy"):
        if input_driven:
            open_input_driven(scheduler, req_id, 4)
        else:
            scheduler.add_request(stream_input(req_id, 4))

    output = scheduler.schedule()
    req_ids = list(output.num_scheduled_tokens)
    # An input-driven row may carry several tokens; a turn step samples one.
    width = 2 if input_driven else 1
    sampled = {"ended": [EOS, TOKEN][:width], "healthy": [TOKEN, TOKEN][:width]}
    # Row i, position j: (token, 10 * i + j), unique per row and position.
    token_values = np.array(
        [
            [[t, 10 * i + j] for j, t in enumerate(sampled[r])]
            for i, r in enumerate(req_ids)
        ],
        dtype=np.float32,
    )
    if end == "aborted":
        scheduler.finish_requests("ended", RequestStatus.FINISHED_ABORTED)
    outputs = scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[sampled[r] for r in req_ids],
            failed_req_ids={"ended"} if end == "failed" else None,
            row_bound_exceeded_req_ids={"ended"} if end == "overflow" else None,
            token_values=token_values,
        ),
    )

    emitted = [o for client in outputs.values() for o in client.outputs]
    with_rows = [o for o in emitted if o.new_token_values is not None]
    assert [o.request_id for o in with_rows] == ["healthy"]
    (healthy,) = with_rows
    row = req_ids.index("healthy")
    np.testing.assert_array_equal(
        healthy.new_token_values, token_values[row, : len(healthy.new_token_ids)]
    )
    assert all(not o.new_token_ids for o in emitted if o.request_id == "ended")


MODEL_FAILURE_MESSAGE = "The model could not advance the request's state"
"""The message of the `RequestError` a failed row carries (PSTATE-FAIL-002)."""


# @spec PSTATE-FAIL-002
@pytest.mark.parametrize("parked", [False, True], ids=["running", "parked"])
def test_reported_failure_carries_a_model_failure_error(
    monkeypatch, caplog_vllm, parked
):
    """The finished output carries a `model_failure` error that is not
    retryable, so a client raises `GenerationError`, and core logs a warning
    that names the request."""
    scheduler = make_scheduler(monkeypatch)
    if parked:
        open_stream(scheduler, "stream-7", 4, [EOS])
        scheduler.add_request(stream_input("other", 4))
    else:
        scheduler.add_request(stream_input("stream-7", 4))

    _, outputs = step(scheduler, failed_req_ids={"stream-7"})

    output = finished_output(outputs, "stream-7")
    assert output.finish_reason == FinishReason.ERROR
    assert output.new_token_ids == []
    assert output.error == RequestError(
        code="model_failure", message=MODEL_FAILURE_MESSAGE, retryable=False
    )
    assert type(output.error.to_exception()) is GenerationError
    assert [
        r.getMessage()
        for r in caplog_vllm.records
        if r.levelno == logging.WARNING and "stream-7" in r.getMessage()
    ] == ["Request stream-7: the model could not advance the request's state."]


# @spec PSTATE-FAIL-002
def test_reported_failure_finishes_parked_stream(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    parked = open_stream(scheduler, "parked", 4, [EOS])
    scheduler.add_request(stream_input("running", 4))

    step(scheduler, failed_req_ids={"parked"})

    assert parked.status == RequestStatus.FINISHED_ERROR
    assert "parked" not in scheduler.requests
    assert scheduler.requests["running"].status == RequestStatus.RUNNING


# @spec PSTATE-ADMIT-014
def test_abort_ahead_of_failure_report_fixes_aborted_outcome(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = stream_input("s", 4)
    scheduler.add_request(request)
    output = scheduler.schedule()
    scheduler.finish_requests("s", RequestStatus.FINISHED_ABORTED)

    outputs = scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=["s"], sampled_token_ids=[[TOKEN]], failed_req_ids={"s"}
        ),
    )

    assert request.status == RequestStatus.FINISHED_ABORTED
    assert not outputs.get(0) or not outputs[0].outputs


# @spec PSTATE-ADMIT-014
def test_abort_after_failure_keeps_error_outcome(monkeypatch):
    scheduler = make_scheduler(monkeypatch)
    request = stream_input("s", 4)
    scheduler.add_request(request)
    step(scheduler, failed_req_ids={"s"})

    scheduler.finish_requests("s", RequestStatus.FINISHED_ABORTED)

    assert request.status == RequestStatus.FINISHED_ERROR


# Configuration


# @spec PSTATE-DECL-037
@pytest.mark.parametrize("mode", ["input_driven", "turn"])
def test_nonzero_watermark_is_refused_for_a_state_model(monkeypatch, mode):
    """A state model never preempts, and its cache holds every active request
    at its largest, so the watermark only delays a request that fits."""
    facts = INPUT_DRIVEN_FACTS if mode == "input_driven" else None
    with pytest.raises(
        ValueError,
        match=r"--watermark \(SchedulerConfig\.watermark\) "
        "is not supported for this model",
    ):
        make_scheduler(monkeypatch, facts=facts, watermark=0.01)


# Ordinary models


# @spec PSTATE-DECL-037
def test_nonzero_watermark_is_accepted_for_an_ordinary_model():
    """Guard: passes on the base."""
    scheduler = create_scheduler(watermark=0.01)

    assert scheduler.scheduler_config.watermark == 0.01


# @spec PSTATE-DECL-013
@pytest.mark.parametrize("max_tokens", [1, 2])
def test_ordinary_stream_parks_on_length_stop(max_tokens):
    scheduler = create_scheduler()
    request = open_stream(
        scheduler, "s", 4, [TOKEN] * max_tokens, max_tokens=max_tokens
    )

    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert scheduler.num_waiting_for_streaming_input == 1


# @spec PSTATE-DECL-013
def test_ordinary_stream_folds_full_history():
    scheduler = create_scheduler()
    request = open_stream(scheduler, "s", 20, [TOKEN, EOS])

    scheduler.add_request(stream_input("s", 10))

    assert list(request.prompt_token_ids) == [0] * 20 + [TOKEN] + [0] * 10
    assert request.num_computed_tokens == 21
    assert len(request.block_hashes) == 1


# @spec PSTATE-DECL-013
def test_ordinary_stream_parks_on_eos_at_max_model_len():
    scheduler = create_scheduler(max_model_len=MAX_MODEL_LEN, block_size=BLOCK_SIZE)
    request = open_stream(scheduler, "s", MAX_MODEL_LEN - 1, [EOS])

    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ


# @spec PSTATE-DECL-013
def test_ordinary_stream_closed_while_parked_is_aborted_without_output():
    scheduler = create_scheduler()
    request = open_stream(scheduler, "s", 4, [EOS])

    scheduler.add_request(stream_input("s", 4, resumable=False))
    _, outputs = step(scheduler)

    assert request.status == RequestStatus.FINISHED_ABORTED
    assert "s" not in scheduler.requests
    assert not any(o.request_id == "s" for eco in outputs.values() for o in eco.outputs)
