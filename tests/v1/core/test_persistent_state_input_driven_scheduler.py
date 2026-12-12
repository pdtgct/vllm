# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler input path of input-driven streams: arrival, promotion, delivery,
bookkeeping, budgets and the deferred queue.

An input-driven model declares `persistent_state_stream_mode = "input_driven"`.
Its stream stays resident, takes each input whole in place of the previous one
and never feeds an emitted token back as input. Reports, stops, failures, ends
and the idle state are in `test_persistent_state_input_driven_lifecycle.py`.
"""

from collections import deque

import pytest

import vllm.v1.core.sched.scheduler as scheduler_module
from vllm.multimodal.inputs import PlaceholderRange
from vllm.sampling_params import (
    RequestOutputKind,
    SamplingParams,
    StructuredOutputsParams,
)
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import FinishReason
from vllm.v1.request import Request, RequestStatus

from .persistent_state_history import (
    MAX_INPUT,
    MAX_PENDING,
    NUM_TURNS,
    _check_bounded,
    _input_len,
    _measured,
    retained_bytes,
)
from .test_persistent_state_scheduler import (
    EOS,
    INPUT_COMPLETE,
    INPUT_DRIVEN_FACTS,
    MAX_MODEL_LEN,
    REPEATS,
    ROW_BOUND,
    STOP_TOKEN,
    TOKEN,
    admission_request,
    close,
    encoder_decoder,
    free_blocks,
    make_scheduler,
    new_request_data,
    open_input_driven,
    over_the_encoder_compute_budget,
    rows_runner_output,
    rows_step,
    sent_state_pages,
    state_pages,
    stream_input,
    terminal_output,
    update,
)

pytestmark = pytest.mark.cpu_test

LLAVA = "llava-hf/llava-1.5-7b-hf"
BUDGET = 16
"""A token budget below `MAX_MODEL_LEN`, so that it binds before the length."""
LARGE = {"max_model_len": 1024, "max_num_batched_tokens": 2048}
"""Room for inputs whose images exceed the smallest llava encoder cache."""
ENCODER_CACHE = 600
"""An encoder cache just above one llava image, below the input budget."""


def input_driven(monkeypatch, *, facts=None, **kwargs):
    """A scheduler for an input-driven model; `kwargs` go to `make_scheduler`."""
    return make_scheduler(
        monkeypatch, facts={**INPUT_DRIVEN_FACTS, **(facts or {})}, **kwargs
    )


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


def with_params(request: Request, **fields) -> Request:
    """`request` with `DELTA` sampling parameters that set `fields`, processed
    as `create_requests` processes them."""
    params = SamplingParams(
        max_tokens=100, output_kind=RequestOutputKind.DELTA, **fields
    )
    params.update_from_generation_config({}, EOS)
    request.sampling_params = params
    return request


def idle_streams(scheduler, *req_ids: str) -> None:
    """Admit each stream and run a one-token first input, so that each is idle
    and a later input returns it to the tail of `running`."""
    for req_id in req_ids:
        open_input_driven(scheduler, req_id, 1)
    rows_step(scheduler)


def send(scheduler, req_id: str, *inputs: int | list[int]) -> None:
    """Add each of `inputs` to the stream `req_id`, in order."""
    for data in inputs:
        scheduler.add_request(update(req_id, data))


def schedules(scheduler, num_steps: int) -> list[dict[str, int]]:
    """The tokens each of `num_steps` steps schedules, by request id."""
    return [
        dict(rows_step(scheduler)[0].num_scheduled_tokens) for _ in range(num_steps)
    ]


def scheduled_layout(output, req_id: str) -> list[int]:
    """The tokens one step sends the worker for `req_id`: the prompt of a new
    request, or the compacted layout of a delivery."""
    if any(r.req_id == req_id for r in output.scheduled_new_reqs):
        return list(new_request_data(output, req_id).prompt_token_ids)
    return list(output.scheduled_cached_reqs.new_prompt_token_ids[req_id])


def published(outputs, req_id: str) -> list:
    """The outputs one step's `outputs` carry for `req_id`, in order."""
    return [
        o for eco in outputs.values() for o in eco.outputs if o.request_id == req_id
    ]


# Arrival and promotion


# @spec PSTATE-INPUT-001 PSTATE-ADMIT-002
def test_only_the_first_input_passes_through_the_session_update(monkeypatch):
    scheduler = input_driven(monkeypatch)
    calls: list[str] = []
    update_as_session = scheduler._update_request_as_session

    def spy(session, streaming_update):
        calls.append(session.request_id)
        return update_as_session(session, streaming_update)

    monkeypatch.setattr(scheduler, "_update_request_as_session", spy)
    request = open_input_driven(scheduler, "s", [1, 2, 3])

    assert list(request.prompt_token_ids) == [1, 2, 3]
    assert request.num_computed_tokens == 0
    assert request.status == RequestStatus.WAITING
    assert request in scheduler.waiting

    send(scheduler, "s", [4], [5, 6], [7])
    assert schedules(scheduler, 4) == [{"s": 3}, {"s": 1}, {"s": 2}, {"s": 1}]
    assert calls == ["s"]


# @spec PSTATE-INPUT-002
def test_later_inputs_and_the_close_queue_and_no_row_folds_them(monkeypatch):
    """The first row's tokens join nothing: the request holds the compacted
    layout of the next input."""
    scheduler = input_driven(monkeypatch)
    request = open_input_driven(scheduler, "s", [1, 2, 3], [4, 5])
    scheduler.add_request(close("s"))
    assert len(request.streaming_queue) == 2

    rows_step(scheduler, {"s": [TOKEN, TOKEN]})

    assert list(request.prompt_token_ids) == [3, 4, 5]
    assert list(request.all_token_ids) == [3, 4, 5]
    assert len(request.streaming_queue) == 1


# @spec PSTATE-INPUT-003
def test_input_arriving_after_the_first_schedule_is_promoted_at_once(monkeypatch):
    scheduler = input_driven(monkeypatch)
    request = open_input_driven(scheduler, "s", [1, 2, 3])
    scheduler.schedule()

    scheduler.add_request(update("s", [4, 5]))

    assert list(request.prompt_token_ids) == [3, 4, 5]
    assert not request.streaming_queue


# @spec PSTATE-INPUT-003
def test_schedule_promotes_the_next_queued_input_and_not_before(monkeypatch):
    scheduler = input_driven(monkeypatch)
    request = open_input_driven(scheduler, "s", [1, 2, 3], [4, 5], [6])
    assert list(request.prompt_token_ids) == [1, 2, 3]
    assert len(request.streaming_queue) == 2

    rows_step(scheduler)
    assert list(request.prompt_token_ids) == [3, 4, 5]
    second = scheduler.schedule()

    assert second.num_scheduled_tokens == {"s": 2}
    assert list(request.prompt_token_ids) == [5, 6]


# @spec PSTATE-INPUT-004 PSTATE-HIST-002 PSTATE-INPUT-025
def test_promotion_rebinds_the_request_to_the_compacted_layout(monkeypatch):
    scheduler = input_driven(monkeypatch, model=LLAVA)
    first = with_images("s", list(range(1, 21)), ("first", 2, 5), continuation=True)
    second = with_images("s", list(range(21, 31)), ("second", 2, 3), continuation=True)
    second.arrival_time = first.arrival_time + 1.0
    request = open_input_driven(scheduler, "s", first, second)
    prompt = request.prompt_token_ids
    all_token_ids = request._all_token_ids
    mm_features = request.mm_features
    freed: list[list[str]] = []
    free = scheduler.encoder_cache_manager.free

    def recording_free(freed_request):
        freed.append([f.identifier for f in freed_request.mm_features])
        free(freed_request)

    monkeypatch.setattr(scheduler.encoder_cache_manager, "free", recording_free)

    scheduler.schedule()

    layout = [20, *range(21, 31)]
    assert list(request.prompt_token_ids) == layout
    assert list(request.all_token_ids) == layout
    assert freed == [["first"]]
    assert not scheduler.encoder_cache_manager.get_cached_input_ids(request)
    assert request.prompt_token_ids is not prompt
    assert request._all_token_ids is not all_token_ids
    assert request.mm_features is not mm_features
    assert [(f.identifier, f.mm_position.offset) for f in request.mm_features] == [
        ("second", 1 + 2)
    ]
    assert request.num_prompt_tokens == len(layout)
    assert request.num_computed_tokens == 1
    assert request.block_hashes == []
    assert request.arrival_time == second.arrival_time
    assert request.position_offset == 20 - 1


# @spec PSTATE-INPUT-005 PSTATE-INPUT-006
def test_promotion_leaves_scheduler_outputs_already_built_unchanged(monkeypatch):
    """Three schedules run before any output returns; each output keeps the
    input it was built from."""
    scheduler = input_driven(monkeypatch, async_scheduling=True)
    request = open_input_driven(scheduler, "s", [1, 2, 3], [4, 5], [6, 7], [8])

    outputs = [scheduler.schedule() for _ in range(3)]

    assert [o.num_scheduled_tokens for o in outputs] == [{"s": 3}, {"s": 2}, {"s": 2}]
    assert request.num_in_flight_tokens == 3 + 2 + 2
    assert list(request.prompt_token_ids) == [7, 8]
    assert [scheduled_layout(o, "s") for o in outputs] == [
        [1, 2, 3],
        [3, 4, 5],
        [5, 6, 7],
    ]


# Input frontier and rows


# @spec PSTATE-INPUT-006 PSTATE-ASYNC-007
def test_frontier_advances_at_schedule_and_never_moves_back(monkeypatch):
    scheduler = input_driven(monkeypatch, async_scheduling=True)
    open_input_driven(scheduler, "s", 3, 2)

    first, second = scheduler.schedule(), scheduler.schedule()

    assert [first.num_scheduled_tokens, second.num_scheduled_tokens] == [
        {"s": 3},
        {"s": 2},
    ]
    for output in (first, second):
        scheduler.update_from_output(output, rows_runner_output(output, {"s": [TOKEN]}))
        assert "s" not in scheduler.schedule().num_scheduled_tokens


# @spec PSTATE-INPUT-007
def test_row_applies_exactly_the_held_input(monkeypatch):
    """No held input, no row: the first row is the whole prompt and each later
    row the input alone, its frontier token already computed."""
    scheduler = input_driven(monkeypatch)
    open_input_driven(scheduler, "s", 4)
    steps = [rows_step(scheduler, {"s": [TOKEN]})[0], rows_step(scheduler)[0]]
    for num_tokens in (2, 1):
        scheduler.add_request(update("s", num_tokens))
        steps.append(rows_step(scheduler, {"s": [TOKEN]})[0])

    assert [o.num_scheduled_tokens for o in steps] == [
        {"s": 4},
        {},
        {"s": 2},
        {"s": 1},
    ]


# @spec PSTATE-ASYNC-007
def test_no_barrier_or_length_hold_back_for_an_input_driven_stream(monkeypatch):
    """With `max_tokens=1` a turn stream would be held back by both."""
    scheduler = input_driven(monkeypatch, async_scheduling=True)
    assert scheduler.admit_stream(stream_input("s", 0, max_tokens=1)) is None
    for num_tokens in (3, 2):
        scheduler.add_request(update("s", num_tokens, max_tokens=1))
    scheduler.schedule()
    assert scheduler.requests["s"].num_in_flight_tokens == 3

    assert scheduler.schedule().num_scheduled_tokens == {"s": 2}


# @spec PSTATE-ASYNC-008 PSTATE-INPUT-006
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_each_input_reaches_the_model_once_in_order(monkeypatch, async_scheduling):
    scheduler = input_driven(monkeypatch, async_scheduling=async_scheduling)
    inputs = [[1, 2], [3, 4, 5], [6], [7, 8]]
    open_input_driven(scheduler, "s", *inputs)

    if async_scheduling:
        outputs = [scheduler.schedule() for _ in inputs]
        for output in outputs:
            scheduler.update_from_output(
                output, rows_runner_output(output, {"s": [TOKEN]})
            )
    else:
        outputs = [rows_step(scheduler, {"s": [TOKEN]})[0] for _ in inputs]

    assert [o.num_scheduled_tokens.get("s") for o in outputs] == [2, 3, 1, 2]
    assert [scheduled_layout(o, "s") for o in outputs] == [
        [1, 2],
        [2, 3, 4, 5],
        [5, 6],
        [6, 7, 8],
    ]
    assert "s" not in scheduler.schedule().num_scheduled_tokens


# @spec PSTATE-ASYNC-008 PSTATE-PRES-001
def test_allocation_failure_neither_preempts_nor_repeats_the_held_input(
    monkeypatch,
):
    scheduler = input_driven(monkeypatch)
    request = open_input_driven(scheduler, "s", 3, 2)
    rows_step(scheduler)
    allocate = scheduler.kv_cache_manager.allocate_slots
    failing = True

    def allocate_slots(*args, **kwargs):
        return None if failing else allocate(*args, **kwargs)

    monkeypatch.setattr(scheduler.kv_cache_manager, "allocate_slots", allocate_slots)

    output, _ = rows_step(scheduler)
    assert not output.preempted_req_ids
    assert not request.is_finished()
    scheduled = [output.num_scheduled_tokens.get("s")]
    failing = False
    for _ in range(2):
        output, _ = rows_step(scheduler)
        assert not output.preempted_req_ids
        scheduled.append(output.num_scheduled_tokens.get("s"))

    assert [n for n in scheduled if n is not None] == [2]


# @spec PSTATE-ASYNC-008 PSTATE-DECL-021
def test_no_stop_of_an_input_driven_stream_is_resumed(monkeypatch):
    """The model declares `"eos"` resumable, which only a turn stream reads."""
    scheduler = input_driven(monkeypatch)
    request = open_input_driven(scheduler, "s", 3, 2)
    returned: list[bool] = []
    handle_stopped_request = scheduler._handle_stopped_request

    def spy(stopped):
        finished = handle_stopped_request(stopped)
        returned.append(finished)
        return finished

    monkeypatch.setattr(scheduler, "_handle_stopped_request", spy)

    rows_step(scheduler, {"s": [TOKEN, EOS]})

    assert request.status == RequestStatus.FINISHED_STOPPED
    assert "s" not in scheduler.requests
    assert False not in returned


# Async-scheduling bookkeeping


# @spec PSTATE-ASYNC-009
def test_async_schedule_adds_no_placeholders_for_an_input_driven_stream(
    monkeypatch,
):
    scheduler = input_driven(monkeypatch, async_scheduling=True)
    request = open_input_driven(scheduler, "s", [1, 2, 3], [4, 5])

    for _ in range(2):
        scheduler.schedule()
        assert request.num_output_placeholders == 0
        assert request.num_output_placeholder_steps == 0
        assert request.spec_token_ids == []
        assert request.next_decode_eligible_step == 0

    assert request.num_in_flight_tokens == 3 + 2
    assert request.num_computed_tokens == 1 + 2
    assert list(request.prompt_token_ids) == [3, 4, 5]


# @spec PSTATE-ASYNC-010
def test_rows_advance_counters_by_the_input_and_append_no_token(monkeypatch):
    scheduler = input_driven(monkeypatch)
    request = open_input_driven(scheduler, "s", [1, 2, 3])

    output = scheduler.schedule()
    assert (request.num_computed_tokens, request.num_in_flight_tokens) == (3, 3)
    scheduler.update_from_output(
        output, rows_runner_output(output, {"s": [TOKEN] * ROW_BOUND})
    )

    assert list(request.all_token_ids) == [1, 2, 3]
    assert list(request.output_token_ids) == []
    assert request.num_in_flight_tokens == 0
    scheduler.add_request(update("s", [4, 5]))
    scheduler.schedule()
    assert (request.num_computed_tokens, request.num_in_flight_tokens) == (1 + 2, 2)


# @spec PSTATE-ASYNC-011 PSTATE-TURN-010
@pytest.mark.parametrize("mode", ["input_driven", "turn"])
def test_check_stop_is_not_called_for_rows_of_an_input_driven_model(monkeypatch, mode):
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS if mode == "input_driven" else None
    )
    calls: list[str] = []
    check_stop = scheduler_module.check_stop

    def spy(request, *args, **kwargs):
        calls.append(request.request_id)
        return check_stop(request, *args, **kwargs)

    monkeypatch.setattr(scheduler_module, "check_stop", spy)
    if mode == "input_driven":
        open_input_driven(scheduler, "s", 4)
    else:
        scheduler.add_request(stream_input("s", 4))

    rows_step(scheduler, {"s": [TOKEN]})

    assert bool(calls) is (mode == "turn")


# @spec PSTATE-HIST-013 PSTATE-ASYNC-010
def test_emitted_tokens_are_never_retained(monkeypatch):
    """1,000 rows of `ROW_BOUND` tokens; the model reads no positions, so the
    stream never meets the position limit."""
    scheduler = input_driven(
        monkeypatch, facts={"persistent_state_reads_positions": False}
    )
    request = open_input_driven(scheduler, "s", [1])

    for i in range(1000):
        rows_step(scheduler, {"s": [TOKEN] * ROW_BOUND})
        assert request.num_output_tokens == 0
        scheduler.add_request(update("s", [i % 7 + 1]))

    assert list(request.output_token_ids) == []
    assert request.num_tokens == len(request.prompt_token_ids) == 2


def _row_len(turn: int) -> int:
    return turn % (ROW_BOUND + 1)


# @spec PSTATE-HIST-008 PSTATE-HIST-012 PSTATE-HIST-013
def test_input_driven_scheduler_request_history_stays_bounded_over_many_inputs(
    monkeypatch,
):
    """Under async scheduling, with as many steps in flight as the batch queue
    holds, a stream of a model that ignores positions keeps one frontier token
    and one input in its request, in each step's delivery and in each held
    scheduler output, however many inputs its rows have applied. The client
    keeps the credit bound of inputs queued, and each step takes one."""
    scheduler = make_scheduler(
        monkeypatch,
        max_num_seqs=1,
        max_model_len=512,
        facts={**INPUT_DRIVEN_FACTS, "persistent_state_reads_positions": False},
        async_scheduling=True,
    )
    depth = scheduler.vllm_config.max_concurrent_batches
    sent = MAX_PENDING + 1
    request = open_input_driven(
        scheduler, "stream", *(_input_len(turn) for turn in range(sent))
    )
    batch_queue: deque = deque()
    sizes: dict[str, list[int]] = {
        "request": [],
        "delivery": [],
        "batch queue": [],
        "input queue": [],
    }
    for turn in range(NUM_TURNS):
        measured = _measured(turn)
        output = scheduler.schedule()
        assert output.num_scheduled_tokens.get("stream") == _input_len(turn)
        batch_queue.append(output)
        if measured:
            sizes["delivery"].append(
                retained_bytes(output.scheduled_new_reqs, output.scheduled_cached_reqs)
            )
        if len(batch_queue) == depth:
            if measured:
                sizes["batch queue"].append(retained_bytes(*batch_queue))
            done = batch_queue.popleft()
            scheduler.update_from_output(
                done, rows_runner_output(done, {"stream": [7] * _row_len(turn)})
            )
        if len(request.streaming_queue) < MAX_PENDING:
            scheduler.add_request(update("stream", _input_len(sent)))
            sent += 1
        # Every input, in tokens: the frontier and one input, never a row's
        # output.
        assert len(request.all_token_ids) <= 1 + MAX_INPUT
        assert len(request.prompt_token_ids) <= 1 + MAX_INPUT
        assert len(request.streaming_queue) == MAX_PENDING
        if not measured:
            continue
        sizes["request"].append(
            retained_bytes(request, exclude=(request.streaming_queue,))
        )
        sizes["input queue"].append(retained_bytes(request.streaming_queue))

    _check_bounded(sizes)


# Budgets and deferral


# @spec PSTATE-INPUT-008
def test_held_input_that_fits_the_remaining_budget_runs_whole(monkeypatch):
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", 10)
    send(scheduler, "b", BUDGET - 10)

    assert schedules(scheduler, 1) == [{"a": 10, "b": BUDGET - 10}]


# @spec PSTATE-INPUT-008 PSTATE-INPUT-026 PSTATE-TURN-010
def test_input_reaching_the_position_limit_runs_whole(monkeypatch):
    """With positions read, inputs of 30 and 33 tokens reach the last position
    the clamp admits with one sampled token."""
    scheduler = input_driven(monkeypatch)
    last = MAX_MODEL_LEN - 1 - 30
    request = open_input_driven(scheduler, "s", 30, last)

    assert schedules(scheduler, 2) == [{"s": 30}, {"s": last}]
    assert request.position_offset == 30 - 1


# @spec PSTATE-INPUT-009 PSTATE-ADMIT-029
def test_held_input_that_does_not_fit_is_deferred_whole(monkeypatch):
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", 10)
    send(scheduler, "b", [1] * 7)
    request = scheduler.requests["b"]
    layout = list(request.prompt_token_ids)

    output, outputs = rows_step(scheduler)

    assert output.num_scheduled_tokens == {"a": 10}
    assert request.status == RequestStatus.RUNNING
    assert request in scheduler.running
    assert list(request.prompt_token_ids) == layout
    assert request.num_computed_tokens == 1
    assert request.num_in_flight_tokens == 0
    assert not published(outputs, "b")
    assert schedules(scheduler, 1) == [{"b": 7}]


STEP_CONTAINERS = (
    "new_reqs",
    "running_reqs",
    "req_to_new_blocks",
    "num_scheduled_tokens",
    "scheduled_encoder_inputs",
    "found_short",
    "serviced",
    "running_not_reached",
)
"""The fields of the scheduler's `InputStep` that hold a step's requests."""


# @spec PSTATE-HIST-012
def test_step_record_holds_no_request_once_schedule_returns(monkeypatch):
    """`a`'s input runs and `b`'s is found short in the first step, and the
    deferred queue's service runs `b`'s in the second. Once each `schedule`
    returns, the scheduler's step record holds none of that step's requests,
    block lists or counts, so it keeps no ended stream alive while the engine
    is idle."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", 10)
    send(scheduler, "b", [1] * 7)

    for scheduled in ({"a": 10}, {"b": 7}):
        output, _ = rows_step(scheduler)
        assert output.num_scheduled_tokens == scheduled
        step = scheduler._input_step
        assert [name for name in STEP_CONTAINERS if getattr(step, name)] == []


# @spec PSTATE-INPUT-008 PSTATE-INPUT-009
def test_held_input_beyond_the_remaining_input_budget_is_deferred_whole(
    monkeypatch,
):
    """The token budget (128) exceeds the input budget (64); nothing bounds it
    without speculative decoding. Two held 40-token inputs fit the token budget
    together but not the input budget, so the second is deferred whole and
    runs whole in the next step."""
    scheduler = input_driven(
        monkeypatch,
        max_num_batched_tokens=MAX_MODEL_LEN,
        max_num_scheduled_tokens=2 * MAX_MODEL_LEN,
    )
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", [2] * 40)
    send(scheduler, "b", [3] * 40)
    request = scheduler.requests["b"]
    layout = list(request.prompt_token_ids)

    output, outputs = rows_step(scheduler)

    assert output.num_scheduled_tokens == {"a": 40}
    assert request.status == RequestStatus.RUNNING
    assert request in scheduler.running
    assert list(request.prompt_token_ids) == layout
    assert request.num_computed_tokens == 1
    assert request.num_in_flight_tokens == 0
    assert not published(outputs, "b")
    assert schedules(scheduler, 1) == [{"b": 40}]


# @spec PSTATE-INPUT-009 PSTATE-INPUT-008
def test_deferred_input_keeps_none_of_its_encoder_selection(monkeypatch):
    """`s`'s first image fits the encoder cache that `q` leaves and its second
    does not, so `s` is deferred whole; `r`'s image then fits only if `s` kept
    no part of the cache."""
    scheduler = input_driven(
        monkeypatch,
        model=LLAVA,
        max_num_seqs=3,
        encoder_cache_size=ENCODER_CACHE,
        **LARGE,
    )
    assert scheduler.encoder_cache_manager.cache_size == ENCODER_CACHE
    idle_streams(scheduler, "q", "s")
    scheduler.add_request(
        with_images("q", 400, ("q-image", 10, 350), continuation=True)
    )
    scheduler.add_request(
        with_images(
            "s", 310, ("s-first", 5, 100), ("s-second", 150, 200), continuation=True
        )
    )
    scheduler.add_request(with_images("r", 210, ("r-image", 5, 200), resumable=False))
    request = scheduler.requests["s"]

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"q": 400, "r": 210}
    assert output.scheduled_encoder_inputs == {"q": [0], "r": [0]}
    assert request.num_computed_tokens == 1
    assert request.num_tokens == 1 + 310
    assert not scheduler.encoder_cache_manager.get_cached_input_ids(request)


# @spec PSTATE-INPUT-010
def test_first_input_is_never_chunked(monkeypatch):
    """Passes on the base: the waiting loop schedules a prompt whole or not at
    all while chunked prefill is off."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    open_input_driven(scheduler, "a", 10)
    open_input_driven(scheduler, "b", 10)

    assert schedules(scheduler, 2) == [{"a": 10}, {"b": 10}]


# @spec PSTATE-INPUT-011 PSTATE-INPUT-013
def test_input_found_short_runs_before_an_input_promoted_in_its_step(monkeypatch):
    """`b` is examined and found short in the step whose
    `_update_after_schedule` promotes `a`'s next input."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", 10, 10)
    send(scheduler, "b", 7)

    assert schedules(scheduler, 3) == [{"a": 10}, {"b": 7}, {"a": 10}]


# @spec PSTATE-INPUT-011 PSTATE-INPUT-013
def test_input_a_loop_stopped_before_runs_before_a_later_input(monkeypatch):
    """`a` exhausts the token budget, so the running loop never reaches `b`."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", BUDGET, BUDGET)
    send(scheduler, "b", 4)

    assert schedules(scheduler, 3) == [{"a": BUDGET}, {"b": 4}, {"a": BUDGET}]


# @spec PSTATE-INPUT-011 PSTATE-INPUT-013
def test_first_inputs_behind_a_waiting_head_that_did_not_fit_run_first(
    monkeypatch,
):
    """`c`'s first input heads the waiting queue and does not fit; `d`'s behind
    it would have. Both run in arrival order before `a`'s next input."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=3, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", 10, 10)
    open_input_driven(scheduler, "c", 10)
    open_input_driven(scheduler, "d", 4)

    assert schedules(scheduler, 3) == [{"a": 10}, {"c": 10, "d": 4}, {"a": 10}]


# @spec PSTATE-INPUT-012 PSTATE-INPUT-015
def test_deferred_entry_keeps_its_place_through_a_paused_step(monkeypatch):
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", 10, 10, 10)
    send(scheduler, "b", 7)
    assert schedules(scheduler, 1) == [{"a": 10}]

    scheduler.set_pause_state(PauseState.PAUSED_ALL)
    assert schedules(scheduler, 1) == [{}]
    scheduler.set_pause_state(PauseState.UNPAUSED)

    assert schedules(scheduler, 2) == [{"b": 7}, {"a": 10}]


# @spec PSTATE-INPUT-013 PSTATE-INPUT-011
def test_deferred_queue_service_stops_at_the_first_entry_that_does_not_fit(
    monkeypatch,
):
    """`r` would fit beside `p`, but `q` is ahead of it and does not."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=4, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET)
    for req_id, num_tokens in (("p", 10), ("q", 10), ("r", 4)):
        open_input_driven(scheduler, req_id, num_tokens)

    assert schedules(scheduler, 3) == [
        {"a": BUDGET},
        {"p": 10},
        {"q": 10, "r": 4},
    ]


# @spec PSTATE-INPUT-014 PSTATE-INPUT-013
def test_first_input_served_from_the_deferred_queue_is_scheduled_once(
    monkeypatch,
):
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET)
    request = open_input_driven(scheduler, "p", 10)
    assert schedules(scheduler, 1) == [{"a": BUDGET}]

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"p": 10}
    assert [r.req_id for r in output.scheduled_new_reqs] == ["p"]
    assert new_request_data(output, "p").num_computed_tokens == 0
    assert "p" not in output.scheduled_cached_reqs.req_ids
    assert request in scheduler.running
    assert request.num_computed_tokens == 10


# @spec PSTATE-INPUT-014 PSTATE-INPUT-013
def test_request_behind_a_deferred_waiting_head_that_does_not_fit_runs(
    monkeypatch,
):
    """`x`'s first input leaves 4 tokens of the budget, so `y`'s and then `p`'s
    are deferred. In the next step `y`'s leaves 4 tokens, so the service stops
    at `p`'s; `f`, which joined the waiting queue behind `p` after the first
    step and has no deferred entry, fits those 4 tokens."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=4, max_num_scheduled_tokens=BUDGET
    )
    for req_id, num_tokens in (("x", BUDGET - 4), ("y", BUDGET - 4), ("p", 10)):
        open_input_driven(scheduler, req_id, num_tokens)
    assert schedules(scheduler, 1) == [{"x": BUDGET - 4}]
    open_input_driven(scheduler, "f", 4)

    assert schedules(scheduler, 2) == [{"y": BUDGET - 4, "f": 4}, {"p": 10}]


# @spec PSTATE-INPUT-015 PSTATE-INPUT-012
def test_paused_new_passes_over_a_deferred_first_input(monkeypatch):
    """Under `PAUSED_NEW` running streams still run; the first input waits and
    keeps its place ahead of them."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET, 10, 10)
    open_input_driven(scheduler, "p", 10)
    assert schedules(scheduler, 1) == [{"a": BUDGET}]

    scheduler.set_pause_state(PauseState.PAUSED_NEW)
    assert schedules(scheduler, 1) == [{"a": 10}]
    scheduler.set_pause_state(PauseState.UNPAUSED)

    assert schedules(scheduler, 2) == [{"p": 10}, {"a": 10}]


# @spec PSTATE-INPUT-015 PSTATE-INPUT-012
def test_deferred_plain_request_waits_for_room_and_keeps_its_place(monkeypatch):
    """A newly admitted stream fills `max_num_active_reqs`, so the plain request
    is passed over until the stream ends."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET, 10, 10)
    scheduler.add_request(stream_input("x", 10, resumable=False))
    assert schedules(scheduler, 1) == [{"a": BUDGET}]
    assert scheduler.admit_stream(admission_request("b")) is None

    assert schedules(scheduler, 1) == [{"a": 10}]
    scheduler.finish_requests("b", RequestStatus.FINISHED_ABORTED)

    assert schedules(scheduler, 2) == [{"x": 10}, {"a": 10}]


# @spec PSTATE-INPUT-015
def test_room_is_counted_where_the_service_reaches_each_plain_request(monkeypatch):
    """Passes on the base: `x` takes the last unit of room, so the service
    passes over `y` in the same step; `y` keeps its place and runs once `x`
    has ended."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=2, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET, 4)
    for req_id in ("x", "y"):
        scheduler.add_request(stream_input(req_id, 4, resumable=False))
    assert schedules(scheduler, 1) == [{"a": BUDGET}]

    assert schedules(scheduler, 2) == [{"x": 4, "a": 4}, {"y": 4}]


# @spec PSTATE-INPUT-015
def test_waiting_loop_passes_over_a_plain_request_without_room(monkeypatch):
    """With `a` running and `s` admitted, `max_num_active_reqs` has no room
    for `p` or `q`, so the waiting loop passes over both and schedules the
    first input of `s` behind them, which needs no room. Neither joins the
    deferred queue or counts as skipped: each still waits for capacity, in its
    place, and once `a` ends `p` runs first."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=2, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", 4)
    for req_id in ("p", "q"):
        scheduler.add_request(stream_input(req_id, 4, resumable=False))
    assert scheduler.admit_stream(admission_request("s")) is None
    scheduler.add_request(update("s", 4))

    assert schedules(scheduler, 1) == [{"a": 4, "s": 4}]
    assert not scheduler.deferred_inputs
    assert not {r.request_id for r in scheduler.deferred_waiting} & {"p", "q"}
    assert [request.request_id for request in scheduler.waiting] == ["p", "q"]

    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert schedules(scheduler, 1) == [{"p": 4}]
    assert [request.request_id for request in scheduler.waiting] == ["q"]


# @spec PSTATE-INPUT-015 PSTATE-INPUT-011
@pytest.mark.parametrize(
    ("max_num_seqs", "deferred"), [(3, ["s"]), (4, ["s", "y"])], ids=["no_room", "room"]
)
def test_room_for_a_candidate_the_waiting_loop_stops_before_is_counted_at_the_stop(
    monkeypatch, max_num_seqs, deferred
):
    """`x` takes a unit of room, and the waiting loop stops at the first input
    of `s`, which does not fit the budget left and joins the deferred queue;
    `y`, which the stop leaves unreached, joins it only when room is left at
    the stop."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=max_num_seqs, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET - 10)
    scheduler.add_request(stream_input("x", 4, resumable=False))
    assert scheduler.admit_stream(admission_request("s")) is None
    scheduler.add_request(update("s", 10))
    scheduler.add_request(stream_input("y", 4, resumable=False))

    assert schedules(scheduler, 1) == [{"a": BUDGET - 10, "x": 4}]
    assert [request.request_id for request in scheduler.deferred_inputs] == deferred


# @spec PSTATE-INPUT-015
def test_first_input_of_an_admitted_stream_needs_no_further_room(monkeypatch):
    """Passes on the base: the waiting loop exempts a stream in
    `resumed_streaming_sessions` from its free-slot test."""
    scheduler = input_driven(monkeypatch, max_num_seqs=1)
    open_input_driven(scheduler, "s", 4)

    assert schedules(scheduler, 1) == [{"s": 4}]


# @spec PSTATE-INPUT-016
def test_fcfs_serves_an_entry_with_k_ahead_within_k_plus_one_steps(monkeypatch):
    """One input fits each step; `a`'s next input, found short behind `p`,
    joins the queue behind `q` and `r`."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=4, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET, 10)
    for req_id in ("p", "q", "r"):
        open_input_driven(scheduler, req_id, 10)

    assert schedules(scheduler, 5) == [
        {"a": BUDGET},
        {"p": 10},
        {"q": 10},
        {"r": 10},
        {"a": 10},
    ]


def open_with_priority(scheduler, req_id: str, num_tokens: int, priority: int):
    """Open the stream `req_id` with `priority` and its first input."""
    admission, first = admission_request(req_id), update(req_id, num_tokens)
    admission.priority = first.priority = priority
    assert scheduler.admit_stream(admission) is None
    scheduler.add_request(first)


# @spec PSTATE-INPUT-017
def test_priority_orders_the_deferred_queue_before_first_deferral(monkeypatch):
    """`h` outranks `p` and `q` and is deferred a step after them: it overtakes
    `q`, while `q` never overtakes `p`."""
    scheduler = input_driven(
        monkeypatch,
        max_num_seqs=4,
        max_num_scheduled_tokens=BUDGET,
        scheduling_policy="priority",
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET)
    for req_id in ("p", "q"):
        open_with_priority(scheduler, req_id, 10, priority=1)
    assert schedules(scheduler, 1) == [{"a": BUDGET}]
    open_with_priority(scheduler, "h", 10, priority=0)

    assert schedules(scheduler, 3) == [{"p": 10}, {"h": 10}, {"q": 10}]


# Plain requests


# @spec PSTATE-INPUT-027 PSTATE-ASYNC-009 PSTATE-ASYNC-010
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_plain_request_runs_its_prompt_in_one_row(monkeypatch, async_scheduling):
    scheduler = input_driven(monkeypatch, async_scheduling=async_scheduling)
    request = stream_input("p", [1, 2, 3, 4], resumable=False)
    scheduler.add_request(request)

    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {"p": 4}
    assert request.num_output_placeholders == 0
    if async_scheduling:
        assert "p" not in scheduler.schedule().num_scheduled_tokens
    outputs = scheduler.update_from_output(
        first, rows_runner_output(first, {"p": [TOKEN, TOKEN]})
    )

    [output] = published(outputs, "p")
    assert output.new_token_ids == [TOKEN, TOKEN]
    assert request.is_finished()
    assert list(request.all_token_ids) == [1, 2, 3, 4]
    assert "p" not in scheduler.schedule().num_scheduled_tokens


# @spec PSTATE-INPUT-028 PSTATE-END-001
@pytest.mark.parametrize("bound", ["token_budget", "encoder_cache", "encoder_compute"])
def test_plain_request_that_cannot_fit_an_empty_step_is_refused_at_add(
    monkeypatch, bound
):
    """Under `encoder_compute`, an encoder-decoder model's prompt fits the
    token budget, and its two items fit the encoder cache, but not the encoder
    compute budget of one step; the base accepts the request and never
    schedules it."""
    if bound == "token_budget":
        scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
        request = stream_input("p", BUDGET + 1, resumable=False)
    elif bound == "encoder_compute":
        scheduler = encoder_decoder(monkeypatch)
        request = over_the_encoder_compute_budget(scheduler, "p", resumable=False)
    else:
        scheduler = input_driven(
            monkeypatch, model=LLAVA, encoder_cache_size=ENCODER_CACHE, **LARGE
        )
        request = with_images(
            "p", ENCODER_CACHE + 10, ("image", 5, ENCODER_CACHE + 1), resumable=False
        )

    scheduler.add_request(request)

    assert request.status == RequestStatus.FINISHED_ERROR
    assert "p" not in scheduler.requests
    assert request not in scheduler.waiting


# Delivery


# @spec PSTATE-INPUT-018
def test_only_the_first_input_is_sent_as_a_new_request(monkeypatch):
    """Later inputs, including one that returns the idle stream to running, are
    deliveries to the kept worker row."""
    scheduler = input_driven(monkeypatch)
    open_input_driven(scheduler, "s", 3, 2)
    first, _ = rows_step(scheduler)
    queued, _ = rows_step(scheduler)
    scheduler.add_request(update("s", 1))
    resumed, _ = rows_step(scheduler)

    assert [o.num_scheduled_tokens for o in (first, queued, resumed)] == [
        {"s": 3},
        {"s": 2},
        {"s": 1},
    ]
    assert [r.req_id for r in first.scheduled_new_reqs] == ["s"]
    for output in (queued, resumed):
        assert not output.scheduled_new_reqs
        assert output.scheduled_cached_reqs.req_ids == ["s"]


# @spec PSTATE-INPUT-019 PSTATE-HIST-004
def test_delivery_carries_the_layout_features_and_offset(monkeypatch):
    scheduler = input_driven(monkeypatch, model=LLAVA)
    second = with_images("s", list(range(21, 31)), ("image", 2, 3), continuation=True)
    request = open_input_driven(scheduler, "s", list(range(1, 21)), second)

    first, _ = rows_step(scheduler)
    delivery, _ = rows_step(scheduler)

    assert delivery.num_scheduled_tokens == {"s": 10}
    assert not delivery.scheduled_new_reqs
    cached = delivery.scheduled_cached_reqs
    assert list(cached.new_prompt_token_ids["s"]) == [20, *range(21, 31)]
    assert [
        (f.identifier, f.mm_position.offset) for f in cached.new_mm_features["s"]
    ] == [("image", 1 + 2)]
    assert cached.new_position_offsets == {"s": 19}
    assert request.position_offset == 19
    assert new_request_data(first, "s").position_offset == 0
    nothing_to_deliver = first.scheduled_cached_reqs
    for field in (
        nothing_to_deliver.new_prompt_token_ids,
        nothing_to_deliver.new_mm_features,
        nothing_to_deliver.new_position_offsets,
    ):
        assert "s" not in field


# @spec PSTATE-INPUT-020
def test_delivery_replaces_the_pending_encoder_inputs(monkeypatch):
    """The first input's two images leave pending ids 0 and 1; the delivery of
    one image replaces them with 0, and a delivery with no image sends no
    removal by confirmed progress."""
    scheduler = input_driven(monkeypatch, model=LLAVA)
    open_input_driven(
        scheduler,
        "s",
        with_images("s", 20, ("a", 2, 5), ("b", 10, 4), continuation=True),
        with_images("s", 10, ("c", 2, 3), continuation=True),
        5,
    )
    first, _ = rows_step(scheduler)
    assert first.scheduled_encoder_inputs == {"s": [0, 1]}

    delivery, _ = rows_step(scheduler)

    assert delivery.num_scheduled_tokens == {"s": 10}
    assert delivery.scheduled_encoder_inputs == {"s": [0]}
    assert scheduler._pending_encoder_input_ids["s"] == {0}
    assert "s" not in delivery.encoder_input_updates
    without_image, _ = rows_step(scheduler)
    assert without_image.num_scheduled_tokens == {"s": 5}
    assert "s" not in without_image.encoder_input_updates


# @spec PSTATE-INPUT-003 PSTATE-INPUT-004 PSTATE-HIST-012 PSTATE-INPUT-027
@pytest.mark.parametrize("plain", [False, True], ids=["stream", "plain_request"])
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_encoder_decoder_input_releases_only_its_own_cache_slots(
    monkeypatch, async_scheduling, plain
):
    """Each input of the stream, or the plain request's one input, holds one
    audio item of its own size. The step that schedules an input takes its
    item's encoder-cache slots and releases them, and no other input's, so the
    whole cache is free after every schedule, every collected row and the
    request's end."""
    scheduler = encoder_decoder(monkeypatch, async_scheduling=async_scheduling)
    manager = scheduler.encoder_cache_manager
    req_id = "p" if plain else "s"
    sizes = [300] if plain else [100, 200, 300]
    if plain:
        scheduler.add_request(with_audio("p", "audio-300", 300, resumable=False))
    else:
        open_input_driven(
            scheduler,
            "s",
            *(with_audio("s", f"audio-{n}", n, continuation=True) for n in sizes),
            close("s"),
        )
    taken: list[int] = []
    allocate = manager.allocate

    def recording_allocate(request, input_id):
        taken.append(request.get_num_encoder_embeds(input_id))
        allocate(request, input_id)

    monkeypatch.setattr(manager, "allocate", recording_allocate)
    free_slots: list[int] = []

    def schedule():
        output = scheduler.schedule()
        free_slots.append(manager.num_free_slots)
        return output

    def collect(output):
        scheduler.update_from_output(
            output, rows_runner_output(output, {req_id: [TOKEN]})
        )
        free_slots.append(manager.num_free_slots)

    if async_scheduling:
        outputs = [schedule() for _ in sizes]
        for output in outputs:
            collect(output)
    else:
        outputs = []
        for _ in sizes:
            outputs.append(schedule())
            collect(outputs[-1])

    assert [o.scheduled_encoder_inputs for o in outputs] == [{req_id: [0]}] * len(sizes)
    assert taken == sizes
    assert req_id not in scheduler.requests
    assert free_slots == [manager.cache_size] * (2 * len(sizes))


# Positions


# @spec PSTATE-INPUT-025 PSTATE-HIST-004
@pytest.mark.parametrize(
    ("reads_positions", "offsets"),
    [(True, [19, 29, 29]), (False, [0, 0, 0])],
    ids=["reads_positions", "ignores_positions"],
)
def test_promotion_carries_the_dropped_positions_to_the_next_delivery(
    monkeypatch, reads_positions, offsets
):
    scheduler = input_driven(
        monkeypatch, facts={"persistent_state_reads_positions": reads_positions}
    )
    request = open_input_driven(scheduler, "s", 20, 10, 5)
    outputs, seen = [], []
    for _ in range(3):
        outputs.append(rows_step(scheduler)[0])
        seen.append(request.position_offset)

    assert [o.num_scheduled_tokens for o in outputs] == [
        {"s": 20},
        {"s": 10},
        {"s": 5},
    ]
    assert seen == offsets
    delivered = [o.scheduled_cached_reqs.new_position_offsets for o in outputs[1:]]
    assert delivered == ([{"s": 19}, {"s": 29}] if reads_positions else [{}, {}])


# @spec PSTATE-INPUT-026 PSTATE-END-001
def test_input_past_the_position_limit_ends_the_stream_after_the_accepted_ones(
    monkeypatch,
):
    """Inputs of 30, 30 and 10 tokens: the third would carry the stream past
    position 63, so it ends the stream once the second has run."""
    scheduler = input_driven(monkeypatch)
    request = open_input_driven(scheduler, "s", 30, 30, 10)

    first, _ = rows_step(scheduler)
    last, outputs = rows_step(scheduler)

    assert [first.num_scheduled_tokens, last.num_scheduled_tokens] == [
        {"s": 30},
        {"s": 30},
    ]
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert [(o.terminal, o.finish_reason) for o in published(outputs, "s")] == [
        (False, INPUT_COMPLETE),
        (True, FinishReason.LENGTH),
    ]


# @spec PSTATE-INPUT-026
def test_model_without_positions_bounds_each_layout_not_the_stream(monkeypatch):
    """Six inputs of 30 tokens: each layout is 31 tokens long, the stream 180."""
    scheduler = input_driven(
        monkeypatch, facts={"persistent_state_reads_positions": False}
    )
    request = open_input_driven(scheduler, "s", 30)
    rows_step(scheduler)

    for _ in range(5):
        scheduler.add_request(update("s", 30))
        assert schedules(scheduler, 1) == [{"s": 30}]

    assert not request.is_finished()
    assert request.position_offset == 0


# Pages


# @spec PSTATE-PRES-009 PSTATE-PAGE-001
def test_stream_keeps_one_page_initialized_once_across_inputs_and_idle(
    monkeypatch,
):
    scheduler = input_driven(monkeypatch)
    free_before = free_blocks(scheduler)
    open_input_driven(scheduler, "s", 4, 2)
    first, _ = rows_step(scheduler)
    pages = state_pages(scheduler, "s")
    assert sent_state_pages(scheduler, first, "s") == pages
    assert new_request_data(first, "s").num_computed_tokens == 0
    assert first.new_state_block_ids == {0: pages[0]}

    later = [rows_step(scheduler)[0], rows_step(scheduler)[0]]
    scheduler.add_request(update("s", 3))
    later.append(rows_step(scheduler)[0])

    assert [o.num_scheduled_tokens for o in later] == [{"s": 2}, {}, {"s": 3}]
    for output in later:
        assert not output.scheduled_new_reqs
        assert output.new_state_block_ids is None
        assert sent_state_pages(scheduler, output, "s") in (None, [[]])
    assert state_pages(scheduler, "s") == pages
    assert free_blocks(scheduler) == free_before - 1


# Request parameters

FIELD_CLASSES: dict[str, tuple[str, object]] = {
    # Fixed and compared (PSTATE-DECL-028).
    "temperature": ("fixed", 0.5),
    "watermarking": ("fixed", True),
    "top_p": ("fixed", 0.5),
    "top_k": ("fixed", 5),
    "min_p": ("fixed", 0.1),
    "seed": ("fixed", 7),
    "stop_token_ids": ("fixed", [STOP_TOKEN]),
    "ignore_eos": ("fixed", True),
    "detokenize": ("fixed", False),
    "skip_special_tokens": ("fixed", False),
    "spaces_between_special_tokens": ("fixed", False),
    "include_stop_str_in_output": ("fixed", True),
    "stream_interval": ("fixed", 3),
    "logit_bias": ("fixed", {1: 1.0}),
    "allowed_token_ids": ("fixed", [1, 2]),
    "extra_args": ("fixed", {"key": 1}),
    "skip_reading_prefix_cache": ("fixed", True),
    "routed_experts_prompt_start": ("fixed", 2),
    # Refused for every request of the mode (PSTATE-DECL-024).
    "structured_outputs": ("refused", StructuredOutputsParams(regex="a+")),
    "min_tokens": ("refused", 1),
    "repetition_detection": ("refused", REPEATS),
    "trace_decode_token_ids": ("refused", [1]),
    "logprobs": ("refused", 0),
    "logprob_token_ids": ("refused", [1]),
    "prompt_logprobs": ("refused", 0),
    "prompt_logprob_token_ids": ("refused", [[1]]),
    # History readers core refuses for a stream (PSTATE-DECL-034).
    "presence_penalty": ("refused", 0.5),
    "frequency_penalty": ("refused", 0.5),
    "repetition_penalty": ("refused", 1.5),
    "bad_words": ("refused", ["word"]),
    "thinking_token_budget": ("refused", 4),
    # Client-owned: never refused, fixed or compared (PSTATE-DECL-034).
    "n": ("kept", 2),
    "output_kind": ("kept", RequestOutputKind.FINAL_ONLY),
    "stop": ("kept", ["word"]),
    # Ignored (PSTATE-DECL-027).
    "max_tokens": ("kept", 1),
    "flat_logprobs": ("kept", True),
    "prompt_logprob_start": ("kept", 1),
    "skip_clone": ("kept", True),
    "output_text_buffer_length": ("kept", 3),
    "_eos_token_id": ("kept", 1),
    "_all_stop_token_ids": ("kept", {1}),
    "_watermarking_skipped": ("kept", True),
    "_stop_token_ids_set": ("kept", frozenset({1})),
    "_bad_words_token_ids": ("kept", [[1]]),
    "_detokenize_logprobs": ("kept", False),
}
"""Each `SamplingParams` field, whether an input that differs from the stream's
admission snapshot in it alone ends the stream ("fixed", "refused") or not
("kept"), and a value that differs from the snapshot's."""


# @spec PSTATE-DECL-028
def test_every_sampling_field_is_classified():
    """A field added to `SamplingParams` is fixed until a spec classifies it;
    this table must classify it too.

    Guard: passes on the base because the table lists every field the base's
    `SamplingParams` has; it fails when a field is added unclassified."""
    assert set(FIELD_CLASSES) == set(SamplingParams.__struct_fields__)


# @spec PSTATE-DECL-028 PSTATE-DECL-030 PSTATE-DECL-024 PSTATE-DECL-027
# @spec PSTATE-DECL-034 PSTATE-END-001
@pytest.mark.parametrize("field", sorted(FIELD_CLASSES))
def test_input_differing_in_one_field_ends_the_stream_exactly_when_it_is_fixed(
    monkeypatch, field
):
    """A refused field ends the stream as a differing fixed field does."""
    kind, value = FIELD_CLASSES[field]
    params = admission_request("s").sampling_params.clone()
    assert getattr(params, field) != value
    setattr(params, field, value)
    differing = update("s", [4])
    differing.sampling_params = params
    scheduler = input_driven(monkeypatch)
    request = open_input_driven(scheduler, "s", [1, 2, 3], differing)

    _, outputs = rows_step(scheduler)

    if kind == "kept":
        assert scheduler.requests["s"] is request
        assert list(request.prompt_token_ids) == [3, 4]
    else:
        assert "s" not in scheduler.requests
        assert request.status == RequestStatus.FINISHED_ERROR
        output = terminal_output(outputs, "s")
        assert output.finish_reason == FinishReason.ERROR
        assert output.error is not None
        assert output.error.code == "validation_error"


# @spec PSTATE-DECL-028 PSTATE-DECL-027
def test_inputs_never_change_the_stream_sampling_parameters(monkeypatch):
    scheduler = input_driven(monkeypatch)
    admission = admission_request("s")
    snapshot = admission.sampling_params.clone()
    assert scheduler.admit_stream(admission) is None
    scheduler.add_request(update("s", [1, 2], max_tokens=1))
    scheduler.add_request(with_params(update("s", [3]), skip_clone=True))
    scheduler.add_request(with_params(update("s", [4]), flat_logprobs=True))

    assert schedules(scheduler, 3) == [{"s": 2}, {"s": 1}, {"s": 1}]
    assert admission.sampling_params == snapshot


# @spec PSTATE-DECL-027
def test_max_tokens_limits_neither_a_row_nor_the_stream(monkeypatch):
    scheduler = input_driven(monkeypatch)
    assert scheduler.admit_stream(stream_input("s", 0, max_tokens=1)) is None
    for prompt in ([1, 2], [3], [4]):
        scheduler.add_request(update("s", prompt, max_tokens=1))

    for num_tokens in (2, 1, 1):
        output, outputs = rows_step(scheduler, {"s": [TOKEN] * ROW_BOUND})
        assert output.num_scheduled_tokens == {"s": num_tokens}
        assert "s" in scheduler.requests
        assert FinishReason.LENGTH not in [
            o.finish_reason for o in published(outputs, "s")
        ]


# @spec PSTATE-DECL-029 PSTATE-DECL-030
@pytest.mark.parametrize(
    "temperature", [0.5, 1.0], ids=["admitted_value", "other_value"]
)
def test_first_input_is_compared_with_the_admission_parameters(
    monkeypatch, temperature
):
    """The stream was admitted with temperature 0.5; its first input is the
    first to carry a value to compare."""
    scheduler = input_driven(monkeypatch)
    admission = with_params(admission_request("s"), temperature=0.5)
    assert scheduler.admit_stream(admission) is None

    scheduler.add_request(with_params(update("s", [1, 2, 3]), temperature=temperature))

    if temperature == 0.5:
        assert admission.status == RequestStatus.WAITING
        assert schedules(scheduler, 1) == [{"s": 3}]
    else:
        assert admission.status == RequestStatus.FINISHED_ERROR
        assert "s" not in scheduler.requests
        [(ended, error)] = scheduler.ended_state_streams
        assert ended is admission
        assert error is not None and error.code == "validation_error"


# @spec PSTATE-DECL-030
def test_stop_token_ids_are_compared_as_a_set(monkeypatch):
    scheduler = input_driven(monkeypatch)
    admission = with_params(
        admission_request("s"), stop_token_ids=[STOP_TOKEN, TOKEN + 1]
    )
    assert scheduler.admit_stream(admission) is None
    for prompt in ([1, 2, 3], [4]):
        scheduler.add_request(
            with_params(update("s", prompt), stop_token_ids=[TOKEN + 1, STOP_TOKEN])
        )

    assert schedules(scheduler, 2) == [{"s": 3}, {"s": 1}]
