# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler input path of input-driven streams: arrival, promotion, delivery,
bookkeeping, budgets and the precedence order.

An input-driven model declares `persistent_state_stream_mode = "input_driven"`.
Its stream stays resident, takes each input whole in place of the previous one
and never feeds an emitted token back as input. Each step schedules the inputs
that requests hold in precedence order, the deferred inputs first, and stops at
the first eligible input that does not fit. Reports, stops, failures, ends and
the idle state are in `test_persistent_state_input_driven_lifecycle.py`.
"""

import gc
import itertools
import logging
import random
import weakref
from collections import OrderedDict, deque

import pytest

import vllm.v1.core.sched.scheduler as scheduler_module
from vllm.logger import _print_warning_once
from vllm.sampling_params import (
    RequestOutputKind,
    SamplingParams,
    StructuredOutputsParams,
)
from vllm.v1.core.encoder_cache_manager import (
    EncoderCacheManager,
    EncoderDecoderCacheManager,
    SingleUseEncoderCacheManager,
)
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.engine import EngineCoreEventType, FinishReason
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
    CACHED_EMBEDS,
    CACHED_IMAGE,
    ENCODER_CACHE,
    EOS,
    INPUT_COMPLETE,
    INPUT_DRIVEN_FACTS,
    LARGE,
    LLAVA,
    MAX_MODEL_LEN,
    REPEATS,
    REUSED_EMBEDS,
    ROW_BOUND,
    STOP_TOKEN,
    TOKEN,
    admission_request,
    close,
    encoder_decoder,
    fail_allocation,
    free_blocks,
    hold_cached_image,
    image_scheduler,
    make_scheduler,
    new_request_data,
    open_input_driven,
    over_the_encoder_compute_budget,
    reusing_cached_image,
    rows_runner_output,
    rows_step,
    sent_state_pages,
    state_pages,
    stream_input,
    terminal_output,
    update,
    with_audio,
    with_images,
)

pytestmark = pytest.mark.cpu_test

BUDGET = 16
"""A token budget below `MAX_MODEL_LEN`, so that it binds before the length."""


def input_driven(monkeypatch, *, facts=None, **kwargs):
    """A scheduler for an input-driven model; `kwargs` go to `make_scheduler`."""
    return make_scheduler(
        monkeypatch, facts={**INPUT_DRIVEN_FACTS, **(facts or {})}, **kwargs
    )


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


# @spec PSTATE-FAIL-016 PSTATE-INPUT-007 PSTATE-INPUT-011 PSTATE-ASYNC-008
# @spec PSTATE-PRES-001
def test_allocation_failure_ends_the_request_and_the_step_continues(
    monkeypatch, caplog_vllm
):
    """The KV allocation of `starved`'s held input fails although the input
    fits. The step schedules `b`'s input behind it and preempts nothing, and
    the step's update ends `starved` with an error that is not retryable."""
    scheduler = input_driven(monkeypatch)
    idle_streams(scheduler, "starved", "b")
    send(scheduler, "starved", 3, 2)
    send(scheduler, "b", 4)
    request = scheduler.requests["starved"]
    fail_allocation(monkeypatch, scheduler, "starved")

    output, outputs = rows_step(scheduler, {"b": [TOKEN]})

    assert output.num_scheduled_tokens == {"b": 4}
    assert not output.preempted_req_ids
    assert request.status == RequestStatus.FINISHED_ERROR
    assert "starved" not in scheduler.requests
    ending = terminal_output(outputs, "starved")
    assert (ending.finish_reason, ending.new_token_ids) == (FinishReason.ERROR, [])
    assert ending.error is not None
    assert ending.error.code == "kv_allocation_failed"
    assert not ending.error.retryable
    assert any(
        r.levelno == logging.ERROR and "starved" in r.getMessage()
        for r in caplog_vllm.records
    )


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


# Budgets and the precedence order


# @spec PSTATE-INPUT-011 PSTATE-INPUT-007
def test_held_input_that_fits_the_remaining_budget_runs_whole(monkeypatch):
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", 10)
    send(scheduler, "b", BUDGET - 10)

    assert schedules(scheduler, 1) == [{"a": 10, "b": BUDGET - 10}]


# @spec PSTATE-INPUT-007 PSTATE-INPUT-026 PSTATE-TURN-010
def test_input_reaching_the_position_limit_runs_whole(monkeypatch):
    """With positions read, inputs of 30 and 33 tokens reach the last position
    the clamp admits with one sampled token."""
    scheduler = input_driven(monkeypatch)
    last = MAX_MODEL_LEN - 1 - 30
    request = open_input_driven(scheduler, "s", 30, last)

    assert schedules(scheduler, 2) == [{"s": 30}, {"s": last}]
    assert request.position_offset == 30 - 1


# @spec PSTATE-INPUT-032 PSTATE-INPUT-007 PSTATE-ADMIT-029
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


# @spec PSTATE-HIST-012
def test_scheduler_keeps_no_aborted_stream_alive(monkeypatch):
    """`a`'s input runs and `b`'s is deferred in the first step, and `b`'s runs
    in the second. Once both streams are aborted, nothing the scheduler keeps
    from those steps refers to either request, so it keeps no ended stream
    alive while the engine is idle."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", 10)
    send(scheduler, "b", [1] * 7)
    streams = [weakref.ref(scheduler.requests[req_id]) for req_id in ("a", "b")]
    assert schedules(scheduler, 2) == [{"a": 10}, {"b": 7}]

    scheduler.finish_requests(("a", "b"), RequestStatus.FINISHED_ABORTED)
    gc.collect()

    assert [stream() for stream in streams] == [None, None]


# @spec PSTATE-INPUT-011 PSTATE-INPUT-032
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


# @spec PSTATE-INPUT-007 PSTATE-INPUT-011 PSTATE-INPUT-032
def test_input_that_does_not_fit_keeps_none_of_its_encoder_selection(monkeypatch):
    """`s`'s first image fits the encoder cache that `q`'s leaves and its
    second does not, so the step stops at `s` and leaves `r`, which it does not
    reach, for the next step. The attempt keeps no part of the cache, which
    holds nothing once the step has released `q`'s image, a stream's, and
    evicted it; the next step runs `s` and then `r`."""
    scheduler = input_driven(
        monkeypatch,
        model=LLAVA,
        max_num_seqs=3,
        encoder_cache_size=ENCODER_CACHE,
        **LARGE,
    )
    manager = scheduler.encoder_cache_manager
    assert manager.cache_size == ENCODER_CACHE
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

    first = scheduler.schedule()

    assert first.num_scheduled_tokens == {"q": 400}
    assert first.scheduled_encoder_inputs == {"q": [0]}
    assert request.num_computed_tokens == 1
    assert request.num_tokens == 1 + 310
    assert not manager.get_cached_input_ids(request)
    assert not manager.cached
    assert first.free_encoder_mm_hashes == []
    second = scheduler.schedule()
    assert second.num_scheduled_tokens == {"s": 310, "r": 210}
    assert second.scheduled_encoder_inputs == {"s": [0, 1], "r": [0]}


# @spec PSTATE-INPUT-041
def test_input_that_does_not_fit_evicts_no_encoder_cache_entry(monkeypatch):
    """`p`'s input, first in the step, references a 350-slot entry. `q`'s image
    takes 200 of the 250 slots left; `s`'s first image would fit only by
    evicting `p`'s entry, which a request references, so the step leaves `s`
    unscheduled and evicts nothing. The next output reports `p`'s and `q`'s
    entries, which the step's release evicted. An abandoned selection that hit
    an entry is covered by `test_abandoned_selection_keeps_the_entry_it_hit`."""
    scheduler = input_driven(
        monkeypatch,
        model=LLAVA,
        max_num_seqs=3,
        encoder_cache_size=ENCODER_CACHE,
        **LARGE,
    )
    idle_streams(scheduler, "p", "q", "s")
    scheduler.add_request(with_images("p", 360, ("p-image", 5, 350), continuation=True))
    scheduler.add_request(with_images("q", 210, ("q-image", 5, 200), continuation=True))
    scheduler.add_request(
        with_images(
            "s", 470, ("s-first", 5, 150), ("s-second", 160, 300), continuation=True
        )
    )

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"p": 360, "q": 210}
    assert output.free_encoder_mm_hashes == []
    assert sorted(scheduler.schedule().free_encoder_mm_hashes) == [
        "p-image",
        "q-image",
    ]


# @spec PSTATE-INPUT-041
@pytest.mark.parametrize(
    ("facts", "encoder_decoder_model", "manager_cls"),
    [
        (INPUT_DRIVEN_FACTS, False, SingleUseEncoderCacheManager),
        (INPUT_DRIVEN_FACTS, True, EncoderDecoderCacheManager),
        ({}, False, EncoderCacheManager),
    ],
    ids=["input_driven", "encoder_decoder", "turn_mode"],
)
def test_scheduler_selects_the_encoder_cache_manager(
    monkeypatch, facts, encoder_decoder_model, manager_cls
):
    """An input-driven model that is not an encoder-decoder model gets a cache
    that keeps no unreferenced entry; other models keep their manager."""
    if encoder_decoder_model:
        scheduler = encoder_decoder(monkeypatch)
    else:
        scheduler = make_scheduler(monkeypatch, facts=facts, model=LLAVA)

    assert type(scheduler.encoder_cache_manager) is manager_cls


# @spec PSTATE-INPUT-007 PSTATE-INPUT-041
def test_abandoned_selection_keeps_the_entry_it_hit(monkeypatch):
    """`s`'s first image hits the entry that `p`'s input allocated earlier in
    the step, and its second does not fit beside `q`'s image, so the step
    abandons `s`'s selection. Releasing `s`'s reference evicts nothing: `p`
    still references the entry, and the step's output reports no eviction."""
    scheduler = input_driven(
        monkeypatch,
        model=LLAVA,
        max_num_seqs=3,
        encoder_cache_size=ENCODER_CACHE,
        **LARGE,
    )
    idle_streams(scheduler, "p", "q", "s")
    scheduler.add_request(with_images("p", 310, ("p-image", 5, 300), continuation=True))
    scheduler.add_request(with_images("q", 210, ("q-image", 5, 200), continuation=True))
    scheduler.add_request(
        with_images(
            "s", 470, ("p-image", 5, 300), ("s-second", 310, 150), continuation=True
        )
    )
    request = scheduler.requests["s"]

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"p": 310, "q": 210}
    assert output.scheduled_encoder_inputs == {"p": [0], "q": [0]}
    assert output.free_encoder_mm_hashes == []
    assert not scheduler.encoder_cache_manager.get_cached_input_ids(request)


class _CopyCountingDict(OrderedDict):
    """An `EncoderCacheManager.freeable` that counts the entries its copies
    read."""

    def __init__(self, *args) -> None:
        super().__init__(*args)
        self.num_copied = 0

    def copy(self) -> "_CopyCountingDict":
        self.num_copied += len(self)
        return _CopyCountingDict(self)


UNIT_CACHE = 4096
"""An encoder cache that the one-embedding units of a few streams fill within
the test."""


def with_unit(req_id: str, identifier: str, **kwargs) -> Request:
    """A two-token input whose one image `identifier` takes one encoder-cache
    slot."""
    return with_images(req_id, 2, (identifier, 1, 1), **kwargs)


def unit_scheduler(monkeypatch, num_streams: int):
    """A scheduler of an input-driven llava model whose encoder cache holds
    `UNIT_CACHE` embeddings, with a counting `freeable`. The model ignores
    positions, so that a stream takes any number of inputs."""
    scheduler = input_driven(
        monkeypatch,
        facts={"persistent_state_reads_positions": False},
        model=LLAVA,
        max_num_seqs=num_streams,
        encoder_cache_size=UNIT_CACHE,
        **LARGE,
    )
    manager = scheduler.encoder_cache_manager
    assert manager.cache_size == UNIT_CACHE
    manager.freeable = _CopyCountingDict(manager.freeable)
    return scheduler


# @spec PSTATE-HIST-012 PSTATE-INPUT-007
def test_stream_keeps_no_released_encoder_cache_entry(monkeypatch):
    """Four streams send inputs of one unique one-slot image each, more units
    in all than the encoder cache holds. After each step the cache holds no
    entry that a stream released, the next scheduler output reports each
    released identifier once, and no step copies an entry of `freeable` that
    it does not evict."""
    num_streams = 4
    num_steps = UNIT_CACHE // num_streams + 100
    scheduler = unit_scheduler(monkeypatch, num_streams)
    manager = scheduler.encoder_cache_manager
    streams = [f"s{i}" for i in range(num_streams)]
    idle_streams(scheduler, *streams)
    sent: list[str] = []
    reported: list[str] = []
    for step in range(num_steps):
        for req_id in streams:
            identifier = f"{req_id}-unit-{step}"
            scheduler.add_request(with_unit(req_id, identifier, continuation=True))
            sent.append(identifier)
        output, _ = rows_step(scheduler)
        assert len(output.num_scheduled_tokens) == num_streams
        reported.extend(output.free_encoder_mm_hashes)
        assert manager.freeable.num_copied == 0
        assert not manager.freeable
        assert not manager.cached
        assert manager.num_free_slots == UNIT_CACHE
    reported.extend(scheduler.schedule().free_encoder_mm_hashes)

    assert manager.freeable.num_copied == 0
    assert sorted(reported) == sorted(sent)


# @spec PSTATE-INPUT-041
def test_plain_requests_keep_no_released_entry(monkeypatch):
    """Plain requests of an input-driven model release their images in the
    step that schedules them, and the cache evicts each at once: no entry is
    left, and the next scheduler output reports every image."""
    scheduler = unit_scheduler(monkeypatch, 4)
    manager = scheduler.encoder_cache_manager
    plain = [f"plain-{i}" for i in range(4)]
    for req_id in plain:
        scheduler.add_request(with_unit(req_id, f"{req_id}-image", resumable=False))

    output = scheduler.schedule()

    assert output.scheduled_encoder_inputs == {req_id: [0] for req_id in plain}
    assert not manager.cached
    assert not manager.freeable
    assert manager.num_free_slots == UNIT_CACHE
    assert sorted(scheduler.schedule().free_encoder_mm_hashes) == sorted(
        f"{req_id}-image" for req_id in plain
    )


# @spec PSTATE-INPUT-041 PSTATE-END-014
@pytest.mark.parametrize("num_embeds", [1, 2])
def test_identifier_a_stream_released_is_encoded_again_at_its_new_count(
    monkeypatch, num_embeds
):
    """`s`'s second input repeats the identifier of its first input's one-slot
    image, which the stream released and the cache evicted. The cache holds no
    entry to compare, so core schedules the image to encode again, at either
    count, and the step that encodes it also reports the identifier, so that
    the worker drops the old tensor first."""
    scheduler = input_driven(monkeypatch, model=LLAVA)
    idle_streams(scheduler, "s")
    scheduler.add_request(with_images("s", 4, ("shared", 1, 1), continuation=True))
    first, _ = rows_step(scheduler)
    assert first.scheduled_encoder_inputs == {"s": [0]}
    scheduler.add_request(
        with_images("s", 4, ("shared", 1, num_embeds), continuation=True)
    )

    second, _ = rows_step(scheduler)

    assert second.scheduled_encoder_inputs == {"s": [0]}
    assert "shared" in second.free_encoder_mm_hashes
    assert "shared" in scheduler.schedule().free_encoder_mm_hashes


# @spec PSTATE-INPUT-041 PSTATE-END-014
def test_identifier_a_plain_request_released_is_encoded_again(monkeypatch):
    """The plain request `p` runs its 300-slot image `shared`, which its step
    releases and the cache evicts. `r`'s input repeats `shared` at 100 slots in
    the next step: core encodes it afresh, not rejected, and the same output
    tells the worker to drop the 300-slot tensor first."""
    scheduler = input_driven(
        monkeypatch,
        model=LLAVA,
        max_num_seqs=2,
        encoder_cache_size=ENCODER_CACHE,
        **LARGE,
    )
    scheduler.add_request(with_images("p", 310, ("shared", 5, 300), resumable=False))
    rows_step(scheduler)
    assert "shared" not in scheduler.encoder_cache_manager.cached
    open_input_driven(
        scheduler, "r", with_images("r", 110, ("shared", 5, 100), continuation=True)
    )

    output, _ = rows_step(scheduler)

    assert output.scheduled_encoder_inputs == {"r": [0]}
    assert "shared" in output.free_encoder_mm_hashes


class _WorkerEncoderCache:
    """What the worker does with the encoder cache in a step: it drops the
    reported identifiers, encodes each scheduled item it does not hold, and
    gathers every feature of a scheduled request at its embedding count."""

    def __init__(self) -> None:
        self.num_embeds: dict[str, int] = {}
        self.features: dict[str, list] = {}

    def execute(self, output) -> list[str]:
        for mm_hash in output.free_encoder_mm_hashes:
            self.num_embeds.pop(mm_hash, None)
        for new_req in output.scheduled_new_reqs:
            self.features[new_req.req_id] = list(new_req.mm_features)
        cached_reqs = output.scheduled_cached_reqs
        for req_id in cached_reqs.new_prompt_token_ids:
            self.features[req_id].clear()
        for req_id, features in cached_reqs.new_mm_features.items():
            self.features[req_id].extend(features)
        for req_id, input_ids in output.scheduled_encoder_inputs.items():
            for input_id in input_ids:
                feature = self.features[req_id][input_id]
                self.num_embeds.setdefault(
                    feature.identifier, feature.mm_position.get_num_embeds()
                )
        errors = []
        for req_id in output.num_scheduled_tokens:
            for feature in self.features.get(req_id, []):
                held = self.num_embeds.get(feature.identifier)
                needed = feature.mm_position.get_num_embeds()
                if held != needed:
                    errors.append(
                        f"{req_id} needs {feature.identifier}@{needed}, "
                        f"worker holds {held}"
                    )
        for req_id in output.finished_req_ids:
            self.features.pop(req_id, None)
        return errors


def _check_encoder_cache(manager, worker: _WorkerEncoderCache) -> list[str]:
    """The manager's bookkeeping agrees with itself and with the worker."""
    errors = []
    held = sum(manager.num_embeds_by_hash.values())
    if manager.num_free_slots != manager.cache_size - held:
        errors.append("free slots")
    if manager.num_freeable_slots != manager.num_free_slots + sum(
        manager.freeable.values()
    ):
        errors.append("freeable slots")
    if set(manager.freeable) != {h for h, refs in manager.cached.items() if not refs}:
        errors.append("freeable is not the unreferenced entries")
    if manager.freeable:
        errors.append("the cache keeps unreferenced entries")
    for mm_hash, num_embeds in manager.num_embeds_by_hash.items():
        if worker.num_embeds.get(mm_hash) != num_embeds:
            errors.append(f"{mm_hash}@{num_embeds} not on the worker")
    unreported = set(worker.num_embeds) - set(manager.cached) - set(manager.freed)
    if unreported:
        errors.append(f"worker keeps unreported entries {sorted(unreported)[:4]}")
    return errors


_FUZZ_SIZES = (1, 1, 2, 40, 150, 290)
_FUZZ_POOL = {f"pool{i}": _FUZZ_SIZES[i % len(_FUZZ_SIZES)] for i in range(8)}


def _fuzz_input(rng, req_id: str, next_id, **kwargs) -> Request:
    """An input of one to three images: mostly fresh identifiers, otherwise a
    shared identifier, sometimes at another count than usual."""
    images: list[tuple[str, int, int]] = []
    offset, total = 1, 0
    counts: dict[str, int] = {}
    for _ in range(rng.choice((1, 1, 1, 2, 3))):
        if rng.random() < 0.6:
            identifier, num_embeds = f"u{next(next_id)}", rng.choice(_FUZZ_SIZES)
        else:
            identifier = rng.choice(list(_FUZZ_POOL))
            num_embeds = _FUZZ_POOL[identifier]
            if rng.random() < 0.2:
                num_embeds = rng.choice(_FUZZ_SIZES)
        # A request names an identifier at one count.
        num_embeds = counts.setdefault(identifier, num_embeds)
        if total + num_embeds > 500:
            continue
        total += num_embeds
        images.append((identifier, offset, num_embeds))
        offset += num_embeds + 1
    if not images:
        images.append((f"u{next(next_id)}", 1, 1))
        offset = 3
    return with_images(req_id, offset + 1, *images, **kwargs)


# @spec PSTATE-HIST-012 PSTATE-INPUT-007 PSTATE-END-014
@pytest.mark.parametrize("seed", range(8))
def test_encoder_cache_matches_the_worker_under_mixed_traffic(monkeypatch, seed):
    """Six lanes of streams and a flow of plain requests repeat identifiers,
    sometimes at another count, through a 600-slot cache under asynchronous
    scheduling. After every step the worker holds every feature a scheduled
    request needs at its count, keeps no entry the manager neither holds nor
    reported, and the manager's slot counts agree with its entries."""
    rng = random.Random(seed)
    scheduler = input_driven(
        monkeypatch,
        facts={"persistent_state_reads_positions": False},
        model=LLAVA,
        encoder_cache_size=ENCODER_CACHE,
        max_num_seqs=9,
        async_scheduling=True,
        **LARGE,
    )
    manager = scheduler.encoder_cache_manager
    worker = _WorkerEncoderCache()
    next_id = itertools.count()
    lanes: dict[int, str | None] = {}
    num_streams = num_plain = 0
    previous = None
    for step in range(150):
        for lane in range(6):
            req_id = lanes.get(lane)
            if req_id is None or req_id not in scheduler.requests:
                req_id = f"s{num_streams}"
                num_streams += 1
                if scheduler.admit_stream(admission_request(req_id)) is not None:
                    lanes[lane] = None
                    continue
                lanes[lane] = req_id
            queued = len(scheduler.requests[req_id].streaming_queue or ())
            draw = rng.random()
            if queued < 2 and draw < 0.7:
                scheduler.add_request(
                    _fuzz_input(rng, req_id, next_id, continuation=True)
                )
            elif draw > 0.97:
                scheduler.add_request(close(req_id))
                lanes[lane] = None
        if rng.random() < 0.4:
            scheduler.add_request(
                _fuzz_input(rng, f"p{num_plain}", next_id, resumable=False)
            )
            num_plain += 1
        output = scheduler.schedule()
        errors = worker.execute(output) + _check_encoder_cache(manager, worker)
        assert not errors, f"step {step}: {errors}"
        if previous is not None:
            scheduler.update_from_output(previous, rows_runner_output(previous, {}))
        previous = output


# @spec PSTATE-END-014 PSTATE-INPUT-011 PSTATE-INPUT-032
def test_input_rejected_in_the_walk_neither_stops_the_step_nor_waits(monkeypatch):
    """`a`'s first input reuses the identifier of the image that the plain
    request `holder` schedules earlier in the step, with another embedding
    count. The step schedules none of `a`'s input and does not defer it, and
    runs `b`'s first input behind it."""
    scheduler = image_scheduler(monkeypatch, max_num_seqs=3)
    hold_cached_image(scheduler)
    request = open_input_driven(
        scheduler, "a", reusing_cached_image("a", continuation=True)
    )
    open_input_driven(scheduler, "b", 4)

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"holder": CACHED_EMBEDS + 10, "b": 4}
    assert request not in scheduler.deferred_inputs


# @spec PSTATE-END-014 PSTATE-INPUT-007
def test_rejected_input_keeps_no_encoder_cache_reference(monkeypatch):
    """The plain request `holder`, earlier in the step, schedules `hit-image`
    and the cached image. `a`'s input hits `hit-image` and then reuses the
    cached image's identifier with another embedding count: the step rejects
    it, `a` keeps no reference, nothing is evicted in the step, and the next
    output reports both entries once `holder` has released them."""
    scheduler = image_scheduler(monkeypatch, max_num_seqs=2)
    scheduler.add_request(
        with_images(
            "holder",
            470,
            ("hit-image", 5, 100),
            (CACHED_IMAGE, 110, CACHED_EMBEDS),
            resumable=False,
        )
    )
    request = open_input_driven(
        scheduler,
        "a",
        with_images(
            "a",
            320,
            ("hit-image", 5, 100),
            (CACHED_IMAGE, 110, REUSED_EMBEDS),
            continuation=True,
        ),
    )
    manager = scheduler.encoder_cache_manager

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"holder": 470}
    assert output.free_encoder_mm_hashes == []
    assert not manager.get_cached_input_ids(request)
    assert sorted(scheduler.schedule().free_encoder_mm_hashes) == sorted(
        [CACHED_IMAGE, "hit-image"]
    )


# @spec PSTATE-END-014 PSTATE-INPUT-011 PSTATE-INPUT-032 PSTATE-INPUT-041
def test_input_that_does_not_fit_the_token_budget_is_deferred_not_rejected(
    monkeypatch,
):
    """`holder`'s input references the cached image and `b`'s leaves too
    little of the token budget for `a`'s, which reuses the identifier with
    another embedding count. The step defers `a` on its own token budget
    without selecting its features, so it does not reject it. The next step
    runs `a` first; the cache dropped the entry when `holder` released it, so
    `a`'s image is encoded afresh."""
    scheduler = image_scheduler(
        monkeypatch, max_num_seqs=3, max_num_scheduled_tokens=600
    )
    open_input_driven(
        scheduler,
        "holder",
        with_images(
            "holder",
            CACHED_EMBEDS + 10,
            (CACHED_IMAGE, 5, CACHED_EMBEDS),
            continuation=True,
        ),
    )
    open_input_driven(scheduler, "b", 40)
    request = open_input_driven(
        scheduler, "a", reusing_cached_image("a", continuation=True)
    )

    output, outputs = rows_step(scheduler)

    assert output.num_scheduled_tokens == {"holder": CACHED_EMBEDS + 10, "b": 40}
    assert request in scheduler.deferred_inputs
    assert not scheduler.encoder_cache_manager.get_cached_input_ids(request)
    assert not published(outputs, "a")
    output, outputs = rows_step(scheduler)
    assert output.num_scheduled_tokens == {"a": REUSED_EMBEDS + 10}
    assert output.scheduled_encoder_inputs == {"a": [0]}
    assert CACHED_IMAGE in output.free_encoder_mm_hashes
    assert not request.is_finished()


def _image_behind_a_full_cache(scheduler, req_id: str, *images) -> Request:
    """Have the plain request `holder` schedule the cached image
    (`hold_cached_image`) and `b`'s input an image that takes the encoder
    cache's other slots, then open `req_id` with an input of `images` and `c`
    with an input of 4 tokens behind them.

    Returns:
        The request the scheduler holds for `req_id`.

    """
    hold_cached_image(scheduler)
    open_input_driven(
        scheduler,
        "b",
        with_images(
            "b",
            260,
            ("b-image", 5, ENCODER_CACHE - CACHED_EMBEDS),
            continuation=True,
        ),
    )
    request = open_input_driven(
        scheduler, req_id, with_images(req_id, 600, *images, continuation=True)
    )
    open_input_driven(scheduler, "c", 4)
    return request


# @spec PSTATE-END-014 PSTATE-INPUT-011
def test_feature_that_does_not_fit_hides_a_later_reused_identifier(monkeypatch):
    """Guard: passes on the base. `a`'s first image needs more of the encoder
    cache than `holder`'s and `b`'s images leave, and its second reuses the
    cached image's identifier with another embedding count. The step stops at
    `a`'s first image: it defers the input, keeps none of its selection, does
    not reach `c`, and ends nothing."""
    scheduler = image_scheduler(monkeypatch, max_num_seqs=4)
    request = _image_behind_a_full_cache(
        scheduler, "a", ("a-image", 5, 380), (CACHED_IMAGE, 390, REUSED_EMBEDS)
    )

    output, outputs = rows_step(scheduler)

    assert output.num_scheduled_tokens == {"holder": CACHED_EMBEDS + 10, "b": 260}
    assert output.scheduled_encoder_inputs == {"holder": [0], "b": [0]}
    assert request in scheduler.deferred_inputs
    assert not published(outputs, "a")
    assert not request.is_finished()
    assert not scheduler.encoder_cache_manager.get_cached_input_ids(request)


# @spec PSTATE-END-014 PSTATE-INPUT-011
def test_reused_identifier_reached_before_a_feature_that_does_not_fit_is_rejected(
    monkeypatch,
):
    """`a`'s first image reuses the cached image's identifier with another
    embedding count, and its second needs more of the encoder cache than
    `holder`'s and `b`'s images leave. The step rejects the input at its first
    image and runs `c`'s input behind it."""
    scheduler = image_scheduler(monkeypatch, max_num_seqs=4)
    request = _image_behind_a_full_cache(
        scheduler, "a", (CACHED_IMAGE, 5, REUSED_EMBEDS), ("a-image", 210, 380)
    )

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {
        "holder": CACHED_EMBEDS + 10,
        "b": 260,
        "c": 4,
    }
    assert request not in scheduler.deferred_inputs


# @spec PSTATE-END-014 PSTATE-INPUT-011
@pytest.mark.parametrize("hit", [False, True], ids=["allocated", "hit"])
def test_input_reusing_an_identifier_the_step_references_is_rejected(monkeypatch, hit):
    """`b`'s input, earlier in the step, references an encoder-cache entry:
    one it allocates for `shared` with 100 embeddings, or the cached image's,
    which the plain request `holder` allocates and `b` hits with the entry's
    count. `a`'s input gives the identifier 150 embeddings: the step rejects
    it and runs `c`'s input behind it."""
    scheduler = image_scheduler(monkeypatch, max_num_seqs=4)
    identifier, count = (CACHED_IMAGE, CACHED_EMBEDS) if hit else ("shared", 100)
    if hit:
        hold_cached_image(scheduler)
    image = with_images("b", count + 10, (identifier, 5, count), continuation=True)
    open_input_driven(scheduler, "b", image)
    request = open_input_driven(
        scheduler, "a", with_images("a", 160, (identifier, 5, 150), continuation=True)
    )
    open_input_driven(scheduler, "c", 4)

    output = scheduler.schedule()

    expected = {"b": count + 10, "c": 4}
    if hit:
        expected["holder"] = CACHED_EMBEDS + 10
    assert output.num_scheduled_tokens == expected
    assert request not in scheduler.deferred_inputs


# @spec PSTATE-END-014 PSTATE-INPUT-032 PSTATE-INPUT-016
def test_deferred_input_that_a_later_step_rejects_leaves_the_deferred_inputs(
    monkeypatch,
):
    """Under async scheduling `d`'s second input leaves too little of the
    token budget for the stream `holder`'s input, which schedules the cached
    image, and for `a`'s, which reuses its identifier with another embedding
    count, so both are deferred. The next step runs `holder`'s input and
    rejects `a`'s while `a`'s first row is in flight: the input leaves the
    deferred inputs at once, `e`'s input behind it runs, and the step after
    schedules nothing of `a`."""
    scheduler = image_scheduler(
        monkeypatch,
        max_num_seqs=4,
        max_num_scheduled_tokens=600,
        async_scheduling=True,
    )
    open_input_driven(scheduler, "d", 4, 250)
    hold_cached_image(scheduler, after=1)
    request = open_input_driven(
        scheduler, "a", 4, reusing_cached_image("a", continuation=True)
    )
    assert scheduler.schedule().num_scheduled_tokens == {"d": 4, "holder": 1, "a": 4}
    assert scheduler.schedule().num_scheduled_tokens == {"d": 250}
    assert request in scheduler.deferred_inputs
    open_input_driven(scheduler, "e", 4)

    output = scheduler.schedule()

    assert request not in scheduler.deferred_inputs
    assert output.num_scheduled_tokens == {"holder": CACHED_EMBEDS + 10, "e": 4}
    assert "a" not in scheduler.schedule().num_scheduled_tokens


# @spec PSTATE-INPUT-007
def test_first_input_is_never_chunked(monkeypatch):
    """`b`'s first input does not fit the budget `a`'s leaves; it runs whole
    in the next step."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    open_input_driven(scheduler, "a", 10)
    open_input_driven(scheduler, "b", 10)

    assert schedules(scheduler, 2) == [{"a": 10}, {"b": 10}]


# @spec PSTATE-INPUT-011 PSTATE-INPUT-032
@pytest.mark.parametrize("behind", ["running", "waiting"])
def test_no_input_behind_the_first_that_does_not_fit_runs_in_its_step(
    monkeypatch, behind
):
    """`b`'s held input does not fit the budget `a`'s leaves. `c`'s, behind
    `b` among the running streams or in the waiting queue, would fit, but the
    step stops at `b` and `c` waits for the next step."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=3, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a", "b", *(["c"] if behind == "running" else []))
    send(scheduler, "a", 10)
    send(scheduler, "b", 10)
    if behind == "running":
        send(scheduler, "c", 4)
    else:
        open_input_driven(scheduler, "c", 4)

    assert schedules(scheduler, 2) == [{"a": 10}, {"b": 10, "c": 4}]


# @spec PSTATE-INPUT-032 PSTATE-INPUT-011
def test_inputs_deferred_in_one_step_keep_the_order_the_step_met_them(monkeypatch):
    """`b`'s input arrived before `a`'s, but `a` is ahead of `b` in `running`.
    The step that `z` fills leaves both unscheduled, and `a`'s runs first."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=3, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "z", "a", "b")
    send(scheduler, "z", BUDGET)
    late, early = update("a", 10), update("b", 10)
    late.arrival_time = early.arrival_time + 1.0
    for data in (late, early):
        scheduler.add_request(data)
    assert [r.request_id for r in scheduler.running] == ["z", "a", "b"]

    assert schedules(scheduler, 3) == [{"z": BUDGET}, {"a": 10}, {"b": 10}]


# @spec PSTATE-INPUT-011 PSTATE-INPUT-032
def test_deferred_input_runs_before_an_input_promoted_in_its_step(monkeypatch):
    """`b`'s input does not fit in the step whose `_update_after_schedule`
    promotes `a`'s next input; no step has left that input unscheduled."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", 10, 10)
    send(scheduler, "b", 7)

    assert schedules(scheduler, 3) == [{"a": 10}, {"b": 7}, {"a": 10}]


# @spec PSTATE-INPUT-011 PSTATE-INPUT-032
def test_input_the_step_stops_at_runs_before_a_later_input(monkeypatch):
    """`a` exhausts the token budget, so the step stops at `b`."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a", "b")
    send(scheduler, "a", BUDGET, BUDGET)
    send(scheduler, "b", 4)

    assert schedules(scheduler, 3) == [{"a": BUDGET}, {"b": 4}, {"a": BUDGET}]


# @spec PSTATE-INPUT-011 PSTATE-INPUT-032
def test_first_inputs_behind_a_waiting_head_that_did_not_fit_run_first(
    monkeypatch,
):
    """`c`'s first input heads the waiting queue and does not fit; `d`'s behind
    it would have. Both run, in the order the step met them, before `a`'s next
    input."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=3, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", 10, 10)
    open_input_driven(scheduler, "c", 10)
    open_input_driven(scheduler, "d", 4)

    assert schedules(scheduler, 3) == [{"a": 10}, {"c": 10, "d": 4}, {"a": 10}]


# @spec PSTATE-INPUT-032 PSTATE-INPUT-015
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


# @spec PSTATE-INPUT-011 PSTATE-INPUT-032
def test_step_stops_at_the_first_deferred_input_that_does_not_fit(monkeypatch):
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


# @spec PSTATE-INPUT-033 PSTATE-INPUT-032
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


# @spec PSTATE-INPUT-033 PSTATE-INPUT-018 PSTATE-INPUT-027
@pytest.mark.parametrize("deferred", [False, True], ids=["at_once", "deferred"])
@pytest.mark.parametrize("plain", [False, True], ids=["first_input", "plain_request"])
def test_request_scheduled_from_the_waiting_queue_runs_counted_once(
    monkeypatch, plain, deferred
):
    """Whether or not an earlier step deferred it, the step that schedules a
    first input or a plain request moves the request to `running`, records
    its scheduled event and prefill statistics, and sends it to the worker as
    a new request."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    if deferred:
        idle_streams(scheduler, "a")
        send(scheduler, "a", BUDGET)
    if plain:
        request = stream_input("r", 10, resumable=False)
        scheduler.add_request(request)
    else:
        request = open_input_driven(scheduler, "r", 10)
    if deferred:
        assert scheduler.schedule().num_scheduled_tokens == {"a": BUDGET}

    output = scheduler.schedule()

    assert output.num_scheduled_tokens == {"r": 10}
    assert request.status == RequestStatus.RUNNING
    assert scheduler.running.count(request) == 1
    assert scheduler.get_request_counts() == (len(scheduler.running), 0)
    assert [r.req_id for r in output.scheduled_new_reqs] == ["r"]
    assert EngineCoreEventType.SCHEDULED in [e.type for e in request.events]
    assert request.prefill_stats is not None
    assert request.prefill_stats.num_prompt_tokens == 10


# @spec PSTATE-INPUT-011 PSTATE-INPUT-032
def test_request_behind_a_deferred_input_that_does_not_fit_waits_for_it(
    monkeypatch,
):
    """`x`'s first input leaves 4 tokens of the budget, so `y`'s and then `p`'s
    are deferred. In the next step `y`'s leaves 4 tokens and the step stops at
    `p`'s; `f`, which joined the waiting queue after the first step, would fit
    those 4 tokens but runs behind `p`."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=4, max_num_scheduled_tokens=BUDGET
    )
    for req_id, num_tokens in (("x", BUDGET - 4), ("y", BUDGET - 4), ("p", 10)):
        open_input_driven(scheduler, req_id, num_tokens)
    assert schedules(scheduler, 1) == [{"x": BUDGET - 4}]
    open_input_driven(scheduler, "f", 4)

    assert schedules(scheduler, 2) == [{"y": BUDGET - 4}, {"p": 10, "f": 4}]


# @spec PSTATE-INPUT-015 PSTATE-INPUT-032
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


# @spec PSTATE-INPUT-015 PSTATE-ADMIT-028
def test_paused_new_runs_an_idle_stream_input_but_not_a_first_input(monkeypatch):
    """`a`'s new input makes the idle stream running, so it runs under
    `PAUSED_NEW`; the first input of the admitted stream `b` waits in the
    waiting queue until the engine is unpaused."""
    scheduler = input_driven(monkeypatch)
    idle_streams(scheduler, "a")
    assert scheduler.admit_stream(admission_request("b")) is None
    scheduler.set_pause_state(PauseState.PAUSED_NEW)
    send(scheduler, "a", 4)
    send(scheduler, "b", 4)

    assert schedules(scheduler, 1) == [{"a": 4}]
    scheduler.set_pause_state(PauseState.UNPAUSED)
    assert schedules(scheduler, 1) == [{"b": 4}]


# @spec PSTATE-INPUT-015 PSTATE-INPUT-032
def test_plain_request_without_a_free_row_waits_in_its_place(monkeypatch):
    """`a` and the admitted stream `b` hold both active rows, so every step
    passes over the plain request `x` until `b` ends; `x` then runs in its
    place, behind `a`'s held input."""
    scheduler = input_driven(monkeypatch, max_num_scheduled_tokens=BUDGET)
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET, 10, 10)
    assert scheduler.admit_stream(admission_request("b")) is None
    scheduler.add_request(stream_input("x", 10, resumable=False))
    assert schedules(scheduler, 2) == [{"a": BUDGET}, {"a": 10}]

    scheduler.finish_requests("b", RequestStatus.FINISHED_ABORTED)

    assert schedules(scheduler, 2) == [{"a": 10}, {"x": 10}]


# @spec PSTATE-INPUT-015
def test_room_is_counted_where_the_step_reaches_each_plain_request(monkeypatch):
    """`x` takes the last free row, so the step passes over `y`; `y` keeps its
    place and runs once `x` has ended."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=2, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET, 4)
    for req_id in ("x", "y"):
        scheduler.add_request(stream_input(req_id, 4, resumable=False))
    assert schedules(scheduler, 1) == [{"a": BUDGET}]

    assert schedules(scheduler, 2) == [{"x": 4, "a": 4}, {"y": 4}]


# @spec PSTATE-INPUT-015 PSTATE-INPUT-011
def test_step_passes_over_a_plain_request_without_a_free_row(monkeypatch):
    """`a` and the admitted stream `s` hold both active rows. Under the
    priority policy the plain requests `p` and `q` wait ahead of `s`, whose
    first input needs no free row: the step passes over `p` and `q` and runs
    `s`'s input. Neither joins the deferred inputs, which would run ahead of
    `s`'s next input: once `a` ends, that input runs first, and `p` runs in
    the step after it."""
    scheduler = input_driven(
        monkeypatch,
        max_num_seqs=2,
        max_num_scheduled_tokens=BUDGET,
        scheduling_policy="priority",
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", 4)
    admission, first = admission_request("s"), update("s", 4)
    admission.priority = first.priority = 1
    assert scheduler.admit_stream(admission) is None
    for req_id in ("p", "q"):
        scheduler.add_request(stream_input(req_id, 4, resumable=False))
    scheduler.add_request(first)
    assert [request.request_id for request in scheduler.waiting] == ["p", "q", "s"]

    assert schedules(scheduler, 1) == [{"a": 4, "s": 4}]
    assert [request.request_id for request in scheduler.waiting] == ["p", "q"]

    send(scheduler, "s", BUDGET)
    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert schedules(scheduler, 2) == [{"s": BUDGET}, {"p": 4}]
    assert [request.request_id for request in scheduler.waiting] == ["q"]


# @spec PSTATE-INPUT-015 PSTATE-INPUT-011
@pytest.mark.parametrize(
    ("max_num_seqs", "later"),
    [(3, [{"s": 10, "a": 6}, {"y": 4}]), (4, [{"s": 10, "y": 4}, {"a": 6}])],
    ids=["no_room", "room"],
)
def test_room_for_a_plain_request_the_step_stop_leaves_unreached_is_counted_at_it(
    monkeypatch, max_num_seqs, later
):
    """`x` takes a free row, and the step stops at the first input of `s`,
    which does not fit the budget left and is deferred; `y`, which the stop
    leaves unreached, is deferred only when a row is free at the stop, and
    only then runs ahead of `a`'s next input."""
    scheduler = input_driven(
        monkeypatch, max_num_seqs=max_num_seqs, max_num_scheduled_tokens=BUDGET
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET - 10, 6)
    scheduler.add_request(stream_input("x", 4, resumable=False))
    assert scheduler.admit_stream(admission_request("s")) is None
    scheduler.add_request(update("s", 10))
    scheduler.add_request(stream_input("y", 4, resumable=False))

    assert schedules(scheduler, 3) == [{"a": BUDGET - 10, "x": 4}, *later]


# @spec PSTATE-INPUT-015
def test_first_input_of_an_admitted_stream_needs_no_further_room(monkeypatch):
    """The stream's admission took the one active row; its first input runs
    in that row."""
    scheduler = input_driven(monkeypatch, max_num_seqs=1)
    open_input_driven(scheduler, "s", 4)

    assert schedules(scheduler, 1) == [{"s": 4}]


# @spec PSTATE-INPUT-016
def test_fcfs_serves_an_entry_with_k_ahead_within_k_plus_one_steps(monkeypatch):
    """One input fits each step; `a`'s next input, left unscheduled behind
    `p`, joins the deferred inputs behind `q` and `r`."""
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


# @spec PSTATE-INPUT-016 PSTATE-INPUT-011 PSTATE-INPUT-032 PSTATE-ASYNC-007
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_queued_inputs_of_one_stream_delay_no_other_input_past_the_bound(
    monkeypatch, async_scheduling
):
    """`busy` heads `running` with eight inputs queued, four other streams
    each receive one input every three steps, and one input fits a step. The
    test derives deferral from the schedules: an input held at a step's start
    that the step leaves unscheduled is deferred behind the inputs already
    deferred and those ahead of it in `running`. An input deferred with k
    inputs ahead of it runs within the next k + 1 steps, and each row applies
    one whole input."""
    streams = ["busy", "o1", "o2", "o3", "o4"]
    length = 6
    scheduler = input_driven(
        monkeypatch,
        max_num_seqs=len(streams),
        max_num_scheduled_tokens=length,
        async_scheduling=async_scheduling,
        facts={"persistent_state_reads_positions": False},
    )
    idle_streams(scheduler, *streams)
    sent = dict.fromkeys(streams, 0)
    ran = dict.fromkeys(streams, 0)
    send(scheduler, "busy", *[length] * 8)
    sent["busy"] = 8
    depth = scheduler.vllm_config.max_concurrent_batches
    in_flight: deque = deque()
    deferred: dict[str, tuple[int, int]] = {}
    waits: list[tuple[int, int]] = []
    for step in range(60):
        for i, req_id in enumerate(streams[1:]):
            if step < 18 and step % 3 == i % 3:
                send(scheduler, req_id, length)
                sent[req_id] += 1
        held = [r.request_id for r in scheduler.running]
        held = [req_id for req_id in held if sent[req_id] > ran[req_id]]
        output = scheduler.schedule()
        scheduled = output.num_scheduled_tokens
        assert set(scheduled.values()) <= {length}
        for req_id in scheduled:
            ran[req_id] += 1
            if req_id in deferred:
                deferred_at, k = deferred.pop(req_id)
                waits.append((step - deferred_at, k))
        for req_id in held:
            if req_id not in scheduled and req_id not in deferred:
                deferred[req_id] = (step, len(deferred))
        in_flight.append(output)
        if len(in_flight) == depth:
            done = in_flight.popleft()
            scheduler.update_from_output(done, rows_runner_output(done, {}))

    assert ran == sent
    assert not deferred
    assert max((k for _, k in waits), default=0) > 0
    for wait, k in waits:
        assert wait <= k + 1


def open_with_priority(scheduler, req_id: str, num_tokens: int, priority: int):
    """Open the stream `req_id` with `priority` and its first input."""
    admission, first = admission_request(req_id), update(req_id, num_tokens)
    admission.priority = first.priority = priority
    assert scheduler.admit_stream(admission) is None
    scheduler.add_request(first)


# @spec PSTATE-INPUT-016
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


# @spec PSTATE-INPUT-016 PSTATE-INPUT-011
def test_deferred_input_runs_before_a_held_input_of_higher_priority(monkeypatch):
    """Under the priority policy `a` outranks `p`, but `p`'s first input is
    deferred and `a`'s next input is not, so `p`'s runs first."""
    scheduler = input_driven(
        monkeypatch,
        max_num_seqs=3,
        max_num_scheduled_tokens=BUDGET,
        scheduling_policy="priority",
    )
    idle_streams(scheduler, "a")
    send(scheduler, "a", BUDGET, 10)
    open_with_priority(scheduler, "p", 10, priority=1)

    assert schedules(scheduler, 3) == [{"a": BUDGET}, {"p": 10}, {"a": 10}]


# @spec PSTATE-INPUT-004 PSTATE-INPUT-016
def test_stream_keeps_its_admission_priority_whatever_its_inputs_carry(
    monkeypatch,
):
    scheduler = input_driven(monkeypatch, scheduling_policy="priority")
    admission = admission_request("s")
    admission.priority = 1
    assert scheduler.admit_stream(admission) is None
    for num_tokens in (3, 2):
        data = update("s", num_tokens)
        data.priority = 0
        scheduler.add_request(data)
    assert admission.priority == 1

    assert schedules(scheduler, 2) == [{"s": 3}, {"s": 2}]
    assert admission.priority == 1


# Declaration


# @spec PSTATE-DECL-038 PSTATE-INPUT-011
def test_prefill_schedule_interval_warns_once_and_holds_back_no_input(
    monkeypatch, caplog_vllm
):
    """A step that the option would leave to decode rows, which
    `throttle_prefills` marks, schedules `a`'s held input and `p`'s first
    input. The cache of `warning_once` is cleared so that a configuration an
    earlier test built does not hide the warning."""
    _print_warning_once.cache_clear()
    scheduler = input_driven(monkeypatch, prefill_schedule_interval=2)
    warnings = [
        r
        for r in caplog_vllm.records
        if r.levelno == logging.WARNING
        and "prefill_schedule_interval" in r.getMessage()
    ]
    assert len(warnings) == 1
    idle_streams(scheduler, "a")
    send(scheduler, "a", 4)
    open_input_driven(scheduler, "p", 10)

    output = scheduler.schedule(throttle_prefills=True)

    assert output.num_scheduled_tokens == {"a": 4, "p": 10}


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
