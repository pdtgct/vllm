# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler lifecycle of input-driven streams: completion reports, stops,
failures, stream ends, idle and running.

A row of an input-driven model applies one input and returns 0 to `ROW_BOUND`
tokens. Each applied input yields one completion report; the stream ends at its
end entry (the close or a stream-ending input), at a stop row, a failure or an
abort, and goes idle while it has no input and no row in flight.
"""

import logging

import pytest

from vllm.multimodal.inputs import PlaceholderRange
from vllm.outputs import RequestError
from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus, StreamEnd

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
    MODEL_FAILURE_MESSAGE,
    REPEATS,
    REUSED_EMBEDS,
    ROW_BOUND,
    STOP_TOKEN,
    admission_request,
    close,
    encoder_decoder,
    fail_allocation,
    free_blocks,
    hold_cached_image,
    image_scheduler,
    make_scheduler,
    new_request_data,
    num_rows,
    open_input_driven,
    over_the_encoder_compute_budget,
    reports,
    reusing_cached_image,
    rows_runner_output,
    rows_step,
    state_pages,
    stream_input,
    terminal_output,
    update,
    with_images,
)
from .utils import create_requests

pytestmark = pytest.mark.cpu_test

VALIDATION_ERROR = (FinishReason.ERROR, "validation_error")
"""The finish reason and error code of a refused input."""


def outputs_for(outputs, req_id: str) -> list[EngineCoreOutput]:
    """Every output that one step's `outputs` carry for `req_id`, in order."""
    return [
        o for eco in outputs.values() for o in eco.outputs if o.request_id == req_id
    ]


def collect(scheduler, output, rows: dict[str, list[int]], **kwargs):
    """Process the runner output of the scheduled step `output`."""
    return scheduler.update_from_output(
        output, rows_runner_output(output, rows, **kwargs)
    )


def schedule_two_rows(scheduler, req_id: str):
    """Schedule two steps that each run a row of `req_id` before either
    output returns, as async scheduling does for an input-driven stream."""
    first = scheduler.schedule()
    second = scheduler.schedule()
    assert req_id in first.num_scheduled_tokens
    assert req_id in second.num_scheduled_tokens
    return first, second


def open_with(scheduler, req_id: str, *inputs: int, **params):
    """Admit `req_id` with the sampling `params` and send each input, of that
    many tokens, with the same `params`."""
    assert scheduler.admit_stream(stream_input(req_id, 0, **params)) is None
    for num_tokens in inputs:
        scheduler.add_request(update(req_id, num_tokens, **params))
    return scheduler.requests[req_id]


def plain_request(req_id: str, num_tokens: int = 4):
    """A state request of an input-driven model without streaming input."""
    return stream_input(req_id, num_tokens, resumable=False)


# Completion reports


# @spec PSTATE-REPORT-002 PSTATE-TURN-003 PSTATE-TURN-002
@pytest.mark.parametrize(
    "row", [[], [11], [11, 12, 13]], ids=["no_tokens", "one_token", "row_bound"]
)
def test_each_applied_row_publishes_one_completion_report(monkeypatch, row):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    request = open_input_driven(scheduler, "s", 4, 5)

    _, outputs = rows_step(scheduler, {"s": row})

    assert [
        (o.terminal, o.finish_reason, o.new_token_ids)
        for o in outputs_for(outputs, "s")
    ] == [(False, INPUT_COMPLETE, row)]
    assert not request.is_finished()


# @spec PSTATE-REPORT-003
def test_turn_stream_outputs_never_carry_input_complete(monkeypatch):
    """Guard: a turn stream through a fold, a park and a close."""
    scheduler = make_scheduler(monkeypatch)
    scheduler.add_request(stream_input("s", 4))
    scheduler.add_request(update("s", 4))
    published = []
    for token in (11, EOS, 12, EOS):
        _, outputs = rows_step(scheduler, {"s": [token]})
        published += outputs_for(outputs, "s")
    scheduler.add_request(update("s", 4))
    scheduler.add_request(close("s"))
    for token in (13, EOS):
        _, outputs = rows_step(scheduler, {"s": [token]})
        published += outputs_for(outputs, "s")

    assert published[-1].terminal
    assert all(o.finish_reason != INPUT_COMPLETE for o in published)


# @spec PSTATE-REPORT-003 PSTATE-REPORT-012
def test_only_reports_and_a_plain_request_finish_carry_input_complete(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    open_input_driven(scheduler, "s", 4, 5, close("s"))
    scheduler.add_request(plain_request("p"))
    published = []
    for rows in ({"s": [11], "p": [21]}, {"s": [12]}):
        _, outputs = rows_step(scheduler, rows)
        published += [o for eco in outputs.values() for o in eco.outputs]

    carrying = [o for o in published if o.finish_reason == INPUT_COMPLETE]
    assert sorted(o.request_id for o in carrying) == ["p", "s", "s"]
    assert not any(o.terminal for o in carrying)
    assert "p" not in scheduler.requests
    assert published[-1].request_id == "s"
    assert published[-1].finish_reason == FinishReason.STOP


# @spec PSTATE-REPORT-004
def test_reports_follow_input_order_and_a_stop_row_is_its_own_report(monkeypatch):
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, async_scheduling=True
    )
    open_input_driven(scheduler, "s", 4, 5, 6)
    first, second = schedule_two_rows(scheduler, "s")

    first_outputs = collect(scheduler, first, {"s": [11]})
    second_outputs = collect(scheduler, second, {"s": [12, EOS]})

    assert [r.new_token_ids for r in reports(first_outputs, "s")] == [[11]]
    [stop_row] = outputs_for(second_outputs, "s")
    assert stop_row.finish_reason == FinishReason.STOP
    assert stop_row.new_token_ids == [12, EOS]


# @spec PSTATE-REPORT-005 PSTATE-FAIL-015
def test_failed_row_gets_no_report_and_others_report_in_the_same_step(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    open_input_driven(scheduler, "failed", 4, 5)
    open_input_driven(scheduler, "healthy", 4, 5)

    _, outputs = rows_step(
        scheduler, {"failed": [11], "healthy": [12]}, failed={"failed"}
    )

    assert [r.new_token_ids for r in reports(outputs, "healthy")] == [[12]]
    [ending] = outputs_for(outputs, "failed")
    assert ending.terminal
    assert ending.finish_reason == FinishReason.ERROR
    assert ending.new_token_ids == []


# @spec PSTATE-REPORT-011
def test_input_complete_status_gives_the_input_complete_reason():
    (request,) = create_requests(num_requests=1)
    request.status = RequestStatus.FINISHED_INPUT_COMPLETE

    assert request.is_finished()
    assert request.get_finished_reason() == FinishReason.INPUT_COMPLETE


# @spec PSTATE-REPORT-012 PSTATE-END-008 PSTATE-TURN-002
@pytest.mark.parametrize(
    ("row", "finish_reason", "tokens"),
    [
        ([11, 12, 13], INPUT_COMPLETE, [11, 12, 13]),
        ([11, EOS, 12], FinishReason.STOP, [11, EOS]),
    ],
    ids=["input_complete", "stop"],
)
def test_plain_request_finishes_with_its_one_row(
    monkeypatch, row, finish_reason, tokens
):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    free_before = free_blocks(scheduler)
    request = plain_request("p")
    scheduler.add_request(request)

    output, outputs = rows_step(scheduler, {"p": row})

    assert request.is_finished()
    # A stop trims the row's tokens, not the request's counters.
    assert request.num_computed_tokens == output.num_scheduled_tokens["p"]
    [finished] = outputs_for(outputs, "p")
    assert finished.finish_reason == finish_reason
    assert finished.new_token_ids == tokens
    assert finished.terminal is False
    assert "p" not in scheduler.requests
    assert free_blocks(scheduler) == free_before
    later, later_outputs = rows_step(scheduler, {"p": [14]})
    assert "p" not in later.num_scheduled_tokens
    assert not outputs_for(later_outputs, "p")


# Stream end


# @spec PSTATE-END-001 PSTATE-END-002 PSTATE-END-004 PSTATE-DECL-030 PSTATE-INPUT-026
@pytest.mark.parametrize(
    ("num_tokens", "params", "token_budget", "ending"),
    [
        (4, {"repetition_detection": REPEATS}, None, VALIDATION_ERROR),
        (4, {"stop_token_ids": [STOP_TOKEN]}, None, VALIDATION_ERROR),
        (MAX_MODEL_LEN, {}, None, (FinishReason.LENGTH, None)),
        (MAX_MODEL_LEN, {"repetition_detection": REPEATS}, None, VALIDATION_ERROR),
        (9, {}, 8, VALIDATION_ERROR),
    ],
    ids=[
        "refused_field",
        "fixed_field",
        "position_limit",
        "refused_field_past_limit",
        "token_budget",
    ],
)
def test_arrival_check_makes_the_input_end_the_stream(
    monkeypatch, num_tokens, params, token_budget, ending
):
    """The input arrives behind an unscheduled first input, so the stream ends
    after the first input's report. An input that fails checks (3) and (4)
    takes the outcome of (3)."""
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, max_num_scheduled_tokens=token_budget
    )
    request = open_input_driven(scheduler, "s", 4, update("s", num_tokens, **params))

    _, outputs = rows_step(scheduler, {"s": [11]})

    assert [r.new_token_ids for r in reports(outputs, "s")] == [[11]]
    terminal = terminal_output(outputs, "s")
    assert terminal.new_token_ids == []
    assert (terminal.finish_reason, terminal.error and terminal.error.code) == ending
    assert request.is_finished()


# @spec PSTATE-END-001
def test_input_whose_features_exceed_the_encoder_cache_ends_the_stream(monkeypatch):
    scheduler = make_scheduler(
        monkeypatch,
        facts=INPUT_DRIVEN_FACTS,
        model="llava-hf/llava-1.5-7b-hf",
        max_model_len=1024,
        encoder_cache_size=576,
    )
    cache_size = scheduler.encoder_cache_manager.cache_size
    request = open_input_driven(
        scheduler,
        "s",
        4,
        update(
            "s",
            cache_size + 10,
            mm_hashes_list=[["large-image"]],
            mm_positions=[[PlaceholderRange(offset=2, length=cache_size + 1)]],
        ),
    )

    _, outputs = rows_step(scheduler, {"s": [11]})

    assert [r.new_token_ids for r in reports(outputs, "s")] == [[11]]
    ending = terminal_output(outputs, "s")
    assert ending.finish_reason == FinishReason.ERROR
    assert ending.error.code == "validation_error"
    assert request.is_finished()


# @spec PSTATE-END-001 PSTATE-END-002 PSTATE-END-004
def test_input_whose_features_exceed_the_encoder_compute_budget_ends_the_stream(
    monkeypatch,
):
    """An encoder-decoder model's prompt does not count its encoder tokens: the
    input's four tokens fit the token budget and its two items fit the encoder
    cache, but not the encoder compute budget of one step."""
    scheduler = encoder_decoder(monkeypatch)
    request = open_input_driven(
        scheduler,
        "s",
        4,
        over_the_encoder_compute_budget(scheduler, "s", continuation=True),
    )

    _, outputs = rows_step(scheduler, {"s": [11]})

    assert [r.new_token_ids for r in reports(outputs, "s")] == [[11]]
    ending = terminal_output(outputs, "s")
    assert ending.new_token_ids == []
    assert ending.finish_reason == FinishReason.ERROR
    assert ending.error.code == "validation_error"
    assert request.is_finished()


def repeating_image(req_id: str, first: int, second: int, **kwargs) -> Request:
    """`with_images` of a llava model whose features, back to back from offset
    1, are `image-a` with 300 embeddings and then `image-b` twice, with `first`
    and then `second` embeddings, in a prompt of 805 tokens."""
    request = with_images(
        req_id,
        300 + first + second + 5,
        ("image-a", 1, 300),
        ("image-b", 301, first),
        ("image-b-again", 301 + first, second),
        **kwargs,
    )
    # `create_requests` refuses one identifier with two lengths.
    request.mm_features[2].identifier = "image-b"
    return request


# @spec PSTATE-END-001 PSTATE-INPUT-028
@pytest.mark.parametrize(
    ("counts", "token_budget"),
    [((400, 100), None), ((100, 400), None), ((400, 100), 800)],
    ids=["larger_first", "smaller_first", "over_the_token_budget"],
)
@pytest.mark.parametrize("plain", [False, True], ids=["stream", "plain_request"])
def test_input_repeating_an_identifier_with_another_count_is_refused_at_arrival(
    monkeypatch, plain, counts, token_budget
):
    """The input's `image-b` takes 400 and 100 embeddings, in either order,
    beside `image-a`'s 300, and the encoder cache holds 600. Core refuses the
    input at arrival, as a stream's end entry, which drops the input behind
    it, or at a plain request's ADD, with a message that names `image-b`,
    before it tests the budgets: counted once with its last count, the first
    order fits them, but a step selects the features in order and needs 700
    embeddings before it reaches the repeat; the input's 805 tokens exceed a
    token budget of 800."""
    scheduler = make_scheduler(
        monkeypatch,
        facts=INPUT_DRIVEN_FACTS,
        model=LLAVA,
        encoder_cache_size=ENCODER_CACHE,
        max_num_scheduled_tokens=token_budget,
        **LARGE,
    )
    if plain:
        request = repeating_image("p", *counts, resumable=False)
        scheduler.add_request(request)
        assert request.status == RequestStatus.FINISHED_ERROR
        assert request not in scheduler.waiting
        [(_, error)] = scheduler.refused_requests
    else:
        request = open_input_driven(
            scheduler, "s", 4, repeating_image("s", *counts, continuation=True)
        )
        scheduler.add_request(update("s", 4))
        assert [type(entry) for entry in request.streaming_queue] == [StreamEnd]
        end = request.streaming_queue[0]
        assert end.status == RequestStatus.FINISHED_ERROR
        error = end.error

    assert error is not None
    assert error.code == "validation_error"
    assert "image-b" in error.message


# @spec PSTATE-END-001 PSTATE-END-006
def test_input_after_the_close_is_dropped(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    request = open_input_driven(scheduler, "s", 4, close("s"))
    num_queued = len(request.streaming_queue)

    scheduler.add_request(update("s", 5))

    assert len(request.streaming_queue) == num_queued
    _, outputs = rows_step(scheduler, {"s": [11]})
    assert [(o.finish_reason, o.terminal) for o in outputs_for(outputs, "s")] == [
        (INPUT_COMPLETE, False),
        (FinishReason.STOP, True),
    ]


# @spec PSTATE-END-002 PSTATE-END-001 PSTATE-END-003
def test_stream_ending_input_takes_the_place_of_the_close(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    request = open_input_driven(
        scheduler,
        "s",
        [1] * 4,
        [2] * 5,
        update("s", [3] * 6, stop_token_ids=[STOP_TOKEN]),
    )
    num_queued = len(request.streaming_queue)

    scheduler.add_request(close("s"))
    scheduler.add_request(update("s", [4] * 4))

    assert len(request.streaming_queue) == num_queued
    published = []
    for row in ([11], [12]):
        _, outputs = rows_step(scheduler, {"s": row})
        published += outputs_for(outputs, "s")
    assert [(o.new_token_ids, o.finish_reason, o.terminal) for o in published] == [
        ([11], INPUT_COMPLETE, False),
        ([12], INPUT_COMPLETE, False),
        ([], FinishReason.ERROR, True),
    ]
    assert published[-1].error.code == "validation_error"
    assert 3 not in list(request.prompt_token_ids)


# @spec PSTATE-END-003 PSTATE-END-002
def test_rows_in_flight_report_when_a_stream_ending_input_arrives(monkeypatch):
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, async_scheduling=True
    )
    open_input_driven(scheduler, "s", 4, 5)
    first, second = schedule_two_rows(scheduler, "s")

    scheduler.add_request(update("s", 4, stop_token_ids=[STOP_TOKEN]))
    first_outputs = collect(scheduler, first, {"s": [11]})
    second_outputs = collect(scheduler, second, {"s": [12]})

    assert [r.new_token_ids for r in reports(first_outputs, "s")] == [[11]]
    assert [r.new_token_ids for r in reports(second_outputs, "s")] == [[12]]
    assert terminal_output(second_outputs, "s").error.code == "validation_error"


# @spec PSTATE-END-004 PSTATE-TURN-003 PSTATE-PAGE-004
def test_end_entry_finishes_the_stream_behind_its_last_report(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    free_before = free_blocks(scheduler)
    request = open_input_driven(
        scheduler, "s", 4, update("s", 4, stop_token_ids=[STOP_TOKEN])
    )

    _, outputs = rows_step(scheduler, {"s": [11]})

    [step_outputs] = outputs.values()
    assert [
        (o.new_token_ids, o.finish_reason, o.terminal, o.error and o.error.code)
        for o in step_outputs.outputs
        if o.request_id == "s"
    ] == [
        ([11], INPUT_COMPLETE, False, None),
        ([], FinishReason.ERROR, True, "validation_error"),
    ]
    assert request.status == RequestStatus.FINISHED_ERROR
    assert free_blocks(scheduler) == free_before
    assert num_rows(scheduler) == 0


# @spec PSTATE-END-005 PSTATE-ADMIT-014
@pytest.mark.parametrize(
    ("cause", "status"),
    [
        ("stop_row", RequestStatus.FINISHED_STOPPED),
        ("failure", RequestStatus.FINISHED_ERROR),
        ("abort", RequestStatus.FINISHED_ABORTED),
    ],
)
def test_cause_processed_before_the_end_entry_fixes_the_outcome(
    monkeypatch, cause, status
):
    """Promotion has reached a stream-ending input while both rows are in
    flight; the first terminal cause core processes wins."""
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, async_scheduling=True
    )
    request = open_input_driven(scheduler, "s", 4, 5)
    first, second = schedule_two_rows(scheduler, "s")
    scheduler.add_request(update("s", 4, stop_token_ids=[STOP_TOKEN]))

    if cause == "abort":
        scheduler.finish_requests("s", RequestStatus.FINISHED_ABORTED)
    rows = {"s": [11, EOS] if cause == "stop_row" else [11]}
    failed = {"s"} if cause == "failure" else None
    published = outputs_for(collect(scheduler, first, rows, failed=failed), "s")
    published += outputs_for(collect(scheduler, second, {"s": [12]}), "s")

    assert request.status == status
    assert not any(o.error and o.error.code == "validation_error" for o in published)
    assert [o.terminal for o in published] == ([] if cause == "abort" else [True])


# @spec PSTATE-END-006 PSTATE-ADMIT-027
@pytest.mark.parametrize("admitted_only", [False, True], ids=["idle", "never_fed"])
def test_close_reaching_a_stream_without_work_finishes_it_at_once(
    monkeypatch, admitted_only
):
    """The `never_fed` case is upstream's close of an admitted stream."""
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    free_before = free_blocks(scheduler)
    if admitted_only:
        request = admission_request("s")
        assert scheduler.admit_stream(request) is None
    else:
        request = open_input_driven(scheduler, "s", 4)
        rows_step(scheduler, {"s": [11]})

    scheduler.add_request(close("s"))

    assert request.status == RequestStatus.FINISHED_STOPPED
    assert "s" not in scheduler.requests
    assert num_rows(scheduler) == 0
    assert free_blocks(scheduler) == free_before


# @spec PSTATE-INPUT-003 PSTATE-END-004
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_close_arriving_while_the_last_row_is_in_flight_ends_the_stream_behind_it(
    monkeypatch, async_scheduling
):
    """The stream holds no input and no queued entry when the close arrives, so
    no later step schedules it; the close is reached at `add_request` and the
    stream ends when core collects the row."""
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, async_scheduling=async_scheduling
    )
    free_before = free_blocks(scheduler)
    request = open_input_driven(scheduler, "s", 4)
    output = scheduler.schedule()
    assert request.num_in_flight_tokens == 4
    assert request.num_computed_tokens == request.num_tokens

    scheduler.add_request(close("s"))

    assert request.status == RequestStatus.RUNNING
    assert "s" not in scheduler.schedule().num_scheduled_tokens
    outputs = collect(scheduler, output, {"s": [11]})
    assert [(o.finish_reason, o.terminal) for o in outputs_for(outputs, "s")] == [
        (INPUT_COMPLETE, False),
        (FinishReason.STOP, True),
    ]
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert "s" not in scheduler.requests
    assert num_rows(scheduler) == 0
    assert free_blocks(scheduler) == free_before


# @spec PSTATE-END-007 PSTATE-END-006 PSTATE-END-004 PSTATE-TURN-003
def test_n_inputs_and_a_close_give_n_reports_and_one_terminal_output(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    free_before = free_blocks(scheduler)
    open_input_driven(scheduler, "s", 4, 5, 6, close("s"))

    per_step = []
    for row in ([11], [12, 13], []):
        _, outputs = rows_step(scheduler, {"s": row})
        per_step.append(
            [
                (o.new_token_ids, o.finish_reason, o.terminal, o.error)
                for o in outputs_for(outputs, "s")
            ]
        )

    assert per_step == [
        [([11], INPUT_COMPLETE, False, None)],
        [([12, 13], INPUT_COMPLETE, False, None)],
        [([], INPUT_COMPLETE, False, None), ([], FinishReason.STOP, True, None)],
    ]
    assert "s" not in scheduler.requests
    assert free_blocks(scheduler) == free_before


# Stops


# @spec PSTATE-END-008 PSTATE-ASYNC-011 PSTATE-TURN-002
@pytest.mark.parametrize("stop", [EOS, STOP_TOKEN], ids=["eos", "stop_token"])
def test_first_stop_in_a_row_ends_the_stream_and_drops_later_tokens(monkeypatch, stop):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    request = open_with(scheduler, "s", 4, stop_token_ids=[STOP_TOKEN])
    output = scheduler.schedule()
    num_computed_tokens = request.num_computed_tokens

    outputs = collect(scheduler, output, {"s": [11, stop, 12]})

    assert request.status == RequestStatus.FINISHED_STOPPED
    stop_row = terminal_output(outputs, "s")
    assert stop_row.new_token_ids == [11, stop]
    assert stop_row.finish_reason == FinishReason.STOP
    assert request.num_computed_tokens == num_computed_tokens


# @spec PSTATE-END-008 PSTATE-REPORT-012
def test_row_ignoring_eos_publishes_every_token(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    (request,) = create_requests(
        num_requests=1, num_tokens=4, req_ids=["p"], ignore_eos=True
    )
    scheduler.add_request(request)

    _, outputs = rows_step(scheduler, {"p": [11, EOS, 12]})

    assert request.is_finished()
    [finished] = outputs_for(outputs, "p")
    assert finished.new_token_ids == [11, EOS, 12]
    assert finished.finish_reason == INPUT_COMPLETE


# @spec PSTATE-DECL-021 PSTATE-TURN-002
def test_eos_row_ends_a_stream_whose_model_declares_eos_resumable(monkeypatch):
    facts = {
        **INPUT_DRIVEN_FACTS,
        "persistent_state_resumable_stops": frozenset({"eos"}),
    }
    scheduler = make_scheduler(monkeypatch, facts=facts)
    request = open_input_driven(scheduler, "s", 4, 5)

    _, outputs = rows_step(scheduler, {"s": [11, EOS]})

    assert request.status == RequestStatus.FINISHED_STOPPED
    assert terminal_output(outputs, "s").finish_reason == FinishReason.STOP
    assert "s" not in scheduler.requests


# @spec PSTATE-END-009 PSTATE-TURN-003 PSTATE-TURN-002 PSTATE-PAGE-004
def test_stop_row_frees_the_stream_and_drops_its_rows_in_flight(monkeypatch):
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, async_scheduling=True
    )
    free_before = free_blocks(scheduler)
    open_input_driven(scheduler, "s", 4, 5, 6)
    first, second = schedule_two_rows(scheduler, "s")

    first_outputs = collect(scheduler, first, {"s": [11, EOS, 12]})

    [stop_row] = outputs_for(first_outputs, "s")
    assert (stop_row.finish_reason, stop_row.terminal) == (FinishReason.STOP, True)
    assert stop_row.new_token_ids == [11, EOS]
    assert "s" not in scheduler.requests
    assert free_blocks(scheduler) == free_before
    assert not outputs_for(collect(scheduler, second, {"s": [13]}), "s")
    assert "s" not in scheduler.schedule().num_scheduled_tokens


# Failures


# @spec PSTATE-FAIL-010
def test_failed_row_ends_the_stream_with_an_error(monkeypatch):
    """Guard: `failed_req_ids` ends a state request on the base too."""
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    request = open_input_driven(scheduler, "s", 4, 5)

    _, outputs = rows_step(scheduler, {"s": [11]}, failed={"s"})

    assert request.status == RequestStatus.FINISHED_ERROR
    assert not reports(outputs, "s")
    assert terminal_output(outputs, "s").finish_reason == FinishReason.ERROR


# @spec PSTATE-FAIL-012 PSTATE-FAIL-013
def test_row_in_both_failure_sets_is_handled_once_as_an_overflow(monkeypatch):
    assert (
        ModelRunnerOutput(req_ids=[], sampled_token_ids=[]).row_bound_exceeded_req_ids
        is None
    )
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    open_input_driven(scheduler, "s", 4)

    _, outputs = rows_step(scheduler, {"s": [11]}, failed={"s"}, overflow={"s"})

    [ending] = outputs_for(outputs, "s")
    assert ending.error.code == "row_bound_exceeded"


# @spec PSTATE-FAIL-013
def test_overflow_publishes_no_token_and_names_the_row_bound(monkeypatch, caplog_vllm):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    open_input_driven(scheduler, "overflowing", 4)

    _, outputs = rows_step(
        scheduler, {"overflowing": [11, 12, 13]}, overflow={"overflowing"}
    )

    [ending] = outputs_for(outputs, "overflowing")
    assert ending.new_token_ids == []
    assert ending.finish_reason == FinishReason.ERROR
    assert ending.error.code == "row_bound_exceeded"
    assert not ending.error.retryable
    assert "persistent_state_max_row_output_tokens" in ending.error.message
    assert str(ROW_BOUND) in ending.error.message
    assert any(
        r.levelno == logging.WARNING
        and "overflowing" in r.getMessage()
        and str(ROW_BOUND) in r.getMessage()
        for r in caplog_vllm.records
    )


# @spec PSTATE-FAIL-014
@pytest.mark.parametrize("plain", [False, True], ids=["stream", "plain_request"])
def test_overflow_ends_the_request_with_a_row_bound_error(monkeypatch, plain):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    if plain:
        request = plain_request("r")
        scheduler.add_request(request)
    else:
        request = open_input_driven(scheduler, "r", 4, 5)

    _, outputs = rows_step(scheduler, {"r": [11]}, overflow={"r"})

    assert request.status == RequestStatus.FINISHED_ERROR
    [ending] = outputs_for(outputs, "r")
    assert ending.finish_reason == FinishReason.ERROR
    assert ending.error.code == "row_bound_exceeded"
    assert ending.terminal is not plain


# @spec PSTATE-FAIL-013 PSTATE-FAIL-015 PSTATE-FAIL-002
@pytest.mark.parametrize("plain", [False, True], ids=["stream", "plain_request"])
def test_failed_row_ends_the_request_with_a_model_failure_error(
    monkeypatch, caplog_vllm, plain
):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    if plain:
        request = plain_request("r")
        scheduler.add_request(request)
    else:
        request = open_input_driven(scheduler, "r", 4, 5)

    _, outputs = rows_step(scheduler, {"r": [11]}, failed={"r"})

    assert request.status == RequestStatus.FINISHED_ERROR
    [ending] = outputs_for(outputs, "r")
    assert ending.finish_reason == FinishReason.ERROR
    assert ending.new_token_ids == []
    assert ending.error == RequestError(
        code="model_failure", message=MODEL_FAILURE_MESSAGE, retryable=False
    )
    assert ending.terminal is not plain
    assert any(
        r.levelno == logging.WARNING and "Request r:" in r.getMessage()
        for r in caplog_vllm.records
    )


# @spec PSTATE-FAIL-015 PSTATE-REPORT-005
def test_failure_collected_for_a_row_in_flight_ends_only_its_stream(monkeypatch):
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, async_scheduling=True
    )
    failed = open_input_driven(scheduler, "failed", 4, 5)
    healthy = open_input_driven(scheduler, "healthy", 4, 5)
    first, second = schedule_two_rows(scheduler, "failed")
    assert "healthy" in second.num_scheduled_tokens

    first_outputs = collect(
        scheduler, first, {"failed": [11], "healthy": [21]}, failed={"failed"}
    )
    second_outputs = collect(scheduler, second, {"failed": [12], "healthy": [22]})

    assert failed.status == RequestStatus.FINISHED_ERROR
    [ending] = outputs_for(first_outputs, "failed")
    assert ending.terminal
    assert ending.error is not None
    assert ending.error.code == "model_failure"
    assert not outputs_for(second_outputs, "failed")
    assert [r.new_token_ids for r in reports(first_outputs, "healthy")] == [[21]]
    assert [r.new_token_ids for r in reports(second_outputs, "healthy")] == [[22]]
    assert not healthy.is_finished()


# @spec PSTATE-FAIL-016 PSTATE-REPORT-012
def test_allocation_failure_ends_a_plain_request_with_one_output(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    request = plain_request("p")
    scheduler.add_request(request)
    fail_allocation(monkeypatch, scheduler, "p")

    output, outputs = rows_step(scheduler)

    assert "p" not in output.num_scheduled_tokens
    assert request.status == RequestStatus.FINISHED_ERROR
    [ending] = outputs_for(outputs, "p")
    assert (ending.finish_reason, ending.terminal) == (FinishReason.ERROR, False)
    assert ending.error is not None
    assert ending.error.code == "kv_allocation_failed"
    assert scheduler.get_request_counts() == (0, 0)


# @spec PSTATE-FAIL-016 PSTATE-ADMIT-014
def test_abort_before_the_update_fixes_the_outcome_of_a_failed_allocation(
    monkeypatch,
):
    """The allocations of both streams' first inputs fail in one step.
    `aborted` is aborted before the step's update, which ends only `failed`
    with the allocation error."""
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    aborted = open_input_driven(scheduler, "aborted", 4)
    failed = open_input_driven(scheduler, "failed", 4)
    fail_allocation(monkeypatch, scheduler, "aborted", "failed")
    output = scheduler.schedule()
    scheduler.finish_requests("aborted", RequestStatus.FINISHED_ABORTED)

    outputs = collect(scheduler, output, {})

    assert aborted.status == RequestStatus.FINISHED_ABORTED
    assert not outputs_for(outputs, "aborted")
    assert failed.status == RequestStatus.FINISHED_ERROR
    ending = terminal_output(outputs, "failed")
    assert ending.error is not None
    assert ending.error.code == "kv_allocation_failed"


# @spec PSTATE-FAIL-016 PSTATE-ADMIT-014 PSTATE-INPUT-015
@pytest.mark.parametrize(
    ("row", "flags"),
    [
        ([11], {}),
        ([11, EOS], {}),
        ([11], {"failed": {"s"}}),
        ([11], {"overflow": {"s"}}),
    ],
    ids=["token", "stop", "failed", "row_bound_exceeded"],
)
def test_allocation_failure_drops_the_row_its_ending_update_collects(
    monkeypatch, row, flags
):
    """Under async scheduling `s`'s first row is in flight when the allocation
    of its second input fails. That input's image, which the first input left
    in the encoder cache, is a cache hit that the attempt references. `s` is
    not tried again and keeps no encoder-cache reference, and the next update
    ends it with the allocation error before it reads the row, whose tokens,
    stop, failure or overflow publish nothing."""
    scheduler = make_scheduler(
        monkeypatch,
        facts=INPUT_DRIVEN_FACTS,
        model="llava-hf/llava-1.5-7b-hf",
        async_scheduling=True,
    )
    inputs = [
        update(
            "s",
            5,
            mm_hashes_list=[["image"]],
            mm_positions=[[PlaceholderRange(offset=1, length=3)]],
        )
        for _ in range(2)
    ]
    request = open_input_driven(scheduler, "s", *inputs)
    first = scheduler.schedule()
    failing = fail_allocation(monkeypatch, scheduler, "s")
    second = scheduler.schedule()
    failing.clear()
    third = scheduler.schedule()
    assert "s" in first.num_scheduled_tokens
    assert "s" not in second.num_scheduled_tokens
    assert "s" not in third.num_scheduled_tokens
    assert not scheduler.encoder_cache_manager.get_cached_input_ids(request)

    outputs = collect(scheduler, first, {"s": row}, **flags)

    assert request.status == RequestStatus.FINISHED_ERROR
    [ending] = outputs_for(outputs, "s")
    assert (ending.terminal, ending.new_token_ids) == (True, [])
    assert ending.error is not None
    assert ending.error.code == "kv_allocation_failed"
    for later in (second, third):
        assert not outputs_for(collect(scheduler, later, {}), "s")


def _rejected_after(scheduler, req_id: str, *inputs: int, plain: bool = False):
    """Open `req_id` with `inputs` and then an input whose image reuses the
    cached image's identifier with another embedding count, or add it as a
    plain request with that one input. A request opened first holds the cached
    image in the step that reaches that input (`hold_cached_image`).

    Returns:
        The request the scheduler holds.

    """
    hold_cached_image(scheduler, after=len(inputs))
    if plain:
        request = reusing_cached_image(req_id, resumable=False)
        scheduler.add_request(request)
        return request
    rejected = reusing_cached_image(req_id, continuation=True)
    return open_input_driven(scheduler, req_id, *inputs, rejected)


def _assert_rejection(ending) -> None:
    """`ending` is the finished output with no tokens of a rejected input."""
    assert ending.new_token_ids == []
    assert ending.finish_reason == FinishReason.ERROR
    assert ending.error is not None
    assert ending.error.code == "validation_error"
    assert not ending.error.retryable


# @spec PSTATE-END-014 PSTATE-ADMIT-014 PSTATE-INPUT-011 PSTATE-INPUT-015
def test_rejection_ends_the_stream_in_the_update_that_collects_its_last_row(
    monkeypatch,
):
    """A batch queue of three steps: `a` has rows in steps N-2 and N-1, and the
    walk of step N rejects its next input, behind which another input waits.
    The update of N-2 publishes that row's report alone; the walk of N+1 runs
    `b`'s input and no input of `a`; the update of N-1 publishes its report
    and then the rejection."""
    scheduler = image_scheduler(monkeypatch, async_scheduling=True, max_num_seqs=3)
    request = _rejected_after(scheduler, "a", 4, 5)
    scheduler.add_request(update("a", 4))
    first, second = schedule_two_rows(scheduler, "a")
    assert "a" not in scheduler.schedule().num_scheduled_tokens

    first_outputs = collect(scheduler, first, {"a": []})

    assert [
        (o.new_token_ids, o.finish_reason, o.terminal)
        for o in outputs_for(first_outputs, "a")
    ] == [([], INPUT_COMPLETE, False)]
    assert not request.is_finished()
    open_input_driven(scheduler, "b", 4)
    assert scheduler.schedule().num_scheduled_tokens == {"b": 4}
    second_outputs = collect(scheduler, second, {"a": [12]})
    report, ending = outputs_for(second_outputs, "a")
    assert (report.new_token_ids, report.finish_reason) == ([12], INPUT_COMPLETE)
    assert ending.terminal
    _assert_rejection(ending)
    assert request.status == RequestStatus.FINISHED_ERROR


# @spec PSTATE-END-014
def test_rejection_names_the_identifier_and_the_count_the_input_gives_it(
    monkeypatch, caplog_vllm
):
    """Under async scheduling a row of `a` is in flight when the walk rejects
    its next input: the update that collects the row publishes its report and
    then the rejection, whose message names the input's count and not the
    cached entry's. A warning logs both counts."""
    scheduler = image_scheduler(monkeypatch, async_scheduling=True)
    request = _rejected_after(scheduler, "a", 4)
    first = scheduler.schedule()
    assert "a" not in scheduler.schedule().num_scheduled_tokens

    outputs = collect(scheduler, first, {"a": [11]})

    report, ending = outputs_for(outputs, "a")
    assert report.new_token_ids == [11]
    assert ending.terminal
    _assert_rejection(ending)
    assert CACHED_IMAGE in ending.error.message
    assert str(REUSED_EMBEDS) in ending.error.message
    assert str(CACHED_EMBEDS) not in ending.error.message
    assert request.status == RequestStatus.FINISHED_ERROR
    assert any(
        r.levelno == logging.WARNING
        and CACHED_IMAGE in r.getMessage()
        and str(CACHED_EMBEDS) in r.getMessage()
        and str(REUSED_EMBEDS) in r.getMessage()
        for r in caplog_vllm.records
    )


# @spec PSTATE-END-014 PSTATE-REPORT-012
@pytest.mark.parametrize("plain", [False, True], ids=["stream", "plain_request"])
def test_rejection_without_a_row_in_flight_ends_the_request_in_the_next_update(
    monkeypatch, plain
):
    scheduler = image_scheduler(monkeypatch)
    request = _rejected_after(scheduler, "a", plain=plain)

    output, outputs = rows_step(scheduler)

    assert "a" not in output.num_scheduled_tokens
    [ending] = outputs_for(outputs, "a")
    _assert_rejection(ending)
    assert ending.terminal is not plain
    assert request.status == RequestStatus.FINISHED_ERROR
    assert num_rows(scheduler) == 0


# @spec PSTATE-END-014 PSTATE-ADMIT-014
def test_stream_reopened_under_a_rejected_id_survives_the_next_update(
    monkeypatch,
):
    """The walk rejects `a`'s input, and `a` is aborted and reopened before the
    next update, as a call that leaves the batch queue short of full allows.
    The rejection ended with the aborted stream, and the reopened one runs."""
    scheduler = image_scheduler(monkeypatch)
    _rejected_after(scheduler, "a")
    output = scheduler.schedule()
    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    reopened = open_input_driven(scheduler, "a", 4)

    outputs = collect(scheduler, output, {})

    assert not outputs_for(outputs, "a")
    assert not reopened.is_finished()
    assert rows_step(scheduler)[0].num_scheduled_tokens == {"a": 4}


# @spec PSTATE-END-014 PSTATE-END-005
def test_input_and_close_after_a_rejection_publish_nothing(monkeypatch):
    """Guard: passes on the base. The next update publishes the rejection's
    end alone, and no later step publishes anything for `a`."""
    scheduler = image_scheduler(monkeypatch)
    _rejected_after(scheduler, "a")
    output = scheduler.schedule()
    scheduler.add_request(update("a", 4))
    scheduler.add_request(close("a"))

    outputs = collect(scheduler, output, {})

    [ending] = outputs_for(outputs, "a")
    assert (ending.terminal, ending.finish_reason) == (True, FinishReason.ERROR)
    assert not outputs_for(rows_step(scheduler)[1], "a")


# @spec PSTATE-END-014 PSTATE-ADMIT-014 PSTATE-FAIL-014 PSTATE-FAIL-015
@pytest.mark.parametrize(
    ("row", "flags", "expected"),
    [
        ([11, EOS], {}, (FinishReason.STOP, None)),
        ([11], {"failed": {"a"}}, (FinishReason.ERROR, "model_failure")),
        ([11], {"overflow": {"a"}}, (FinishReason.ERROR, "row_bound_exceeded")),
    ],
    ids=["stop", "failed", "row_bound_exceeded"],
)
def test_end_of_the_row_in_flight_stands_over_a_rejection(
    monkeypatch, row, flags, expected
):
    """Guard: passes on the base. A row of `a` is in flight when the walk
    rejects its next input; the row's stop, failure or overflow ends `a`, with
    one terminal output, and the update of the next step publishes nothing for
    `a`."""
    scheduler = image_scheduler(monkeypatch, async_scheduling=True)
    _rejected_after(scheduler, "a", 4)
    first = scheduler.schedule()
    second = scheduler.schedule()

    outputs = collect(scheduler, first, {"a": row}, **flags)

    ending = terminal_output(outputs, "a")
    error_code = None if ending.error is None else ending.error.code
    assert (ending.finish_reason, error_code) == expected
    assert not outputs_for(collect(scheduler, second, {}), "a")


# @spec PSTATE-END-014 PSTATE-ADMIT-014
def test_abort_before_the_update_stands_over_a_rejection(monkeypatch):
    """Guard: passes on the base."""
    scheduler = image_scheduler(monkeypatch)
    request = _rejected_after(scheduler, "a")
    output = scheduler.schedule()
    scheduler.finish_requests("a", RequestStatus.FINISHED_ABORTED)

    outputs = collect(scheduler, output, {})

    assert request.status == RequestStatus.FINISHED_ABORTED
    assert not outputs_for(outputs, "a")


# Page reuse


# @spec PSTATE-PAGE-008 PSTATE-END-009 PSTATE-FAIL-015
@pytest.mark.parametrize("ending", ["abort", "stop_row", "failure"])
def test_page_freed_with_rows_in_flight_is_fresh_for_its_next_owner(
    monkeypatch, ending
):
    scheduler = make_scheduler(
        monkeypatch,
        facts=INPUT_DRIVEN_FACTS,
        async_scheduling=True,
        max_num_seqs=1,
        num_blocks=2,
    )
    open_input_driven(scheduler, "old", 4, 5)
    first, second = schedule_two_rows(scheduler, "old")
    old_pages = state_pages(scheduler, "old")
    num_free = free_blocks(scheduler)

    if ending == "abort":
        scheduler.finish_requests("old", RequestStatus.FINISHED_ABORTED)
        assert free_blocks(scheduler) == num_free + 1
    rows = {"old": [11, EOS] if ending == "stop_row" else [11]}
    failed = {"old"} if ending == "failure" else None
    published = outputs_for(collect(scheduler, first, rows, failed=failed), "old")
    assert free_blocks(scheduler) == num_free + 1

    open_input_driven(scheduler, "new", 4)
    third = scheduler.schedule()
    late_outputs = collect(scheduler, second, {"old": [12]})

    assert [o.terminal for o in published] == ([] if ending == "abort" else [True])
    assert not outputs_for(late_outputs, "old")
    assert state_pages(scheduler, "new") == old_pages
    assert new_request_data(third, "new").num_computed_tokens == 0


# @spec PSTATE-PAGE-008 PSTATE-END-009 PSTATE-END-010 PSTATE-FAIL-015
@pytest.mark.parametrize("late_failure", [None, "failed", "overflow"])
@pytest.mark.parametrize("ending", ["abort", "stop_row", "failure"])
@pytest.mark.parametrize("async_scheduling", [False, True], ids=["sync", "async"])
def test_rows_in_flight_of_an_ended_stream_skip_a_request_reusing_its_id(
    monkeypatch, async_scheduling, ending, late_failure
):
    """A single request may reuse the id of a stream that ended with a row in
    flight; that row's tokens and failure stay the ended stream's."""
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, async_scheduling=async_scheduling
    )
    open_input_driven(scheduler, "s", 4, 5)
    first, second = schedule_two_rows(scheduler, "s")
    if ending == "abort":
        scheduler.finish_requests("s", RequestStatus.FINISHED_ABORTED)
    rows = {"s": [11, EOS] if ending == "stop_row" else [11]}
    collect(scheduler, first, rows, failed={"s"} if ending == "failure" else None)
    assert "s" not in scheduler.requests

    plain = plain_request("s")
    scheduler.add_request(plain)
    third = scheduler.schedule()
    late_outputs = collect(
        scheduler,
        second,
        {"s": [12]},
        failed={"s"} if late_failure == "failed" else None,
        overflow={"s"} if late_failure == "overflow" else None,
    )

    assert not outputs_for(late_outputs, "s")
    assert plain.status == RequestStatus.RUNNING
    assert plain.num_in_flight_tokens == third.num_scheduled_tokens["s"]
    [finished] = outputs_for(collect(scheduler, third, {"s": [21]}), "s")
    assert (finished.finish_reason, finished.new_token_ids) == (INPUT_COMPLETE, [21])
    assert plain.status == RequestStatus.FINISHED_INPUT_COMPLETE
    assert plain.num_in_flight_tokens == 0


# Admission, idle and running


# @spec PSTATE-ADMIT-002 PSTATE-END-001 PSTATE-END-004
def test_refused_first_input_ends_the_admitted_stream_at_once(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    request = admission_request("s")
    assert scheduler.admit_stream(request) is None

    scheduler.add_request(update("s", 6, repetition_detection=REPEATS))

    assert request.status == RequestStatus.FINISHED_ERROR
    assert len(request.prompt_token_ids) == 0
    assert "s" not in scheduler.requests
    assert num_rows(scheduler) == 0


# @spec PSTATE-ADMIT-027
def test_stream_goes_idle_after_its_last_row(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    request = open_input_driven(scheduler, "s", 4)
    num_waiting = scheduler.num_waiting_for_streaming_input

    rows_step(scheduler, {"s": [11]})

    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert request not in scheduler.running
    assert request in scheduler.kv_holding_waiting
    assert request in scheduler.deferred_waiting
    assert scheduler.num_waiting_for_streaming_input == num_waiting + 1
    assert "s" not in scheduler.schedule().num_scheduled_tokens


# @spec PSTATE-ADMIT-027 PSTATE-ADMIT-029
def test_stream_with_a_row_in_flight_is_not_idle(monkeypatch):
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, async_scheduling=True
    )
    request = open_input_driven(scheduler, "s", 4, 5)
    first, second = schedule_two_rows(scheduler, "s")

    collect(scheduler, first, {"s": [11]})

    assert request.status == RequestStatus.RUNNING
    assert request in scheduler.running
    collect(scheduler, second, {"s": [12]})
    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ


# @spec PSTATE-ADMIT-028
def test_input_for_an_idle_stream_resumes_it_as_a_delivery(monkeypatch):
    scheduler = make_scheduler(monkeypatch, facts=INPUT_DRIVEN_FACTS)
    request = open_input_driven(scheduler, "s", 4)
    rows_step(scheduler, {"s": [11]})
    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    pages = state_pages(scheduler, "s")
    num_waiting = scheduler.num_waiting_for_streaming_input

    scheduler.add_request(update("s", 5))

    assert request.status == RequestStatus.RUNNING
    assert request in scheduler.running
    assert request not in scheduler.kv_holding_waiting
    assert request not in scheduler.deferred_waiting
    assert request not in scheduler.resumed_streaming_sessions
    assert scheduler.num_waiting_for_streaming_input == num_waiting - 1
    output = scheduler.schedule()
    assert "s" in output.scheduled_cached_reqs.req_ids
    assert all(r.req_id != "s" for r in output.scheduled_new_reqs)
    assert state_pages(scheduler, "s") == pages


# @spec PSTATE-ADMIT-029
def test_stream_runs_exactly_while_it_holds_an_input_or_a_row(monkeypatch):
    """A token budget of 8 runs one 6-token input per step, so `a`'s second
    input leaves `s`'s out of the second step."""
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, max_num_scheduled_tokens=8
    )
    open_input_driven(scheduler, "a", 4, 6)
    request = open_input_driven(scheduler, "s", 4, 6)
    assert request.status == RequestStatus.WAITING
    assert request in scheduler.waiting

    first, _ = rows_step(scheduler, {"a": [11], "s": [12]})
    assert set(first.num_scheduled_tokens) == {"a", "s"}
    assert request.status == RequestStatus.RUNNING

    deferred, _ = rows_step(scheduler, {"a": [13]})
    assert "s" not in deferred.num_scheduled_tokens
    assert request.status == RequestStatus.RUNNING
    assert request in scheduler.running

    last, _ = rows_step(scheduler, {"s": [14]})
    assert "s" in last.num_scheduled_tokens
    assert request.status == RequestStatus.WAITING_FOR_STREAMING_REQ


# @spec PSTATE-ADMIT-030 PSTATE-ADMIT-004
def test_idle_stream_holds_an_active_row_and_counts_as_skipped_waiting(
    monkeypatch,
):
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, max_num_seqs=2, max_num_active_seqs=2
    )
    idle = open_input_driven(scheduler, "idle", 4)
    busy = open_input_driven(scheduler, "busy", 4, 5)
    rows_step(scheduler, {"idle": [11], "busy": [12]})
    assert idle.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    assert busy.status == RequestStatus.RUNNING

    assert scheduler.admit_stream(admission_request("third")) == "active_limit"
    stats = scheduler.make_stats()
    assert stats.num_running_reqs == 1
    assert stats.num_skipped_waiting_reqs == 1
    assert scheduler.num_waiting_for_streaming_input == 1
