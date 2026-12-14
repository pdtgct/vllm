# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent state at the engine core for an input-driven model: admission
refusals, stream-ending inputs at the ADD, ends with rows in flight, and plain
requests through the engine-core process, the in-process client, the input
processor and `LLM`.

The engine-core tests run a bare `EngineCoreProc` over a real scheduler of a
model that declares the input-driven mode, and step the scheduler directly;
the input processor is the input-driven stub's own, and `LLM` runs the stub
on CUDA, or on any platform over a stand-in engine-core client that runs no
model. The turn-mode rules are in `test_persistent_state_engine.py`.
"""

import gc
import os
from collections import deque
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import regex as re
import torch

import vllm.v1.worker.gpu.sample.logits_processor.loader as logits_loader
from tests.utils import create_new_process_for_each_test
from tests.v1.core.test_persistent_state_scheduler import (
    CACHED_IMAGE,
    INPUT_COMPLETE,
    INPUT_DRIVEN_FACTS,
    MAX_MODEL_LEN,
    REPEATS,
    STATE_FACTS,
    TOKEN,
    hold_cached_image,
    image_scheduler,
    make_scheduler,
    reusing_cached_image,
    rows_runner_output,
    rows_step,
    stream_input,
    terminal_output,
)
from tests.v1.engine.test_persistent_state_engine import (
    INAPPLICABLE,
    INPUT_DRIVEN_ARCH,
    _abort_from_eager_queue,
    _abort_from_input_queue,
    _add,
    _admission,
    _assert_ended_after_free,
    _bare_core,
    _close,
    _core_request,
    _CustomLogitsProcessor,
    _drain_inputs,
    _engine_kwargs,
    _free_pages,
    _no_tokens,
    _only_output,
    _params,
    _paused_and_full,
    _reject_in_preprocessing,
    _reject_in_validation,
    _spy_on_grammar_init,
    _stream_request,
    input_driven_input_processor_of_stub,
    load_stub_models,
)
from vllm import LLM, SamplingParams
from vllm.config import ParallelConfig, VllmConfig
from vllm.config.ec_manager_config import EncoderCacheManagerConfig
from vllm.config.fault_tolerance import FaultToleranceConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.exceptions import VLLMValidationError
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest
from vllm.multimodal.cache.base import MultiModalCacheMissError
from vllm.outputs import RequestError
from vllm.sampling_params import RequestOutputKind, StructuredOutputsParams
from vllm.v1.engine import (
    EngineCoreOutput,
    EngineCoreOutputs,
    EngineCoreRequest,
    FinishReason,
)
from vllm.v1.engine.core import EngineCore, EngineCoreProc, EngineShutdownState
from vllm.v1.engine.core_client import EngineCoreClient, InprocClient
from vllm.v1.engine.input_processor import InputProcessor
from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel
from vllm.v1.request import Request

ADAPTER = LoRARequest("adapter", 1, "/adapter")

REFUSED_FIELDS = [
    ("structured_outputs", dict(structured_outputs=StructuredOutputsParams(regex="a"))),
    ("min_tokens", dict(min_tokens=1)),
    ("repetition_detection", dict(repetition_detection=REPEATS)),
    ("trace_decode_token_ids", dict(trace_decode_token_ids=[1])),
    ("logprobs", dict(logprobs=0)),
    ("logprob_token_ids", dict(logprob_token_ids=[1])),
    ("prompt_logprobs", dict(prompt_logprobs=0)),
    ("prompt_logprob_token_ids", dict(prompt_logprob_token_ids=[[1]])),
]
"""Fields every request of the mode is refused (PSTATE-DECL-024)."""

HISTORY_READERS = [
    ("presence_penalty", dict(presence_penalty=0.5)),
    ("frequency_penalty", dict(frequency_penalty=0.5)),
    ("repetition_penalty", dict(repetition_penalty=1.1)),
    ("bad_words", dict(bad_words=["no"])),
    ("thinking_token_budget", dict(thinking_token_budget=8)),
]
"""Stream fields whose effect reads the output history (PSTATE-DECL-034)."""

STREAM_REFUSALS = [
    *REFUSED_FIELDS,
    *HISTORY_READERS,
    ("lora_request", dict(lora_request=ADAPTER)),
]
"""What core refuses in a stream's admission and on each of its inputs."""

STREAM_REFUSAL_IDS = [field for field, _ in STREAM_REFUSALS]

CLIENT_OWNED: list[dict[str, object]] = [
    dict(n=2),
    dict(stop=["."]),
    dict(output_kind=RequestOutputKind.FINAL_ONLY),
]
"""Fields core neither refuses nor compares (PSTATE-DECL-034)."""

PROCESSOR_SOURCES = ["model_config", "entry_point"]


def _core(monkeypatch: pytest.MonkeyPatch, **scheduler_kwargs):
    """A bare engine core over a real scheduler of an input-driven model, and
    the scheduler's free page count before any request.

    The core's own config describes the model as `ModelConfig` does for the
    scheduler, with no custom logits processor loaded from either source.
    """
    scheduler = make_scheduler(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, **scheduler_kwargs
    )
    core = _bare_core(scheduler)
    model_config = core.vllm_config.model_config
    for name, value in {**STATE_FACTS, **INPUT_DRIVEN_FACTS}.items():
        setattr(model_config, name, value)
    model_config.logits_processors = None
    monkeypatch.setattr(logits_loader, "entry_points", lambda **kwargs: [])
    return core, _free_pages(scheduler)


def _load_processors(
    monkeypatch: pytest.MonkeyPatch, core: EngineCoreProc, source: str
) -> None:
    """Load a custom logits processor from the model config or an entry
    point, as `AsyncLLM` reads them."""
    if source == "model_config":
        for config in (core.vllm_config, core.scheduler.vllm_config):
            config.model_config.logits_processors = ["pkg.module:Processor"]
        return
    installed = SimpleNamespace(
        name="custom",
        value=f"{_CustomLogitsProcessor.__module__}:_CustomLogitsProcessor",
        group=logits_loader.LOGITSPROCS_GROUP,
        load=lambda: _CustomLogitsProcessor,
    )
    monkeypatch.setattr(logits_loader, "entry_points", lambda **kwargs: [installed])


def _input(
    request_id: str = "s",
    num_tokens: int = 2,
    *,
    continuation: bool = True,
    resumable: bool = True,
    lora_request: LoRARequest | None = None,
    **fields,
) -> Request:
    """An input of the stream `request_id`, or with `resumable` false a plain
    request, whose sampling parameters set `fields`."""
    request = _stream_request(
        request_id,
        num_tokens,
        continuation=continuation,
        resumable=resumable,
        sampling_params=_params(**fields),
    )
    request.lora_request = lora_request
    return request


def _carrying(
    request: EngineCoreRequest, lora_request: LoRARequest | None = None, **fields
) -> EngineCoreRequest:
    """`request` with sampling parameters that set `fields`."""
    request.sampling_params = _params(**fields)
    request.lora_request = lora_request
    return request


def _admission_carrying(**carried) -> EngineCoreRequest:
    """An `admit_stream` request for `s` that carries `carried`."""
    return _carrying(_admission(), **carried)


def _plain_core_request(num_tokens: int = 2, **carried) -> EngineCoreRequest:
    """A plain request `plain`, as a client sends it, that carries `carried`."""
    return _carrying(
        _core_request("plain", [1] * num_tokens, client_index=1), **carried
    )


def _open_stream(core: EngineCoreProc, *num_tokens: int) -> Request:
    """Admit the stream `s` through the engine core and send one input of each
    length in `num_tokens`."""
    assert core.admit_stream(_admission()) is None
    for n in num_tokens:
        _add(core, _input(num_tokens=n))
    return core.scheduler.requests["s"]


def _make_idle(core: EngineCoreProc) -> None:
    """Open `s` with one input and collect its only row."""
    _open_stream(core, 2)
    rows_step(core.scheduler, {"s": [TOKEN]})


def _finishes(outputs: Mapping[int, EngineCoreOutputs], request_id: str = "s"):
    """The finish reason and terminal flag of each output that one step's
    `outputs` carry for `request_id`, in order."""
    return [
        (output.finish_reason, output.terminal)
        for client_outputs in outputs.values()
        for output in client_outputs.outputs
        if output.request_id == request_id
    ]


def _assert_held_and_silent(core: EngineCoreProc) -> None:
    """The ADD left the stream held and published nothing."""
    assert core.output_queue.published == []
    assert core.scheduler.has_request("s")


def _assert_reported_then_ended(
    core: EngineCoreProc,
    free_pages: int,
    finish_reason: FinishReason,
    code: str | None = None,
):
    """Run the step that collects the accepted input's row, and assert that it
    publishes the input's completion report and then the stream's terminal
    output, with no tokens, after freeing the stream."""
    _, outputs = rows_step(core.scheduler, {"s": [TOKEN]})

    assert _finishes(outputs) == [(INPUT_COMPLETE, False), (finish_reason, True)]
    end = terminal_output(outputs, "s")
    assert end.new_token_ids == []
    assert (end.error.code if end.error is not None else None) == code
    assert not core.scheduler.has_request("s")
    assert _free_pages(core.scheduler) == free_pages
    return end


def _assert_names_the_field(message: str, field: str) -> None:
    assert re.search(f"{field}.* is not supported for this model", message)


# Admission


# @spec PSTATE-ADMIT-025 PSTATE-ADMIT-001 PSTATE-DECL-024
# @spec PSTATE-DECL-025 PSTATE-DECL-034
@pytest.mark.parametrize(("field", "carried"), STREAM_REFUSALS, ids=STREAM_REFUSAL_IDS)
def test_admit_stream_refuses_a_refused_field_or_adapter(monkeypatch, field, carried):
    """A refusal creates no request, publishes nothing and compiles no
    grammar."""
    core, _ = _core(monkeypatch)
    grammar_init = _spy_on_grammar_init(core)

    assert core.admit_stream(_admission_carrying(**carried)) == "validation_error"

    assert not core.scheduler.has_request("s")
    assert core.output_queue.published == []
    grammar_init.assert_not_called()


# @spec PSTATE-ADMIT-025 PSTATE-ADMIT-018 PSTATE-DECL-024
# @spec PSTATE-DECL-025 PSTATE-DECL-034
@pytest.mark.parametrize(("field", "carried"), STREAM_REFUSALS, ids=STREAM_REFUSAL_IDS)
def test_opening_add_with_a_refused_field_or_adapter_gets_a_terminal_error(
    monkeypatch, field, carried
):
    core, free_pages = _core(monkeypatch)

    _add(core, _input(continuation=False, **carried))

    assert not core.scheduler.has_request("s")
    output = _assert_ended_after_free(
        core, free_pages, FinishReason.ERROR, "validation_error"
    )
    assert output.error.retryable is False
    _assert_names_the_field(output.error.message, field)


# @spec PSTATE-ADMIT-025 PSTATE-DECL-034
@pytest.mark.parametrize("source", PROCESSOR_SOURCES)
def test_admit_stream_refuses_while_custom_logits_processors_are_loaded(
    monkeypatch, source
):
    core, _ = _core(monkeypatch)
    _load_processors(monkeypatch, core, source)

    assert core.admit_stream(_admission()) == "validation_error"

    assert not core.scheduler.has_request("s")
    assert core.output_queue.published == []


# @spec PSTATE-ADMIT-025 PSTATE-ADMIT-018 PSTATE-DECL-034
@pytest.mark.parametrize("source", PROCESSOR_SOURCES)
def test_opening_add_is_refused_while_custom_logits_processors_are_loaded(
    monkeypatch, source
):
    core, free_pages = _core(monkeypatch)
    _load_processors(monkeypatch, core, source)

    _add(core, _input(continuation=False))

    assert not core.scheduler.has_request("s")
    output = _assert_ended_after_free(
        core, free_pages, FinishReason.ERROR, "validation_error"
    )
    _assert_names_the_field(output.error.message, "logits_processors")


# @spec PSTATE-ADMIT-001 PSTATE-ADMIT-022 PSTATE-ADMIT-025
@pytest.mark.parametrize(
    ("held", "carried", "reason"),
    [
        (True, dict(min_tokens=1), "duplicate_request_id"),
        (False, dict(min_tokens=1), "validation_error"),
        (False, {}, "engine_paused"),
    ],
    ids=["held_id_first", "validation_before_pause", "pause_before_capacity"],
)
def test_admit_stream_returns_the_first_refusal_in_order(
    monkeypatch, held, carried, reason
):
    # Full either way: the held stream takes one of two rows, or nothing is
    # held and the single row is taken.
    core, _ = _core(monkeypatch, max_num_seqs=2 if held else 1)
    if held:
        _open_stream(core)
    _paused_and_full(core)

    assert core.admit_stream(_admission_carrying(**carried)) == reason


# @spec PSTATE-ADMIT-022 PSTATE-ADMIT-018 PSTATE-ADMIT-025 PSTATE-ADMIT-021
@pytest.mark.parametrize("held", [True, False], ids=["held_id_first", "validation"])
def test_opening_add_takes_the_first_refusal_in_order(monkeypatch, held):
    """An opener whose id core holds ends the held stream, whatever it
    carries; otherwise its refused field outranks the pause and capacity."""
    core, free_pages = _core(monkeypatch, max_num_seqs=2 if held else 1)
    if held:
        _open_stream(core)
    _paused_and_full(core)

    _add(core, _input(continuation=False, min_tokens=1))

    assert not core.scheduler.has_request("s")
    _, output, _, _ = _only_output(core)
    assert (output.request_id, output.finish_reason, output.terminal) == (
        "s",
        FinishReason.ERROR,
        True,
    )
    if held:
        assert output.error is None
    else:
        assert output.error is not None
        assert (output.error.code, output.error.retryable) == (
            "validation_error",
            False,
        )


# Stream-ending inputs


# @spec PSTATE-DECL-024 PSTATE-DECL-025 PSTATE-DECL-034
# @spec PSTATE-END-001 PSTATE-END-002 PSTATE-END-004
@pytest.mark.parametrize(("field", "carried"), STREAM_REFUSALS, ids=STREAM_REFUSAL_IDS)
def test_input_with_a_refused_field_or_adapter_ends_the_stream_after_earlier_inputs(
    monkeypatch, field, carried
):
    """The input becomes the stream's end entry: the input accepted before it
    still runs and reports, then the stream ends with the refusal."""
    core, free_pages = _core(monkeypatch)
    _open_stream(core, 2)

    _add(core, _input(**carried))

    _assert_held_and_silent(core)
    end = _assert_reported_then_ended(
        core, free_pages, FinishReason.ERROR, "validation_error"
    )
    _assert_names_the_field(end.error.message, field)


# @spec PSTATE-TURN-019 PSTATE-END-001 PSTATE-END-002 PSTATE-END-004
@pytest.mark.parametrize("make", INAPPLICABLE.values(), ids=INAPPLICABLE.keys())
def test_inapplicable_continuation_ends_the_stream_after_earlier_inputs(
    monkeypatch, make
):
    core, free_pages = _core(monkeypatch)
    _open_stream(core, 2)

    _add(core, make(continuation=True))

    _assert_held_and_silent(core)
    _assert_reported_then_ended(
        core, free_pages, FinishReason.ERROR, "validation_error"
    )


def _reject_on_cache_miss(core: EngineCoreProc, request: EngineCoreRequest):
    core._handle_mm_cache_miss(request, MultiModalCacheMissError(["h1"]))


# @spec PSTATE-ADMIT-022 PSTATE-END-001 PSTATE-END-002 PSTATE-END-004
@pytest.mark.parametrize(
    ("reject", "code"),
    [
        (_reject_in_validation, "validation_error"),
        (_reject_in_preprocessing, None),
        (_reject_on_cache_miss, "multimodal_cache_miss"),
    ],
    ids=["validation", "preprocessing", "cache_miss"],
)
def test_rejected_continuation_ends_the_stream_after_earlier_inputs(
    monkeypatch, reject, code
):
    """A cache miss's terminal output still names the missed hashes."""
    core, free_pages = _core(monkeypatch)
    _open_stream(core, 2)

    reject(
        core,
        _core_request("s", [1], resumable=True, continuation=True, client_index=1),
    )
    _drain_inputs(core)

    _assert_held_and_silent(core)
    end = _assert_reported_then_ended(core, free_pages, FinishReason.ERROR, code)
    if reject is _reject_on_cache_miss:
        assert end.mm_cache_miss_hashes == ["h1"]


LATE_INPUTS = {
    **INAPPLICABLE,
    "refused": lambda continuation: _input(min_tokens=1),
    "applicable": lambda continuation: _input(),
}


# @spec PSTATE-END-001 PSTATE-TURN-019 PSTATE-END-007
@pytest.mark.parametrize("make", LATE_INPUTS.values(), ids=LATE_INPUTS.keys())
def test_input_after_the_end_entry_is_dropped(monkeypatch, make):
    """Whatever an input after the close carries, the close still ends the
    stream once the inputs before it report."""
    core, free_pages = _core(monkeypatch)
    _open_stream(core, 2)
    _add(core, _close())

    _add(core, make(continuation=True))

    _assert_held_and_silent(core)
    _assert_reported_then_ended(core, free_pages, FinishReason.STOP)


# @spec PSTATE-DECL-029 PSTATE-DECL-030 PSTATE-END-001
@pytest.mark.parametrize(
    ("temperature", "ends"), [(0.5, False), (0.7, True)], ids=["same", "changed"]
)
def test_opening_add_fixes_the_streams_sampling_parameters(
    monkeypatch, temperature, ends
):
    """A stream that skipped `admit_stream` takes its fixed fields from its
    opening ADD."""
    core, free_pages = _core(monkeypatch)
    _add(core, _input(continuation=False, temperature=0.5))

    _add(core, _input(temperature=temperature))

    _assert_held_and_silent(core)
    if ends:
        _assert_reported_then_ended(
            core, free_pages, FinishReason.ERROR, "validation_error"
        )
    else:
        _, outputs = rows_step(core.scheduler, {"s": [TOKEN]})
        assert _finishes(outputs) == [(INPUT_COMPLETE, False)]
        assert core.scheduler.has_request("s")


# @spec PSTATE-DECL-034 PSTATE-END-001
@pytest.mark.parametrize("where", ["admission", "input"])
@pytest.mark.parametrize("fields", CLIENT_OWNED, ids=["n", "stop", "output_kind"])
def test_client_owned_fields_are_neither_refused_nor_compared(
    monkeypatch, fields, where
):
    """The stream is admitted and its input applied, though the input's
    client-owned field differs from the admission's."""
    core, _ = _core(monkeypatch)
    admitted = fields if where == "admission" else {}
    assert core.admit_stream(_admission_carrying(**admitted)) is None

    _add(core, _input(**(fields if where == "input" else {})))

    _assert_held_and_silent(core)
    _, outputs = rows_step(core.scheduler, {"s": [TOKEN]})
    assert _finishes(outputs) == [(INPUT_COMPLETE, False)]
    assert core.scheduler.has_request("s")


# Ends at the ADD boundary

END_ENTRIES = {
    "close": (_close, FinishReason.STOP, None),
    "refused": (lambda: _input(min_tokens=1), FinishReason.ERROR, "validation_error"),
    "inapplicable": (
        lambda: _no_tokens(continuation=True),
        FinishReason.ERROR,
        "validation_error",
    ),
}


# @spec PSTATE-END-004 PSTATE-END-006 PSTATE-PAGE-004
@pytest.mark.parametrize(
    ("make", "finish_reason", "code"), END_ENTRIES.values(), ids=END_ENTRIES.keys()
)
def test_end_entry_reaching_an_idle_stream_finishes_it_at_its_add(
    monkeypatch, make, finish_reason, code
):
    """With no input left and no row in flight, the ADD itself publishes the
    one terminal output, after the free."""
    core, free_pages = _core(monkeypatch)
    _make_idle(core)

    _add(core, make())

    assert not core.scheduler.has_request("s")
    _assert_ended_after_free(core, free_pages, finish_reason, code)


# @spec PSTATE-END-006 PSTATE-END-004 PSTATE-PAGE-004
@pytest.mark.parametrize(
    ("make", "finish_reason", "code"),
    [END_ENTRIES["close"], END_ENTRIES["refused"]],
    ids=["close", "refused_first_input"],
)
def test_end_entry_reaching_an_admitted_stream_finishes_it_at_its_add(
    monkeypatch, make, finish_reason, code
):
    """The close is a guard: it finishes an admitted stream as it does a
    turn stream."""
    core, free_pages = _core(monkeypatch)
    _open_stream(core)

    _add(core, make())

    assert not core.scheduler.has_request("s")
    _assert_ended_after_free(core, free_pages, finish_reason, code)


# @spec PSTATE-ADMIT-018 PSTATE-END-001 PSTATE-END-002 PSTATE-END-004
# @spec PSTATE-INPUT-026 PSTATE-PAGE-004
@pytest.mark.parametrize(
    ("num_tokens", "scheduler_kwargs", "finish_reason", "code"),
    [
        pytest.param(MAX_MODEL_LEN, {}, FinishReason.LENGTH, None, id="position_limit"),
        pytest.param(
            9,
            dict(max_num_scheduled_tokens=8),
            FinishReason.ERROR,
            "validation_error",
            id="unfit",
        ),
    ],
)
def test_opening_add_whose_input_ends_the_stream_finishes_it_at_its_add(
    monkeypatch, num_tokens, scheduler_kwargs, finish_reason, code
):
    """The opener's own input is the end entry of a stream with no accepted
    input, so the ADD publishes the one terminal output, after the free, and
    the stream's admission leaves no reservation: the single row is free."""
    core, free_pages = _core(monkeypatch, max_num_seqs=1, **scheduler_kwargs)

    _add(core, _input(num_tokens=num_tokens, continuation=False))

    assert not core.scheduler.has_request("s")
    output = _assert_ended_after_free(core, free_pages, finish_reason)
    assert (output.error.code if output.error is not None else None) == code
    assert core.scheduler.stream_admission_refusal() is None


# @spec PSTATE-END-001 PSTATE-ADMIT-022 PSTATE-TURN-006
def test_continuation_for_an_unheld_stream_is_dropped_before_any_end_check(
    monkeypatch,
):
    """Guard: passes on the base, where the drop is the first ADD guard."""
    core, _ = _core(monkeypatch)

    _add(core, _input(min_tokens=1))

    assert not core.scheduler.has_request("s")
    assert core.output_queue.published == []


# @spec PSTATE-ADMIT-022 PSTATE-END-001 PSTATE-END-010
def test_shutdown_rejects_an_input_before_any_end_check(monkeypatch):
    """Guard: the stream ends at once as an abort, with its accepted input
    unrun, instead of taking the input as its end entry."""
    core, free_pages = _core(monkeypatch)
    _open_stream(core, 2)
    core.shutdown_state = EngineShutdownState.REQUESTED

    _add(core, _input(min_tokens=1))

    assert not core.scheduler.has_request("s")
    _assert_ended_after_free(core, free_pages, FinishReason.ABORT)


# Ends with rows in flight


def _pause_aborting(core: EngineCoreProc) -> None:
    core.pause_scheduler(mode="abort", clear_cache=False)


def _shut_down(core: EngineCoreProc) -> None:
    core.shutdown_state = EngineShutdownState.REQUESTED
    core.vllm_config.shutdown_timeout = 0
    core._handle_shutdown()


def _input_in_shutdown(core: EngineCoreProc) -> None:
    core.shutdown_state = EngineShutdownState.REQUESTED
    _add(core, _input())


def _opener_for_the_held_id(core: EngineCoreProc) -> None:
    _add(core, _input(continuation=False))


def _recover_under_fail_policy(core: EngineCoreProc) -> None:
    """Run the fault sentinel's recovery from a failed step under
    `request_failure_policy="fail"`, with no worker left to query."""
    parallel_config = ParallelConfig()
    parallel_config.fault_tolerance_config = FaultToleranceConfig(
        request_failure_policy="fail"
    )
    core.engine_index = 0
    core.model_executor.is_failed = True
    EngineCoreSentinel(core, parallel_config).on_fault(RuntimeError("step failed"))


END_CAUSES: dict[str, tuple[Callable[[EngineCoreProc], None], FinishReason]] = {
    "abort_from_input_queue": (_abort_from_input_queue, FinishReason.ABORT),
    "abort_from_eager_queue": (_abort_from_eager_queue, FinishReason.ABORT),
    "abort_mode_pause": (_pause_aborting, FinishReason.ABORT),
    "shutdown": (_shut_down, FinishReason.ABORT),
    "input_in_shutdown": (_input_in_shutdown, FinishReason.ABORT),
    "opener_for_the_held_id": (_opener_for_the_held_id, FinishReason.ERROR),
    "fail_policy_recovery": (_recover_under_fail_policy, FinishReason.ABORT),
}


# @spec PSTATE-END-010 PSTATE-PAGE-004 PSTATE-PAGE-008
@pytest.mark.parametrize(
    ("end", "finish_reason"), END_CAUSES.values(), ids=END_CAUSES.keys()
)
def test_end_with_two_rows_in_flight_frees_the_stream_at_once(
    monkeypatch, end, finish_reason
):
    """The queued input is dropped, the outputs of both rows are dropped when
    they arrive, and the one terminal output follows the free."""
    core, free_pages = _core(monkeypatch, async_scheduling=True)
    _open_stream(core, 2, 2, 2)
    in_flight = [core.scheduler.schedule(), core.scheduler.schedule()]
    # No barrier holds the stream while its first row is in flight.
    assert ["s" in step.num_scheduled_tokens for step in in_flight] == [True, True]

    end(core)
    collected = [
        core.scheduler.update_from_output(
            step, rows_runner_output(step, {"s": [TOKEN]})
        )
        for step in in_flight
    ]

    assert not core.scheduler.has_request("s")
    assert [_finishes(outputs) for outputs in collected] == [[], []]
    _assert_ended_after_free(core, free_pages, finish_reason)


# @spec PSTATE-END-010 PSTATE-PAGE-008
def test_recovery_leaves_no_dropped_row_for_a_request_reusing_the_id(monkeypatch):
    """Recovery discards the rows in flight with the stream it ends, so the
    row of a plain request that reuses the stream's id is not dropped in place
    of one of them."""
    core, _ = _core(monkeypatch, async_scheduling=True)
    _open_stream(core, 2, 2)
    in_flight = [core.scheduler.schedule(), core.scheduler.schedule()]
    assert ["s" in step.num_scheduled_tokens for step in in_flight] == [True, True]
    _recover_under_fail_policy(core)

    _add(core, _input(continuation=False, resumable=False))
    _, outputs = rows_step(core.scheduler, {"s": [TOKEN]})

    [output] = [o for eco in outputs.values() for o in eco.outputs]
    assert (output.request_id, output.finish_reason, output.terminal) == (
        "s",
        INPUT_COMPLETE,
        False,
    )
    assert output.new_token_ids == [TOKEN]


PLAIN_END_CAUSES = {
    cause: END_CAUSES[cause][0]
    for cause in (
        "abort_from_input_queue",
        "abort_from_eager_queue",
        "abort_mode_pause",
        "shutdown",
        "fail_policy_recovery",
    )
}
"""The ends of PSTATE-END-010 that can reach a plain request, other than those
of PSTATE-ADMIT-021 (`HELD_ID_ENDS`): all but an input in shutdown, which
needs a stream."""
CORE_STARTED_ENDS = {"abort_mode_pause", "shutdown", "fail_policy_recovery"}
"""The ends that core starts, and for which core publishes the abort output."""


# @spec PSTATE-END-010 PSTATE-PAGE-008 PSTATE-REPORT-012
@pytest.mark.parametrize("cause", PLAIN_END_CAUSES)
def test_end_with_its_row_in_flight_frees_a_plain_request_at_once(monkeypatch, cause):
    """Passes on the base. The end frees the request and its page before the
    row's output arrives, and that output is dropped. An end that core starts
    publishes, after the free, the one output of any aborted request: no
    tokens, `ABORT` and `terminal` false. For an explicit abort the frontend's
    `OutputProcessor.abort_requests` publishes that output before core
    receives the abort, so core publishes none; that frontend path is
    upstream's, and the stream tests of PSTATE-PAGE-008 check that a freed
    page is reinitialized only for a new owner in a later step."""
    core, free_pages = _core(monkeypatch, async_scheduling=True)
    _add(core, _input(continuation=False, resumable=False))
    in_flight = core.scheduler.schedule()
    assert in_flight.num_scheduled_tokens == {"s": 2}

    PLAIN_END_CAUSES[cause](core)

    assert not core.scheduler.has_request("s")
    assert _free_pages(core.scheduler) == free_pages
    if cause in CORE_STARTED_ENDS:
        _, output, held, free_at_publish = _only_output(core)
        assert (output.finish_reason, output.terminal, output.new_token_ids) == (
            FinishReason.ABORT,
            False,
            [],
        )
        assert not held
        assert free_at_publish == free_pages
    published = list(core.output_queue.published)
    assert len(published) == (1 if cause in CORE_STARTED_ENDS else 0)

    collected = core.scheduler.update_from_output(
        in_flight, rows_runner_output(in_flight, {"s": [TOKEN]})
    )
    assert _finishes(collected) == []
    assert core.output_queue.published == published


HELD_ID_ENDS = {
    "opener": lambda core: _add(core, _input(continuation=False)),
    "plain_request": lambda core: _add(
        core, _input(continuation=False, resumable=False)
    ),
    "admit_stream": lambda core: core.admit_stream(_admission()),
}
"""The ends of PSTATE-ADMIT-021 for a held id: an opener, a second ADD without
the continuation flag, and an `admit_stream` call."""


# @spec PSTATE-END-010 PSTATE-ADMIT-021 PSTATE-ADMIT-022 PSTATE-REPORT-012
@pytest.mark.parametrize(
    "shutting_down", [False, True], ids=["running", "shutting_down"]
)
@pytest.mark.parametrize("end", HELD_ID_ENDS)
def test_held_id_ends_a_plain_request_with_terminal_false(
    monkeypatch, end, shutting_down
):
    """An end of PSTATE-ADMIT-021 ends a held plain request at once, with its
    row in flight, and core publishes after the free the request's one
    output: no tokens and `terminal` false, as every output of a plain
    request; `ABORT` for an ADD while core shuts down (PSTATE-ADMIT-022) and
    `ERROR` otherwise, `admit_stream` refusing `duplicate_request_id`."""
    core, free_pages = _core(monkeypatch, async_scheduling=True)
    _add(core, _input(continuation=False, resumable=False))
    in_flight = core.scheduler.schedule()
    assert in_flight.num_scheduled_tokens == {"s": 2}
    if shutting_down:
        core.shutdown_state = EngineShutdownState.REQUESTED
    finish_reason = (
        FinishReason.ABORT
        if shutting_down and end != "admit_stream"
        else FinishReason.ERROR
    )

    result = HELD_ID_ENDS[end](core)

    if end == "admit_stream":
        assert result == "duplicate_request_id"

    assert not core.scheduler.has_request("s")
    assert _free_pages(core.scheduler) == free_pages
    _, output, held, free_at_publish = _only_output(core)
    assert (output.finish_reason, output.terminal, output.new_token_ids) == (
        finish_reason,
        False,
        [],
    )
    assert not held
    assert free_at_publish == free_pages
    collected = core.scheduler.update_from_output(
        in_flight, rows_runner_output(in_flight, {"s": [TOKEN]})
    )
    assert _finishes(collected) == []
    assert len(core.output_queue.published) == 1


# Plain requests

PLAIN_REFUSALS = [
    *[pytest.param(carried, {}, field, id=field) for field, carried in REFUSED_FIELDS],
    pytest.param(dict(lora_request=ADAPTER), {}, "lora_request", id="lora_request"),
    pytest.param(
        dict(num_tokens=9), dict(max_num_scheduled_tokens=8), None, id="unfit_prompt"
    ),
]
"""What core refuses at a plain request's ADD, with the scheduler options it
needs and the field its message names."""


# @spec PSTATE-ADMIT-023 PSTATE-DECL-024 PSTATE-DECL-025 PSTATE-INPUT-028
# @spec PSTATE-REPORT-012
@pytest.mark.parametrize(("carried", "scheduler_kwargs", "field"), PLAIN_REFUSALS)
def test_engine_core_process_rejects_a_plain_request_at_its_add(
    monkeypatch, carried, scheduler_kwargs, field
):
    """The rejection is published at the ADD, before the request joins the
    waiting queue, in one output whose `terminal` is false, as every output of
    a plain request is: a plain request is not a stream."""
    core, _ = _core(monkeypatch, **scheduler_kwargs)

    _add(core, _input("plain", continuation=False, resumable=False, **carried))

    assert not core.scheduler.has_request("plain")
    _, output, _, _ = _only_output(core)
    assert (output.request_id, output.finish_reason, output.terminal) == (
        "plain",
        FinishReason.ERROR,
        False,
    )
    assert output.error is not None and output.error.code == "validation_error"
    if field is not None:
        _assert_names_the_field(output.error.message, field)


def _in_process_client(monkeypatch: pytest.MonkeyPatch, **scheduler_kwargs):
    """An in-process client over an `EngineCore` that holds what `_core`'s
    engine-core process holds."""
    process, _ = _core(monkeypatch, **scheduler_kwargs)
    _spy_on_grammar_init(process)
    engine_core = object.__new__(EngineCore)
    engine_core.__dict__.update(process.__dict__)
    client = object.__new__(InprocClient)
    client.engine_core = engine_core
    return client


# @spec PSTATE-ADMIT-023 PSTATE-DECL-024 PSTATE-DECL-025 PSTATE-INPUT-028
@pytest.mark.parametrize(("carried", "scheduler_kwargs", "field"), PLAIN_REFUSALS)
def test_in_process_client_raises_a_plain_request_refusal(
    monkeypatch, carried, scheduler_kwargs, field
):
    client = _in_process_client(monkeypatch, **scheduler_kwargs)

    with pytest.raises(VLLMValidationError) as raised:
        client.add_request(_plain_core_request(**carried))

    assert not client.engine_core.scheduler.has_request("plain")
    if field is not None:
        _assert_names_the_field(str(raised.value), field)


# @spec PSTATE-DECL-024 PSTATE-DECL-025
@pytest.mark.parametrize(
    ("carried", "field"),
    [
        *[pytest.param(carried, field, id=field) for field, carried in REFUSED_FIELDS],
        pytest.param(dict(lora_request=ADAPTER), "lora_request", id="lora_request"),
    ],
)
def test_input_processor_refuses_a_field_naming_its_parameter(carried, field):
    """`process_inputs` runs for every request and input that `AsyncLLM` or
    `LLMEngine` adds, so `LLM.generate` raises under every engine-core
    client; the field's refusal comes before upstream's own checks of it,
    such as LoRA support or trace replay being enabled."""
    processor = input_driven_input_processor_of_stub()
    lora_request = carried.pop("lora_request", None)

    with pytest.raises(VLLMValidationError) as raised:
        processor.process_inputs(
            "plain",
            TokensPrompt(prompt_token_ids=[1, 2]),
            _params(**carried),
            supported_tasks=("generate",),
            lora_request=lora_request,
        )

    assert raised.value.parameter == field
    _assert_names_the_field(str(raised.value), field)


# @spec PSTATE-DECL-013 PSTATE-DECL-024
def test_input_processor_of_a_turn_model_keeps_the_fields():
    """Guard: passes on the base. A turn model's requests keep logprobs."""
    load_stub_models()
    processor = InputProcessor(EngineArgs(**_engine_kwargs()).create_engine_config())

    request = processor.process_inputs(
        "plain",
        TokensPrompt(prompt_token_ids=[1, 2]),
        _params(logprobs=0),
        supported_tasks=("generate",),
    )

    assert request.sampling_params is not None
    assert request.sampling_params.logprobs == 0


requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


@contextmanager
def _stub_llm(multiprocessing: bool) -> Iterator[LLM]:
    """An `LLM` of the input-driven stub, with its engine core in another
    process or, through `InprocClient`, in this one."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1" if multiprocessing else "0"
    load_stub_models()
    # The null block plus one 16-byte state page per running request.
    llm = LLM(**_engine_kwargs(INPUT_DRIVEN_ARCH), num_gpu_blocks_override=3)
    try:
        yield llm
    finally:
        llm.llm_engine.engine_core.shutdown()
        del llm
        gc.collect()


def _generates(llm: LLM) -> bool:
    """Whether a plain request still completes through `llm`."""
    [output] = llm.generate(
        [TokensPrompt(prompt_token_ids=[1, 2])], SamplingParams(max_tokens=2)
    )
    return output.finished


# @spec PSTATE-DECL-024 PSTATE-DECL-025 PSTATE-ADMIT-023
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("multiprocessing", [True, False])
@pytest.mark.parametrize(
    ("carried", "field"),
    [
        pytest.param(dict(logprobs=0), "logprobs", id="logprobs"),
        pytest.param(dict(lora_request=ADAPTER), "lora_request", id="lora_request"),
    ],
)
def test_llm_generate_refuses_a_field_under_every_client(
    multiprocessing, carried, field
):
    """The refusal is raised before the request is sent, so the next call
    runs."""
    with _stub_llm(multiprocessing) as llm:
        lora_request = carried.pop("lora_request", None)
        with pytest.raises(VLLMValidationError) as raised:
            llm.generate(
                [TokensPrompt(prompt_token_ids=[1, 2])],
                SamplingParams(max_tokens=2, **carried),
                lora_request=lora_request,
            )

        assert raised.value.parameter == field
        assert not llm.llm_engine.has_unfinished_requests()
        assert _generates(llm)


# @spec PSTATE-ADMIT-032 PSTATE-ADMIT-023 PSTATE-DECL-024
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("multiprocessing", [True, False])
def test_llm_raises_core_refusal_and_drops_the_rest_of_the_call(multiprocessing):
    """Requests built without `process_inputs` reach core, which refuses them
    at their ADDs: the engine-core process publishes each refusal as its own
    message, and `LLMEngine.step` raises the first, while `InprocClient`
    raises at the first add. Either way the call's other requests, the second
    refused request and a request with `n=2` with its parent, are dropped,
    and the next call runs, ignoring the second refusal."""
    with _stub_llm(multiprocessing) as llm:
        engine = llm.llm_engine

        with pytest.raises(VLLMValidationError) as raised:
            # Core publishes each refusal at its ADD, before the step that
            # runs the request queued behind them.
            for request_id in ("refused", "also_refused"):
                refused = _core_request(request_id, [1, 2])
                refused.sampling_params = SamplingParams(
                    max_tokens=2, logprobs=0, output_kind=RequestOutputKind.FINAL_ONLY
                )
                engine.add_request(refused.request_id, refused, refused.sampling_params)
            llm.enqueue([TokensPrompt(prompt_token_ids=[3, 4])], SamplingParams(n=2))
            llm.wait_for_completion()

        _assert_names_the_field(str(raised.value), "logprobs")
        assert not engine.has_unfinished_requests()
        assert not engine.output_processor.request_states
        assert not engine.output_processor.parent_requests
        assert not engine.output_processor.external_req_ids
        assert _generates(llm)


STEP_BUDGET = 8
"""The token budget of one step of `_ProcessClient`'s engine core."""


class _ProcessClient:
    """An engine-core client that delivers core's outputs as the engine-core
    process does: core refuses at its ADD a prompt longer than `STEP_BUDGET`
    tokens (PSTATE-INPUT-028) and publishes each refusal as its own message,
    and each other request finishes at the next step with `max_tokens`
    tokens."""

    def __init__(self) -> None:
        self.published: deque[EngineCoreOutputs] = deque()
        self.running: dict[str, int] = {}

    def get_supported_tasks(self) -> tuple[str, ...]:
        return ("generate",)

    def reset_mm_cache(self) -> None:
        pass

    def dp_engines_running(self) -> bool:
        return False

    def shutdown(self) -> None:
        pass

    def add_request(self, request: EngineCoreRequest) -> None:
        assert request.prompt_token_ids is not None
        assert request.sampling_params is not None
        num_tokens = len(request.prompt_token_ids)
        if num_tokens <= STEP_BUDGET:
            self.running[request.request_id] = request.sampling_params.max_tokens
            return
        error = RequestError(
            code="validation_error",
            message=f"The input's {num_tokens} tokens exceed the token budget "
            f"of one step ({STEP_BUDGET})",
        )
        self.published.append(
            EngineCoreOutputs(
                outputs=[
                    EngineCoreOutput(
                        request.request_id,
                        [],
                        finish_reason=FinishReason.ERROR,
                        error=error,
                    )
                ],
                finished_requests={request.request_id},
            )
        )

    def get_output(self) -> EngineCoreOutputs:
        if self.published:
            return self.published.popleft()
        outputs = [
            EngineCoreOutput(
                request_id, [TOKEN] * max_tokens, finish_reason=FinishReason.LENGTH
            )
            for request_id, max_tokens in self.running.items()
        ]
        self.running.clear()
        return EngineCoreOutputs(outputs=outputs)

    def abort_requests(self, request_ids: list[str]) -> None:
        for request_id in request_ids:
            self.running.pop(request_id, None)


def _llm_over_process_client(monkeypatch: pytest.MonkeyPatch) -> LLM:
    """An `LLM` of the input-driven stub over a `_ProcessClient`; it runs on
    any platform because the client runs no model."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    client = _ProcessClient()
    monkeypatch.setattr(
        EngineCoreClient, "make_client", staticmethod(lambda **kwargs: client)
    )
    load_stub_models()
    return LLM(**_engine_kwargs(INPUT_DRIVEN_ARCH))


UNFIT_PROMPT = TokensPrompt(prompt_token_ids=[1] * (STEP_BUDGET + 1))


# @spec PSTATE-ADMIT-032
@pytest.mark.parametrize(
    "later_refusal",
    [
        pytest.param(
            (UNFIT_PROMPT, SamplingParams(max_tokens=2)), id="core_refuses_it_too"
        ),
        pytest.param(
            (
                TokensPrompt(prompt_token_ids=[1, 2]),
                SamplingParams(max_tokens=2, logprobs=0),
            ),
            id="process_inputs_refuses_it",
        ),
    ],
)
def test_next_call_ignores_a_refusal_of_a_request_the_call_dropped(
    monkeypatch, later_refusal
):
    """Core refuses the call's first prompt at its ADD. The call's later
    prompt is refused too: by core, which publishes that refusal behind the
    first, after the call has raised the first and dropped the request; or
    by `process_inputs`, which raises at the add, before any step. Either
    way the next call does not raise the refusal of the request the failed
    call dropped, and completes."""
    llm = _llm_over_process_client(monkeypatch)
    prompt, params = later_refusal

    with pytest.raises(VLLMValidationError):
        llm.generate([UNFIT_PROMPT, prompt], [SamplingParams(max_tokens=2), params])

    assert not llm.llm_engine.has_unfinished_requests()
    assert _generates(llm)


# @spec PSTATE-ADMIT-032 PSTATE-DECL-026
def test_failed_call_drops_the_parent_of_a_request_with_n_above_one(monkeypatch):
    """The call's prompt with `n=2` is pending when core's refusal of the
    other prompt fails the call, which drops the prompt's two child requests
    and its parent."""
    llm = _llm_over_process_client(monkeypatch)
    output_processor = llm.llm_engine.output_processor

    with pytest.raises(VLLMValidationError):
        llm.generate(
            [UNFIT_PROMPT, TokensPrompt(prompt_token_ids=[1, 2])],
            [SamplingParams(max_tokens=2), SamplingParams(max_tokens=2, n=2)],
        )

    assert not output_processor.request_states
    assert not output_processor.parent_requests
    assert not output_processor.external_req_ids
    assert _generates(llm)


# @spec PSTATE-ADMIT-032 PSTATE-END-014
def test_step_raises_the_rejection_of_a_plain_request_after_the_step_outputs(
    monkeypatch,
):
    """Core's walk rejects the plain request `rejected` in the step that runs
    `running` to its end. `LLMEngine.step` processes the step's outputs, so
    that `running` finishes, and then raises the rejection."""
    llm = _llm_over_process_client(monkeypatch)
    engine = llm.llm_engine
    running_id, rejected_id = [
        engine.add_request(req_id, _core_request(req_id, [1, 2]), _params())
        for req_id in ("running", "rejected")
    ]
    scheduler = image_scheduler(monkeypatch, max_num_seqs=3)
    hold_cached_image(scheduler)
    scheduler.add_request(stream_input(running_id, 4, resumable=False))
    scheduler.add_request(reusing_cached_image(rejected_id, resumable=False))
    _, outputs = rows_step(scheduler, {running_id: [TOKEN]})
    engine.engine_core.published.append(outputs[0])

    with pytest.raises(VLLMValidationError, match=CACHED_IMAGE):
        engine.step()

    assert running_id not in engine.output_processor.request_states


# @spec PSTATE-DECL-026 PSTATE-ADMIT-031
@pytest.mark.parametrize(
    ("carried", "source"),
    [
        *[pytest.param(carried, None, id=field) for field, carried in HISTORY_READERS],
        *[
            pytest.param(carried, None, id=next(iter(carried)))
            for carried in CLIENT_OWNED
        ],
        *[pytest.param({}, source, id=source) for source in PROCESSOR_SOURCES],
    ],
)
def test_plain_request_keeps_what_a_stream_is_refused(monkeypatch, carried, source):
    """Guard: passes on the base. A plain request opens without admission and
    keeps every parameter upstream accepts beyond those every request of the
    mode is refused."""
    core, _ = _core(monkeypatch)
    if source is not None:
        _load_processors(monkeypatch, core, source)

    _add(core, _input("plain", continuation=False, resumable=False, **carried))

    assert core.scheduler.has_request("plain")
    assert core.output_queue.published == []


# @spec PSTATE-DECL-005 PSTATE-INPUT-041
def test_input_driven_model_refuses_a_custom_encoder_cache_manager():
    """A custom manager could keep entries that no request references."""
    base = EngineArgs(**_engine_kwargs(INPUT_DRIVEN_ARCH)).create_engine_config()
    manager_cls = "vllm.v1.core.encoder_cache_manager.EncoderCacheManager"

    with pytest.raises(
        ValueError,
        match="ec_manager_config.encoder_cache_manager_cls is not supported "
        "for this model",
    ):
        VllmConfig(
            model_config=base.model_config,
            cache_config=base.cache_config,
            scheduler_config=base.scheduler_config,
            ec_manager_config=EncoderCacheManagerConfig(
                encoder_cache_manager_cls=manager_cls
            ),
        )
