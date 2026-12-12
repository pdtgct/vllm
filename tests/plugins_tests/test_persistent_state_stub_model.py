# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-request GPU state held by a standard state layer, end to end.

The dummy-model plugin's `StubPersistentStateForCausalLM` emits a function of
every token the request has fed it and ends each turn with EOS, so a lost,
shared, uninitialized or doubly written state changes the tokens. Its
input-driven variant returns, for each input's row, tokens that depend on
every input the stream has applied.
"""

import asyncio
import gc
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import pytest
import torch
from vllm_add_dummy_model import my_persistent_state as stub
from vllm_add_dummy_model.my_persistent_state import expected_turns, without_eos

import vllm.envs as envs
import vllm.v1.worker.gpu.cudagraph_utils as cudagraph_utils
from tests.utils import create_new_process_for_each_test
from vllm import LLM, ModelRegistry, SamplingParams
from vllm.config import ModelConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.protocol import StreamingInput
from vllm.inputs import TokensPrompt
from vllm.model_executor.model_loader import get_model_cls
from vllm.model_executor.models.interfaces import SupportsRealtime, supports_realtime
from vllm.plugins import load_general_plugins
from vllm.sampling_params import RequestOutputKind
from vllm.utils.vmm_driver import vmm_unavailable_reason
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.async_llm import AsyncLLM
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.engine.exceptions import StreamAdmissionError
from vllm.v1.request import RequestStatus
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

INPUTS = [[10, 20, 30], [40, 50], [60]]
MAX_TOKENS = 16
STUB_ARCH = "StubPersistentStateForCausalLM"
NO_WARMUP_ARCH = "StubNoWarmupPersistentStateForCausalLM"
CHUNKED_ARCH = "StubChunkedPrefillPersistentStateForCausalLM"
INPUT_DRIVEN_ARCH = "StubInputDrivenPersistentStateForCausalLM"
INITIAL_TOTAL = 5

INPUT_COMPLETE = 5
"""`FinishReason.INPUT_COMPLETE` as it crosses the engine-core protocol."""

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _engine_kwargs(arch: str = STUB_ARCH, **hf_overrides) -> dict:
    return dict(
        model="facebook/opt-125m",
        hf_overrides={"architectures": [arch], **hf_overrides},
        load_format="dummy",
        max_model_len=256,
        max_num_seqs=2,
        # The null block plus one 16-byte state page per running request. The
        # cap is load-bearing: sized from device memory, a 16-byte page gives
        # a block count in the billions, and the scheduler's block pool holds
        # one host object per block.
        num_gpu_blocks_override=3,
    )


def _shutdown(llm: LLM) -> None:
    """End the engine core this `LLM` started, then drop the object."""
    llm.llm_engine.engine_core.shutdown()
    del llm
    gc.collect()


@contextmanager
def _llm(**kwargs) -> Iterator[LLM]:
    llm = LLM(**kwargs)
    try:
        yield llm
    finally:
        _shutdown(llm)


def _register_no_warmup_arch() -> None:
    """Register the stub variants the plugin does not, and the input-driven
    stub where the plugin is not installed."""
    for arch in (NO_WARMUP_ARCH, CHUNKED_ARCH, INPUT_DRIVEN_ARCH):
        if arch not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(
                arch, f"vllm_add_dummy_model.my_persistent_state:{arch}"
            )


@contextmanager
def _in_process_llm(
    arch: str = STUB_ARCH, *, hf_overrides: dict | None = None, **kwargs
) -> Iterator[LLM]:
    """An engine in this process, so a test can read the stub's `EVENTS`;
    `hf_overrides` adds to or replaces the stub's own.

    Without an extensible KV cache, which refuses the block-count override
    the stub's 16-byte page needs; the sizing warmup is covered by the worker
    tests.
    """
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    _register_no_warmup_arch()
    _clear_stub_records()
    engine_kwargs = _engine_kwargs(
        arch, **{"stub_initial_total": INITIAL_TOTAL, **(hf_overrides or {})}
    )
    with _llm(**{**engine_kwargs, **kwargs}) as llm:
        yield llm


PAGE_ELEMS = 1 << 16
"""Elements per state component in a page of an engine that sizes its own KV
cache: a 1 MiB page. A 16-byte page would give a block count in the billions,
and the scheduler's block pool holds one host object per block."""

SIZED_MEMORY_UTILIZATION = 0.3
"""The share of device memory the sized engines may use, so a page count stays
in the thousands on any device."""


@contextmanager
def _sized_llm(**kwargs) -> Iterator[LLM]:
    """An engine in this process whose KV cache core sizes from device memory:
    no block-count override and no `kv_cache_memory_bytes`, so with the
    extensible KV cache on, startup profiles, warms up, captures and then
    extends it as it does in serving. Needs a CUDA device."""
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    _clear_stub_records()
    engine_kwargs = _engine_kwargs(
        stub_initial_total=INITIAL_TOTAL, stub_page_elems=PAGE_ELEMS
    )
    del engine_kwargs["num_gpu_blocks_override"]
    engine_kwargs["gpu_memory_utilization"] = SIZED_MEMORY_UTILIZATION
    with _llm(**{**engine_kwargs, **kwargs}) as llm:
        yield llm


def _skip_without_vmm() -> None:
    if (reason := vmm_unavailable_reason()) is not None:
        pytest.skip(f"VMM unavailable: {reason}")


def _clear_stub_records() -> None:
    for records in (
        stub.EVENTS,
        stub.PREFILL_STARTS,
        stub.PAGES,
        stub.PROMPTS,
        stub.LAYOUTS_AT_CAPTURE,
        stub.CAPTURES,
        stub.FORWARDS,
        stub.STATUS_SLOTS,
    ):
        records.clear()


def _runner(llm: LLM):
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient)
    return client.engine_core.model_executor.driver_worker.worker.model_runner


# @spec PSTATE-DECL-019 PSTATE-DECL-004
@pytest.mark.parametrize(
    ("arch", "declared"),
    [
        (STUB_ARCH, (True, True, frozenset({"eos"}), False, "turn", None)),
        (NO_WARMUP_ARCH, (False, False, frozenset({"eos"}), False, "turn", None)),
        (CHUNKED_ARCH, (True, True, frozenset({"eos"}), True, "turn", None)),
    ],
)
def test_model_config_exposes_the_state_declarations(arch, declared):
    load_general_plugins()
    _register_no_warmup_arch()
    config = ModelConfig(
        model="facebook/opt-125m", hf_overrides={"architectures": [arch]}
    )
    assert config.has_persistent_state
    assert (
        config.persistent_state_reads_positions,
        config.persistent_state_accepts_synthetic_warmup,
        config.persistent_state_resumable_stops,
        config.persistent_state_chunked_prefill,
        config.persistent_state_stream_mode,
        config.persistent_state_max_row_output_tokens,
    ) == declared


# @spec PSTATE-DECL-019
def test_model_config_exposes_the_input_driven_declarations():
    load_general_plugins()
    _register_no_warmup_arch()
    config = ModelConfig(
        model="facebook/opt-125m", hf_overrides={"architectures": [INPUT_DRIVEN_ARCH]}
    )
    assert config.has_persistent_state
    assert (
        config.persistent_state_stream_mode,
        config.persistent_state_max_row_output_tokens,
    ) == ("input_driven", stub.ROW_BOUND)


class _DuplexStub(stub.StubPersistentStateForCausalLM):
    persistent_state_resumable_stops = frozenset({"eos", "max_tokens"})


class _UnknownStopStub(stub.StubPersistentStateForCausalLM):
    persistent_state_resumable_stops = frozenset({"eos", "stop_token"})


def _config_for(model_cls) -> ModelConfig:
    arch = model_cls.__name__
    ModelRegistry.register_model(arch, model_cls)
    return ModelConfig(
        model="facebook/opt-125m", hf_overrides={"architectures": [arch]}
    )


# @spec PSTATE-DECL-004
def test_model_config_exposes_declared_resumable_stops():
    load_general_plugins()
    config = _config_for(_DuplexStub)
    assert config.persistent_state_resumable_stops == frozenset({"eos", "max_tokens"})


# @spec PSTATE-DECL-004
def test_configuration_refuses_an_unknown_resumable_stop():
    load_general_plugins()
    with pytest.raises(ValueError, match="persistent_state_resumable_stops"):
        _config_for(_UnknownStopStub)


class _InputDrivenChunkedStub(stub.StubInputDrivenPersistentStateForCausalLM):
    persistent_state_chunked_prefill = True


class _InputDrivenUnboundedStub(stub.StubInputDrivenPersistentStateForCausalLM):
    persistent_state_max_row_output_tokens = None


class _InputDrivenZeroBoundStub(stub.StubInputDrivenPersistentStateForCausalLM):
    persistent_state_max_row_output_tokens = 0


class _InputDrivenLanguageDetectionStub(stub.StubInputDrivenPersistentStateForCausalLM):
    supports_explicit_language_detection = True


# @spec PSTATE-DECL-020
@pytest.mark.parametrize(
    ("model_cls", "attribute"),
    [
        (_InputDrivenChunkedStub, "persistent_state_chunked_prefill"),
        (_InputDrivenUnboundedStub, "persistent_state_max_row_output_tokens"),
        (_InputDrivenZeroBoundStub, "persistent_state_max_row_output_tokens"),
        (_InputDrivenLanguageDetectionStub, "supports_explicit_language_detection"),
    ],
)
def test_configuration_refuses_an_input_driven_model_it_cannot_serve(
    model_cls, attribute
):
    """Chunked prefill splits the input one row applies whole, the row bound
    sizes every row's output, and the speech-to-text routes send a model of
    the mode no language-detection request."""
    load_general_plugins()
    with pytest.raises(
        ValueError, match=rf"{attribute}.*is not supported for this model"
    ):
        _config_for(model_cls)


class _InputDrivenUnreadStopsStub(stub.StubInputDrivenPersistentStateForCausalLM):
    persistent_state_resumable_stops = frozenset({"eos", "stop_token"})


class _InputDrivenPositionFreeStub(_InputDrivenUnreadStopsStub):
    persistent_state_reads_positions = False


# @spec PSTATE-DECL-021 PSTATE-DECL-004
@pytest.mark.parametrize(
    ("model_cls", "reads_positions"),
    [(_InputDrivenUnreadStopsStub, True), (_InputDrivenPositionFreeStub, False)],
)
def test_configuration_reads_no_resumable_stops_of_an_input_driven_model(
    model_cls, reads_positions
):
    """No stop of an input-driven stream is resumable, so a stop core would
    refuse for a turn-stream model is not read; either position fact holds."""
    load_general_plugins()
    config = _config_for(model_cls)
    assert config.persistent_state_reads_positions is reads_positions
    assert config.persistent_state_stream_mode == "input_driven"


class _InputDrivenRealtimeStub(
    stub.StubInputDrivenPersistentStateForCausalLM, SupportsRealtime
):
    """Leaves `realtime_feeds_output_tokens` at its default."""


# @spec PSTATE-DECL-033
def test_configuration_accepts_an_input_driven_model_that_feeds_realtime_output():
    """Setting `realtime_feeds_output_tokens` false is the model's duty; core
    does not read it."""
    load_general_plugins()
    assert getattr(_InputDrivenRealtimeStub, "realtime_feeds_output_tokens", True)
    config = _config_for(_InputDrivenRealtimeStub)
    assert config.has_persistent_state
    assert supports_realtime(get_model_cls(config))


def _stub_layer_spec(**hf_config):
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            get_vocab_size=lambda: 64,
            hf_config=SimpleNamespace(**hf_config),
            max_model_len=256,
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    layer = stub.StubStateLayer(vllm_config, prefix="state")
    return layer.get_kv_cache_config(vllm_config).spec


# @spec PSTATE-DECL-002
@pytest.mark.parametrize("initial_total", [0, INITIAL_TOTAL])
def test_stub_state_declares_one_initial_value_per_component(initial_total):
    spec = _stub_layer_spec(stub_initial_total=initial_total)
    assert spec.initial_values == (initial_total, stub.TURN_LEN - 1)
    assert len(spec.initial_values) == len(spec.shapes)


# @spec PSTATE-PAGE-001 PSTATE-PAGE-005
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("enforce_eager", [True, False])
@pytest.mark.parametrize("initial_total", [0, INITIAL_TOTAL])
def test_llm_reuses_slots_from_a_fresh_state(
    enforce_eager, initial_total, async_scheduling
):
    """Six prompts through two slots: each produces the tokens of a page that
    holds its initial values, so a reused slot never carries its previous
    owner's sum. Under async scheduling the step after a request's stop is
    enqueued before core frees its page, so the old owner's work is still on
    the runner stream when the new owner initializes the page."""
    with _llm(
        **_engine_kwargs(stub_initial_total=initial_total),
        enforce_eager=enforce_eager,
        async_scheduling=async_scheduling,
    ) as llm:
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        prompts = [[11 * i + 1, 11 * i + 2, 11 * i + 3] for i in range(6)]
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
        outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], params)
    assert [without_eos(output.outputs[0].token_ids) for output in outputs] == [
        expected_turns([prompt], vocab_size, initial_total=initial_total)[0]
        for prompt in prompts
    ]


WATCHDOG = 120
"""Seconds before a streaming test counts as hung."""


async def _stream(
    llm: AsyncLLM,
    request_id: str,
    inputs: list[list[int]] = INPUTS,
    *,
    hold: asyncio.Event | None = None,
    turns_done: asyncio.Event | None = None,
    park_before: frozenset[int] = frozenset(),
) -> list[list[int]]:
    """Stream `inputs` and return each turn's tokens. With `hold`, the input
    iterator stays open after its last input until `hold` is set, so the
    stream stays held, parked; `turns_done` is set once every input's turn has
    ended. The input at each index in `park_before` waits until every earlier
    turn has ended, so the stream parks before it."""
    num_ended = [0]
    turn_ended = asyncio.Event()

    async def stream_inputs():
        for index, prompt in enumerate(inputs):
            while index in park_before and num_ended[0] < index:
                turn_ended.clear()
                await turn_ended.wait()
            # Copies: the output processor extends a request's prompt in place.
            yield StreamingInput(prompt=TokensPrompt(prompt_token_ids=list(prompt)))
        if hold is not None:
            await hold.wait()

    params = SamplingParams(
        temperature=0, max_tokens=MAX_TOKENS, output_kind=RequestOutputKind.DELTA
    )
    turns: list[list[int]] = [[]]
    async for output in llm.generate(stream_inputs(), params, request_id):
        completion = output.outputs[0]
        turns[-1].extend(completion.token_ids)
        if completion.finish_reason is not None and not output.finished:
            turns.append([])
            num_ended[0] += 1
            turn_ended.set()
            if turns_done is not None and len(turns) == len(inputs) + 1:
                turns_done.set()
    return [without_eos(turn) for turn in turns if turn]


async def _stream_in_waves(
    llm: AsyncLLM,
    inputs: list[list[list[int]]],
    park_before: frozenset[int] = frozenset(),
) -> list[list[list[int]]]:
    """Stream each entry of `inputs`, at most `max_num_seqs` (two) at a time.
    While two streams are held, a third is refused with `active_limit`; once
    the oldest ends, the next stream takes its row."""
    results: list = [None] * len(inputs)
    pending = list(range(len(inputs)))
    held: dict[int, tuple[asyncio.Future, asyncio.Event]] = {}
    while pending or held:
        while pending and len(held) < 2:
            index = pending.pop(0)
            hold, turns_done = asyncio.Event(), asyncio.Event()
            task = asyncio.ensure_future(
                _stream(
                    llm,
                    f"stream-{index}",
                    inputs[index],
                    hold=hold,
                    turns_done=turns_done,
                    park_before=park_before,
                )
            )
            waiter = asyncio.ensure_future(turns_done.wait())
            await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
            if not waiter.done():
                waiter.cancel()
                task.result()
                raise AssertionError(f"stream-{index} ended before its turns")
            held[index] = (task, hold)
        if pending:
            with pytest.raises(StreamAdmissionError) as excinfo:
                await _stream(llm, "refused", inputs[pending[0]])
            assert excinfo.value.reason == "active_limit"
        oldest = min(held)
        task, hold = held.pop(oldest)
        hold.set()
        results[oldest] = await task
    return results


@pytest.mark.asyncio
async def test_async_llm_streams_keep_their_state_across_inputs():
    """Three streaming sessions through two rows: each keeps its state from
    one input to the next, the third is refused while both rows are held, and
    it starts from a fresh page once one of the first two ends."""
    llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**_engine_kwargs()))
    try:
        expected = expected_turns(INPUTS, llm.model_config.get_vocab_size())
        results = await asyncio.wait_for(_stream_in_waves(llm, [INPUTS] * 3), WATCHDOG)
        assert results == [expected] * 3
    finally:
        llm.shutdown()


# @spec PSTATE-PAGE-001
@pytest.mark.asyncio
async def test_page_is_initialized_once_across_the_turns_of_a_stream():
    """A later turn, which core compacts, continues from its page rather than
    from the initial values."""
    llm = AsyncLLM.from_engine_args(
        AsyncEngineArgs(**_engine_kwargs(stub_initial_total=INITIAL_TOTAL))
    )
    try:
        expected = expected_turns(
            INPUTS, llm.model_config.get_vocab_size(), initial_total=INITIAL_TOTAL
        )
        result = await asyncio.wait_for(_stream(llm, "stream"), WATCHDOG)
        assert result == expected
    finally:
        llm.shutdown()


# @spec PSTATE-ASYNC-003
@pytest.mark.asyncio
async def test_async_scheduling_applies_each_committed_input_exactly_once():
    """Four sessions through two rows under async scheduling, in waves. A step
    run for a row after its stop would add the EOS token to the session's
    state and shift every later turn."""
    llm = AsyncLLM.from_engine_args(
        AsyncEngineArgs(**_engine_kwargs(), async_scheduling=True)
    )
    try:
        assert llm.vllm_config.scheduler_config.async_scheduling
        inputs = [[[i + 1, i + 2], [i + 3], [i + 4, i + 5, i + 6]] for i in range(4)]
        vocab_size = llm.model_config.get_vocab_size()
        results = await asyncio.wait_for(_stream_in_waves(llm, inputs), WATCHDOG)
        assert results == [expected_turns(i, vocab_size) for i in inputs]
    finally:
        llm.shutdown()


# @spec PSTATE-HIST-004
@pytest.mark.asyncio
async def test_positions_stay_absolute_across_compacted_turns():
    llm = AsyncLLM.from_engine_args(
        AsyncEngineArgs(**_engine_kwargs(stub_reads_positions=True))
    )
    try:
        expected = expected_turns(
            INPUTS, llm.model_config.get_vocab_size(), reads_positions=True
        )
        result = await asyncio.wait_for(_stream(llm, "stream"), WATCHDOG)
        assert result == expected
    finally:
        llm.shutdown()


# @spec PSTATE-FAIL-001
@create_new_process_for_each_test("spawn")
def test_model_reported_failure_ends_only_its_request():
    with _llm(**_engine_kwargs()) as llm:
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
        healthy = [1, 2, 3]
        failing = [4, stub.FAIL_TOKEN, 6]
        outputs = llm.generate(
            [{"prompt_token_ids": healthy}, {"prompt_token_ids": failing}], params
        )
    assert outputs[0].outputs[0].finish_reason == "stop"
    assert (
        without_eos(outputs[0].outputs[0].token_ids)
        == expected_turns([healthy], vocab_size)[0]
    )
    assert outputs[1].outputs[0].finish_reason == "error"


# @spec PSTATE-PREP-001 PSTATE-PREP-003
@create_new_process_for_each_test("spawn")
def test_startup_runs_no_request_through_a_model_that_declines_warmup():
    with _in_process_llm(NO_WARMUP_ARCH):
        assert [event for event in stub.EVENTS if event[0] == "add"] == []


# @spec PSTATE-PREP-001
@create_new_process_for_each_test("spawn")
def test_startup_warms_up_a_model_that_accepts_it():
    """The control of the test above: the same startup does run warmup
    requests through a model that accepts them."""
    with _in_process_llm():
        assert [event for event in stub.EVENTS if event[0] == "add"] != []


# @spec PSTATE-PREP-005
@create_new_process_for_each_test("spawn")
def test_warmup_requests_read_initialized_pages():
    with _in_process_llm():
        assert stub.PREFILL_STARTS
        assert set(stub.PREFILL_STARTS) == {INITIAL_TOTAL}


# @spec PSTATE-PREP-004 PSTATE-PREP-008
@create_new_process_for_each_test("spawn")
def test_engine_is_ready_after_the_model_state_is_prepared_and_captured():
    """The engine core exists, and so can report ready, only once its startup
    has prepared the model state and captured its serving graphs."""
    construct = EngineCore.__init__

    def recording_construct(self, *args, **kwargs):
        construct(self, *args, **kwargs)
        stub.EVENTS.append(("ready",))

    with (
        patch.object(EngineCore, "__init__", recording_construct),
        _in_process_llm() as llm,
    ):
        events = list(stub.EVENTS)
        assert events.count(("prepare_execution_memory",)) == 1
        assert events.count(("ready",)) == 1
        ready = events.index(("ready",))
        assert events.index(("prepare_execution_memory",)) < ready
        assert events.index(("capture", False)) < ready
        adds = [i for i, event in enumerate(events) if event[0] == "add"]
        assert all(i > events.index(("prepare_execution_memory",)) for i in adds)
        assert _engine_core(llm).is_inference_ready()


# @spec PSTATE-PREP-006
@create_new_process_for_each_test("spawn")
def test_full_wake_after_deep_sleep_recaptures_model_state_graphs_once():
    with _in_process_llm(enable_sleep_mode=True) as llm:
        ready = len(stub.EVENTS)
        llm.sleep(level=1)
        llm.wake_up(tags=["weights"])
        assert stub.EVENTS[ready:] == []
        llm.wake_up(tags=["kv_cache"])
        assert stub.EVENTS[ready:] == [("clear",), ("capture", False)]
        # A wake of an awake engine remaps nothing.
        llm.wake_up()
        assert stub.EVENTS[ready:] == [("clear",), ("capture", False)]


# @spec PSTATE-PREP-006
@create_new_process_for_each_test("spawn")
def test_light_sleep_and_cache_reset_keep_model_state_graphs():
    with _in_process_llm(enable_sleep_mode=True) as llm:
        ready = len(stub.EVENTS)
        llm.sleep(level=0)
        llm.wake_up(tags=["scheduling"])
        assert llm.reset_prefix_cache()
        llm.sleep(level=0)
        llm.wake_up()
        assert stub.EVENTS[ready:] == []


# Runner CUDA graphs over state pages


# @spec PSTATE-PREP-009
@requires_cuda
@create_new_process_for_each_test("spawn")
def test_model_state_holds_the_bound_state_layout_when_it_captures():
    """The serving capture sees the layout of the views the state layer reads,
    one page per block id."""
    with _in_process_llm() as llm:
        runner = _runner(llm)
        layouts = runner.model_state.state_group_layouts
        [layer] = [
            layer
            for layer in runner.compilation_config.static_forward_context.values()
            if isinstance(layer, stub.StubStateLayer)
        ]
        serving = [d for profile_only, d in stub.LAYOUTS_AT_CAPTURE if not profile_only]
        # Shutdown releases the layer's views, so check them while bound.
        assert serving[-1] == stub.describe_layouts(layouts)
        [layout] = layouts
        components = layout.layers[layer.prefix]
        assert len(components) == len(layer.kv_cache) == 2
        for component, tensor in zip(components, layer.kv_cache, strict=True):
            assert component.tensor is tensor
            assert (component.dtype, component.page_shape) == (torch.int64, (1,))
            assert component.page(2).data_ptr() == (
                tensor.data_ptr() + 2 * component.page_stride * tensor.element_size()
            )


PAGE_INPUTS = [[10, 20, 30], [40, 50], [60], [70, 80]]
"""A first turn, a park before the second input, and two inputs sent back to
back, so the fourth normally queues behind the third and folds into it."""


# @spec PSTATE-ACC-008 PSTATE-PRES-009
@requires_cuda
@pytest.mark.asyncio
async def test_stream_keeps_its_page_and_address_until_its_terminal_finish(
    monkeypatch,
):
    """Three streams through two pages: every turn of a stream, after a park
    and through compaction, runs on the block id and device addresses of its
    first turn; the two held streams use different pages, and the third gets
    a page only after a stream ends."""
    # The worker's page records come back through a function sent by RPC.
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    llm = AsyncLLM.from_engine_args(AsyncEngineArgs(**_engine_kwargs()))
    try:
        expected = expected_turns(PAGE_INPUTS, llm.model_config.get_vocab_size())
        results = await asyncio.wait_for(
            _stream_in_waves(llm, [PAGE_INPUTS] * 3, park_before=frozenset({1})),
            WATCHDOG,
        )

        def recorded_pages(worker):
            from vllm_add_dummy_model import my_persistent_state

            return dict(my_persistent_state.PAGES)

        [pages] = await llm.engine_core.collective_rpc_async(recorded_pages)
    finally:
        llm.shutdown()
    assert results == [expected] * 3
    per_stream = []
    for index in range(3):
        [entries] = [v for k, v in pages.items() if k.startswith(f"stream-{index}")]
        # One entry per turn; RPC returns each tuple as a list.
        assert len(entries) == len(PAGE_INPUTS)
        offsets = [offset for _, _, offset in entries]
        # Every later turn was compacted, and the page stayed.
        assert offsets[0] == 0 and all(o > 0 for o in offsets[1:]), offsets
        pages_held = {
            (block_id, tuple(addresses)) for block_id, addresses, _ in entries
        }
        assert len(pages_held) == 1, entries
        per_stream.append(pages_held.pop())
    first, second, third = per_stream
    assert first != second
    # The third opened once the first ended, on the page the first released.
    assert third == first


# An engine core driven in this process, one step at a time


def _engine_core(llm: LLM) -> EngineCore:
    client = llm.llm_engine.engine_core
    assert isinstance(client, InprocClient)
    return client.engine_core


def _core_input(
    request_id: str,
    prompt: list[int],
    *,
    resumable: bool = True,
    continuation: bool = False,
) -> EngineCoreRequest:
    """A greedy input as the engine core receives it: an opener, a
    continuation, a close (`resumable=False, continuation=True`) or, with
    neither flag, a single request."""
    params = SamplingParams(
        temperature=0, max_tokens=MAX_TOKENS, output_kind=RequestOutputKind.DELTA
    )
    params.update_from_generation_config({}, eos_token_id=stub.EOS_TOKEN_ID)
    return EngineCoreRequest(
        request_id=request_id,
        prompt_token_ids=list(prompt),
        mm_features=None,
        sampling_params=params,
        pooling_params=None,
        arrival_time=time.time(),
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=resumable,
        continuation=continuation,
    )


def _close(request_id: str) -> EngineCoreRequest:
    """The close as `AsyncLLM` sends it: a one-token `[0]` final request."""
    return _core_input(request_id, [0], resumable=False, continuation=True)


class _CoreDriver:
    """Steps an in-process engine core and collects each request's tokens per
    turn and the request ids each nonempty step scheduled.

    Streams are routed as `AsyncLLM` routes them: `admit` admits the stream
    with no prompt, and every input, the first and the close included, is a
    continuation of it, so the first input resumes the admitted stream and
    records its row reservation. Because the test adds each input between
    steps, the order of every input relative to every stop is fixed: an
    input added while its stream runs queues and folds at the turn's stop,
    and one added while the stream is parked resumes it. `InprocClient`
    refuses streaming inputs for a state model because the engine-core
    process owns the stream guards and terminal outputs; these tests read
    neither.

    For the input-driven mode, `reports` keeps the tokens of each output that
    finishes with `INPUT_COMPLETE` (a stream's completion reports, a plain
    request's finishing output), `terminals` each request's terminal output
    and `outputs` every output. `overlaps[i]` holds the ids in `batches[i]`
    that had a row in a step still in flight when core scheduled it, so a
    stream with two rows in flight at once appears there.
    """

    def __init__(self, core: EngineCore) -> None:
        self.core = core
        self.scheduler = cast(Scheduler, core.scheduler)
        self.turns: dict[str, list[list[int]]] = {}
        self.reports: dict[str, list[list[int]]] = {}
        self.terminals: dict[str, EngineCoreOutput] = {}
        self.outputs: dict[str, list[EngineCoreOutput]] = {}
        self.batches: list[frozenset[str]] = []
        self.overlaps: list[frozenset[str]] = []
        self.num_steps = 0
        schedule = self.scheduler.schedule

        def recording_schedule(*args, **kwargs):
            in_flight = {
                req_id
                for _, scheduled, _ in core.batch_queue or ()
                for req_id in scheduled.num_scheduled_tokens
            }
            output = schedule(*args, **kwargs)
            if output.num_scheduled_tokens:
                batch = frozenset(output.num_scheduled_tokens)
                self.batches.append(batch)
                self.overlaps.append(batch & in_flight)
            return output

        self.scheduler.schedule = recording_schedule  # type: ignore[method-assign]

    def add(self, request: EngineCoreRequest) -> None:
        req, wave = self.core.preprocess_add_request(request)
        self.core.add_request(req, wave)

    def admit(self, request_id: str) -> None:
        assert self.core.admit_stream(_core_input(request_id, [])) is None

    def send(self, request_id: str, prompt: list[int]) -> None:
        """The next input of the admitted stream `request_id`."""
        self.add(_core_input(request_id, prompt, continuation=True))

    def open(self, request_id: str, inputs: list[list[int]]) -> None:
        """Admit the stream `request_id` and send it `inputs`."""
        self.admit(request_id)
        for prompt in inputs:
            self.send(request_id, prompt)

    def step(self) -> None:
        outputs, model_executed = self.core.step_fn()
        self.core.post_step(model_executed)
        self.num_steps += 1
        for engine_core_outputs in (outputs or {}).values():
            for output in engine_core_outputs.outputs:
                self.outputs.setdefault(output.request_id, []).append(output)
                turns = self.turns.setdefault(output.request_id, [[]])
                turns[-1].extend(output.new_token_ids)
                if output.finish_reason is not None:
                    turns.append([])
                if output.terminal:
                    self.terminals[output.request_id] = output
                elif output.finish_reason == INPUT_COMPLETE:
                    reports = self.reports.setdefault(output.request_id, [])
                    reports.append(list(output.new_token_ids))

    def run_until(self, done: Callable[[], bool], max_steps: int = 200) -> None:
        for _ in range(max_steps):
            if done():
                return
            self.step()
        raise AssertionError(f"not done after {max_steps} steps")

    def run_until_idle(self) -> None:
        """Step until core holds no request and has no step in flight."""
        self.run_until(
            lambda: not self.scheduler.has_requests() and not self.core.batch_queue
        )

    def run_until_reported(self, request_id: str, num_reports: int) -> None:
        """Step until core has published `num_reports` completion reports for
        `request_id`."""
        self.run_until(lambda: len(self.reports.get(request_id, [])) >= num_reports)

    def num_turns_ended(self, request_id: str) -> int:
        return len(self.turns.get(request_id, [[]])) - 1

    def tokens(self, request_id: str) -> list[list[int]]:
        """Each ended turn's tokens, EOS excluded."""
        return [without_eos(turn) for turn in self.turns[request_id][:-1]]

    def published(self, request_id: str) -> list[int]:
        """Every token core published for `request_id`, in order."""
        outputs = self.outputs.get(request_id, [])
        return [token for output in outputs for token in output.new_token_ids]


def _assert_page_held(scheduler, request_id: str, block_id: int) -> None:
    """`request_id` still references its page, and the pool cannot hand it to
    another request."""
    assert scheduler.kv_cache_manager.get_block_ids(request_id) == ([block_id],)
    pool = scheduler.kv_cache_manager.block_pool
    assert pool.blocks[block_id].ref_cnt > 0
    free = pool.free_block_queue.get_all_free_blocks()
    assert block_id not in {block.block_id for block in free}


def _page_addresses(runner, block_id: int) -> tuple[int, ...]:
    """The device address of each state component's page `block_id`."""
    [layout] = runner.model_state.state_group_layouts
    [components] = layout.layers.values()
    return tuple(component.page(block_id).data_ptr() for component in components)


def _worker_row(runner, request_id: str) -> tuple[int, int]:
    """The worker row of `request_id` and the first block id of its block-table
    row."""
    index = runner.req_states.req_id_to_index[request_id]
    return index, int(runner.block_tables.block_tables[0].gpu[index, 0])


FOLD_INPUTS = [[10, 20, 30], [40, 50], [60], [70, 80]]
"""A first turn that parks, a second input that resumes it, and two inputs
that reach core while the stream runs and so fold."""


# @spec PSTATE-PRES-009 PSTATE-ACC-008
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_stream_keeps_its_page_and_address_through_forced_folds(async_scheduling):
    """A stream parks after its first turn, resumes, and then folds twice and
    ends on a close it folds the same way: core adds each later input while
    the previous turn runs, so the stream never parks between those turns.
    Every turn, compacted after the first, runs on the block id and device
    addresses of the first turn; a request running beside the stream gets
    another page, and the stream's page goes to another request only after
    the stream's terminal finish."""
    with _in_process_llm(async_scheduling=async_scheduling) as llm:
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        driver = _CoreDriver(_engine_core(llm))
        scheduler = driver.scheduler
        stub.PAGES.clear()

        driver.admit("s")
        stream = scheduler.requests["s"]
        driver.send("s", FOLD_INPUTS[0])
        assert stream in scheduler.resumed_streaming_sessions
        driver.run_until(lambda: driver.num_turns_ended("s") == 1)
        assert stream.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        [[page]] = scheduler.kv_cache_manager.get_block_ids("s")
        _assert_page_held(scheduler, "s", page)

        driver.send("s", FOLD_INPUTS[1])
        assert stream.status == RequestStatus.WAITING
        for prompt in FOLD_INPUTS[2:]:
            driver.send("s", prompt)
        assert stream.streaming_queue is not None
        assert len(stream.streaming_queue) == 2
        driver.add(_core_input("beside", [1, 2, 3], resumable=False))

        # Each stop folds the next queued input: the stream is waiting to be
        # scheduled again, not parked, and the queue is one shorter.
        for turn, num_queued in ((2, 1), (3, 0)):
            driver.run_until(lambda turn=turn: driver.num_turns_ended("s") == turn)
            assert stream.status != RequestStatus.WAITING_FOR_STREAMING_REQ
            assert scheduler.num_waiting_for_streaming_input == 0
            assert len(stream.streaming_queue) == num_queued
            _assert_page_held(scheduler, "s", page)
        driver.add(_close("s"))
        assert len(stream.streaming_queue) == 1
        driver.run_until(lambda: "s" not in scheduler.requests)
        assert stream.status == RequestStatus.FINISHED_STOPPED
        assert driver.num_turns_ended("s") == len(FOLD_INPUTS)
        driver.run_until_idle()
        held = {req_id: list(entries) for req_id, entries in stub.PAGES.items()}

        # Two requests take both pages, so one of them takes the stream's.
        driver.add(_core_input("after-0", [4, 5], resumable=False))
        driver.add(_core_input("after-1", [6, 7], resumable=False))
        driver.run_until_idle()
        after = {stub.PAGES[r][0][0] for r in ("after-0", "after-1")}

    assert driver.tokens("s") == expected_turns(
        FOLD_INPUTS, vocab_size, initial_total=INITIAL_TOTAL
    )
    assert driver.tokens("beside") == expected_turns(
        [[1, 2, 3]], vocab_size, initial_total=INITIAL_TOTAL
    )
    entries = held["s"]
    # One entry per turn: the park, the resume and both folds re-add the row.
    assert len(entries) == len(FOLD_INPUTS)
    offsets = [offset for _, _, offset in entries]
    assert offsets[0] == 0 and all(o > 0 for o in offsets[1:]), offsets
    assert len({(block_id, addresses) for block_id, addresses, _ in entries}) == 1
    assert entries[0][0] == page
    assert held["beside"][0][0] != page
    assert page in after


GRAPH_MODES = ("PIECEWISE", "FULL", "FULL_DECODE_ONLY", "FULL_AND_PIECEWISE")
GRAPH_PROMPTS = [[1, 2, 3], [40, 50]]


def _page_values(runner, block_ids) -> dict[int, tuple[int, ...]]:
    [layout] = runner.model_state.state_group_layouts
    [components] = layout.layers.values()
    return {
        block_id: tuple(int(c.page(block_id).item()) for c in components)
        for block_id in block_ids
    }


RESOLVED_MODES = {
    "PIECEWISE": CUDAGraphMode.PIECEWISE,
    # A state group's metadata builder supports full graphs only for uniform
    # batches, so with compilation off (as here) core keeps full graphs for
    # decode only. With torch.compile and attention as a splitting op, core
    # resolves FULL to FULL_AND_PIECEWISE instead.
    "FULL": CUDAGraphMode.FULL_DECODE_ONLY,
    "FULL_DECODE_ONLY": CUDAGraphMode.FULL_DECODE_ONLY,
    "FULL_AND_PIECEWISE": CUDAGraphMode.FULL_AND_PIECEWISE,
}


def _graph_kwargs(cudagraph_mode: str | None) -> dict:
    """Engine arguments for a runner graph mode with compilation off, or for an
    eager run when `cudagraph_mode` is None. A piecewise mode uses breakable
    CUDA graphs, around which the stub's state update runs eagerly."""
    if cudagraph_mode is None:
        return {"enforce_eager": True}
    if CUDAGraphMode[cudagraph_mode].requires_piecewise_compilation():
        os.environ["VLLM_USE_BREAKABLE_CUDAGRAPH"] = "1"
    return {
        "compilation_config": {
            "mode": CompilationMode.NONE,
            "cudagraph_mode": cudagraph_mode,
        }
    }


def _count_steps(runner) -> list[int]:
    """Count the runner's `execute_model` calls from now on, in the one entry
    of the returned list."""
    execute_model = runner.execute_model
    num_steps = [0]

    def counting_execute_model(*args, **kwargs):
        num_steps[0] += 1
        return execute_model(*args, **kwargs)

    runner.execute_model = counting_execute_model
    return num_steps


def _assert_graphs_replayed(
    cudagraph_mode: str | None,
    resolved: CUDAGraphMode,
    forwards: list[tuple[int, int]],
    num_steps: int,
) -> None:
    """An eager run (`cudagraph_mode` None) ran a decode-only step through the
    Python model forward; under a graph mode, core resolved the mode it should
    and no decode-only step ran the forward, so each replayed a graph."""
    decode_only_eager = [f for f in forwards if f[0] > 0 and f[1] == 0]
    if cudagraph_mode is None:
        assert decode_only_eager
        return
    assert resolved == RESOLVED_MODES[cudagraph_mode], resolved
    # Unverified on hardware for breakable piecewise graphs: assumes a
    # replayed graph runs no Python model forward.
    assert decode_only_eager == [], (
        "a decode-only step ran the Python model forward, so it did not "
        f"replay a graph (resolved {resolved}, forwards {forwards})"
    )
    assert len(forwards) < num_steps, (
        f"every one of {num_steps} steps ran the Python model forward, so "
        f"none replayed a graph (resolved {resolved}, forwards {forwards})"
    )


# @spec PSTATE-ACC-005 PSTATE-DECL-006
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("cudagraph_mode", [None, *GRAPH_MODES])
def test_runner_graph_replays_each_row_on_its_own_page(cudagraph_mode):
    """Two requests on different pages decode together through a runner graph
    captured with compilation off, and produce the tokens and page contents of
    the stub's eager semantics, which the eager arm (`None`) checks too; the
    page no request holds keeps its contents."""
    # The null block, a page per row, and a page no request is given.
    with _in_process_llm(
        num_gpu_blocks_override=4, **_graph_kwargs(cudagraph_mode)
    ) as llm:
        runner = _runner(llm)
        resolved = runner.compilation_config.cudagraph_mode
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        all_pages = [1, 2, 3]
        before = _page_values(runner, all_pages)
        stub.PAGES.clear()
        stub.PROMPTS.clear()
        stub.FORWARDS.clear()
        num_steps = _count_steps(runner)
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
        outputs = llm.generate([{"prompt_token_ids": p} for p in GRAPH_PROMPTS], params)
        torch.accelerator.synchronize()
        page_of = {
            stub.PROMPTS[req_id]: entries[0][0]
            for req_id, entries in stub.PAGES.items()
        }
        after = _page_values(runner, all_pages)
        forwards = list(stub.FORWARDS)

    turns = [
        expected_turns([prompt], vocab_size, initial_total=INITIAL_TOTAL)[0]
        for prompt in GRAPH_PROMPTS
    ]
    assert [without_eos(o.outputs[0].token_ids) for o in outputs] == turns
    assert sorted(page_of) == sorted(tuple(p) for p in GRAPH_PROMPTS)
    assert len(set(page_of.values())) == len(GRAPH_PROMPTS)
    for prompt, turn in zip(GRAPH_PROMPTS, turns, strict=True):
        expected_page = (INITIAL_TOTAL + sum(prompt) + sum(turn), stub.TURN_LEN - 1)
        assert after[page_of[tuple(prompt)]] == expected_page, prompt
    [spare] = set(all_pages) - set(page_of.values())
    assert after[spare] == before[spare]
    _assert_graphs_replayed(cudagraph_mode, resolved, forwards, num_steps[0])


def _expected_rows(
    inputs: list[list[int]], vocab_size: int, *, reads_positions: bool = False
) -> list[list[int]]:
    """Each input's row of the input-driven stub, on a page that starts at
    `INITIAL_TOTAL`."""
    return stub.expected_input_driven_rows(
        inputs,
        vocab_size,
        initial_total=INITIAL_TOTAL,
        reads_positions=reads_positions,
    )


def _expected_page(
    inputs: list[list[int]], *, reads_positions: bool = False
) -> tuple[int, int]:
    """The page of an input-driven stream after the rows of `inputs`."""
    total = stub.expected_input_driven_sum(
        inputs, initial_total=INITIAL_TOTAL, reads_positions=reads_positions
    )
    return total, stub.TURN_LEN - 1


ROW_STREAMS = {
    "a": [[10, 20, 30], [41], [42], [43], [44], [45]],
    "b": [[1, 2, 3], [4], [5], [6]],
}
"""Two input-driven streams whose later inputs, one token each, run as decode
rows that apply deliveries, and whose rows return 0 to `ROW_BOUND` tokens."""


# @spec PSTATE-ACC-005 PSTATE-INPUT-024
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("cudagraph_mode", [None, *GRAPH_MODES])
def test_runner_graph_replays_input_driven_rows_on_their_own_pages(cudagraph_mode):
    """The input-driven arm of the test above, under async scheduling. Two
    streams on different pages apply their later inputs as deliveries in
    decode rows that the runner graph replays, a row of a stream starting
    while its previous row is in flight. Each row returns the tokens of the
    stub's eager semantics for the layout it was scheduled with, which the
    eager arm checks too, and leaves its own stream's page holding the sum of
    that stream's inputs; the page no request holds keeps its contents."""
    with _in_process_llm(
        INPUT_DRIVEN_ARCH,
        num_gpu_blocks_override=4,
        async_scheduling=True,
        **_graph_kwargs(cudagraph_mode),
    ) as llm:
        runner = _runner(llm)
        resolved = runner.compilation_config.cudagraph_mode
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        all_pages = [1, 2, 3]
        before = _page_values(runner, all_pages)
        stub.PAGES.clear()
        stub.FORWARDS.clear()
        num_steps = _count_steps(runner)
        driver = _CoreDriver(_engine_core(llm))
        for name, inputs in ROW_STREAMS.items():
            driver.open(name, inputs)
        for name, inputs in ROW_STREAMS.items():
            driver.run_until_reported(name, len(inputs))
        torch.accelerator.synchronize()
        page_of = {name: stub.PAGES[name][0][0] for name in ROW_STREAMS}
        after = _page_values(runner, all_pages)
        forwards, steps = list(stub.FORWARDS), num_steps[0]
        for name in ROW_STREAMS:
            driver.add(_close(name))
        driver.run_until_idle()

    expected = {
        name: _expected_rows(inputs, vocab_size) for name, inputs in ROW_STREAMS.items()
    }
    row_lengths = {len(row) for rows in expected.values() for row in rows}
    assert row_lengths == set(range(stub.ROW_BOUND + 1))
    assert {name: driver.reports[name] for name in ROW_STREAMS} == expected
    # A row of a stream was scheduled while its previous row was in flight.
    assert any(driver.overlaps), driver.batches
    assert len(set(page_of.values())) == len(ROW_STREAMS)
    for name, inputs in ROW_STREAMS.items():
        assert after[page_of[name]] == _expected_page(inputs), name
    [spare] = set(all_pages) - set(page_of.values())
    assert after[spare] == before[spare]
    _assert_graphs_replayed(cudagraph_mode, resolved, forwards, steps)


# Model-state graphs over state pages


def _state_layer(runner) -> stub.StubStateLayer:
    [layer] = [
        layer
        for layer in runner.compilation_config.static_forward_context.values()
        if isinstance(layer, stub.StubStateLayer)
    ]
    return layer


def _page_counts(description: tuple) -> tuple[int, ...]:
    """The page count of each component in `stub.describe_layouts` output."""
    return tuple(
        component[2]
        for _, layers in description
        for _, components in layers
        for component in components
    )


def _generate_two_pages(llm: LLM, runner) -> tuple[list[int], list[list[int]]]:
    """Run `GRAPH_PROMPTS` as two requests and return the block ids of their
    pages, in prompt order, and each prompt's tokens."""
    stub.PAGES.clear()
    stub.PROMPTS.clear()
    params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
    outputs = llm.generate([{"prompt_token_ids": p} for p in GRAPH_PROMPTS], params)
    torch.accelerator.synchronize()
    page_of = {
        stub.PROMPTS[req_id]: entries[0][0] for req_id, entries in stub.PAGES.items()
    }
    assert sorted(page_of) == sorted(tuple(p) for p in GRAPH_PROMPTS)
    return (
        [page_of[tuple(p)] for p in GRAPH_PROMPTS],
        [without_eos(o.outputs[0].token_ids) for o in outputs],
    )


# @spec PSTATE-PREP-009 PSTATE-PREP-010
@requires_cuda
@create_new_process_for_each_test("spawn")
def test_extensible_kv_cache_keeps_the_layout_of_a_block_zero_capture():
    """With the extensible KV cache on and its size left to core, the model
    state captures a graph over block id 0 while only the minimum blocks are
    backed. `extend_kv_cache` then backs every assignable page and rebinds the
    layers to views of the same pages with the final count; the layout keeps
    the reservation capacity as its page count, its base address and strides,
    and the scheduler assigns only block ids below it."""
    _skip_without_vmm()
    extend = gpu_worker.extend_kv_cache
    capture = GPUModelRunner._capture_model_state_cudagraphs

    def recording_extend(runner, kv_cache_config, num_blocks):
        committed = runner.extensible_kv_cache.num_committed_blocks
        stub.EVENTS.append(("extend", committed, num_blocks))
        extend(runner, kv_cache_config, num_blocks)

    def recording_capture(self, profile_only):
        committed = self.extensible_kv_cache.num_committed_blocks
        stub.EVENTS.append(("committed_at_capture", committed))
        capture(self, profile_only)

    with (
        patch.object(gpu_worker, "extend_kv_cache", recording_extend),
        patch.object(
            GPUModelRunner, "_capture_model_state_cudagraphs", recording_capture
        ),
        _sized_llm(enable_extensible_kv_cache=True) as llm,
    ):
        runner = _runner(llm)
        kv_cache = runner.extensible_kv_cache
        assert kv_cache is not None
        assert runner.cache_config.enable_extensible_kv_cache
        prompts = [[11 * i + 1, 11 * i + 2, 11 * i + 3] for i in range(4)]
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
        started = len(stub.EVENTS)
        llm.generate([{"prompt_token_ids": p} for p in prompts], params)
        torch.accelerator.synchronize()

        events = list(stub.EVENTS)
        # Profiling captures nothing under the extensible KV cache, which
        # measures after warmup: the one capture is the serving capture.
        assert [e for e in events if e[0] == "capture"] == [("capture", False)]
        [extend_at] = [i for i, e in enumerate(events) if e[0] == "extend"]
        assert events.index(("capture", False)) < extend_at
        # Only the minimum is backed at the capture, and still at the extension.
        assert [e[1] for e in events if e[0] == "committed_at_capture"] == [
            kv_cache.min_committed_blocks
        ]
        assert events[extend_at][1] == kv_cache.min_committed_blocks

        layouts = runner.model_state.state_group_layouts
        [(profile_only, at_capture)] = stub.LAYOUTS_AT_CAPTURE
        assert not profile_only
        # The layout the graph was captured through is the layout now: the
        # same addresses, dtypes, page counts, shapes and strides.
        assert stub.describe_layouts(layouts) == at_capture
        capacity = kv_cache.capacity_blocks
        assert set(_page_counts(at_capture)) == {capacity}
        [layout] = layouts
        [components] = layout.layers.values()
        layer = _state_layer(runner)
        num_blocks = runner.kv_cache_config.num_blocks
        assert num_blocks == kv_cache.num_committed_blocks
        # Core backs fewer pages than it reserved (it keeps a margin of at
        # least 1 GiB, about a thousand pages, out of the measured budget), so
        # a layout refreshed to the final count would fail below.
        assert num_blocks < capacity
        for component, view in zip(components, layer.kv_cache, strict=True):
            # The layer reads the final count, from the same base and stride.
            assert view.shape[0] == num_blocks
            assert view.data_ptr() == component.tensor.data_ptr()
            assert view.stride(0) == component.page_stride
            assert (view.dtype, tuple(view.shape[1:])) == (
                component.dtype,
                component.page_shape,
            )
        [(_, block_ids, num_pages)] = stub.CAPTURES
        assert block_ids == (0,) * runner.max_num_reqs
        assert num_pages == (capacity,) * len(components)

        scheduler = cast(Scheduler, _engine_core(llm).scheduler)
        assert scheduler.kv_cache_manager.block_pool.num_gpu_blocks <= capacity
        assigned = {
            block_id for entries in stub.PAGES.values() for block_id, _, _ in entries
        }
        # Core backed every page before it scheduled the first request: the
        # extension came before the prompts' requests were added. (Startup's
        # synthetic warmup requests run earlier, before the capture.)
        assert extend_at < started
        assert [e for e in events[started:] if e[0] == "add"] != []
        # The warmup and the four prompts' requests each held a page.
        assert assigned and 0 not in assigned
        assert max(assigned) < capacity


# @spec PSTATE-PREP-010
@requires_cuda
@create_new_process_for_each_test("spawn")
def test_profiling_cache_layout_is_captured_over_block_zero_then_replaced():
    """Without the extensible KV cache, with profiled sizing, no block-count
    override and a capture size of 0, the profiling cache has one block. The
    stub captures over block id 0 of it, profiling teardown clears the layout,
    and the serving capture runs over the serving layout, whose page count is
    the allocated block count."""
    teardown = cudagraph_utils._teardown_profiling_state

    def recording_teardown(runner):
        teardown(runner)
        stub.EVENTS.append(("teardown", len(runner.model_state.state_group_layouts)))

    with (
        patch.object(cudagraph_utils, "_teardown_profiling_state", recording_teardown),
        _sized_llm(
            enable_extensible_kv_cache=False,
            compilation_config={
                "mode": CompilationMode.NONE,
                "cudagraph_mode": "NONE",
            },
        ) as llm,
    ):
        runner = _runner(llm)
        assert getattr(runner, "extensible_kv_cache", None) is None
        assert not runner.compilation_config.max_cudagraph_capture_size
        events = list(stub.EVENTS)
        # The profiling capture, its release, the teardown that leaves no
        # layout, and then the serving capture.
        order = [
            events.index(("capture", True)),
            events.index(("clear",)),
            events.index(("teardown", 0)),
            events.index(("capture", False)),
        ]
        assert order == sorted(order)
        assert [e for e in events if e[0] == "capture"] == [
            ("capture", True),
            ("capture", False),
        ]

        num_blocks = runner.kv_cache_config.num_blocks
        assert num_blocks > 1
        layouts = runner.model_state.state_group_layouts
        [(_, profiling), (_, serving)] = stub.LAYOUTS_AT_CAPTURE
        assert set(_page_counts(profiling)) == {1}
        assert set(_page_counts(serving)) == {num_blocks}
        assert stub.describe_layouts(layouts) == serving
        for view in _state_layer(runner).kv_cache:
            assert view.shape[0] == num_blocks
        rows = (0,) * runner.max_num_reqs
        assert [(True, rows, (1, 1)), (False, rows, (num_blocks,) * 2)] == stub.CAPTURES


# @spec PSTATE-PRES-008 PSTATE-PREP-010
@requires_cuda
@create_new_process_for_each_test("spawn")
def test_block_zero_graph_replays_on_requests_pages_and_spares_witness_pages():
    """The graph captured over block id 0 before the extensible KV cache was
    extended replays on the pages two requests used, which `extend_kv_cache`
    backed: it reads and updates exactly those pages, as an eager run does,
    leaves the sampled witness pages alone, and is not captured again."""
    _skip_without_vmm()
    with _sized_llm(enable_extensible_kv_cache=True) as llm:
        runner = _runner(llm)
        # Fail, rather than pass without extending, if core disabled the feature.
        assert runner.extensible_kv_cache is not None
        state = runner.model_state
        graph = state.state_graph
        assert graph is not None and graph.graph is not None
        captured = graph.graph
        [first, second], tokens = _generate_two_pages(llm, runner)
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        turns = [
            expected_turns([p], vocab_size, initial_total=INITIAL_TOTAL)[0]
            for p in GRAPH_PROMPTS
        ]
        assert tokens == turns
        assert 0 not in (first, second) and first != second

        tensors = graph.tensors
        backed = _state_layer(runner).kv_cache[0].shape[0]
        targets = [first, second]
        # Sampled witness pages: the null block, low pages, and the middle and
        # last backed pages.
        witnesses = sorted({0, 1, 2, 3, backed // 2, backed - 1}.difference(targets))

        def snapshot() -> dict[int, list[torch.Tensor]]:
            return {i: [t[i].clone() for t in tensors] for i in targets + witnesses}

        before = snapshot()
        # Each page holds its request's state.
        for prompt, turn, block_id in zip(GRAPH_PROMPTS, turns, targets, strict=True):
            assert before[block_id][0][0].item() == (
                INITIAL_TOTAL + sum(prompt) + sum(turn)
            )
            assert before[block_id][1][0].item() == stub.TURN_LEN - 1

        deltas = [3, 5]
        graph.set_inputs(targets, deltas)
        graph.replay()
        torch.accelerator.synchronize()
        replayed, replayed_out = snapshot(), graph.out.clone()

        # The eager arm: the same update from the same page contents.
        with torch.inference_mode():
            for block_id in targets:
                for tensor, saved in zip(tensors, before[block_id], strict=True):
                    tensor[block_id].copy_(saved)
        graph.run()
        torch.accelerator.synchronize()
        eager, eager_out = snapshot(), graph.out.clone()

        assert torch.equal(replayed_out, eager_out)
        for block_id in targets + witnesses:
            for got, want in zip(replayed[block_id], eager[block_id], strict=True):
                assert torch.equal(got, want), block_id
        # Each row read and updated its own page, by the block id it was given.
        for row, (block_id, delta) in enumerate(zip(targets, deltas, strict=True)):
            for k in range(len(tensors)):
                assert torch.equal(replayed[block_id][k], before[block_id][k] + delta)
                assert replayed_out[k, row].item() == before[block_id][k][0].item()
        # No sampled witness page changed, including block id 0, which the
        # capture named.
        for block_id in witnesses:
            for got, want in zip(replayed[block_id], before[block_id], strict=True):
                assert torch.equal(got, want), block_id

        # No recapture or release since startup.
        assert [e for e in stub.EVENTS if e[0] in ("capture", "clear")] == [
            ("capture", False)
        ]
        assert len(stub.CAPTURES) == 1
        assert state.state_graph is graph and graph.graph is captured


# @spec PSTATE-PREP-010 PSTATE-PREP-006
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("extensible", [True, False])
def test_layout_is_unchanged_by_sleep_wake_and_the_recapture(extensible):
    """With no state held, a level 1 sleep and a full wake remap the KV cache
    at the same addresses, and the recapture runs over a layout with the
    startup layout's addresses, dtypes, page counts, shapes and strides."""
    if extensible:
        _skip_without_vmm()
        engine = _sized_llm(enable_extensible_kv_cache=True, enable_sleep_mode=True)
    else:
        engine = _in_process_llm(enable_sleep_mode=True)
    with engine as llm:
        runner = _runner(llm)
        if extensible:
            # Fail, rather than pass without it, if core disabled the feature.
            assert runner.extensible_kv_cache is not None
        before = stub.describe_layouts(runner.model_state.state_group_layouts)
        assert [d for profile_only, d in stub.LAYOUTS_AT_CAPTURE if not profile_only][
            -1
        ] == before
        ready = len(stub.EVENTS)
        num_captures = len(stub.LAYOUTS_AT_CAPTURE)

        llm.sleep(level=1)
        assert stub.describe_layouts(runner.model_state.state_group_layouts) == before
        llm.wake_up(tags=["weights"])
        # A partial wake keeps the layout and recaptures nothing.
        assert stub.EVENTS[ready:] == []
        assert len(stub.LAYOUTS_AT_CAPTURE) == num_captures
        assert stub.describe_layouts(runner.model_state.state_group_layouts) == before
        llm.wake_up(tags=["kv_cache"])

        assert stub.EVENTS[ready:] == [("clear",), ("capture", False)]
        assert len(stub.LAYOUTS_AT_CAPTURE) == num_captures + 1
        profile_only, at_recapture = stub.LAYOUTS_AT_CAPTURE[-1]
        assert not profile_only
        assert at_recapture == before
        assert stub.describe_layouts(runner.model_state.state_group_layouts) == before
        # The recapture addressed block id 0 again.
        assert stub.CAPTURES[-1][1] == (0,) * runner.max_num_reqs
        assert runner.model_state.state_graph is not None


# Batch invariance

BATCH_INVARIANT_SETTINGS = """What `VLLM_BATCH_INVARIANT=1` selects here, from the code.

On a CUDA device of capability 8.x (A40 is 8.6, L40S 8.9) the worker's
`init_batch_invariance` installs the Triton matmul, linear, softmax,
log_softmax, mean and bmm overrides, sets `VLLM_USE_AOT_COMPILE=0` and
inductor's `batch_invariant` flag, and turns TF32 off. The mode changes the
graph settings only through `VllmConfig._maybe_enable_breakable_cudagraph`,
which turns breakable CUDA graphs on, and compilation mode NONE, for an
unquantized bf16 model with a matmul shape in the device family's tuned table
(none for 8.6, `ada` for 8.9). The stub's dtype is the fp16 of
facebook/opt-125m's config, so the stub keeps the engine's default
compilation and graph settings; the test prints what they resolved to. The
`PERSISTENT_STATE` backend inherits `supports_batch_invariance` from the
short-conv backend, so the mode does not refuse it."""

BI_STREAMS = {"stream": [[10, 20, 30], [40, 50], [60]], "stream-b": [[1, 2], [3, 4, 5]]}
BI_SINGLES = {"single": [7, 8, 9], "single-b": [11, 12], "single-c": [13, 14, 15, 16]}

BI_RUNS: dict[str, dict[str, int]] = {
    "stream_alone": {"stream": 0},
    "single_alone": {"single": 0},
    "pair": {"stream": 0, "single": 0},
    "four": {"stream": 0, "single": 0, "stream-b": 0, "single-b": 0},
    "staggered": {"stream": 0, "single-b": 2, "single": 4, "stream-b": 6},
    "singles": {"single": 0, "single-b": 0, "single-c": 0},
}
"""Each run's requests, by name, and the step of the run before which core
receives each. A stream's inputs and its close all arrive with its admission,
so each input after the first folds at the previous turn's stop.

The staggered joins come at even steps, which share steps with the stream in
both scheduling modes. Without async scheduling every `step_fn` call
schedules every row. With async scheduling at depth 2, the batch queue holds
two steps: each call schedules one step and then processes the oldest, and
the per-request barrier keeps a state request out of a step while its own is
in flight. A request scheduled at call k is processed at call k + 1, which
schedules without it, so the stream, which opens at call 0, runs at calls 0,
2, 4 and so on; a request that joins before an even call runs at the even
calls with it, and one that joined before an odd call would never share a step
with it. A deeper queue keeps a request out for more calls, so the test pins
depth 2."""


def _add_bi_request(
    driver: _CoreDriver, run: str, name: str, streams: dict[str, list[list[int]]]
) -> None:
    request_id = f"{run}/{name}"
    if name in BI_SINGLES:
        driver.add(_core_input(request_id, BI_SINGLES[name], resumable=False))
        return
    driver.open(request_id, streams[name])
    driver.add(_close(request_id))


def _check_batch_invariant_settings(llm: LLM, async_scheduling: bool) -> None:
    """Check and print what batch-invariant mode selected
    (`BATCH_INVARIANT_SETTINGS`)."""
    scheduler_config = llm.llm_engine.vllm_config.scheduler_config
    assert scheduler_config.async_scheduling is async_scheduling
    assert envs.VLLM_BATCH_INVARIANT
    # Set by the worker's `init_batch_invariance`, in this process.
    assert os.environ["VLLM_USE_AOT_COMPILE"] == "0"
    compilation = _runner(llm).compilation_config
    settings = {
        "device": torch.cuda.get_device_name(),
        "capability": torch.cuda.get_device_capability(),
        "compilation_mode": compilation.mode,
        "cudagraph_mode": compilation.cudagraph_mode,
        "use_breakable_cudagraph": compilation.use_breakable_cudagraph,
        "async_scheduling": async_scheduling,
        "async_scheduling_depth": scheduler_config.async_scheduling_depth,
    }
    print(f"batch-invariant settings: {settings}")
    assert not compilation.use_breakable_cudagraph, settings


def _run_compositions(
    driver: _CoreDriver,
    runs: dict[str, dict[str, int]],
    streams: dict[str, list[list[int]]],
) -> dict[str, list[frozenset[str]]]:
    """Run each of `runs` to its end, adding each request before the step the
    run gives it, and return the batches each run scheduled."""
    batches: dict[str, list[frozenset[str]]] = {}
    for run, starts in runs.items():
        pending = dict(starts)
        first_batch = len(driver.batches)
        for step in range(200):
            for name in [n for n, at in pending.items() if at <= step]:
                _add_bi_request(driver, run, name, streams)
                del pending[name]
            if not pending and not driver.scheduler.has_requests():
                break
            driver.step()
        else:
            raise AssertionError(f"run {run} did not finish")
        batches[run] = driver.batches[first_batch:]
    return batches


def _assert_runs_shared_steps(batches: dict[str, list[frozenset[str]]]) -> None:
    """The rows really shared steps, so each run is the batch it names, and
    each request that joined mid-stream shared a step with the stream."""

    def rows(run: str) -> list[int]:
        return [len(batch) for batch in batches[run]]

    assert max(rows("pair")) == 2
    assert max(rows("four")) == 4
    assert max(rows("singles")) == 3
    assert len(set(rows("staggered"))) > 1, rows("staggered")
    for name in ("single-b", "single", "stream-b"):
        pair = {"staggered/stream", f"staggered/{name}"}
        assert any(pair <= batch for batch in batches["staggered"]), (
            name,
            [sorted(batch) for batch in batches["staggered"]],
        )


# @spec PSTATE-DECL-006
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_batch_invariant_mode_gives_state_requests_the_same_tokens_in_any_batch(
    async_scheduling,
):
    """Supplementary evidence, not an arm of PSTATE-ACC-007, which names the
    Nemotron streaming plugin and the input-driven stub: with batch-invariant
    mode on, core accepts a state model (PSTATE-DECL-006), and one state
    stream and one single state request produce the same token ids alone and
    in batches of two, three and four rows that mix streams and single
    requests, including rows that join mid-stream, so each row stays on its
    own state. The stub computes exact int64 sums, which no reduction order
    changes, so this test cannot reveal a batch-variance failure.
    `BATCH_INVARIANT_SETTINGS` records the settings."""
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    with _in_process_llm(
        max_num_seqs=4,
        num_gpu_blocks_override=5,
        async_scheduling=async_scheduling,
        async_scheduling_depth=2,
    ) as llm:
        _check_batch_invariant_settings(llm, async_scheduling)
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        driver = _CoreDriver(_engine_core(llm))
        batches = _run_compositions(driver, BI_RUNS, BI_STREAMS)

    _assert_runs_shared_steps(batches)
    stream = driver.tokens("stream_alone/stream")
    single = driver.tokens("single_alone/single")
    assert stream == expected_turns(
        BI_STREAMS["stream"], vocab_size, initial_total=INITIAL_TOTAL
    )
    assert single == expected_turns(
        [BI_SINGLES["single"]], vocab_size, initial_total=INITIAL_TOTAL
    )
    for run, starts in BI_RUNS.items():
        if "stream" in starts:
            assert driver.tokens(f"{run}/stream") == stream, run
        if "single" in starts:
            assert driver.tokens(f"{run}/single") == single, run


ID_BI_STREAMS = {"stream": ROW_STREAMS["a"], "stream-b": ROW_STREAMS["b"]}

ID_BI_RUNS: dict[str, dict[str, int]] = {
    **BI_RUNS,
    "staggered": {"stream": 0, "single-b": 1, "single": 2, "stream-b": 3},
}
"""`BI_RUNS` for the input-driven mode, in which no barrier holds a stream
back: the stream has a row in every step while it holds an input, so a request
that joins before any of its first six steps shares a step with it."""


# @spec PSTATE-ACC-007 PSTATE-INPUT-024
@requires_cuda
@create_new_process_for_each_test("spawn")
def test_batch_invariant_mode_gives_input_driven_rows_the_same_tokens_in_any_batch():
    """The input-driven arm of PSTATE-ACC-007 for the stub, under async
    scheduling: one stream, whose later inputs are deliveries, with a row
    scheduled while its previous row is in flight and rows that return 0 to
    `ROW_BOUND` tokens, and one plain request return the same rows alone and in
    batches of two, three and four rows that mix streams and plain requests,
    including rows that join mid-stream. As in the test above, the stub's
    exact int64 sums cannot reveal a batch-variance failure."""
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    with _in_process_llm(
        INPUT_DRIVEN_ARCH,
        max_num_seqs=4,
        num_gpu_blocks_override=5,
        async_scheduling=True,
        async_scheduling_depth=2,
    ) as llm:
        _check_batch_invariant_settings(llm, async_scheduling=True)
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        driver = _CoreDriver(_engine_core(llm))
        batches = _run_compositions(driver, ID_BI_RUNS, ID_BI_STREAMS)

    _assert_runs_shared_steps(batches)
    assert any("stream_alone/stream" in ids for ids in driver.overlaps), batches
    stream = driver.reports["stream_alone/stream"]
    single = driver.reports["single_alone/single"]
    assert stream == _expected_rows(ID_BI_STREAMS["stream"], vocab_size)
    assert {len(row) for row in stream} >= {0, stub.ROW_BOUND}
    assert single == _expected_rows([BI_SINGLES["single"]], vocab_size)
    for run, starts in ID_BI_RUNS.items():
        if "stream" in starts:
            assert driver.reports[f"{run}/stream"] == stream, run
        if "single" in starts:
            assert driver.reports[f"{run}/single"] == single, run


ORDINARY_PROMPTS = [
    list(range(100, 105)),
    list(range(200, 217)),
    list(range(300, 333)),
    list(range(400, 409)),
]


# @spec PSTATE-DECL-013
@requires_cuda
@create_new_process_for_each_test("spawn")
def test_batch_invariant_mode_is_consistent_for_an_ordinary_model():
    """An internal-consistency check, not the upstream regression: with
    batch-invariant mode on, an ordinary model (facebook/opt-125m with dummy
    weights) gives each prompt the same greedy token ids alone and in batches
    of two and four in either order, and no persistent-state check is active.
    It pins no upstream token ids. Prefix caching is off, as in the upstream
    batch-invariance tests; the upstream regression arm is
    `tests/v1/determinism/test_batch_invariance.py`."""
    os.environ["VLLM_BATCH_INVARIANT"] = "1"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    with _llm(
        model="facebook/opt-125m",
        load_format="dummy",
        max_model_len=256,
        max_num_seqs=4,
        enable_prefix_caching=False,
        gpu_memory_utilization=SIZED_MEMORY_UTILIZATION,
    ) as llm:
        assert envs.VLLM_BATCH_INVARIANT
        assert not llm.llm_engine.model_config.has_persistent_state
        assert not _engine_core(llm).scheduler.has_unrecomputable_state
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS, ignore_eos=True)

        def tokens(prompts: list[list[int]]) -> list[list[int]]:
            outputs = llm.generate(
                [{"prompt_token_ids": p} for p in prompts], params, use_tqdm=False
            )
            return [list(output.outputs[0].token_ids) for output in outputs]

        alone = [tokens([prompt])[0] for prompt in ORDINARY_PROMPTS]
        assert tokens(ORDINARY_PROMPTS[:2]) == alone[:2]
        assert tokens(ORDINARY_PROMPTS) == alone
        assert tokens(ORDINARY_PROMPTS[::-1]) == alone[::-1]


# Chunked prefill of a state request

CHUNK_CASES = {
    "tail_2": (10, 4, False),
    "tail_1": (9, 4, False),
    "tail_1_async": (9, 4, True),
    "one_token_chunks": (6, 2, False),
}
"""Per case, the first input's length, the chunked engine's token budget and
whether async scheduling is on. With a budget of 4 the input runs as chunks
of 4, 4 and the remainder. With a budget of 2 and a one-token companion
request ahead of it, every chunk is one token, so the intermediate chunks run
on the decode path too."""

COMPANION = [5]


def _chunked_run(
    prompt: list[int], budget: int | None, companion: bool, async_scheduling: bool
):
    """Run `prompt` once on the declaring stub, prefilled in chunks under
    `budget` (unsplit when None), and return its tokens, its final page, the
    sizes of the chunks its first input ran as, and the vocabulary size. The
    companion case runs without async scheduling, under which the barrier
    would keep the companion's decode out of the chunk's steps."""
    kwargs: dict = {
        "enforce_eager": True,
        "async_scheduling": async_scheduling,
        "hf_overrides": {
            "architectures": [CHUNKED_ARCH],
            "stub_initial_total": INITIAL_TOTAL,
            "stub_reads_positions": True,
        },
    }
    if budget is not None:
        kwargs.update(enable_chunked_prefill=True, max_num_batched_tokens=budget)
    with _in_process_llm(CHUNKED_ARCH, **kwargs) as llm:
        # @spec PSTATE-DECL-004: the model's declaration reaches core.
        assert llm.llm_engine.model_config.persistent_state_chunked_prefill
        assert llm.llm_engine.vllm_config.scheduler_config.enable_chunked_prefill
        runner = _runner(llm)
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        scheduler = _engine_core(llm).scheduler
        steps: list[dict[str, int]] = []
        schedule = scheduler.schedule

        def recording_schedule(*args, **kwargs):
            output = schedule(*args, **kwargs)
            steps.append(dict(output.num_scheduled_tokens))
            return output

        scheduler.schedule = recording_schedule  # type: ignore[method-assign]
        stub.PAGES.clear()
        stub.PROMPTS.clear()
        prompts = [COMPANION, prompt] if companion else [prompt]
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
        outputs = llm.generate([{"prompt_token_ids": p} for p in prompts], params)
        torch.accelerator.synchronize()
        [req_id] = [r for r, p in stub.PROMPTS.items() if p == tuple(prompt)]
        block_id = stub.PAGES[req_id][0][0]
        page = _page_values(runner, [block_id])[block_id]
    chunks: list[int] = []
    for step in steps:
        if req_id in step and sum(chunks) < len(prompt):
            chunks.append(step[req_id])
    return list(outputs[-1].outputs[0].token_ids), page, chunks, vocab_size


# @spec PSTATE-DECL-017 PSTATE-DECL-004
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("case", list(CHUNK_CASES))
def test_chunked_first_input_gives_the_unchunked_output_and_page(case):
    """On a state model that declares `persistent_state_chunked_prefill`, a
    first input prefilled in chunks, including a one-token final or
    intermediate chunk, which runs on the decode path, produces the tokens and
    final page contents of the same input prefilled in one step. The oracle
    is the declaring stub's arithmetic, `expected_sums`, with positions read,
    so a chunk run at a wrong position or on a reinitialized page differs."""
    prompt_len, budget, async_scheduling = CHUNK_CASES[case]
    prompt = list(range(1, prompt_len + 1))
    companion = case == "one_token_chunks"
    tokens, page, chunks, vocab_size = _chunked_run(
        prompt, None, False, async_scheduling
    )
    split_tokens, split_page, split_chunks, _ = _chunked_run(
        prompt, budget, companion, async_scheduling
    )
    want, total = stub.expected_sums(
        prompt,
        vocab_size,
        MAX_TOKENS,
        initial_total=INITIAL_TOTAL,
        reads_positions=True,
    )
    assert chunks == [prompt_len]
    assert tokens == want
    assert page == (total, stub.TURN_LEN - 1)
    expected_chunks = {
        "tail_2": [4, 4, 2],
        "tail_1": [4, 4, 1],
        "tail_1_async": [4, 4, 1],
        "one_token_chunks": [1] * prompt_len,
    }[case]
    assert split_chunks == expected_chunks
    assert split_tokens == tokens
    assert split_page == page


# @spec PSTATE-DECL-016
@requires_cuda
@create_new_process_for_each_test("spawn")
def test_state_model_without_the_declaration_prefills_a_first_input_whole():
    """The stub, which does not declare `persistent_state_chunked_prefill`,
    runs with chunked prefill off and a token budget of at least
    `max_model_len`, so a first input runs as one prefill row; an explicit
    request for chunked prefill is refused. (Its decode row continues a turn
    where finishing a prefill would start one, so chunking would end a
    one-token final chunk's turn a token early.)"""
    prompt = list(range(1, 10))
    with _in_process_llm(enforce_eager=True) as llm:
        scheduler_config = llm.llm_engine.vllm_config.scheduler_config
        assert scheduler_config.enable_chunked_prefill is False
        assert (
            scheduler_config.max_num_batched_tokens
            >= llm.llm_engine.model_config.max_model_len
        )
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        stub.PREFILL_STARTS.clear()
        params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS)
        [output] = llm.generate([{"prompt_token_ids": prompt}], params)
        assert stub.PREFILL_STARTS == [INITIAL_TOTAL]
    assert (
        without_eos(output.outputs[0].token_ids)
        == expected_turns([prompt], vocab_size, initial_total=INITIAL_TOTAL)[0]
    )
    with (
        pytest.raises(
            ValueError, match="enable_chunked_prefill is not supported for this model"
        ),
        _in_process_llm(enable_chunked_prefill=True, max_num_batched_tokens=4),
    ):
        pass


def _tokens_summing_to(total: int, vocab_size: int) -> list[int]:
    """Valid prompt token ids whose sum is `total`."""
    tokens = []
    while total > 0:
        tokens.append(min(total, vocab_size - 1))
        total -= tokens[-1]
    return tokens


ONE_TOKEN_INPUT = [7]


# @spec PSTATE-DECL-018
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("path", ["fold", "park"])
def test_one_token_turn_input_gives_the_output_and_page_of_a_one_token_prefill(
    path,
):
    """With chunked prefill off, a stream's one-token second input, queued so
    it folds or sent after the stream parks, has prior state and so runs as a
    decode row; it gives the tokens and page contents of a one-token prefill.

    The oracle is an independent run: a fresh single request whose prompt
    sums to the state the stream held before the input, minus the initial
    value, followed by the same token. Its last prompt token runs on the
    prefill path, from the same sum, so its tokens and final page are what a
    one-token prefill of the input gives. The stub reads no positions here,
    so the different prompt length cannot matter. The stub's arithmetic,
    `expected_turns`, is checked as well."""
    first = [10, 20, 30]
    with _in_process_llm(enable_chunked_prefill=False, enforce_eager=True) as llm:
        runner = _runner(llm)
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        driver = _CoreDriver(_engine_core(llm))
        scheduler = driver.scheduler
        stub.PAGES.clear()
        stub.PREFILL_STARTS.clear()

        driver.admit("s")
        driver.send("s", first)
        if path == "fold":
            driver.send("s", ONE_TOKEN_INPUT)
        driver.run_until(lambda: driver.num_turns_ended("s") == 1)
        stream = scheduler.requests["s"]
        if path == "fold":
            assert stream.status != RequestStatus.WAITING_FOR_STREAMING_REQ
            assert not stream.streaming_queue
        else:
            assert stream.status == RequestStatus.WAITING_FOR_STREAMING_REQ
        [[page]] = scheduler.kv_cache_manager.get_block_ids("s")
        torch.accelerator.synchronize()
        before = _page_values(runner, [page])[page]
        if path == "park":
            driver.send("s", ONE_TOKEN_INPUT)
        driver.run_until(lambda: driver.num_turns_ended("s") == 2)
        torch.accelerator.synchronize()
        after = _page_values(runner, [page])[page]
        driver.add(_close("s"))
        driver.run_until_idle()
        stream_prefill_starts = list(stub.PREFILL_STARTS)

        oracle = _tokens_summing_to(before[0] - INITIAL_TOTAL, vocab_size)
        driver.add(_core_input("oracle", oracle + ONE_TOKEN_INPUT, resumable=False))
        driver.run_until_idle()
        torch.accelerator.synchronize()
        oracle_page = stub.PAGES["oracle"][0][0]
        oracle_after = _page_values(runner, [oracle_page])[oracle_page]

    # The stream's only prefill row was its first input's.
    assert stream_prefill_starts == [INITIAL_TOTAL]
    assert driver.tokens("s")[1] == driver.tokens("oracle")[0]
    assert after == oracle_after
    assert driver.tokens("s") == expected_turns(
        [first, ONE_TOKEN_INPUT], vocab_size, initial_total=INITIAL_TOTAL
    )


ONE_TOKEN_ROW_INPUT = [6]
"""One token whose row, after `[10, 20, 30]` from `INITIAL_TOTAL`, returns
`ROW_BOUND` tokens."""


# @spec PSTATE-DECL-018
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("path", ["queued", "idle"])
def test_one_token_delivery_gives_the_output_and_page_of_a_one_token_prefill(path):
    """The input-driven arm of the test above: a stream's one-token second
    input, queued behind the first or sent once the stream is idle, reaches
    the stream's kept row as a delivery and runs as a decode row; it gives the
    tokens and page contents of a one-token prefill. The oracle is a plain
    request, run in one prefill row, whose prompt sums to the state the
    stream held before the input, minus the initial value, followed by the
    same token.

    Synchronous scheduling: under async scheduling the queued input's row can
    run before the first report is collected, so the page read as the
    oracle's state would already include it."""
    first = [10, 20, 30]
    with _in_process_llm(
        INPUT_DRIVEN_ARCH, enforce_eager=True, async_scheduling=False
    ) as llm:
        runner = _runner(llm)
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        driver = _CoreDriver(_engine_core(llm))
        scheduler = driver.scheduler
        stub.PAGES.clear()

        driver.open("s", [first])
        if path == "queued":
            driver.send("s", ONE_TOKEN_ROW_INPUT)
        driver.run_until_reported("s", 1)
        stream = scheduler.requests["s"]
        if path == "idle":
            driver.run_until(
                lambda: stream.status == RequestStatus.WAITING_FOR_STREAMING_REQ
            )
        [[page]] = scheduler.kv_cache_manager.get_block_ids("s")
        torch.accelerator.synchronize()
        before = _page_values(runner, [page])[page]
        num_forwards = len(stub.FORWARDS)
        if path == "idle":
            driver.send("s", ONE_TOKEN_ROW_INPUT)
        driver.run_until_reported("s", 2)
        torch.accelerator.synchronize()
        after = _page_values(runner, [page])[page]
        forwards = stub.FORWARDS[num_forwards:]
        driver.add(_close("s"))
        driver.run_until_idle()

        oracle = _tokens_summing_to(before[0] - INITIAL_TOTAL, vocab_size)
        driver.add(_core_input("oracle", oracle + ONE_TOKEN_ROW_INPUT, resumable=False))
        driver.run_until_idle()
        torch.accelerator.synchronize()
        oracle_page = stub.PAGES["oracle"][0][0]
        oracle_after = _page_values(runner, [oracle_page])[oracle_page]

    # The input ran alone, as one decode row.
    assert forwards == [(1, 0)]
    assert driver.reports["s"][1] == driver.reports["oracle"][0]
    assert after == oracle_after
    assert driver.reports["s"] == _expected_rows(
        [first, ONE_TOKEN_ROW_INPUT], vocab_size
    )
    assert len(driver.reports["s"][1]) == stub.ROW_BOUND


# Input-driven streams


ROW_INPUTS = [[10, 20, 30], [40, 50], [61], [70, 80], [9], [11, 12, 13]]
"""A first input and later inputs of one to three tokens, which run as decode
and prefill rows that apply deliveries; their rows return 0, 1, 2 and 3
tokens whether the stub reads positions or not."""


def _run_row_inputs(
    async_scheduling: bool, reads_positions: bool
) -> tuple[_CoreDriver, tuple[int, ...], int]:
    """Stream `ROW_INPUTS`, all sent before the first step, and return the
    driver, the stream's page once every row has reported, and the vocabulary
    size."""
    with _in_process_llm(
        INPUT_DRIVEN_ARCH,
        hf_overrides={"stub_reads_positions": reads_positions},
        async_scheduling=async_scheduling,
    ) as llm:
        runner = _runner(llm)
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        driver = _CoreDriver(_engine_core(llm))
        driver.open("s", ROW_INPUTS)
        driver.run_until_reported("s", len(ROW_INPUTS))
        torch.accelerator.synchronize()
        [[page]] = driver.scheduler.kv_cache_manager.get_block_ids("s")
        values = _page_values(runner, [page])[page]
        driver.add(_close("s"))
        driver.run_until_idle()
    return driver, values, vocab_size


# @spec PSTATE-INPUT-021 PSTATE-INPUT-022 PSTATE-REPORT-006 PSTATE-ASYNC-003
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_input_driven_rows_read_the_layout_delivered_in_their_own_step(
    async_scheduling,
):
    """Each input of a stream reaches the model in one row, in order, and the
    row returns the tokens the stub gives for the layout delivered in that
    row's step, trimmed to the row's count of 0 to `ROW_BOUND`: a delivery
    left to a later step, or a page reinitialized at a promotion or a
    delivery, shifts every later row. The page then holds the sum of every
    input from the initial value, each applied once."""
    driver, page, vocab_size = _run_row_inputs(async_scheduling, False)
    expected = _expected_rows(ROW_INPUTS, vocab_size)
    assert {len(row) for row in expected} == set(range(stub.ROW_BOUND + 1))
    assert driver.reports["s"] == expected
    assert sum("s" in batch for batch in driver.batches) == len(ROW_INPUTS)
    # Under async scheduling, a row was scheduled while the previous one ran.
    assert any("s" in ids for ids in driver.overlaps) is async_scheduling
    assert page == _expected_page(ROW_INPUTS)


# @spec PSTATE-INPUT-025 PSTATE-HIST-004
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_input_driven_rows_read_positions_that_continue_across_deliveries(
    async_scheduling,
):
    """With the stub reading positions, each row's tokens and the page depend
    on the absolute position of every input token, so each delivery carries
    the offset by which promotion grew `position_offset`, and the row adds it
    to the positions of its compacted layout."""
    driver, page, vocab_size = _run_row_inputs(async_scheduling, True)
    assert driver.reports["s"] == _expected_rows(
        ROW_INPUTS, vocab_size, reads_positions=True
    )
    assert page == _expected_page(ROW_INPUTS, reads_positions=True)


# @spec PSTATE-INPUT-023 PSTATE-ACC-008 PSTATE-PRES-009 PSTATE-PAGE-001
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_input_driven_stream_keeps_its_rows_and_page_through_deliveries_and_idle(
    async_scheduling,
):
    """Five inputs in three bursts, the stream idle after each. The worker adds
    and removes the stream's model-state row once; at every idle period the
    stream keeps its worker row, its block-table entry, its block id and its
    page addresses, and the pool cannot hand the page out. A plain request
    beside the stream gets another page, and the stream's page goes to
    another request only after the stream's terminal finish. The page sum
    continues from the initial value through every promotion and delivery."""
    bursts = [ROW_INPUTS[:1], ROW_INPUTS[1:3], ROW_INPUTS[3:5]]
    with _in_process_llm(INPUT_DRIVEN_ARCH, async_scheduling=async_scheduling) as llm:
        runner = _runner(llm)
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        driver = _CoreDriver(_engine_core(llm))
        scheduler = driver.scheduler
        stub.PAGES.clear()
        num_events = len(stub.EVENTS)
        driver.admit("s")
        stream = scheduler.requests["s"]
        held = []
        num_sent = 0
        for burst in bursts:
            for prompt in burst:
                driver.send("s", prompt)
            num_sent += len(burst)
            driver.run_until_reported("s", num_sent)
            driver.run_until(
                lambda: stream.status == RequestStatus.WAITING_FOR_STREAMING_REQ
            )
            [[page]] = scheduler.kv_cache_manager.get_block_ids("s")
            _assert_page_held(scheduler, "s", page)
            row = _worker_row(runner, "s")
            held.append((page, _page_addresses(runner, page), row))
        torch.accelerator.synchronize()
        values = _page_values(runner, [page])[page]

        driver.add(_core_input("beside", [1, 2, 3], resumable=False))
        driver.run_until_reported("beside", 1)
        driver.add(_close("s"))
        driver.run_until_idle()
        events = [e for e in stub.EVENTS[num_events:] if e[1:] == ("s",)]
        pages = {req_id: list(entries) for req_id, entries in stub.PAGES.items()}
        # Two requests take both pages, so one of them takes the stream's.
        driver.add(_core_input("after-0", [4, 5], resumable=False))
        driver.add(_core_input("after-1", [6, 7], resumable=False))
        driver.run_until_idle()
        after = {stub.PAGES[r][0][0] for r in ("after-0", "after-1")}

    inputs = [prompt for burst in bursts for prompt in burst]
    assert driver.reports["s"] == _expected_rows(inputs, vocab_size)
    assert values == _expected_page(inputs)
    assert events == [("add", "s"), ("remove", "s")]
    assert len(set(held)) == 1, held
    [(page, addresses, (_, table_entry))] = set(held)
    assert table_entry == page
    assert pages["s"] == [(page, addresses, 0)]
    assert pages["beside"][0][0] != page
    assert page in after


MODEL_FAILURE = (FinishReason.ERROR, "model_failure")
"""The finish reason and error code of a row the model reports failed
(PSTATE-FAIL-002)."""

FAIL_INPUTS = [[10, 20, 30], [40, stub.FAIL_TOKEN], [50], [60, 70]]
"""A row that fails through its flag, behind a row that reports and ahead of
two inputs whose rows a batch queue of depth 3 launches before core collects
the failure."""


# @spec PSTATE-FAIL-005 PSTATE-FAIL-009 PSTATE-ASYNC-008 PSTATE-FAIL-002
@requires_cuda
@create_new_process_for_each_test("spawn")
def test_rows_after_a_failed_row_change_neither_the_page_nor_the_outputs():
    """The failing row marks the stream's page; the rows of the two inputs
    behind it, launched before core collects the failure, read the mark and
    neither commit nor emit. The stream ends with an error after the report
    of its first input, and its page holds that input's sum and the mark.

    Core drops a failed stream's later rows, so the published tokens cannot
    show that the model emitted none: the test reads each row's count in the
    model runner's output, before the scheduler sees it."""
    with _in_process_llm(
        INPUT_DRIVEN_ARCH, async_scheduling=True, async_scheduling_depth=3
    ) as llm:
        runner = _runner(llm)
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        driver = _CoreDriver(_engine_core(llm))
        stub.PAGES.clear()
        row_counts: list[int] = []
        update_from_output = driver.scheduler.update_from_output

        def recording_update(scheduler_output, model_runner_output):
            if "s" in model_runner_output.req_ids:
                index = model_runner_output.req_ids.index("s")
                row_counts.append(len(model_runner_output.sampled_token_ids[index]))
            return update_from_output(scheduler_output, model_runner_output)

        driver.scheduler.update_from_output = recording_update  # type: ignore[method-assign]
        driver.open("s", FAIL_INPUTS)
        driver.run_until(lambda: "s" in driver.terminals)
        driver.run_until_idle()
        torch.accelerator.synchronize()
        [(page, _, _)] = stub.PAGES["s"]
        values = _page_values(runner, [page])[page]

    [row] = _expected_rows(FAIL_INPUTS[:1], vocab_size)
    # Every input got one row: core collected the failure only after it had
    # launched the rows of both later inputs.
    assert sum("s" in batch for batch in driver.batches) == len(FAIL_INPUTS)
    # The rows of the two inputs behind the failing row emitted nothing.
    assert len(row_counts) == len(FAIL_INPUTS)
    assert row_counts[2:] == [0, 0]
    assert driver.reports["s"] == [row]
    assert driver.published("s") == row
    assert _finish(driver.terminals["s"]) == MODEL_FAILURE
    assert values == (_expected_page(FAIL_INPUTS[:1])[0], stub.FAILED)


FAILING_STREAMS = {
    "a": [[10, 20, 30], [41], [42], [43]],
    "b": [[1, 2, 3], [stub.FAIL_TOKEN], [44], [45]],
}
"""Two streams whose later inputs run as decode rows; the second row of `b`
fails through its flag."""


# @spec PSTATE-FAIL-007
@requires_cuda
@create_new_process_for_each_test("spawn")
@pytest.mark.parametrize("cudagraph_mode", [None, "FULL_DECODE_ONLY"])
def test_failure_status_reaches_only_the_row_and_step_that_failed(cudagraph_mode):
    """Under async scheduling, `b`'s failing row runs beside a row of `a` in a
    step that core launched while the step holding `b`'s first row was in
    flight. Each step holds one of `max_concurrent_batches` status slots until
    core processes its output (the stub takes its buffers round-robin), so
    `b`'s first row gets its report and only the failing row ends `b`, with an
    error, while every row of `a` gets its report. Under `FULL_DECODE_ONLY`
    the decode rows, the failing one included, run in a replayed graph."""
    with _in_process_llm(
        INPUT_DRIVEN_ARCH, async_scheduling=True, **_graph_kwargs(cudagraph_mode)
    ) as llm:
        runner = _runner(llm)
        resolved = runner.compilation_config.cudagraph_mode
        num_slots = llm.llm_engine.vllm_config.max_concurrent_batches
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        stub.FORWARDS.clear()
        stub.STATUS_SLOTS.clear()
        num_steps = _count_steps(runner)
        driver = _CoreDriver(_engine_core(llm))
        for name, inputs in FAILING_STREAMS.items():
            driver.open(name, inputs)
        driver.add(_close("a"))
        driver.run_until(lambda: not driver.scheduler.requests)
        driver.run_until_idle()
        forwards, steps = list(stub.FORWARDS), num_steps[0]
        slots = list(stub.STATUS_SLOTS)

    failing_step = [i for i, batch in enumerate(driver.batches) if "b" in batch][1]
    assert "b" in driver.overlaps[failing_step], driver.batches
    assert "a" in driver.batches[failing_step]
    assert driver.reports["b"] == _expected_rows(FAILING_STREAMS["b"][:1], vocab_size)
    assert _finish(driver.terminals["b"]) == MODEL_FAILURE
    assert driver.reports["a"] == _expected_rows(FAILING_STREAMS["a"], vocab_size)
    assert set(slots) == set(range(num_slots))
    _assert_graphs_replayed(cudagraph_mode, resolved, forwards, steps)


BOUND_ROW_INPUT = [10, 20, 32]
"""An input whose row, from `INITIAL_TOTAL`, returns exactly `ROW_BOUND`
tokens."""


def _finish(output: EngineCoreOutput) -> tuple[FinishReason | None, str | None]:
    """An output's finish reason and its error's code."""
    return output.finish_reason, output.error.code if output.error else None


# @spec PSTATE-DECL-023 PSTATE-FAIL-014
@requires_cuda
@create_new_process_for_each_test("spawn")
def test_row_over_the_bound_ends_its_request_with_row_bound_exceeded():
    """A row that needs more tokens than the bound reports itself failed with
    a count above it. Its stream ends with `row_bound_exceeded` after the
    report of the input before it, whose row returned all `ROW_BOUND` of its
    tokens, and a plain request ends the same way; core publishes no token of
    the failed row or of a later row."""
    inputs = [BOUND_ROW_INPUT, [40, stub.OVERFLOW_FLAGGED], [50]]
    with _in_process_llm(INPUT_DRIVEN_ARCH, async_scheduling=True) as llm:
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        driver = _CoreDriver(_engine_core(llm))
        driver.open("s", inputs)
        driver.add(_core_input("plain", [1, 2, stub.OVERFLOW_FLAGGED], resumable=False))
        driver.run_until(lambda: not driver.scheduler.requests)
        driver.run_until_idle()

    [row] = _expected_rows(inputs[:1], vocab_size)
    assert len(row) == stub.ROW_BOUND
    assert driver.reports["s"] == [row]
    assert driver.published("s") == row
    exceeded = (FinishReason.ERROR, "row_bound_exceeded")
    assert _finish(driver.terminals["s"]) == exceeded
    [finished] = [output for output in driver.outputs["plain"] if output.finished]
    assert _finish(finished) == exceeded
    assert driver.published("plain") == []


# @spec PSTATE-PAGE-008 PSTATE-FAIL-014
@requires_cuda
@create_new_process_for_each_test("spawn")
def test_page_of_a_stream_ended_with_rows_in_flight_is_fresh_for_its_next_owner():
    """A row whose count exceeds the bound without the model's flag ends its
    stream with `row_bound_exceeded` while the rows of the two inputs behind
    it, which still write the page, are in flight. Core drops their outputs,
    and each of the two plain requests that then take both pages, one of them
    the stream's, returns the row of a page that holds the initial values."""
    inputs = [BOUND_ROW_INPUT, [40, stub.OVERFLOW_UNFLAGGED], [50], [60, 70]]
    singles = {"next-0": [7, 8, 9], "next-1": [13, 14, 15, 16]}
    with _in_process_llm(
        INPUT_DRIVEN_ARCH, async_scheduling=True, async_scheduling_depth=3
    ) as llm:
        vocab_size = llm.llm_engine.model_config.get_vocab_size()
        driver = _CoreDriver(_engine_core(llm))
        stub.PAGES.clear()
        driver.open("s", inputs)
        driver.run_until(lambda: "s" in driver.terminals)
        for name, prompt in singles.items():
            driver.add(_core_input(name, prompt, resumable=False))
        driver.run_until_idle()
        [(page, _, _)] = stub.PAGES["s"]
        next_pages = {stub.PAGES[name][0][0] for name in singles}

    # The rows of both later inputs were launched before core collected the
    # overflow.
    assert sum("s" in batch for batch in driver.batches) == len(inputs)
    assert _finish(driver.terminals["s"]) == (FinishReason.ERROR, "row_bound_exceeded")
    assert driver.published("s") == _expected_rows(inputs[:1], vocab_size)[0]
    assert page in next_pages
    assert {name: driver.reports[name] for name in singles} == {
        name: _expected_rows([prompt], vocab_size) for name, prompt in singles.items()
    }


NUM_DELIVERIES = 2_000


# @spec PSTATE-HIST-012
@requires_cuda
@create_new_process_for_each_test("spawn")
def test_worker_retains_one_layout_of_an_input_driven_row_over_many_deliveries():
    """Over 2,000 deliveries of 1 to 24 tokens, with up to `MAX_PENDING`
    inputs queued behind the held one, the worker's request state, which
    holds the row's layout and the staging lists between `update_requests`
    and `apply_write`, retains no more bytes than over its first cycle of
    input lengths. The stub declares that it reads no positions, so core
    bounds the stream's positions by its largest layout rather than by all its
    inputs. It takes no multimodal input, so the worker has no encoder cache to
    measure."""
    # Imported here: the worker tests' module imports skip every test of a
    # module that imports them on a host without CUDA.
    from tests.v1.worker.test_persistent_state_worker import (
        MAX_PENDING,
        _check_bounded,
        _input_len,
        retained_bytes,
    )

    arch = _InputDrivenPositionFreeStub.__name__
    ModelRegistry.register_model(arch, _InputDrivenPositionFreeStub)
    num_inputs = NUM_DELIVERIES + 1
    sizes: dict[str, list[int]] = {"request state": []}
    with _in_process_llm(arch) as llm:
        runner = _runner(llm)
        assert runner.encoder_cache is None
        driver = _CoreDriver(_engine_core(llm))
        driver.admit("s")
        num_sent = 0
        for _ in range(2 * num_inputs):
            num_reported = len(driver.reports.get("s", []))
            if num_reported == num_inputs:
                break
            while num_sent < min(num_inputs, num_reported + MAX_PENDING + 1):
                driver.send("s", [1 + num_sent % 50] * _input_len(num_sent))
                num_sent += 1
            driver.step()
            sizes["request state"].append(retained_bytes(runner.req_states))
        else:
            raise AssertionError(f"{num_reported} of {num_inputs} inputs reported")
    _check_bounded(sizes)
