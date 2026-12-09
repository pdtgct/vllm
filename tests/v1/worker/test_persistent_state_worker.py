# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker, model-state and bounded-history behaviour of persistent state."""

import contextlib
import dataclasses
import gc
import sys
import types
from collections import deque
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import vllm.v1.worker.gpu.cudagraph_utils as cudagraph_utils
import vllm.v1.worker.gpu.model_runner as model_runner_module
from tests.multimodal.test_cache import _StubModelConfig
from tests.v1.attention.test_mamba_metadata_builder import _make_vllm_config
from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from tests.v1.core.test_persistent_state_scheduler import (
    INPUT_DRIVEN_FACTS,
    ROW_BOUND,
    STATE_FACTS,
    declare_state_facts,
    make_scheduler,
    open_input_driven,
    rows_runner_output,
    update,
)
from tests.v1.core.utils import (
    EOS_TOKEN_ID,
    create_requests,
    create_scheduler,
    new_kv_cache_group,
)
from tests.v1.engine.test_engine_core import _executor_calls, _pausable_engine_core_proc
from tests.v1.worker.test_gpu_model_runner_v2 import _make_capture_runner
from vllm.config import ModelConfig, VllmConfig
from vllm.model_executor.models.interfaces import SupportsPersistentState
from vllm.multimodal.cache import LruKeyReplicatedReceiverCache
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.tokenizers import get_tokenizer
from vllm.utils.vmm_driver import vmm_unavailable_reason
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_planning import get_kv_cache_config_from_groups
from vllm.v1.core.sched.output import (
    CachedRequestData,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.output_processor import (
    OutputProcessor,
    StreamingInputOutputCollector,
)
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.extensible_kv_cache import ExtensibleKVCache
from vllm.v1.worker.gpu import warmup
from vllm.v1.worker.gpu.input_batch import post_update, prepare_pos_seq_lens
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_runner import ExecuteModelState, GPUModelRunner
from vllm.v1.worker.gpu.model_states.interface import ModelState
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import StatePageInitializer, get_state_group_layouts
from vllm.v1.worker.worker_base import WorkerWrapperBase

requires_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"
)


def _state_spec(**kwargs) -> MambaSpec:
    return MambaSpec(
        block_size=16,
        shapes=((1,), (1,)),
        dtypes=(torch.int64, torch.int64),
        mamba_type=MambaAttentionBackendEnum.PERSISTENT_STATE,
        **kwargs,
    )


# Declarations


# @spec PSTATE-DECL-002
@pytest.mark.parametrize("initial_values", [None, (0, 7)])
def test_mamba_spec_carries_initial_values(initial_values):
    assert _state_spec(initial_values=initial_values).initial_values == initial_values


# @spec PSTATE-DECL-002
def test_mamba_spec_initial_values_default_to_none():
    assert _state_spec().initial_values is None


# @spec PSTATE-DECL-019 PSTATE-DECL-004
def test_state_model_declares_six_facts_with_their_defaults():
    declared = {
        name: getattr(SupportsPersistentState, name)
        for name in dir(SupportsPersistentState)
        if name.startswith("persistent_state_")
    }
    assert declared == {
        "persistent_state_reads_positions": True,
        "persistent_state_accepts_synthetic_warmup": True,
        "persistent_state_resumable_stops": frozenset({"eos"}),
        "persistent_state_chunked_prefill": False,
        "persistent_state_stream_mode": "turn",
        "persistent_state_max_row_output_tokens": None,
    }


# Page initialization and reuse


def _build_state_metadata(seq_lens, query_lens, is_prefilling):
    builder_cls = MambaAttentionBackendEnum.PERSISTENT_STATE.get_class()
    config = _make_vllm_config(256, len(seq_lens), block_size=16)
    builder = builder_cls.get_builder_cls()(
        _state_spec(), ["layer0"], config, torch.device("cpu")
    )
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=seq_lens, query_lens=query_lens),
        block_size=16,
        device=torch.device("cpu"),
        arange_block_indices=True,
    )
    common = common.replace(is_prefilling=torch.tensor(is_prefilling, dtype=torch.bool))
    return builder.build(0, common)


# @spec PSTATE-PAGE-003
def test_state_metadata_marks_a_first_turn_row_as_holding_initial_state():
    """A prefill row with no computed tokens still reads its page."""
    metadata = _build_state_metadata([4, 6], [4, 2], [True, True])
    assert metadata.has_initial_states_p is not None
    assert metadata.has_initial_states_p.tolist() == [True, True]


# @spec PSTATE-PAGE-003
def test_state_metadata_marks_a_single_token_prefill_as_holding_initial_state():
    metadata = _build_state_metadata([8, 9, 1], [1, 1, 1], [False, False, True])
    assert metadata.num_prefills == 1
    assert metadata.has_initial_states_p is not None
    assert metadata.has_initial_states_p.tolist() == [True]


def _two_state_groups():
    """Two state groups of one layer each, whose pages are separate CPU
    tensors; the second declares initial values, the first takes zeros."""
    first = MambaManager.layer_config(_state_spec(), recomputable=False)
    second = MambaManager.layer_config(
        _state_spec(initial_values=(5, 7)), recomputable=False
    )
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            new_kv_cache_group(["a"], first),
            new_kv_cache_group(["b"], second),
        ]
    )
    context = {
        name: SimpleNamespace(
            kv_cache=[torch.full((4, 1), -1, dtype=torch.int64) for _ in range(2)]
        )
        for name in ("a", "b")
    }
    return kv_cache_config, context


# @spec PSTATE-PAGE-001
def test_initializer_writes_each_groups_values_into_its_own_pages_only():
    kv_cache_config, context = _two_state_groups()
    initializer = StatePageInitializer.from_kv_cache_config(
        torch.device("cpu"), kv_cache_config, context
    )
    assert initializer is not None and initializer.group_ids == [0, 1]

    initializer.initialize({0: [1], 1: [2, 3]})

    a_total, a_count = (t[:, 0].tolist() for t in context["a"].kv_cache)
    b_total, b_count = (t[:, 0].tolist() for t in context["b"].kv_cache)
    assert (a_total, a_count) == ([-1, 0, -1, -1], [-1, 0, -1, -1])
    assert (b_total, b_count) == ([-1, -1, 5, 5], [-1, -1, 7, 7])


# @spec PSTATE-PAGE-001
def test_initializer_is_none_without_a_state_group():
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[new_kv_cache_group(["m"], _state_spec())]
    )
    initializer = StatePageInitializer.from_kv_cache_config(
        torch.device("cpu"), kv_cache_config, {}
    )
    assert initializer is None


# State-group layout


def _strided_state_groups():
    """A state group whose layer's two components are views into one
    interleaved buffer, as when components share a page, beside an ordinary
    group the layout must skip."""
    layer = MambaManager.layer_config(_state_spec(), recomputable=False)
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            new_kv_cache_group(["m"], _state_spec()),
            new_kv_cache_group(["s"], layer),
        ]
    )
    buffer = torch.arange(12, dtype=torch.int64).view(4, 3)
    components = [buffer[:, 0:1], buffer[:, 1:2]]
    context = {"s": SimpleNamespace(kv_cache=components)}
    return kv_cache_config, context, buffer, components


# @spec PSTATE-PREP-009
def test_layout_gives_each_components_tensor_dtype_page_shape_and_stride():
    kv_cache_config, context, buffer, components = _strided_state_groups()

    [layout] = get_state_group_layouts(kv_cache_config, context)

    assert layout.group_id == 1
    assert list(layout.layers) == ["s"]
    for component, tensor in zip(layout.layers["s"], components, strict=True):
        assert component.tensor is tensor
        assert component.dtype == torch.int64
        assert component.page_shape == (1,)
        assert component.page_stride == 3


# @spec PSTATE-PREP-009
def test_layout_addresses_a_page_by_block_id():
    kv_cache_config, context, buffer, _ = _strided_state_groups()
    [layout] = get_state_group_layouts(kv_cache_config, context)

    total, count = layout.layers["s"]
    item = buffer.element_size()
    assert total.page(2).data_ptr() == buffer.data_ptr() + 2 * 3 * item
    assert count.page(2).data_ptr() == buffer.data_ptr() + (2 * 3 + 1) * item
    count.page(2).fill_(-1)
    assert buffer[:, 1].tolist() == [1, 4, -1, 10]


# @spec PSTATE-PREP-009
def test_layout_cannot_be_changed_through_the_accessor():
    kv_cache_config, context, _, _ = _strided_state_groups()
    [layout] = get_state_group_layouts(kv_cache_config, context)

    with pytest.raises(dataclasses.FrozenInstanceError):
        layout.group_id = 0  # type: ignore[misc]
    with pytest.raises(TypeError):
        layout.layers["s"] = ()  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        layout.layers["s"][0].tensor = torch.zeros(1)  # type: ignore[misc]


# @spec PSTATE-PREP-009
def test_layout_is_empty_without_a_state_group():
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[new_kv_cache_group(["m"], _state_spec())]
    )
    assert get_state_group_layouts(kv_cache_config, {}) == ()
    assert _bare_model_state().state_group_layouts == ()


class _MinimalModelState(ModelState):
    def prepare_inputs_embeds(self, *args, **kwargs):
        return None

    def prepare_inputs(self, *args, **kwargs):
        return {}

    def prepare_dummy_inputs(self, *args, **kwargs):
        return {}

    def prepare_attn(self, *args, **kwargs):
        return {}


def _bare_model_state() -> ModelState:
    state = _MinimalModelState.__new__(_MinimalModelState)
    state.supports_mm_inputs = False
    return state


# @spec PSTATE-PREP-009
def test_model_state_cannot_replace_its_layout():
    with pytest.raises(AttributeError):
        _bare_model_state().state_group_layouts = ()  # type: ignore[misc]


# @spec PSTATE-PREP-009
def test_profiling_teardown_drops_the_layout_of_the_profiling_cache(monkeypatch):
    """The layout holds the profiling KV cache's views, so the teardown that
    releases that cache drops it too."""
    kv_cache_config, context, _, _ = _strided_state_groups()
    state = _bare_model_state()
    state._state_group_layouts = get_state_group_layouts(kv_cache_config, context)
    runner: Any = GPUModelRunner.__new__(GPUModelRunner)
    runner.compilation_config = SimpleNamespace(static_forward_context={})
    runner.model_state = state
    runner.cache_config = SimpleNamespace(num_gpu_blocks=1)
    runner.kv_caches = []
    runner.attn_groups = []
    runner.kv_cache_config = SimpleNamespace()
    runner.cudagraph_manager = object()
    runner.lora_config = None
    runner.maybe_remove_all_loras = lambda _: None
    monkeypatch.setattr(cudagraph_utils.torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(cudagraph_utils.torch.accelerator, "empty_cache", lambda: None)

    cudagraph_utils._teardown_profiling_state(runner)

    assert state.state_group_layouts == ()


# @spec PSTATE-PREP-005
def test_warmup_initializes_each_groups_pages_from_its_requests_blocks():
    output = SchedulerOutput.make_empty()
    new_reqs: list[Any] = [
        SimpleNamespace(block_ids=([1], [2, 3])),
        SimpleNamespace(block_ids=([4], [5])),
    ]
    output.scheduled_new_reqs = new_reqs
    model_runner = SimpleNamespace(
        state_page_initializer=SimpleNamespace(group_ids=[1])
    )

    warmup._initialize_state_pages(model_runner, output)

    assert output.new_state_block_ids == {1: [2, 3, 5]}
    assert output.new_block_ids_to_zero is None


# @spec PSTATE-PRES-008
@requires_cuda
def test_extensible_kv_cache_growth_keeps_state_pages_and_graphs_valid():
    """A captured graph that updates a held state page stays valid when the
    cache grows: the page keeps its address and contents."""
    if (reason := vmm_unavailable_reason()) is not None:
        pytest.skip(f"VMM unavailable: {reason}")
    num_blocks = 8
    spec = _state_spec()
    layer = MambaManager.layer_config(spec, recomputable=False)
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=16))
    vllm_config.cache_config.kv_cache_layout = KVCacheLayout.BLNHC.name
    config = get_kv_cache_config_from_groups(
        vllm_config,
        [new_kv_cache_group(["state"], layer)],
        available_memory=spec.page_size_bytes * num_blocks,
    )
    kv_cache = ExtensibleKVCache(config, torch.device("cuda"), KVCacheLayout.BLNHC)
    try:
        buf = kv_cache.allocate(kv_cache.size)
        page_size = spec.page_size_bytes
        kv_cache.commit(2)
        state = buf[page_size : 2 * page_size].view(torch.int64)
        ptr = state.data_ptr()
        graph = torch.cuda.CUDAGraph()
        state.add_(1)
        with torch.cuda.graph(graph):
            state.add_(1)
        state.zero_()
        graph.replay()
        torch.accelerator.synchronize()
        assert state.tolist() == [1, 1]

        kv_cache.commit(num_blocks)
        graph.replay()
        torch.accelerator.synchronize()

        assert state.data_ptr() == ptr
        assert state.tolist() == [2, 2]
    finally:
        kv_cache.free()


# Positions


# @spec PSTATE-HIST-004
@requires_cuda
def test_position_offset_shifts_positions_but_not_seq_lens():
    device = torch.device("cuda")
    positions = torch.full((8,), -1, dtype=torch.int64, device=device)
    seq_lens = torch.full((4,), -1, dtype=torch.int32, device=device)
    idx_mapping = torch.tensor([2, 0], dtype=torch.int64, device=device)
    query_start_loc = torch.tensor([0, 2, 3], dtype=torch.int32, device=device)
    num_computed_tokens = torch.tensor([1, 0, 5], dtype=torch.int32, device=device)
    position_offset = torch.tensor([100, 0, 7], dtype=torch.int32, device=device)

    prepare_pos_seq_lens(
        idx_mapping,
        query_start_loc,
        num_computed_tokens,
        positions,
        seq_lens,
        position_offset=position_offset,
    )
    torch.accelerator.synchronize()

    assert positions.tolist() == [12, 13, 101, -1, -1, -1, -1, -1]
    assert seq_lens.tolist() == [7, 2, 0, 0]


# @spec PSTATE-HIST-004
def test_new_request_data_carries_the_position_offset():
    request = create_requests(1)[0]
    request.position_offset = 42

    data = NewRequestData.from_request(request, ([0],), [1, 2, 3])

    assert data.position_offset == 42


# @spec PSTATE-HIST-004
def test_new_request_data_has_no_position_offset_by_default():
    request = create_requests(1)[0]

    data = NewRequestData.from_request(request, ([0],), [1, 2, 3])

    assert data.position_offset == 0


# Per-request failure


# @spec PSTATE-FAIL-001
def test_model_state_reports_no_failures_by_default():
    assert not ModelState.take_failed_requests(SimpleNamespace())


def _model_config(**facts) -> SimpleNamespace:
    """The state facts a runner reads from its model config: `STATE_FACTS`,
    with `facts` overriding them."""
    return SimpleNamespace(**{**STATE_FACTS, **facts})


def _sampling_runner(
    monkeypatch,
    *,
    persistent_state: bool = True,
    facts: dict[str, object] | None = None,
    failed: set[str] | None = None,
    req_ids: tuple[str, ...] = ("failed", "healthy"),
    num_sampled: torch.Tensor | None = None,
):
    """A runner whose `sample_tokens` runs on stubs from sampling on.

    Args:
        monkeypatch: The test's monkeypatch fixture.
        persistent_state: Whether the model is a state model.
        facts: The model config's state facts that override `STATE_FACTS`.
        failed: The ids `take_failed_requests()` returns; None for the default.
        req_ids: The batch's request ids.
        num_sampled: The rows' counts the sampler returns.

    Returns:
        The runner and a record of its step: `events`, the model state's hook
        calls, the status copy and any host synchronize, in order; `outputs`,
        each `AsyncOutput` built, with the counts it would copy; and
        `postprocessed`, the counts `postprocess_sampled` reads.

    """
    record = SimpleNamespace(events=[], outputs=[], postprocessed=None)
    events = record.events

    class FakeAsyncOutput:
        def __init__(self, *, model_runner_output, num_sampled_tokens, **kwargs):
            self.model_runner_output = model_runner_output
            # Cloned on the runner stream: the counts the output copy reads.
            self.num_sampled_tokens = (
                None if num_sampled_tokens is None else num_sampled_tokens.clone()
            )
            self.kwargs = kwargs
            record.outputs.append(self)

        def copy_row_statuses(self):
            events.append("copy_row_statuses")

    class FakeModelState:
        def postprocess_state(self, *args):
            events.append("postprocess_state")

        def take_failed_requests(self):
            events.append("take_failed_requests")
            if failed is None:
                return ModelState.take_failed_requests(self)
            return set(failed)

    def postprocess_sampled(idx_mapping, sampled_tokens, counts, *args):
        if counts is not None:
            record.postprocessed = counts.clone()
        fake_state.postprocess_state()

    fake_state = FakeModelState()
    for module, name in (
        (torch.cuda, "synchronize"),
        (torch.accelerator, "synchronize"),
        (torch.cuda.Event, "synchronize"),
        (torch.cuda.Stream, "synchronize"),
    ):
        if hasattr(module, name):
            monkeypatch.setattr(
                module, name, lambda *args, **kwargs: events.append("synchronize")
            )
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model_config = _model_config(**(facts or {}))
    runner.persistent_state = persistent_state
    runner.eplb = SimpleNamespace(step=lambda **kwargs: None)
    runner.is_last_pp_rank = True
    runner.pcp_manager = None
    runner.pp_handler = None
    runner.speculator = None
    runner.aux_output_connector = None
    runner.num_speculative_steps = 0
    runner.main_stream = None
    runner.output_copy_stream = None
    runner.check_ep_fault = None
    runner.model = SimpleNamespace(compute_logits=None)
    runner.model_state = fake_state
    runner.kv_connector = SimpleNamespace(post_forward=lambda *args, **kwargs: None)
    runner.prompt_logprobs_worker = SimpleNamespace(
        compute_prompt_logprobs=lambda *args: {},
        compute_prompt_token_id_logprobs=lambda *args: {},
    )
    runner.req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=None),
        num_computed_tokens=SimpleNamespace(gpu=None),
        prompt_len=SimpleNamespace(np=None),
    )
    input_batch = SimpleNamespace(
        req_ids=list(req_ids), idx_mapping=None, query_start_loc=None
    )
    runner.execute_model_state = ExecuteModelState(
        input_batch=input_batch,
        attn_metadata=None,
        slot_mappings_by_layer=None,
        hidden_states=object(),
        aux_hidden_states=None,
        dp_sync_state=None,
        finished_req_ids=set(),
        ec_connector_output=None,
        cudagraph_stats=None,
        num_spec_tokens_to_schedule=0,
    )
    num_rejected = None if num_sampled is None else torch.zeros_like(num_sampled)
    sampler_output = SimpleNamespace(sampled_token_ids=None, num_sampled=num_sampled)
    monkeypatch.setattr(
        runner,
        "sample",
        lambda *args: (sampler_output, num_sampled, num_rejected),
        raising=False,
    )
    monkeypatch.setattr(runner, "_get_num_drafted_and_verified", lambda b: (None, None))
    monkeypatch.setattr(runner, "postprocess_sampled", postprocess_sampled)
    monkeypatch.setattr(model_runner_module, "AsyncOutput", FakeAsyncOutput)
    return runner, record


# @spec PSTATE-FAIL-001
@pytest.mark.parametrize(
    ("persistent_state", "reports"),
    [(True, True), (True, False), (False, True)],
    ids=["state_model_reporting", "state_model_default", "ordinary_model"],
)
def test_runner_attaches_failed_ids_after_the_state_postprocesses(
    monkeypatch, persistent_state, reports
):
    """An ordinary model's runner never asks its model state for failures, and
    asking adds no host synchronization."""
    runner, record = _sampling_runner(
        monkeypatch,
        persistent_state=persistent_state,
        failed={"failed"} if reports else None,
    )

    runner.sample_tokens(None)

    outputs = [output.model_runner_output for output in record.outputs]
    if persistent_state:
        assert record.events == ["postprocess_state", "take_failed_requests"]
        if reports:
            assert outputs[0].failed_req_ids == {"failed"}
        else:
            assert not outputs[0].failed_req_ids
    else:
        assert record.events == ["postprocess_state"]
        assert outputs[0].failed_req_ids is None


# Input-driven rows


# @spec PSTATE-ASYNC-012
@requires_cuda
def test_input_driven_post_update_stores_no_sampled_token():
    """Rows that return 0, 1 and 3 tokens, with the rejected counts one logit
    per row gives them, advance only their computed tokens, each by its input's
    length."""
    device = torch.device("cuda")
    idx_mapping = torch.tensor([2, 0, 1], dtype=torch.int64, device=device)
    query_start_loc = torch.tensor([0, 1, 3, 7], dtype=torch.int32, device=device)
    num_sampled = torch.tensor([0, 1, 3], dtype=torch.int32, device=device)
    sampled_tokens = torch.tensor([[7, 8, 9]] * 3, dtype=torch.int64, device=device)
    num_computed_tokens = torch.ones(3, dtype=torch.int32, device=device)
    last_sampled_tokens = torch.full((3, 1), -1, dtype=torch.int64, device=device)
    output_bin_counts = torch.zeros(3, 16, dtype=torch.int32, device=device)
    all_token_ids = torch.arange(24, dtype=torch.int32, device=device).view(3, 8)
    total_len = torch.tensor([2, 3, 5], dtype=torch.int32, device=device)
    kept = (last_sampled_tokens, output_bin_counts, all_token_ids, total_len)
    before = [tensor.clone() for tensor in kept]

    post_update(
        idx_mapping,
        num_computed_tokens,
        last_sampled_tokens,
        output_bin_counts,
        sampled_tokens,
        num_sampled,
        1 - num_sampled,
        query_start_loc,
        all_token_ids,
        total_len,
        input_driven=True,
    )
    torch.accelerator.synchronize()

    assert num_computed_tokens.tolist() == [1 + 2, 1 + 4, 1 + 1]
    for tensor, original in zip(kept, before):
        assert torch.equal(tensor, original)


# @spec PSTATE-FAIL-009
@requires_cuda
def test_runner_copies_row_statuses_after_the_state_postprocesses(monkeypatch):
    """The status copy waits for every write `postprocess_state` makes to the
    flags, and the host never waits for the runner stream."""
    num_sampled = torch.tensor([1, 2], dtype=torch.int32, device="cuda")
    runner, record = _sampling_runner(
        monkeypatch, facts=INPUT_DRIVEN_FACTS, num_sampled=num_sampled
    )

    runner.sample_tokens(None)

    assert record.events.count("copy_row_statuses") == 1
    events = record.events
    assert events.index("copy_row_statuses") > events.index("postprocess_state")
    assert "synchronize" not in events


# @spec PSTATE-FAIL-011
@requires_cuda
def test_runner_zeroes_an_invalid_count_before_the_output_copy(monkeypatch):
    """Counts below 0 and above the row bound are invalid: the output copy and
    `postprocess_sampled` read 0 for them, and the copy gets their flags."""
    num_sampled = torch.tensor(
        [-1, ROW_BOUND + 1, ROW_BOUND - 1], dtype=torch.int32, device="cuda"
    )
    runner, record = _sampling_runner(
        monkeypatch,
        facts=INPUT_DRIVEN_FACTS,
        req_ids=("negative", "over", "valid"),
        num_sampled=num_sampled,
    )

    runner.sample_tokens(None)

    [output] = record.outputs
    assert output.num_sampled_tokens.tolist() == [0, 0, ROW_BOUND - 1]
    assert record.postprocessed.tolist() == [0, 0, ROW_BOUND - 1]
    assert output.kwargs["row_bound_exceeded"].tolist() == [True, True, False]
    assert "synchronize" not in record.events


LAYOUT = [6, 7, 7]
"""A delivery's compacted layout: the frontier token and a two-token input."""


def _audio_feature(identifier: str, data=None) -> MultiModalFeatureSpec:
    return MultiModalFeatureSpec(
        data=data,
        modality="audio",
        identifier=identifier,
        mm_position=PlaceholderRange(offset=1, length=2),
        mm_hash=identifier,
    )


def _delivery(features: list[MultiModalFeatureSpec]) -> SchedulerOutput:
    """A step that delivers `LAYOUT` and `features` to the kept row of the
    input-driven stream "s", whose model ignores positions."""
    cached = CachedRequestData(
        req_ids=["s"],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[1],
        num_output_tokens=[0],
        new_mm_features={"s": features},
        new_prompt_token_ids={"s": list(LAYOUT)},
        new_position_offsets={},
    )
    return dataclasses.replace(
        SchedulerOutput.make_empty(),
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={"s": len(LAYOUT) - 1},
        total_num_scheduled_tokens=len(LAYOUT) - 1,
    )


# @spec PSTATE-INPUT-021
@pytest.mark.cpu_test
def test_worker_resolves_receiver_cache_references_of_a_delivery():
    """A delivered feature the sender knows is cached arrives without data, and
    the worker's receiver cache supplies it, as for a new request."""
    cache = LruKeyReplicatedReceiverCache(_StubModelConfig(mm_processor_cache_gb=1))
    item = MultiModalKwargsItem.dummy(nbytes=64)
    cache.get_and_update_item(item, "audio")
    worker = WorkerWrapperBase()
    worker.mm_receiver_cache = cache
    scheduler_output = _delivery([_audio_feature("audio")])

    worker._apply_mm_cache(scheduler_output)

    [feature] = scheduler_output.scheduled_cached_reqs.new_mm_features["s"]
    assert feature.data is item


class _StopBeforeBatch(Exception):
    """Ends `execute_model` where it starts building the batch, after it has
    applied the step's request updates."""


def _delivery_runner(monkeypatch, events: list[str]) -> GPUModelRunner:
    """A runner that holds the row of the input-driven stream "s" after its
    first input `[5, 6]`, with one feature, and whose `execute_model` stops
    before building the batch.

    Args:
        monkeypatch: The test's monkeypatch fixture.
        events: Receives `update_requests`, every staged-write application and
            every model-state call, in order.

    Returns:
        The runner.

    """

    def recorded(name: str, method=None):
        def call(*args, **kwargs):
            events.append(name)
            return None if method is None else method(*args, **kwargs)

        return call

    class RecordingModelState:
        def __getattr__(self, name: str):
            return recorded(f"model_state.{name}")

    def stop(*args, **kwargs):
        raise _StopBeforeBatch

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model_config = _model_config(
        **INPUT_DRIVEN_FACTS, persistent_state_reads_positions=False
    )
    runner.persistent_state = True
    runner.req_states = RequestState(
        max_num_reqs=2,
        max_model_len=16,
        max_num_batched_tokens=16,
        num_speculative_steps=0,
        vocab_size=16,
        device=torch.device("cuda"),
    )
    runner.req_states.add_request(
        "s", prompt_len=2, all_token_ids=[5, 6], num_computed_tokens=0, max_tokens=1
    )
    runner.req_states.apply_staged_writes()
    runner.encoder_cache = EncoderCache()
    runner.encoder_cache.add_request("s", [_audio_feature("first")])
    runner.model_state = RecordingModelState()
    runner.sampler = SimpleNamespace(
        apply_staged_writes=recorded("sampler.apply_staged_writes")
    )
    runner.block_tables = SimpleNamespace(apply_staged_writes=lambda: None)
    runner.draft_tokens_handler = SimpleNamespace(begin_step=lambda *args: None)
    for name in (
        "pp_handler",
        "pooling_runner",
        "speculator",
        "aux_output_connector",
        "kv_block_zeroer",
        "state_page_initializer",
    ):
        setattr(runner, name, None)
    apply_staged_writes = runner.req_states.apply_staged_writes
    monkeypatch.setattr(
        runner.req_states,
        "apply_staged_writes",
        recorded("req_states.apply_staged_writes", apply_staged_writes),
    )
    monkeypatch.setattr(
        runner, "update_requests", recorded("update_requests", runner.update_requests)
    )
    monkeypatch.setattr(runner, "gather_batch_req_state", stop)
    return runner


# @spec PSTATE-INPUT-021
@requires_cuda
def test_delivery_replaces_the_streams_encoder_cache_features(monkeypatch):
    runner = _delivery_runner(monkeypatch, [])
    delivered = [_audio_feature("second"), _audio_feature("third")]

    with pytest.raises(_StopBeforeBatch):
        runner.execute_model(_delivery(delivered))

    assert runner.encoder_cache.mm_features["s"] == delivered


# @spec PSTATE-INPUT-021 PSTATE-INPUT-022
@requires_cuda
def test_delivery_rewrites_the_kept_row_before_the_forward_pass(monkeypatch):
    """The row holds the layout as a compacted continuation, on the host and,
    once the staged writes are applied, on the device."""
    runner = _delivery_runner(monkeypatch, [])
    states = runner.req_states
    row = states.req_id_to_index["s"]

    with pytest.raises(_StopBeforeBatch):
        runner.execute_model(_delivery([_audio_feature("second")]))
    torch.accelerator.synchronize()

    assert states.prompt_len.np[row] == states.prefill_len.np[row] == len(LAYOUT)
    assert states.num_computed_tokens_np[row] == 1
    assert states.num_computed_prefill_tokens[row] == 1
    assert states.total_len.gpu[row].item() == len(LAYOUT)
    assert states.all_token_ids.gpu[row, : len(LAYOUT)].tolist() == LAYOUT
    assert states.num_computed_tokens.gpu[row].item() == 1


# @spec PSTATE-INPUT-022 PSTATE-INPUT-023
@requires_cuda
def test_delivery_applies_the_staged_writes_once_after_update_requests(
    monkeypatch,
):
    """The model state and the sampler stage nothing for a delivery, and the
    runner makes no model-state call for it."""
    events: list[str] = []
    runner = _delivery_runner(monkeypatch, events)

    with pytest.raises(_StopBeforeBatch):
        runner.execute_model(_delivery([_audio_feature("second")]))

    assert events == ["update_requests", "req_states.apply_staged_writes"]


# Startup and resume preparation


PROFILED_PEAK = 1 << 20
"""The transient peak profiling left in the KV cache's reserved headroom."""

WARMUP_PEAK = 1 << 24
"""The larger transient peak the sizing warmup reaches."""


def _warmup_worker(monkeypatch, *, accepts_synthetic_warmup: bool):
    """A worker whose warmup steps are recorded in `calls`, and whose KV cache
    sizing records the reserved headroom it is given as `("size", bytes)`."""
    calls: list = []
    monkeypatch.setattr(
        gpu_worker, "get_pp_group", lambda: SimpleNamespace(is_last_rank=False)
    )
    monkeypatch.setattr(gpu_worker, "kernel_warmup", lambda worker: None)
    monkeypatch.setattr(gpu_worker, "freeze_gc_heap", lambda: None)
    monkeypatch.setattr(gpu_worker, "maybe_attach_gc_debug_callback", lambda: None)
    monkeypatch.setattr(gpu_worker, "set_random_seed", lambda *args: None)
    monkeypatch.setattr(gpu_worker, "enable_gpu_sync_check", lambda: None)
    monkeypatch.setattr(gpu_worker, "_min_across_ranks", lambda value: value)

    def measure_kv_cache_blocks(kv_cache, *args, **kwargs):
        calls.append(("size", kv_cache.reserved_headroom_bytes))
        return 1

    monkeypatch.setattr(gpu_worker, "measure_kv_cache_blocks", measure_kv_cache_blocks)
    monkeypatch.setattr(
        torch.accelerator, "reset_peak_memory_stats", lambda device: None
    )
    monkeypatch.setattr(
        gpu_worker, "warmup_kernels", lambda *args: calls.append("warmup_kernels")
    )
    monkeypatch.setattr(
        gpu_worker,
        "run_kv_cache_sizing_warmup",
        lambda *args: calls.append("sizing_warmup"),
    )
    kv_cache = SimpleNamespace(
        min_committed_blocks=1,
        reserved_headroom_bytes=PROFILED_PEAK,
        commit=lambda *args, **kwargs: None,
    )

    def record_transient_peak():
        calls.append("record_transient_peak")
        kv_cache.reserved_headroom_bytes = max(
            kv_cache.reserved_headroom_bytes, WARMUP_PEAK
        )

    kv_cache.record_transient_peak = record_transient_peak
    compilation_config = SimpleNamespace(
        mode=gpu_worker.CompilationMode.NONE,
        compilation_time=0.0,
        encoder_compilation_time=0.0,
    )
    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            compilation_config=compilation_config,
            kernel_config=SimpleNamespace(enable_jit_warmup=True),
        ),
        cache_config=SimpleNamespace(
            enable_extensible_kv_cache=True, kv_cache_memory_bytes=None
        ),
        model_config=SimpleNamespace(
            enforce_eager=True,
            seed=0,
            has_persistent_state=True,
            persistent_state_accepts_synthetic_warmup=accepts_synthetic_warmup,
        ),
        parallel_config=SimpleNamespace(data_parallel_index=0),
        scheduler_config=SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        compilation_config=compilation_config,
        device=torch.device("cpu"),
        init_free_memory=0,
        requested_memory=0,
        model_runner=SimpleNamespace(
            is_pooling_model=False,
            maybe_remove_all_loras=lambda lora_config: None,
            lora_config=None,
            _dummy_run=lambda num_tokens, skip_eplb: (None, None),
            _dummy_sampler_run=lambda hidden_states: None,
            model_state=SimpleNamespace(post_warmup=lambda: None),
            extensible_kv_cache=kv_cache,
            block_tables=SimpleNamespace(clear_input_block_tables=lambda: None),
        ),
        _maybe_activate_jit_monitor=lambda: None,
        execute_model=lambda *args, **kwargs: None,
        sample_tokens=lambda *args, **kwargs: None,
    )
    return worker, calls


# @spec PSTATE-PREP-001
def test_worker_skips_both_synthetic_warmups_for_a_model_that_declines_them(
    monkeypatch,
):
    worker, calls = _warmup_worker(monkeypatch, accepts_synthetic_warmup=False)

    gpu_worker.Worker._compile_or_warm_up_model(worker)

    assert "warmup_kernels" not in calls
    assert "sizing_warmup" not in calls


# @spec PSTATE-PREP-001
def test_worker_runs_both_synthetic_warmups_for_a_model_that_accepts_them(
    monkeypatch,
):
    worker, calls = _warmup_worker(monkeypatch, accepts_synthetic_warmup=True)

    gpu_worker.Worker._compile_or_warm_up_model(worker)

    assert {"warmup_kernels", "sizing_warmup"} <= set(calls)


# @spec PSTATE-PREP-002
def test_extensible_kv_cache_is_sized_from_the_profiling_peak_without_warmup(
    monkeypatch,
):
    worker, calls = _warmup_worker(monkeypatch, accepts_synthetic_warmup=False)

    gpu_worker.Worker._compile_or_warm_up_model(worker)

    assert ("size", PROFILED_PEAK) in calls
    assert "record_transient_peak" not in calls


# @spec PSTATE-PREP-002
def test_extensible_kv_cache_keeps_the_warmup_peak_when_warmup_runs(monkeypatch):
    """The control of the test above: with the sizing warmup, the cache is
    sized from the warmup's larger peak."""
    worker, calls = _warmup_worker(monkeypatch, accepts_synthetic_warmup=True)

    gpu_worker.Worker._compile_or_warm_up_model(worker)

    assert ("size", WARMUP_PEAK) in calls


# @spec PSTATE-PREP-004
def test_model_state_prepares_its_workspace_inside_the_profiling_scope(monkeypatch):
    events: list[str] = []

    class Profiled(Exception):
        pass

    @contextlib.contextmanager
    def memory_profiling(*args, **kwargs):
        events.append("enter")
        try:
            yield SimpleNamespace()
        finally:
            events.append("exit")

    def profile_run(*, randomize_inputs=False):
        events.append("profile_run")
        raise Profiled

    worker = SimpleNamespace(
        vllm_config=SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=4),
            speculative_config=None,
        ),
        randomize_dummy_inputs=False,
        cache_config=SimpleNamespace(kv_cache_memory_bytes=None),
        model_runner=SimpleNamespace(
            profile_run=profile_run,
            prepare_execution_memory=lambda: events.append("prepare"),
            model_memory_usage=0,
        ),
        init_snapshot=SimpleNamespace(free_memory=2),
        _scoped_allocator_max_split=lambda **kwargs: contextlib.nullcontext(),
    )
    monkeypatch.setattr(gpu_worker, "maybe_apply_startup_plan", lambda _: None)
    monkeypatch.setattr(gpu_worker, "memory_profiling", memory_profiling)

    with pytest.raises(Profiled):
        gpu_worker.Worker.determine_available_memory(worker)

    assert events == ["enter", "prepare", "profile_run", "exit"]


def _recording_model_state(events: list[tuple]):
    return SimpleNamespace(
        supports_mm_inputs=False,
        needs_cudagraph_capture=lambda: True,
        clear_cudagraphs=lambda: events.append(("clear",)),
        capture_cudagraphs=lambda *, graph_pool, stream, profile_only: events.append(
            ("capture", profile_only)
        ),
        capture_inner_cudagraphs=lambda *args: None,
    )


@contextlib.contextmanager
def _fake_graph_capture(device):
    yield SimpleNamespace(stream=None)


# @spec PSTATE-PREP-006
def test_runner_clears_then_recaptures_serving_graphs_of_the_model_state(
    monkeypatch,
):
    events: list[tuple] = []
    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.model_config = SimpleNamespace(enforce_eager=False)
    runner.model_state = _recording_model_state(events)
    runner.device = torch.device("cpu")
    monkeypatch.setattr(model_runner_module, "graph_capture", _fake_graph_capture)

    runner.recapture_model_state_graphs()

    assert events == [("clear",), ("capture", False)]


# @spec PSTATE-PREP-006
def test_serving_capture_does_not_clear_the_model_state_graphs(monkeypatch):
    events: list[tuple] = []
    runner = _make_capture_runner(monkeypatch, captured=False)
    runner.model_state = _recording_model_state(events)
    runner.device = torch.device("cpu")
    monkeypatch.setattr(model_runner_module, "graph_capture", _fake_graph_capture)
    monkeypatch.setattr(
        model_runner_module, "freeze_gc_for_cudagraph_capture", contextlib.nullcontext
    )
    monkeypatch.setattr(model_runner_module, "lock_workspace", lambda: None)
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(
        torch.accelerator, "get_memory_info", lambda: (1 << 30, 1 << 30)
    )

    runner.capture_model()

    assert events == [("capture", False)]


def _empty_state_scheduler(monkeypatch):
    """A real scheduler of a state model that holds no request."""
    declare_state_facts(monkeypatch)
    spec = MambaSpec(
        block_size=16,
        shapes=((1,),),
        dtypes=(torch.int64,),
        mamba_type=MambaAttentionBackendEnum.PERSISTENT_STATE,
    )
    return create_scheduler(
        max_model_len=64,
        block_size=16,
        # @spec PSTATE-DECL-016: the declared facts include no chunked prefill.
        enable_chunked_prefill=False,
        kv_cache_layer_config=MambaManager.layer_config(spec, recomputable=False),
    )


def _waking_core(monkeypatch, *, fully_awake: bool, was_sleeping: bool = True):
    """A core whose executor is asleep at level 1 or above when `was_sleeping`
    and, after a wake, asleep still unless `fully_awake`."""
    calls: list[str] = []
    core = _pausable_engine_core_proc()
    core.scheduler = _empty_state_scheduler(monkeypatch)
    core.model_executor.is_sleeping = was_sleeping

    def wake_up(tags):
        calls.append("wake_up")
        core.model_executor.is_sleeping = not fully_awake

    core.model_executor.wake_up.side_effect = wake_up
    core.model_executor.collective_rpc.side_effect = lambda method, *args, **kwargs: (
        calls.append(method)
    )
    monkeypatch.setattr(core, "_set_kv_connector_handshake_metadata", MagicMock())
    monkeypatch.setattr(
        core, "resume_scheduler", MagicMock(side_effect=lambda: calls.append("resume"))
    )
    return core, calls


# @spec PSTATE-PREP-006
def test_full_wake_recaptures_before_scheduling_resumes(monkeypatch):
    core, calls = _waking_core(monkeypatch, fully_awake=True)

    EngineCore.wake_up(core)

    assert calls == ["wake_up", "recapture_model_state_graphs", "resume"]


# @spec PSTATE-PREP-006
def test_partial_wake_does_not_recapture(monkeypatch):
    core, calls = _waking_core(monkeypatch, fully_awake=False)

    EngineCore.wake_up(core, ["weights"])

    assert calls == ["wake_up"]


# @spec PSTATE-PREP-006
def test_light_wake_keeps_captured_graphs(monkeypatch):
    core, calls = _waking_core(monkeypatch, fully_awake=True, was_sleeping=False)

    EngineCore.wake_up(core, ["scheduling"])

    assert calls == ["resume"]


# @spec PSTATE-PREP-006
@pytest.mark.parametrize("tags", [None, ["weights", "kv_cache"]])
def test_wake_of_an_awake_executor_does_not_recapture(monkeypatch, tags):
    """After a level-0 sleep, or a repeated wake, nothing was remapped."""
    core, calls = _waking_core(monkeypatch, fully_awake=True, was_sleeping=False)

    EngineCore.wake_up(core, tags)

    assert calls == ["wake_up", "resume"]


# @spec PSTATE-PREP-006
def test_checkpoint_restore_recaptures_after_the_kv_cache_wakes(monkeypatch):
    core = _pausable_engine_core_proc()
    core.scheduler = _empty_state_scheduler(monkeypatch)
    core.vllm_config = MagicMock()
    core.model_executor.is_sleeping = False
    monkeypatch.setattr(core, "_reset_caches", MagicMock())
    core.reject_new_requests = False
    assert core.checkpoint_prepare("wait") is None
    core.model_executor.reset_mock()
    # Preparing released the KV cache; the restore's wake maps it again.
    core.model_executor.is_sleeping = True
    core.model_executor.wake_up.side_effect = lambda tags: setattr(
        core.model_executor, "is_sleeping", False
    )

    core.checkpoint_restore()

    assert _executor_calls(core) == [
        "checkpoint_restore",
        "wake_up",
        "recapture_model_state_graphs",
    ]


# Bounded history


SHARED_OBJECT_MODULES = ("vllm.config", "vllm.tokenizers", "transformers", "tokenizers")
"""Objects every request shares, which a walk stops at: they are not a
request's retained history, and they reach the rest of the engine."""


def retained_bytes(*roots, exclude=()) -> int:
    """Host bytes reachable from `roots`, not through `exclude`: `sys.getsizeof`
    of every object, plus the whole backing storage of each tensor and NumPy
    array once, deduplicated by address, so a small view that keeps a large
    buffer alive counts the buffer. The walk stops at classes, modules,
    functions and the shared config and tokenizer objects."""
    seen: set[int] = {id(obj) for obj in exclude}
    storages: dict[int, int] = {}
    total = 0
    stack = list(roots)
    skipped = (
        type,
        types.ModuleType,
        types.FunctionType,
        types.BuiltinFunctionType,
        types.MethodType,
    )
    while stack:
        obj = stack.pop()
        if (
            id(obj) in seen
            or isinstance(obj, skipped)
            or type(obj).__module__.startswith(SHARED_OBJECT_MODULES)
        ):
            continue
        seen.add(id(obj))
        total += sys.getsizeof(obj)
        if isinstance(obj, torch.Tensor):
            storage = obj.untyped_storage()
            storages[storage.data_ptr()] = storage.nbytes()
        elif isinstance(obj, np.ndarray):
            base = obj
            while isinstance(base.base, np.ndarray):
                base = base.base
            address = base.__array_interface__["data"][0]
            storages[address] = max(storages.get(address, 0), base.nbytes)
        stack.extend(gc.get_referents(obj))
    return total + sum(storages.values())


NUM_TURNS = 10_000
"""Turns each stream runs, as the design asks; a leak of one token a turn
grows a structure by tens of kilobytes over them."""
MEASURE_EVERY = 1
"""Turns between two walks of the retained structures: every turn, so a
structure that holds more for a few turns is seen."""
WARMUP_SAMPLES = 32
"""Walks skipped before the reference window, while queues and the detokenizer
tail first fill."""
WINDOW = 24
"""Walks in the reference window: one full cycle of the input and output
lengths, straight after the queues fill, so a structure that grows for a while
and then levels off exceeds it."""
SLACK = 1024
"""Bytes a structure may exceed its reference-window size by: the allocated
capacity of a container holding the same content varies by up to one deque
block (64 slots). A leak of one token a turn passes it within a few hundred
turns."""
EARLY_ALLOWANCE = 8 * SLACK
"""Bytes a structure may exceed its first walk by before its reference window
ends: the first turns fill the detokenizer tail and vary the input and output
lengths, each a few hundred bytes at most."""
MAX_INPUT = 24
MAX_OUTPUT = 8
MAX_PENDING = 8
"""The default `max_pending_stream_inputs`: the inputs pending, and the turns
undelivered, that the credits allow."""


def _input_len(turn: int) -> int:
    return 1 + turn * 7 % MAX_INPUT


def _output_len(turn: int) -> int:
    return 1 + turn * 3 % MAX_OUTPUT


def _check_bounded(sizes: dict[str, list[int]]) -> None:
    """No walk after the reference window exceeds that window's largest size
    by more than `SLACK`: a structure's size depends on its bounded content,
    never on the number of turns."""
    for name, structure_sizes in sizes.items():
        reference = max(structure_sizes[WARMUP_SAMPLES : WARMUP_SAMPLES + WINDOW])
        # Nor may any walk up to the window's end outgrow the first walk, taken
        # with the queues already full, by more than the content allowance, so
        # a structure that grows early and then shrinks or levels off fails.
        early = max(structure_sizes[: WARMUP_SAMPLES + WINDOW])
        assert early <= structure_sizes[0] + EARLY_ALLOWANCE, (
            f"{name} retained {early} bytes before its reference window ended, "
            f"over {structure_sizes[0]} bytes at its first walk plus "
            f"{EARLY_ALLOWANCE}"
        )
        later = structure_sizes[WARMUP_SAMPLES + WINDOW :]
        assert later, f"{name} has no walk after its reference window"
        worst = max(later)
        assert worst <= reference + SLACK, (
            f"{name} retained {worst} bytes, over {reference} bytes in its "
            f"reference window plus {SLACK}, by walk {later.index(worst)} of "
            f"{len(later)}"
        )


def _measured(turn: int) -> bool:
    return turn % MEASURE_EVERY == MEASURE_EVERY - 1


# @spec PSTATE-HIST-008 PSTATE-HIST-009
@pytest.mark.cpu_test
@pytest.mark.parametrize("backing", ["tensor", "array"])
def test_retained_bytes_counts_the_whole_buffer_behind_a_view(backing):
    if backing == "tensor":
        view = torch.zeros(1 << 16, dtype=torch.uint8)[:8]
    else:
        view = np.zeros(1 << 16, dtype=np.uint8)[:8]

    assert retained_bytes(view) >= 1 << 16


# @spec PSTATE-HIST-008 PSTATE-HIST-009
@pytest.mark.cpu_test
@pytest.mark.parametrize("leak", ["growing_buffer", "one_token_a_turn"])
def test_bound_check_detects_a_planted_leak(leak):
    """A one-element view of a buffer that grows each turn, which a shallow
    size would miss, and a history that keeps one more token each turn."""
    kept: list = []
    sizes = []
    for turn in range(NUM_TURNS):
        if leak == "growing_buffer":
            kept[:] = [torch.zeros(64 * (turn + 1), dtype=torch.uint8)[:1]]
        else:
            kept.append(turn)
        if _measured(turn):
            sizes.append(retained_bytes(kept))

    with pytest.raises(AssertionError, match="retained"):
        _check_bounded({"planted": sizes})


# @spec PSTATE-HIST-008 PSTATE-HIST-009
@pytest.mark.cpu_test
def test_bound_check_detects_early_growth_that_is_later_released():
    """A view whose backing buffer grows 8 KiB a turn through the first cycle
    and is released afterwards."""
    sizes = []
    for turn in range(NUM_TURNS):
        held = 8192 * (turn + 1) if turn < WINDOW else 0
        backing = torch.zeros(held + 1, dtype=torch.uint8)
        sizes.append(retained_bytes([backing[:1]]))

    with pytest.raises(AssertionError, match="before its reference window"):
        _check_bounded({"planted": sizes})


def _chunk(prompt: list[int]) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id="stream",
        prompt_token_ids=prompt,
        mm_features=None,
        sampling_params=SamplingParams(output_kind=RequestOutputKind.DELTA),
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        resumable=True,
        external_req_id="stream-ext",
    )


# @spec PSTATE-HIST-009
@pytest.mark.cpu_test
def test_output_processor_history_stays_bounded_over_many_turns():
    """With a real tokenizer, so the detokenizer's tail is measured too. The
    input queue is held at the credit bound, as a client that sends ahead of
    the engine keeps it, and the client reads only when the credit bound of
    undelivered turns has piled up."""
    tokenizer = get_tokenizer("facebook/opt-125m")
    processor = OutputProcessor(tokenizer, log_stats=False, persistent_state=True)
    queue = StreamingInputOutputCollector(RequestOutputKind.DELTA, "stream")
    processor.add_request(_chunk([1] * _input_len(0)), None, queue=queue)
    for turn in range(1, MAX_PENDING + 1):
        processor.add_request(_chunk([2] * _input_len(turn)), None)
    sizes: dict[str, list[int]] = {
        "request state": [],
        "input queue": [],
        "output backlog": [],
    }
    for turn in range(NUM_TURNS):
        processor.process_outputs(
            [
                EngineCoreOutput(
                    request_id="stream",
                    new_token_ids=[3] * _output_len(turn),
                    finish_reason=FinishReason.STOP,
                )
            ]
        )
        processor.add_request(_chunk([2] * _input_len(turn + MAX_PENDING + 1)), None)
        state = processor.request_states["stream"]
        assert len(state.input_chunk_queue) == MAX_PENDING
        # Every turn, in tokens: one input's prompt, never the history.
        assert len(state.prompt_token_ids or ()) <= MAX_INPUT
        if _measured(turn):
            sizes["request state"].append(
                retained_bytes(state, exclude=(state.queue, state.input_chunk_queue))
            )
            sizes["input queue"].append(retained_bytes(state.input_chunk_queue))
            sizes["output backlog"].append(retained_bytes(queue))
        if turn % MAX_PENDING == MAX_PENDING - 1:
            delivered = 0
            while queue.get_nowait() is not None:
                delivered += 1
            assert delivered == MAX_PENDING

    _check_bounded(sizes)


def _stream_input(turn: int) -> Request:
    params = SamplingParams(max_tokens=64, output_kind=RequestOutputKind.DELTA)
    (request,) = create_requests(
        1,
        num_tokens=_input_len(turn),
        req_ids=["stream"],
        block_size=512,
        sampling_params=params,
    )
    request.resumable = True
    request.continuation = turn > 0
    return request


# @spec PSTATE-HIST-008
@pytest.mark.cpu_test
def test_scheduler_request_history_stays_bounded_over_many_turns(monkeypatch):
    """A stream of a model that ignores positions keeps one frontier token and
    one input in its request and in what the scheduler re-sends, however many
    turns it has run, with the credit bound of inputs queued behind it."""
    declare_state_facts(monkeypatch, persistent_state_reads_positions=False)
    spec = MambaSpec(
        block_size=512,
        shapes=((1,),),
        dtypes=(torch.int64,),
        mamba_type=MambaAttentionBackendEnum.PERSISTENT_STATE,
    )
    scheduler = create_scheduler(
        max_num_seqs=1,
        max_model_len=512,
        block_size=512,
        num_blocks=3,
        enable_chunked_prefill=False,
        kv_cache_layer_config=MambaManager.layer_config(spec, recomputable=False),
    )
    for turn in range(MAX_PENDING + 1):
        scheduler.add_request(_stream_input(turn))
    request = scheduler.requests["stream"]
    sizes: dict[str, list[int]] = {
        "request": [],
        "re-sent history": [],
        "input queue": [],
    }
    for turn in range(NUM_TURNS):
        measured = _measured(turn)
        resent = 0
        for step in range(_output_len(turn)):
            output = scheduler.schedule()
            if step == 0 and measured:
                resent = retained_bytes(
                    output.scheduled_new_reqs, output.scheduled_cached_reqs
                )
            token = EOS_TOKEN_ID if step == _output_len(turn) - 1 else 7
            scheduler.update_from_output(
                output,
                ModelRunnerOutput(req_ids=["stream"], sampled_token_ids=[[token]]),
            )
        scheduler.add_request(_stream_input(turn + MAX_PENDING + 1))
        assert len(request.streaming_queue) == MAX_PENDING
        # Every turn, in tokens: the frontier, one input and one turn's output.
        assert len(request.prompt_token_ids) <= 1 + MAX_INPUT
        assert len(request.all_token_ids) <= 1 + MAX_INPUT + MAX_OUTPUT
        assert len(request.block_hashes) <= 1
        if not measured:
            continue
        sizes["request"].append(
            retained_bytes(request, exclude=(request.streaming_queue,))
        )
        sizes["re-sent history"].append(resent)
        sizes["input queue"].append(retained_bytes(request.streaming_queue))

    _check_bounded(sizes)


def _row_len(turn: int) -> int:
    return turn % (ROW_BOUND + 1)


# @spec PSTATE-HIST-009
@pytest.mark.cpu_test
def test_output_processor_history_stays_bounded_over_many_inputs():
    """The input-driven variant of the turn test above: each input ends with
    its row's completion report, of 1 to `ROW_BOUND` tokens."""
    mode = {"persistent_state_stream_mode": "input_driven"}
    tokenizer = get_tokenizer("facebook/opt-125m")
    processor = OutputProcessor(
        tokenizer, log_stats=False, persistent_state=True, **mode
    )
    queue = StreamingInputOutputCollector(RequestOutputKind.DELTA, "stream", **mode)
    processor.add_request(_chunk([1] * _input_len(0)), None, queue=queue)
    for turn in range(1, MAX_PENDING + 1):
        processor.add_request(_chunk([2] * _input_len(turn)), None)
    sizes: dict[str, list[int]] = {
        "request state": [],
        "input queue": [],
        "output backlog": [],
    }
    for turn in range(NUM_TURNS):
        processor.process_outputs(
            [
                EngineCoreOutput(
                    request_id="stream",
                    new_token_ids=[3] * (1 + turn % ROW_BOUND),
                    finish_reason=FinishReason.INPUT_COMPLETE,
                )
            ]
        )
        processor.add_request(_chunk([2] * _input_len(turn + MAX_PENDING + 1)), None)
        state = processor.request_states["stream"]
        assert len(state.input_chunk_queue) == MAX_PENDING
        assert len(state.prompt_token_ids or ()) <= MAX_INPUT
        if _measured(turn):
            sizes["request state"].append(
                retained_bytes(state, exclude=(state.queue, state.input_chunk_queue))
            )
            sizes["input queue"].append(retained_bytes(state.input_chunk_queue))
            sizes["output backlog"].append(retained_bytes(queue))
        if turn % MAX_PENDING == MAX_PENDING - 1:
            delivered = 0
            while queue.get_nowait() is not None:
                delivered += 1
            assert delivered == MAX_PENDING

    _check_bounded(sizes)


# @spec PSTATE-HIST-008 PSTATE-HIST-012 PSTATE-HIST-013
@pytest.mark.cpu_test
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
