# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for EngineCoreSentinel fault handling."""

from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.v1.core.test_persistent_state_scheduler import make_scheduler
from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import ParallelConfig
from vllm.config.fault_tolerance import FaultToleranceConfig
from vllm.distributed.kv_transfer.kv_connector.utils import KVConnectorOutput
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.fault_tolerance.engine_core_sentinel import EngineCoreSentinel
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus


def _model_output(kv_connector_output: KVConnectorOutput | None) -> ModelRunnerOutput:
    output = ModelRunnerOutput(req_ids=[])
    output.kv_connector_output = kv_connector_output
    return output


def _done_future(result=None, exception=None) -> Future:
    future: Future = Future()
    if exception is not None:
        future.set_exception(exception)
    else:
        future.set_result(result)
    return future


def _make_sentinel(batch_queue: deque) -> tuple[EngineCoreSentinel, MagicMock]:
    scheduler = MagicMock()
    sentinel = EngineCoreSentinel.__new__(EngineCoreSentinel)
    sentinel.engine = SimpleNamespace(
        batch_queue=batch_queue, scheduler=scheduler, deferred_step=None
    )
    return sentinel, scheduler


def test_drain_batch_queue_surfaces_kv_connector_output():
    """Pre-fault KV output must reach the scheduler, not be lost on clear."""
    kv_output = KVConnectorOutput(finished_sending={"req1"})
    batch_queue = deque([(_done_future(_model_output(kv_output)), None, None)])
    sentinel, scheduler = _make_sentinel(batch_queue)

    sentinel._drain_batch_queue()

    assert not batch_queue
    scheduler.update_from_output.assert_called_once()
    sched_output, model_output = scheduler.update_from_output.call_args[0]
    assert isinstance(sched_output, SchedulerOutput)
    assert sched_output.num_scheduled_tokens == {}
    assert model_output.kv_connector_output is kv_output


def test_drain_batch_queue_drops_failures_and_empty_outputs():
    """Failed futures and empty KV outputs are dropped without scheduler calls."""
    batch_queue = deque(
        [
            (_done_future(exception=RuntimeError("boom")), None, None),
            (_done_future(_model_output(None)), None, None),
            (_done_future(_model_output(KVConnectorOutput())), None, None),
        ]
    )
    sentinel, scheduler = _make_sentinel(batch_queue)

    sentinel._drain_batch_queue()

    assert not batch_queue
    scheduler.update_from_output.assert_not_called()


def test_drain_batch_queue_clears_deferred_step():
    """A step deferred before the fault would block all further scheduling."""
    sentinel, _ = _make_sentinel(deque())
    sentinel.engine.deferred_step = (SchedulerOutput.make_empty(), Future())

    sentinel._drain_batch_queue()

    assert sentinel.engine.deferred_step is None


def _recovering_sentinel(
    scheduler, policy: str, batch_queue: deque
) -> EngineCoreSentinel:
    """A sentinel over a mock engine of `scheduler` whose recovery runs under
    `request_failure_policy=policy`."""
    engine = MagicMock(
        engine_index=0,
        scheduler=scheduler,
        batch_queue=batch_queue,
        deferred_step=None,
    )
    engine.model_executor.is_failed = False
    engine.model_executor.collective_rpc.return_value = []
    parallel_config = ParallelConfig()
    parallel_config.fault_tolerance_config = FaultToleranceConfig(
        request_failure_policy=policy
    )
    return EngineCoreSentinel(engine, parallel_config)


def test_recovery_discards_the_rows_in_flight_of_a_freed_state_request(
    monkeypatch,
):
    """Under async scheduling, a state request aborted with a row in flight
    leaves that row to be skipped. Recovery discards the row, so a later
    request with the same id receives the tokens of its own first row."""
    scheduler = make_scheduler(monkeypatch, async_scheduling=True)
    (old,) = create_requests(num_requests=1, max_tokens=20, req_ids=["r"])
    scheduler.add_request(old)
    scheduler.schedule()
    scheduler.finish_requests("r", RequestStatus.FINISHED_ABORTED)
    sentinel = _recovering_sentinel(scheduler, "fail", deque())

    sentinel.on_fault(RuntimeError("step failed"))

    (new,) = create_requests(num_requests=1, max_tokens=20, req_ids=["r"])
    scheduler.add_request(new)
    step = scheduler.schedule()
    outputs = scheduler.update_from_output(
        step, ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[[7]])
    )
    [output] = outputs[0].outputs
    assert (output.request_id, output.new_token_ids) == ("r", [7])


@pytest.mark.parametrize(
    ("policy", "aborted_before_fault"),
    [("fail", False), ("fail", True), ("recompute", True)],
)
def test_recovery_discards_in_flight_rows_of_a_request_a_connector_holds(
    monkeypatch, policy, aborted_before_fault
):
    """Recovery discards the steps in flight, so a finished request whose
    blocks a KV connector still holds waits for none of their rows: its later
    free records none, and a request that reuses its id gets its own output."""
    scheduler = create_scheduler(async_scheduling=True, use_kv_connector=True)
    monkeypatch.setattr(
        scheduler.connector, "request_finished", lambda request, block_ids: (True, None)
    )
    (old,) = create_requests(num_requests=1, max_tokens=20, req_ids=["r"])
    scheduler.add_request(old)
    in_flight = [scheduler.schedule(), scheduler.schedule()]
    assert all("r" in output.num_scheduled_tokens for output in in_flight)
    if aborted_before_fault:
        scheduler.finish_requests("r", RequestStatus.FINISHED_ABORTED)
    sent = KVConnectorOutput(finished_sending={"r"})
    sentinel = _recovering_sentinel(
        scheduler, policy, deque([(_done_future(_model_output(sent)), None, None)])
    )

    sentinel.on_fault(RuntimeError("step failed"))
    assert old.status == RequestStatus.FINISHED_ABORTED
    if policy == "recompute":
        assert (old.num_in_flight_tokens, old.num_stale_output_tokens) == (0, 0)
    sentinel._drain_batch_queue()
    assert "r" not in scheduler.requests
    assert not scheduler.freed_in_flight_tokens

    (new,) = create_requests(num_requests=1, max_tokens=20, req_ids=["r"])
    scheduler.add_request(new)
    step = scheduler.schedule()
    outputs = scheduler.update_from_output(
        step, ModelRunnerOutput(req_ids=["r"], sampled_token_ids=[[7]])
    )
    [output] = outputs[0].outputs
    assert (output.request_id, output.new_token_ids) == ("r", [7])
    assert new.num_in_flight_tokens == 0
