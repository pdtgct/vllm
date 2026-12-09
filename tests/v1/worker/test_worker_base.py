# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
from types import SimpleNamespace

import pytest

from tests.multimodal.test_cache import _StubModelConfig
from vllm.multimodal.cache import LruKeyReplicatedReceiverCache
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.worker import worker_base
from vllm.v1.worker.worker_base import WorkerBase, WorkerWrapperBase

pytestmark = pytest.mark.skip_global_cleanup


class ExtensionA:
    events: list[str]

    def init_worker_extension(self):
        self.events.append("init-a")

    def destroy_worker_extension(self):
        self.events.append("destroy-a")


class ExtensionB: ...


class FailingExtension:
    def destroy_worker_extension(self):
        raise RuntimeError("destroy failed")


@pytest.fixture
def make_wrapper(monkeypatch):
    # Fresh worker class per test, since extension injection mutates its bases.
    class Worker(WorkerBase):
        def __init__(self, **_kwargs):
            self.events: list[str] = []

        def init_device(self):
            self.events.append("device")

        def shutdown(self):
            self.events.append("shutdown")

    classes = {
        cls.__name__: cls for cls in (Worker, ExtensionA, ExtensionB, FailingExtension)
    }
    monkeypatch.setattr(worker_base, "resolve_obj_by_qualname", classes.__getitem__)
    monkeypatch.setattr(
        worker_base,
        "worker_receiver_cache_from_config",
        lambda *_args, **_kwargs: None,
    )

    def make(extension: str) -> WorkerWrapperBase:
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                worker_cls="Worker", worker_extension_cls=extension
            ),
            enable_trace_function_call_for_thread=lambda: None,
        )
        wrapper = WorkerWrapperBase()
        wrapper.init_worker([{"vllm_config": config}])
        wrapper.init_device()
        return wrapper

    return make


def test_worker_extension_hooks_follow_configured_class(make_wrapper):
    for extension, expected in (
        ("ExtensionA", ["device", "init-a", "destroy-a", "shutdown"]),
        ("ExtensionB", ["device", "shutdown"]),
        ("ExtensionA", ["device", "init-a", "destroy-a", "shutdown"]),
    ):
        wrapper = make_wrapper(extension)
        wrapper.shutdown()
        assert wrapper.worker.events == expected


def test_failing_destroy_hook_is_logged_not_raised(make_wrapper, caplog_vllm):
    wrapper = make_wrapper("FailingExtension")
    wrapper.shutdown()
    assert wrapper.worker.events == ["device", "shutdown"]
    assert "Worker extension destroy hook failed" in caplog_vllm.text


# @spec PSTATE-INPUT-021
@pytest.mark.cpu_test
def test_worker_resolves_receiver_cache_references_of_a_delivery():
    """A delivered feature the sender knows is cached arrives without data, and
    the worker's receiver cache supplies it, as for a new request. The step
    delivers the layout `[6, 7, 7]` (the frontier token and a two-token input)
    and the feature to the kept row of the input-driven stream "s"."""
    cache = LruKeyReplicatedReceiverCache(_StubModelConfig(mm_processor_cache_gb=1))
    item = MultiModalKwargsItem.dummy(nbytes=64)
    cache.get_and_update_item(item, "audio")
    worker = WorkerWrapperBase()
    worker.mm_receiver_cache = cache
    feature = MultiModalFeatureSpec(
        data=None,
        modality="audio",
        identifier="audio",
        mm_position=PlaceholderRange(offset=1, length=2),
        mm_hash="audio",
    )
    cached = CachedRequestData(
        req_ids=["s"],
        new_token_ids=[[]],
        new_block_ids=[None],
        num_computed_tokens=[1],
        num_output_tokens=[0],
        new_mm_features={"s": [feature]},
        new_prompt_token_ids={"s": [6, 7, 7]},
        new_position_offsets={},
    )
    scheduler_output = dataclasses.replace(
        SchedulerOutput.make_empty(),
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={"s": 2},
        total_num_scheduled_tokens=2,
    )

    worker._apply_mm_cache(scheduler_output)

    [delivered] = scheduler_output.scheduled_cached_reqs.new_mm_features["s"]
    assert delivered.data is item
