# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`CachedRequestData` pickles stream rows as one tensor per group.

The scheduler sends each input-driven stream's delivered feature to the
workers in `CachedRequestData.new_mm_features`. Pickling packs the features'
tensors into one stacked tensor per (key, shape, dtype); the worker must get
back exactly what the scheduler sent, as tensors it may keep.
"""

import copy
import io
import pickle
from unittest import mock

import pytest
import torch

from vllm.distributed.device_communicators import shm_broadcast, shm_tensor_arena
from vllm.distributed.device_communicators.shm_broadcast import (
    MessageQueue,
    _reduce_tensor,
)
from vllm.distributed.device_communicators.shm_tensor_arena import (
    ShmTensorArena,
    _ArenaPickler,
)
from vllm.multimodal.feature_packing import pack_mm_features
from vllm.multimodal.inputs import (
    MultiModalBatchedField,
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalFlatField,
    MultiModalKwargsItem,
    MultiModalSharedField,
    PlaceholderRange,
)
from vllm.v1.core.sched.output import CachedRequestData


class _SubItem(MultiModalKwargsItem):
    pass


class _SubElem(MultiModalFieldElem):
    pass


def _feature(
    i: int,
    data: dict[str, torch.Tensor] | None,
    field=None,
    is_embed: torch.Tensor | None = None,
) -> MultiModalFeatureSpec:
    field = field or MultiModalBatchedField(keep_on_cpu=True)
    item = (
        None
        if data is None
        else MultiModalKwargsItem(
            {k: MultiModalFieldElem(data=v, field=field) for k, v in data.items()}
        )
    )
    return MultiModalFeatureSpec(
        data=item,
        modality="audio",
        identifier=f"id-{i}",
        mm_position=PlaceholderRange(offset=i, length=1, is_embed=is_embed),
        mm_hash=f"hash-{i}",
    )


def _cached(new_mm_features) -> CachedRequestData:
    req_ids = list(new_mm_features)
    return CachedRequestData(
        req_ids=req_ids,
        new_token_ids=[[7, 8] for _ in req_ids],
        new_block_ids=[([1, 2],) for _ in req_ids],
        num_computed_tokens=[3 for _ in req_ids],
        num_output_tokens=[1 for _ in req_ids],
        new_mm_features=new_mm_features,
        new_prompt_token_ids={r: [5, 6] for r in req_ids},
        new_position_offsets={r: 4 for r in req_ids},
    )


def _assert_same_features(got, sent) -> None:
    assert list(got) == list(sent)
    for req_id in sent:
        assert len(got[req_id]) == len(sent[req_id])
        for g, s in zip(got[req_id], sent[req_id]):
            assert type(g) is type(s)
            assert (g.modality, g.identifier, g.mm_hash) == (
                s.modality,
                s.identifier,
                s.mm_hash,
            )
            assert (g.mm_position.offset, g.mm_position.length) == (
                s.mm_position.offset,
                s.mm_position.length,
            )
            if s.mm_position.is_embed is None:
                assert g.mm_position.is_embed is None
            else:
                assert torch.equal(g.mm_position.is_embed, s.mm_position.is_embed)
            if s.data is None:
                assert g.data is None
                continue
            assert type(g.data) is type(s.data)
            assert list(g.data) == list(s.data)
            for key in s.data:
                ge, se = g.data[key], s.data[key]
                # `MultiModalFieldElem.__eq__` compares only the field's type.
                assert ge.field == se.field
                assert type(ge.data) is type(se.data)
                if isinstance(se.data, list):
                    assert all(
                        torch.equal(a, b) for a, b in zip(ge.data, se.data, strict=True)
                    )
                    continue
                if se.data.is_nested:
                    assert all(
                        torch.equal(a, b)
                        for a, b in zip(ge.data.unbind(), se.data.unbind())
                    )
                    continue
                assert ge.data.dtype == se.data.dtype
                assert ge.data.shape == se.data.shape
                assert torch.equal(ge.data, se.data)


def _stream_rows(n: int, width: int = 2567, prefix: str = "r") -> dict[str, list]:
    return {
        f"{prefix}{i}": [_feature(i, {"rows": torch.full((1, width), float(i))})]
        for i in range(n)
    }


def _dumps(obj) -> tuple[bytes, list]:
    buffers = []

    def callback(buf: pickle.PickleBuffer) -> bool:
        raw = buf.raw()
        if raw.nbytes < 1024 * 1024:
            return True
        buffers.append(raw)
        return False

    bio = io.BytesIO()
    pickler = pickle.Pickler(
        bio, protocol=pickle.HIGHEST_PROTOCOL, buffer_callback=callback
    )
    pickler.dispatch_table = {torch.Tensor: _reduce_tensor}
    pickler.dump(obj)
    return bio.getvalue(), buffers


def _roundtrip(obj):
    data, buffers = _dumps(obj)
    return pickle.loads(data, buffers=buffers)


def test_mixed_features_roundtrip_unchanged():
    """Stacked rows of two shapes and two dtypes, and every feature that must
    take today's path, arrive equal and in order, with every other field."""
    flat = MultiModalFlatField(slices=[slice(0, 2)], dim=0, keep_on_cpu=True)
    sent = {
        "a": [
            _feature(0, {"rows": torch.randn(1, 8), "ids": torch.tensor([1, 2])}),
            _feature(1, None),
        ],
        "b": [_feature(2, {"rows": torch.randn(1, 8), "ids": torch.tensor([3, 4])})],
        "c": [_feature(3, {"rows": torch.randn(1, 16)}, field=flat)],
        "d": [_feature(4, {"rows": torch.randn(1, 16)}, field=flat)],
        "e": [_feature(5, {"rows": torch.randn(1, 8)}, is_embed=torch.ones(1) > 0)],
        "f": [_feature(6, {"rows": torch.randn(1, 8).to(torch.complex64).conj()})],
        "g": [_feature(7, {"rows": torch.nn.Parameter(torch.randn(1, 8))})],
        "h": [_feature(8, {"rows": torch.randn(1, 8, requires_grad=True)})],
        "i": [
            _feature(
                9,
                {"rows": torch.nested.nested_tensor([torch.randn(2), torch.randn(3)])},
            )
        ],
        "k": [_feature(11, {"rows": torch.randn(1, 8).to(torch.float8_e4m3fn)})],
        "l": [
            _feature(
                12,
                {"rows": torch.randn(1, 8)},
                field=MultiModalSharedField(batch_size=1),
            )
        ],
    }
    cached = _cached(sent)
    got = _roundtrip(cached)
    for name in (
        "req_ids",
        "new_token_ids",
        "new_block_ids",
        "num_computed_tokens",
        "num_output_tokens",
        "new_prompt_token_ids",
        "new_position_offsets",
    ):
        assert getattr(got, name) == getattr(cached, name)
    _assert_same_features(got.new_mm_features, sent)


@pytest.mark.parametrize(
    "make, is_embed",
    [
        pytest.param(
            lambda: torch.randn(1, 8).to(torch.complex64).conj(), None, id="conj"
        ),
        pytest.param(lambda: torch.nn.Parameter(torch.randn(1, 8)), None, id="param"),
        pytest.param(lambda: torch.randn(1, 8, requires_grad=True), None, id="grad"),
        pytest.param(
            lambda: torch.nested.nested_tensor([torch.randn(2), torch.randn(3)]),
            None,
            id="nested",
        ),
        pytest.param(
            lambda: torch.quantize_per_tensor(torch.randn(1, 8), 0.1, 0, torch.qint8),
            None,
            id="quantized",
        ),
        pytest.param(lambda: torch.randn(1, 8).to(torch.float8_e4m3fn), None, id="fp8"),
        pytest.param(lambda: torch.randn(1, 8), torch.ones(1) > 0, id="is_embed"),
        pytest.param(lambda: torch.randn(1, 8, device="meta"), None, id="meta"),
        pytest.param(lambda: torch._neg_view(torch.randn(1, 8)), None, id="neg"),
        pytest.param(lambda: torch.randn(1, 1 << 18), None, id="1MiB"),
        pytest.param(lambda: [torch.randn(2), torch.randn(3)], None, id="list"),
    ],
)
def test_unsupported_features_are_not_packed(make, is_embed):
    """Features whose tensors stacking or cloning could change take today's
    path, even when two of them share a group."""
    sent = {
        f"r{i}": [_feature(i, {"rows": make()}, is_embed=is_embed)] for i in range(2)
    }
    assert pack_mm_features(sent) is None


def test_subclasses_and_non_tensor_fields_are_not_packed():
    """A feature keeps today's path, as the very same object, when its item or
    an element is a subclass, or when any of its fields is not a tensor."""
    field = MultiModalBatchedField(keep_on_cpu=True)
    sub_item = _feature(10, None)
    sub_item.data = _SubItem(
        {"rows": MultiModalFieldElem(data=torch.randn(1, 8), field=field)}
    )
    sub_elem = _feature(11, None)
    sub_elem.data = MultiModalKwargsItem(
        {"rows": _SubElem(data=torch.randn(1, 8), field=field)}
    )
    mixed = _feature(12, {"rows": torch.randn(1, 8)})
    mixed.data["meta"] = MultiModalFieldElem(data=[torch.randn(2)], field=field)
    sent = _stream_rows(2, width=8) | {"x": [sub_item], "y": [sub_elem], "z": [mixed]}
    packed = pack_mm_features(sent)
    assert packed is not None
    entries = dict(packed[1])
    for req_id in ("x", "y", "z"):
        assert entries[req_id][0] is sent[req_id][0]
    _assert_same_features(_roundtrip(_cached(sent)).new_mm_features, sent)


def test_other_state_and_copies_survive():
    """Every other instance attribute, including a computed cached property,
    survives pickling, and copy.copy and copy.deepcopy give equal features."""
    sent = _stream_rows(3)
    cached = _cached(sent)
    assert cached.is_context_phase("r0") is False  # computes the cached property
    cached.extra = "kept"
    got = _roundtrip(cached)
    # Read the instance state directly: the property would recompute it.
    assert (
        got.__dict__["_req_id_to_num_output_tokens"]
        == cached.__dict__["_req_id_to_num_output_tokens"]
    )
    assert got.extra == "kept"
    for clone in (copy.copy(cached), copy.deepcopy(cached)):
        _assert_same_features(clone.new_mm_features, sent)


def test_packs_only_groups_of_two_or_more():
    """Only qualifying tensors that share (key, shape, dtype) are stacked."""
    packed = pack_mm_features(_stream_rows(3) | _stream_rows(1, width=9, prefix="w"))
    assert packed is not None
    stacked, _ = packed
    assert [tuple(t.shape) for t in stacked] == [(3, 1, 2567)]
    # A step with no group of two takes today's path.
    assert pack_mm_features(_stream_rows(1)) is None
    assert pack_mm_features({}) is None
    assert _roundtrip(_cached({})).new_mm_features == {}


def test_pickling_leaves_scheduler_features_untouched():
    """The scheduler keeps `req.mm_features` for replay and recovery."""
    sent = _stream_rows(4)
    lists = dict(sent)
    before = {
        r: [(f, f.data, f.data["rows"], f.data["rows"].data) for f in fs]
        for r, fs in sent.items()
    }
    values = {r: fs[0].data["rows"].data.clone() for r, fs in sent.items()}
    cached = _cached(sent)
    _dumps(cached)
    assert cached.new_mm_features is sent
    for r, fs in sent.items():
        assert fs is lists[r]
        for f, (f0, item0, elem0, t0) in zip(fs, before[r]):
            assert f is f0
            assert f.data is item0
            assert f.data["rows"] is elem0
            assert f.data["rows"].data is t0
        assert torch.equal(fs[0].data["rows"].data, values[r])


def test_rebuilt_rows_own_their_storage():
    """The model runner keeps delivered rows after the step, so a rebuilt row
    must not hold the whole stacked step alive."""
    got = _roundtrip(_cached(_stream_rows(4))).new_mm_features
    ptrs = {
        f.data["rows"].data.untyped_storage().data_ptr()
        for fs in got.values()
        for f in fs
    }
    assert len(ptrs) == 4
    for f in (f for fs in got.values() for f in fs):
        assert f.data["rows"].data.untyped_storage().nbytes() == 2567 * 4


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(16, id="inline"),
        pytest.param(128, id="shm_oob"),
        pytest.param(256, id="overflow"),
    ],
)
def test_message_queue_successive_steps(rows, request):
    """Through a real queue, on each of its paths, rows from earlier steps
    keep their values after later steps reuse the ring."""
    path = request.node.callspec.id
    writer = MessageQueue(
        n_reader=1,
        n_local_reader=1,
        max_chunk_bytes=2 * 1024 * 1024,
        max_chunks=1,
        connect_ip="127.0.0.1",
    )
    reader = MessageQueue.create_from_handle(writer.export_handle(), rank=0)
    writer.wait_until_ready()
    reader.wait_until_ready()
    try:
        kept = []
        for step in range(3):
            sent = {
                f"r{i}": [_feature(i, {"rows": torch.full((1, 2567), float(step))})]
                for i in range(rows)
            }
            with (
                mock.patch.object(
                    MessageQueue, "recv", wraps=MessageQueue.recv
                ) as recv,
                mock.patch.object(
                    shm_broadcast.pickle, "loads", wraps=pickle.loads
                ) as loads,
            ):
                writer.enqueue(_cached(sent))
                got = reader.dequeue(timeout=5)
                num_oob = len(loads.call_args.kwargs.get("buffers") or ())
                loads.reset_mock()
                assert recv.call_count == int(path == "overflow")
                assert (num_oob > 0) == (path != "inline")
            _assert_same_features(got.new_mm_features, sent)
            kept.append((step, got.new_mm_features))
        for step, features in kept:
            for fs in features.values():
                assert torch.all(fs[0].data["rows"].data == step)
    finally:
        reader.shutdown()
        writer.shutdown()


def test_arena_path_success_fallback_and_reuse():
    """A stacked step of 8 MiB or more goes into the arena; its slot is freed
    once unpickling ends, because the rows are copies; a later step reuses
    the slot while the earlier rows are still held; and with the slot
    occupied a step falls back to an out-of-band buffer."""
    writer = ShmTensorArena(1, 16 << 20, 1)
    reader = ShmTensorArena(*writer.handle(), reader_rank=0)
    written: list[int] = []
    orig_write = writer.write_tensor

    def spy_write(t):
        idx = orig_write(t)
        if idx is not None:
            written.append(idx)
        return idx

    def drain():
        reader.flush_releases()
        if reader._deferred_releases:
            torch.accelerator.synchronize()
            reader.flush_releases()

    def step(value):
        # 1,024 narrow rows: a 10.5 MB stack, over the arena's 8 MiB minimum.
        sent = {
            f"r{i}": [_feature(i, {"rows": torch.full((1, 2567), float(value))})]
            for i in range(1024)
        }
        buffers = []

        def callback(buf):
            raw = buf.raw()
            if raw.nbytes < 1024 * 1024:
                return True
            buffers.append(raw)
            return False

        bio = io.BytesIO()
        pickler = _ArenaPickler(bio, writer, buffer_callback=callback)
        pickler.dispatch_table = {torch.Tensor: _reduce_tensor}
        n = len(written)
        with mock.patch.dict(
            shm_tensor_arena._TENSOR_ARENAS, {reader.shared_memory.name: reader}
        ):
            pickler.dump(_cached(sent))
            got = pickle.loads(bio.getvalue(), buffers=buffers).new_mm_features
        _assert_same_features(got, sent)
        return got, len(written) - n, len(buffers)

    with mock.patch.object(writer, "write_tensor", side_effect=spy_write):
        first, used, oob = step(1)
        assert (used, oob) == (1, 0)
        drain()
        second, used, oob = step(2)  # reuses the freed slot
        assert (used, oob) == (1, 0)
        drain()
        assert orig_write(torch.zeros(1 << 20)) is not None  # occupy the slot
        third, used, oob = step(3)
        assert (used, oob) == (0, 1)
    for value, got in ((1, first), (2, second), (3, third)):
        for fs in got.values():
            assert torch.all(fs[0].data["rows"].data == value)
