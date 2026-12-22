# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pack many requests' multimodal features into few tensors for pickling.

An input-driven stream delivers one feature per request per step, and each
feature's tensor is reduced separately when the scheduler output is pickled
for the workers. `pack_mm_features` stacks the tensors that share a field
key, shape and dtype into one tensor per group, so that the pickle reduces
one tensor per group instead of one per request. `unpack_mm_features`
rebuilds the features on the receiving side, each tensor a copy with its
own storage, because the model runner keeps delivered features after the
step.

A feature that does not qualify is carried unchanged.
"""

from typing import Any

import torch

from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldElem,
    MultiModalKwargsItem,
)

# Dtypes for which CPU `torch.stack` and `Tensor.clone` are both defined.
_STACKABLE_DTYPES = frozenset(
    {
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.bool,
    }
)

# One packed feature: modality, identifier, mm_position, mm_hash and, in the
# item's key order, (key, field, ref). `ref` is `(group, index)` into the
# stacked tensors, or the unchanged tensor of a group of one.
_PackedFeature = tuple[Any, ...]
# A request's entries: a `MultiModalFeatureSpec` carried unchanged, or a
# `_PackedFeature`.
PackedMMFeatures = tuple[
    list[torch.Tensor], list[tuple[str, list[MultiModalFeatureSpec | _PackedFeature]]]
]


def _is_stackable(t: object) -> bool:
    # Checked in this order: `is_nested` before anything reads the shape.
    return (
        type(t) is torch.Tensor
        and not t.is_nested
        and not t.is_quantized
        and t.dtype in _STACKABLE_DTYPES
        and t.device.type == "cpu"
        and t.layout == torch.strided
        and not t.requires_grad
        and not t.is_conj()
        and not t.is_neg()
    )


def _qualifies(feature: object) -> bool:
    if type(feature) is not MultiModalFeatureSpec:
        return False
    item = feature.data
    if type(item) is not MultiModalKwargsItem or not item:
        return False
    if feature.mm_position.is_embed is not None:
        return False
    return all(
        type(elem) is MultiModalFieldElem and _is_stackable(elem.data)
        for elem in item.values()
    )


def pack_mm_features(
    mm_features: dict[str, list[MultiModalFeatureSpec]],
) -> PackedMMFeatures | None:
    """Pack the features, or return None when no two tensors share a group.

    The features and their tensors are not modified.
    """
    group_of: dict[tuple[str, tuple[int, ...], torch.dtype], int] = {}
    members: list[list[torch.Tensor]] = []
    requests: list[tuple[str, list[Any]]] = []
    for req_id, features in mm_features.items():
        entries: list[Any] = []
        for feature in features:
            if not _qualifies(feature):
                entries.append(feature)
                continue
            fields = []
            for key, elem in feature.data.items():
                tensor = elem.data
                group_key = (key, tuple(tensor.shape), tensor.dtype)
                group = group_of.get(group_key)
                if group is None:
                    group = group_of[group_key] = len(members)
                    members.append([])
                fields.append((key, elem.field, group, len(members[group])))
                members[group].append(tensor)
            entries.append(
                (
                    feature.modality,
                    feature.identifier,
                    feature.mm_position,
                    feature.mm_hash,
                    fields,
                )
            )
        requests.append((req_id, entries))

    if all(len(tensors) < 2 for tensors in members):
        return None

    # Number the stacked groups; a group of one keeps its tensor.
    stacked_index: list[int | None] = []
    stacked: list[torch.Tensor] = []
    for tensors in members:
        if len(tensors) < 2:
            stacked_index.append(None)
        else:
            stacked_index.append(len(stacked))
            stacked.append(torch.stack(tensors))

    for _, entries in requests:
        for i, entry in enumerate(entries):
            if type(entry) is not tuple:
                continue
            modality, identifier, mm_position, mm_hash, fields = entry
            refs = []
            for key, field, group, index in fields:
                g = stacked_index[group]
                ref = members[group][0] if g is None else (g, index)
                refs.append((key, field, ref))
            entries[i] = (modality, identifier, mm_position, mm_hash, tuple(refs))
    return stacked, requests


def unpack_mm_features(
    packed: PackedMMFeatures,
) -> dict[str, list[MultiModalFeatureSpec]]:
    """Rebuild the features that `pack_mm_features` packed.

    Each rebuilt tensor is a copy with its own storage.
    """
    stacked, requests = packed
    rows = [tensor.unbind(0) for tensor in stacked]
    mm_features: dict[str, list[MultiModalFeatureSpec]] = {}
    for req_id, entries in requests:
        features: list[MultiModalFeatureSpec] = []
        for entry in entries:
            if type(entry) is not tuple:
                features.append(entry)
                continue
            modality, identifier, mm_position, mm_hash, refs = entry
            item = MultiModalKwargsItem(
                {
                    key: MultiModalFieldElem(
                        data=(
                            rows[ref[0]][ref[1]].clone() if type(ref) is tuple else ref
                        ),
                        field=field,
                    )
                    for key, field, ref in refs
                }
            )
            features.append(
                MultiModalFeatureSpec(
                    data=item,
                    modality=modality,
                    identifier=identifier,
                    mm_position=mm_position,
                    mm_hash=mm_hash,
                )
            )
        mm_features[req_id] = features
    return mm_features
