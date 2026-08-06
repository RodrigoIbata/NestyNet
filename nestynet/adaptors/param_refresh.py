# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Synchronize the optimizer's canonical TSOP vector with provider models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

import torch

from nestynet.optimizer.registry import base_model_span, param_pack_for

_WRAPPER_CHILD_ATTRIBUTES = (
    "provider",
    "pot",
    "model",
    "module",
    "_model",
    "inner",
    "stage0",
    "stage1",
    "base",
)


def _optional_attribute(obj: Any, name: str) -> Any | None:
    try:
        return getattr(obj, name)
    except AttributeError:
        return None


def _iter_refresh_children(provider: Any) -> Iterator[Any]:
    """Yield refreshable children in the legacy deterministic DFS order."""
    stages = _optional_attribute(provider, "_stages")
    if stages is not None:
        yield from stages

    for name in ("up", "down"):
        child = _optional_attribute(provider, name)
        if child is not None:
            yield child

    leaves = _optional_attribute(provider, "leaf")
    if leaves is not None:
        yield from leaves

    for name in _WRAPPER_CHILD_ATTRIBUTES:
        child = _optional_attribute(provider, name)
        if child is not None:
            yield child


@dataclass
class _RefreshPass:
    """Mutable state for one top-level refresh traversal."""

    p_vec: torch.Tensor
    seen_nodes: set[int] = field(default_factory=set)
    updated_models: set[int] = field(default_factory=set)
    masked_models: set[int] = field(default_factory=set)
    models: list[Any] = field(default_factory=list)

    def run(self, providers: Iterable[Any]) -> None:
        stack = list(providers)
        stack.reverse()
        while stack:
            provider = stack.pop()
            if provider is None or id(provider) in self.seen_nodes:
                continue
            self.seen_nodes.add(id(provider))

            if self._refresh_masked(provider) or self._refresh_leaf(provider):
                continue

            children = list(_iter_refresh_children(provider))
            stack.extend(reversed(children))

    def _record(self, base_model: Any, *, masked: bool = False) -> None:
        model_id = id(base_model)
        if model_id not in self.updated_models:
            self.updated_models.add(model_id)
            self.models.append(base_model)
        if masked:
            self.masked_models.add(model_id)

    def _refresh_masked(self, provider: Any) -> bool:
        """Refresh a mask owner and stop before its forwarded leaf surface."""
        refresh = _optional_attribute(provider, "_refresh_params_masked")
        fixed_indices = _optional_attribute(provider, "fixed_idx")
        if not callable(refresh) or fixed_indices is None:
            return False

        base_provider = _optional_attribute(provider, "base")
        base_model = (
            _optional_attribute(base_provider, "base_model")
            if base_provider is not None
            else None
        )
        if base_model is None or id(base_model) in self.masked_models:
            return True

        span = base_model_span.get(id(base_model))
        if span is None:
            return True
        offset, length = map(int, span)

        refresh(self.p_vec, offset, length)
        self._record(base_model, masked=True)
        return True

    def _refresh_leaf(self, provider: Any) -> bool:
        base_model = _optional_attribute(provider, "base_model")
        update = _optional_attribute(base_model, "update_model_parameters")
        if base_model is None or not callable(update):
            return False

        span = base_model_span.get(id(base_model))
        if span is None:
            # An unregistered leaf is outside this optimizer's parameter ledger.
            return True
        if id(base_model) in self.updated_models:
            return True

        offset, length = map(int, span)
        if length == 0:
            return True

        vector_slice = self.p_vec[offset : offset + length]
        if vector_slice.numel() != length and self.p_vec.numel() == length:
            # Compatibility with callers that pass one model's local TSOP vector.
            offset = 0
            vector_slice = self.p_vec
        if vector_slice.numel() != length:
            raise RuntimeError(
                "NestyNet refresh: bad slice for "
                f"base={type(base_model).__name__} (bm_id={id(base_model)}): "
                f"need {length} values, slice={vector_slice.numel()}, "
                f"vec={self.p_vec.numel()}, off={offset}. "
                "Likely a view provider offset; check registry dedup."
            )

        # A pack may own only a subset of whole model tensors. Update that
        # subset, then reconstruct full TSOP so excluded tensors retain values.
        pack = param_pack_for(base_model)
        pack.apply_tsop_(vector_slice)
        full_tsop = pack.flat_full_tsop().detach()
        load_full = _optional_attribute(base_model, "load_full_parameters_tsop_")
        if callable(load_full):
            load_full(full_tsop)
        else:
            update(full_tsop)
            commit_fixed = _optional_attribute(base_model, "commit_fixed_parameters_to_fit_")
            if callable(commit_fixed):
                commit_fixed()
            else:
                # Compatibility with external provider models implementing the
                # historical directional hook only.
                legacy_refresh = _optional_attribute(base_model, "_refresh_parameters_from_fixed")
                if callable(legacy_refresh):
                    legacy_refresh()

        self._record(base_model)
        return True


def _run_refresh_pass(
    providers: Iterable[Any],
    p_vec: torch.Tensor,
    *,
    seen_nodes: set[int] | None = None,
) -> _RefreshPass:
    refresh_pass = _RefreshPass(
        p_vec=p_vec,
        seen_nodes=set() if seen_nodes is None else seen_nodes,
    )
    refresh_pass.run(providers)
    return refresh_pass


def _refresh_NestyNet_params_many(
    providers: Iterable[Any],
    p_vec: torch.Tensor,
) -> list[Any]:
    """Refresh providers together, updating each shared base model once.

    Returns the unique base models visited in deterministic discovery order so
    callers can fingerprint their parameter state.
    """
    return _run_refresh_pass(providers, p_vec).models


def _refresh_NestyNet_params(
    pr: Any,
    p_vec: torch.Tensor,
    _seen: set[int] | None = None,
) -> None:
    """Refresh one provider tree from the optimizer's global TSOP vector.

    ``_seen`` remains accepted for compatibility with older internal callers.
    """
    _run_refresh_pass((pr,), p_vec, seen_nodes=_seen)
