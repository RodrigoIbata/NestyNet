# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import (
    Any,
    ItemsView,
    Iterable,
    Iterator,
    KeysView,
    Mapping,
    MutableMapping,
    ValuesView,
)

from .param_packs import ParamPack, ParamRegistry

_PROVIDER_CHILD_ATTRIBUTES = (
    "provider",
    "inner",
    "base",
    "pot",
    "model",
    "module",
    "adaptor",
    "_segprov0",
    "_segprov1",
    "up",
    "down",
    "stage0",
    "stage1",
)


def _optional_attribute(obj: Any, name: str) -> Any | None:
    try:
        return getattr(obj, name)
    except AttributeError:
        return None


def iter_provider_graph(root: Any) -> Iterator[Any]:
    """Yield provider-like objects in deterministic, cycle-safe DFS order.

    Composite providers marked ``_registration_terminal`` own their complete
    parameter surface, so traversal deliberately stops at that node.
    """
    stack = [root]
    seen: set[int] = set()
    while stack:
        obj = stack.pop()
        if obj is None or id(obj) in seen:
            continue
        seen.add(id(obj))

        if (
            _optional_attribute(obj, "base_model") is not None
            or callable(_optional_attribute(obj, "base_models"))
            or callable(_optional_attribute(obj, "num_parameters"))
        ):
            yield obj

        if bool(_optional_attribute(obj, "_registration_terminal")):
            continue

        children = [
            child
            for name in _PROVIDER_CHILD_ATTRIBUTES
            if (child := _optional_attribute(obj, name)) is not None
        ]
        stages = _optional_attribute(obj, "_stages")
        if stages is not None:
            try:
                children.extend(list(stages))
            except TypeError:
                children.append(stages)

        # Reverse once because ``stack`` is LIFO; yielded order follows the
        # attribute tuple and then the declared stage order.
        stack.extend(reversed(children))


def provider_residual_rows_changed(
    provider: Any,
    prepare_result: Any = None,
) -> bool:
    """Interpret ``prepare_epoch`` without invoking any preparation hook.

    An explicit return value wins. Legacy wrappers often discard their child's
    result, so ``None`` falls back to capability markers on the provider graph.
    """
    if prepare_result is not None:
        return bool(prepare_result)
    if bool(_optional_attribute(provider, "residual_rows_change_on_prepare")):
        return True
    return any(
        bool(_optional_attribute(node, "residual_rows_change_on_prepare"))
        for node in iter_provider_graph(provider)
    )

# ─────────────────────────────────────────────────────────────────────────────
# Optimizer-facing registry: wraps ParamRegistry and tracks provider→BM
# ─────────────────────────────────────────────────────────────────────────────

class OptimRegistry:
    """
    One per optimizer instance.
    - ParamRegistry owns the per-base-model ParamPacks.
    - We also record provider_id → base_model(s) to support the legacy provider_offset API.
    """
    def __init__(self):
        self._param_registry = ParamRegistry()
        self._providers: list[Any] = []
        self._provider_ids: set[int] = set()
        self._provider_to_bm: dict[int, Any] = {}

    @property
    def param_registry(self) -> ParamRegistry:
        return self._param_registry

    @param_registry.setter
    def param_registry(self, value: ParamRegistry) -> None:
        if not isinstance(value, ParamRegistry):
            raise TypeError("OptimRegistry.param_registry must be a ParamRegistry.")
        self._param_registry = value
        # Replacing the pack ledger is a full rebuild, not a partial reset.
        if hasattr(self, "_provider_to_bm"):
            self._provider_to_bm.clear()
            self._providers.clear()
            self._provider_ids.clear()

    def reset(self) -> None:
        self._param_registry.reset()
        self._provider_to_bm.clear()
        self._providers.clear()
        self._provider_ids.clear()

    def register_provider(self, pr):
        if self.param_registry.finalized:
            raise RuntimeError(
                "Cannot register a provider after OptimRegistry.finalize(); "
                "call reset() first."
            )
        provider_id = id(pr)
        if provider_id in self._provider_ids:
            return

        # Providers must expose which base models they touch
        base_models = _optional_attribute(pr, "base_models")
        if callable(base_models):
            raw_base_models = base_models()
            if raw_base_models is None:
                bms = []
            else:
                try:
                    bms = list(raw_base_models)
                except TypeError:
                    bms = [raw_base_models]
        else:
            bms = [_optional_attribute(pr, "base_model")]
        bms = [base_model for base_model in bms if base_model is not None]

        # Preserve provider order while removing repeated base-model identities.
        unique_bms = []
        seen_bms: set[int] = set()
        for base_model in bms:
            if id(base_model) not in seen_bms:
                unique_bms.append(base_model)
                seen_bms.add(id(base_model))
        bms = unique_bms

        if not bms:
            # Fallback: AutogradAdaptor wraps a plain nn.Module as self.model
            model = _optional_attribute(pr, "model")
            candidates = (model, pr) if model is not pr else (pr,)
            for candidate in candidates:
                if candidate is None:
                    continue
                parameters = _optional_attribute(candidate, "parameters")
                if callable(parameters) and next(iter(parameters()), None) is not None:
                    bms = [candidate]
                    break

        # Ensure packs exist
        for base_model in bms:
            self.param_registry.ensure_pack(base_model)

        # Optional: explicit primary election (ordering only)
        requests_primary = _optional_attribute(pr, "requests_primary")
        output_major = _optional_attribute(pr, "output_major")
        for base_model in bms:
            if callable(requests_primary) and requests_primary(base_model):
                convention = bool(output_major(base_model)) if callable(output_major) else False
                self.param_registry.set_primary(
                    base_model,
                    provider_id,
                    output_major=convention,
                )

        self._providers.append(pr)
        self._provider_ids.add(provider_id)
        if bms:
            self._provider_to_bm[provider_id] = bms[0] if len(bms) == 1 else list(bms)

    def finalize(self, params: Iterable[Any] | None = None):
        self.param_registry.finalize(params)
        self._validate_provider_parameter_counts()

    def _validate_provider_parameter_counts(self) -> None:
        """Ensure provider coordinate counts match their unique owned spans."""
        for provider in self._providers:
            counter = _optional_attribute(provider, "num_parameters")
            if not callable(counter):
                continue

            base_models = self._provider_to_bm.get(id(provider), [])
            if not isinstance(base_models, list):
                base_models = [base_models]
            spans = list(
                dict.fromkeys(
                    self.param_registry.slice_for(base_model)[:2]
                    for base_model in base_models
                )
            )
            owned = sum(length for _, length in spans)
            reported = int(counter())
            if reported != owned:
                raise ValueError(
                    f"Provider {type(provider).__name__}.num_parameters() reports "
                    f"{reported}, but its optimizer-owned parameter spans contain "
                    f"{owned} values. Provider maps and counts must describe the "
                    "same canonical TSOP coordinates. For scalar subset fitting, "
                    "use MaskedProviderAdaptor rather than removing coordinates "
                    "from a full-width provider."
                )
            if len(spans) > 1:
                cursor = spans[0][0]
                for offset, length in spans:
                    if offset != cursor:
                        raise ValueError(
                            f"Provider {type(provider).__name__} owns disjoint or "
                            "reordered parameter spans that one provider_offset "
                            "cannot represent. Expose one composite base_model or "
                            "an explicit local-to-global gather map."
                        )
                    cursor += length

    # Debug print
    def dump_debug(self) -> str:
        pr = self.param_registry
        lines = [f"[NestyNet][param_refresh] discovered {len(pr._order)} base model(s):"]
        for i, pack in enumerate(pr._order):
            owner = pr._primary.get(id(pack.model), "base_model")
            if hasattr(pack.model, "name"):
                nm = str(pack.model.name)
            else:
                nm = type(pack.model).__name__
            lines.append(
                f"  #{i}: base={nm}, params={pack.n_params()}, "
                f"output_major={pack.output_major}, id={id(pack.model)}, primary={owner}"
            )
        return "\n".join(lines)

# ─────────────────────────────────────────────────────────────────────────────
# Active-registry context: lets module-level proxies resolve offsets
# ─────────────────────────────────────────────────────────────────────────────

_active_reg: ContextVar[OptimRegistry | None] = ContextVar("nestynet_active_registry", default=None)

@contextmanager
def use_active_registry(reg: OptimRegistry):
    """
    Activate `reg` as the current registry so that legacy proxies (provider_offset,
    base_model_span) can resolve offsets/slices during assembly.
    """
    tok = _active_reg.set(reg)
    try:
        yield
    finally:
        _active_reg.reset(tok)


def param_pack_for(base_model) -> ParamPack:
    """Return ``base_model``'s optimizer-owned pack from the active registry."""
    registry = _active_reg.get()
    if registry is None:
        raise KeyError("param_pack_for: no active registry")
    return registry.param_registry.pack_for(base_model)

# ─────────────────────────────────────────────────────────────────────────────
# Legacy-compatible proxies
#   • provider_offset: dict-like mapping of provider_id -> BM offset
#   • base_model_span: read-only mapping of bm_id -> (offset, length)
# These read from the *active* OptimRegistry/ParamRegistry.
# ─────────────────────────────────────────────────────────────────────────────

class _ProviderOffsetProxy(MutableMapping[int, int]):
    """
    Dict-like object: provider_id -> offset of its (single) base model's θ-slice.
    Only providers with exactly one base model should call this; multi-BM adaptors
    must use ParamRegistry.slice_for(bm) directly when yielding blocks.
    """
    # Minimal dict interface for legacy calls; we deliberately do not persist entries
    # because the mapping depends on the active optimizer instance.
    def __getitem__(self, pid: int) -> int:
        reg = _active_reg.get()
        if reg is None:
            raise KeyError("provider_offset: no active registry")
        bms = reg._provider_to_bm.get(pid, None)
        if bms is None:
            raise KeyError(f"provider_offset: unknown provider id {pid}")
        bm = bms if not isinstance(bms, list) else bms[0]
        off, _, _, _ = reg.param_registry.slice_for(bm)
        return off

    def __setitem__(self, k: int, v: int) -> None:
        raise RuntimeError("provider_offset is read-only; use ParamRegistry for packing.")

    def __delitem__(self, k: int) -> None:
        raise RuntimeError("provider_offset is read-only.")

    def __iter__(self) -> Iterator[int]:
        reg = _active_reg.get()
        if reg is None: return iter(())
        return iter(reg._provider_to_bm.keys())

    def __len__(self) -> int:
        reg = _active_reg.get()
        return 0 if reg is None else len(reg._provider_to_bm)

    # Useful dict methods
    def get(self, pid: int, d: Any=None) -> Any:
        try:
            return self[pid]
        except KeyError:
            return d

    def items(self) -> ItemsView[int, int]:
        # Materialize view at call time
        reg = _active_reg.get()
        data = {}
        if reg is not None:
            for pid, bms in reg._provider_to_bm.items():
                bm = bms if not isinstance(bms, list) else bms[0]
                off, _, _, _ = reg.param_registry.slice_for(bm)
                data[pid] = off
        return data.items()

    def keys(self) -> KeysView[int]:
        reg = _active_reg.get()
        ks = [] if reg is None else list(reg._provider_to_bm.keys())
        return dict.fromkeys(ks).keys()

    def values(self) -> ValuesView[int]:
        reg = _active_reg.get()
        vs = []
        if reg is not None:
            for bms in reg._provider_to_bm.values():
                bm = bms if not isinstance(bms, list) else bms[0]
                off, _, _, _ = reg.param_registry.slice_for(bm)
                vs.append(off)
        return dict(enumerate(vs)).values()

provider_offset: MutableMapping[int, int] = _ProviderOffsetProxy()

class _BMSpanView(Mapping[int, tuple[int, int]]):
    """Read-only mapping: bm_id -> (offset, length)."""
    def __getitem__(self, bm_id: int) -> tuple[int, int]:
        reg = _active_reg.get()
        if reg is None:
            raise KeyError("base_model_span: no active registry")
        pr = reg.param_registry
        idx = pr._bm_to_idx.get(bm_id, None)
        if idx is None:
            raise KeyError(f"base_model_span: unknown base model id {bm_id}")
        pack = pr._order[idx]
        return (pack.offset, pack.n_params())

    def __iter__(self) -> Iterator[int]:
        reg = _active_reg.get()
        if reg is None: return iter(())
        return iter(reg.param_registry._bm_to_idx.keys())

    def __len__(self) -> int:
        reg = _active_reg.get()
        return 0 if reg is None else len(reg.param_registry._bm_to_idx)

    # Convenience
    def get(self, bm_id: int, d=None):
        try:
            return self[bm_id]
        except KeyError:
            return d

    def items(self):
        reg = _active_reg.get()
        if reg is None:
            return {}
        pr = reg.param_registry
        return {bm_id: (pr._order[i].offset, pr._order[i].n_params())
                for bm_id, i in pr._bm_to_idx.items()}.items()

base_model_span: Mapping[int, tuple[int, int]] = _BMSpanView()

# ─────────────────────────────────────────────────────────────────────────────
# NEW: Back‑compat shims expected by existing optimizer code
#   • new_offsets()                -> returns a fresh OptimRegistry (per optimizer)
#   • use_provider_offsets(holder) -> alias of use_active_registry(holder)
#   • register_provider(node, cursor, ln) -> records provider, returns cursor+ln
#   • bump_version()               -> finalizes current ParamRegistry packing
#   • provider_offset.clear()      -> implemented on the proxy (reset state)
# ─────────────────────────────────────────────────────────────────────────────

def new_offsets() -> OptimRegistry:
    """Create a fresh offsets holder for one optimizer instance."""
    return OptimRegistry()

@contextmanager
def use_provider_offsets(holder: OptimRegistry):
    """
    Legacy alias for use_active_registry. Call sites expect:
        with use_provider_offsets(self.provider_offsets): ...
    """
    # Accept either an OptimRegistry or (rarely) a ParamRegistry that someone passes directly.
    if isinstance(holder, OptimRegistry):
        ctx = use_active_registry(holder)
        with ctx:
            yield
    elif isinstance(holder, ParamRegistry):
        # Wrap a bare ParamRegistry in an OptimRegistry on the fly.
        reg = OptimRegistry()
        reg.param_registry = holder
        with use_active_registry(reg):
            yield
    else:
        # Best-effort: treat as already‑compatible.
        with use_active_registry(holder):  # may raise if incompatible type
            yield

def register_provider(node: Any, cursor: int, ln: int) -> int:
    """
    Legacy registration hook used during graph walk.
    We forward to the active OptimRegistry and mimic the old return value
    by advancing the running 'cursor' by ln so existing code can compute
    total_parameters in the same way as before.
    """
    reg = _active_reg.get()
    if reg is None:
        raise RuntimeError("register_provider() called without an active registry; "
                           "wrap your registration in use_provider_offsets(...).")
    reg.register_provider(node)
    return int(cursor) + int(ln)

def bump_version() -> None:
    """
    Legacy finalize step called after all providers are registered.
    """
    reg = _active_reg.get()
    if reg is not None:
        reg.finalize()

# Extend the proxy with a no‑throw clear() used by some call sites
def _provider_offset_clear(self) -> None:
    reg = _active_reg.get()
    if reg is None:
        return
    reg.reset()

# Monkey‑patch the method onto the proxy instance
setattr(type(provider_offset), "clear", _provider_offset_clear)
