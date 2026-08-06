# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import itertools
import warnings
from dataclasses import replace

import torch

from nestynet.adaptors.adaptors import AutogradAdaptor, LAProvider, SegmentedAdaptor
from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp
from nestynet.optimizer.registry import (
    provider_offset,
    provider_residual_rows_changed,
)


class SequentialAdaptor(torch.nn.Module, LAProvider):
    """
    General sequential wrapper that accepts **SegmentedAdaptor** and **AutogradAdaptor**
    stages. The adaptor itself owns **no Parameters**; a composite base‑model exposes
    a single source of truth so the optimiser packs one vector θ.
    • When all stages are SegmentedAdaptor: behavior matches SequentialSegmentedAdaptor.
    • When some stages are AutogradAdaptor: analytic chain uses autograd JVP/VJP for them.
    """
    def __init__(self, *stages: LAProvider):
        super().__init__()
        if len(stages) < 1:
            raise ValueError("SequentialAdaptor needs at least a stage")
        # Enforce allowed stage types
        for i, st in enumerate(stages):
            if not (isinstance(st, SegmentedAdaptor) or isinstance(st, AutogradAdaptor)):
                raise TypeError(
                    f"SequentialAdaptor requires SegmentedAdaptor or AutogradAdaptor stages; "
                    f"got {type(st).__name__} at position {i}"
                )
        self._seq_stages: tuple[LAProvider, ...] = tuple(stages)
        self.skip_jac_sanity = any(getattr(st, 'skip_jac_sanity', False) for st in self._seq_stages)

        # Provider‑local sizes:
        #  * OSTP sizes -> what the optimiser packs (stage analytic_map length)
        #  * TSOP sizes -> stage‑native scatter width (for segmented: max+1; for autograd: equal to OSTP)
        self._sizes_ostp: list[int] = []
        self._sizes_tsop: list[int] = []
        for st in self._seq_stages:
            if isinstance(st, SegmentedAdaptor):
                bm = st.base_model
                seg_all = torch.arange(int(bm.num_segments), device=bm.device, dtype=torch.long)
                blk_size = int(seg_all.numel() or 1)
                bm.build_global_map_for_all_segments(seg_all, blk_size)
                gm = bm.all_global_map.to(torch.long)
                self._sizes_ostp.append(int(gm.numel()))
                self._sizes_tsop.append(int(gm.max().item()) + 1 if gm.numel() else 0)
            else:  # AutogradAdaptor (OSTP≡TSOP identity)
                Pk = int(sum(p.numel() for p in st.parameters()))
                self._sizes_ostp.append(Pk)
                self._sizes_tsop.append(Pk)
        self._P: int      = int(sum(self._sizes_ostp))
        self._P_tsop: int = int(sum(self._sizes_tsop))
        self._all_segmented: bool = all(isinstance(st, SegmentedAdaptor) for st in self._seq_stages)
        self._offsets: list[int] = list(itertools.accumulate([0] + self._sizes_ostp))[:-1]
        self._trace_autograd_notice_shown = False

        # -------------------------- composite base‑model (SoT) --------------------------
        class _Composite:
            """
            Surface expected by the optimiser:
             - parameters()                             (delegates to child owners)
             - update_model_parameters(θ)               (accepts chain‑OSTP or chain‑TSOP)
             - build_global_map_for_all_segments(...)   (concatenate per‑stage maps)
            """
            def __init__(self, outer: "SequentialAdaptor"):
                self._o = outer
                self._perm_cache: dict[int, torch.Tensor] = {}

            # device / dtype: prefer first segmented stage; fallback to first param device
            @property
            def device(self):
                for st in self._o._seq_stages:
                    if isinstance(st, SegmentedAdaptor):
                        return getattr(st.base_model, "device", torch.device("cpu"))
                # fallback
                for st in self._o._seq_stages:
                    try:    return next(st.parameters()).device
                    except StopIteration: continue
                return torch.device("cpu")

            @property
            def dtype(self):
                for st in self._o._seq_stages:
                    if isinstance(st, SegmentedAdaptor):
                        return getattr(st.base_model, "dtype", torch.float32)
                for st in self._o._seq_stages:
                    try:    return next(st.parameters()).dtype
                    except StopIteration: continue
                return torch.float32

            @property
            def num_parameters(self) -> int:
                return int(self._o._P)

            @property
            def num_segments(self) -> int:
                for st in self._o._seq_stages:
                    if isinstance(st, SegmentedAdaptor):
                        return int(st.base_model.num_segments)
                return 1

            @property
            def Nout_size(self) -> int:
                last = self._o._seq_stages[-1]
                return int(last.base_model.Nout_size) if isinstance(last, SegmentedAdaptor) else getattr(last, "Nout_size", -1)

            # delegate parameters to child owners, dedup by id
            def parameters(self):
                seen = set()
                for st in self._o._seq_stages:
                    owner = st.base_model if isinstance(st, SegmentedAdaptor) else st
                    if not isinstance(owner, torch.nn.Module): continue
                    for p in owner.parameters():
                        pid = id(p)
                        if pid in seen: continue
                        seen.add(pid)
                        yield p

            # Accept chain‑OSTP or chain‑TSOP; scatter per stage
            def update_model_parameters(self, p_any: torch.Tensor):
                o = self._o
                P_os, P_ts = int(o._P), int(o._P_tsop)
                if p_any.numel() not in (P_os, P_ts):
                    raise RuntimeError(
                        f"SequentialAdaptor/_Composite.update_model_parameters: "
                        f"unexpected vector length {p_any.numel()} (expected OSTP {P_os} or TSOP {P_ts})."
                    )
                # TSOP path: split directly per stage (segmented/native widths)
                if p_any.numel() == P_ts:
                    pos = 0
                    for st, li_ts in zip(o._seq_stages, o._sizes_tsop):
                        if li_ts == 0: continue
                        sl_ts = p_any[pos:pos+li_ts]; pos += li_ts
                        owner = st.base_model if isinstance(st, SegmentedAdaptor) else st
                        if isinstance(owner, torch.nn.Module):
                            torch.nn.utils.vector_to_parameters(sl_ts, owner.parameters())
                        if isinstance(st, SegmentedAdaptor):
                            owner.update_model_parameters(sl_ts)
                    return
                # OSTP path: segmented needs OSTP→TSOP; autograd is identity
                pos = 0
                for st, li_os, li_ts in zip(o._seq_stages, o._sizes_ostp, o._sizes_tsop):
                    if li_os == 0: continue
                    sl_os = p_any[pos:pos+li_os]; pos += li_os
                    owner = st.base_model if isinstance(st, SegmentedAdaptor) else st
                    vec_ts = ostp_to_tsop(sl_os, owner) if isinstance(st, SegmentedAdaptor) else sl_os
                    if isinstance(owner, torch.nn.Module):
                        torch.nn.utils.vector_to_parameters(vec_ts, owner.parameters())
                    if isinstance(st, SegmentedAdaptor):
                        owner.update_model_parameters(vec_ts)

            def load_full_parameters_tsop_(self, p_tsop: torch.Tensor):
                """Atomically load a chain-wide authoritative TSOP vector."""
                o = self._o
                if p_tsop.numel() != int(o._P_tsop):
                    raise RuntimeError(
                        f"SequentialAdaptor/_Composite.load_full_parameters_tsop_: "
                        f"unexpected vector length {p_tsop.numel()} (expected {o._P_tsop})."
                    )
                pos = 0
                for st, length in zip(o._seq_stages, o._sizes_tsop):
                    if length == 0:
                        continue
                    values = p_tsop[pos : pos + length]
                    pos += length
                    owner = st.base_model if isinstance(st, SegmentedAdaptor) else st
                    load_full = getattr(owner, "load_full_parameters_tsop_", None)
                    if callable(load_full):
                        load_full(values)
                    elif isinstance(owner, torch.nn.Module):
                        torch.nn.utils.vector_to_parameters(values, owner.parameters())

            def commit_fixed_parameters_to_fit_(self):
                """Commit deliberate fixed-piece edits for every segmented stage."""
                for st in self._o._seq_stages:
                    if isinstance(st, SegmentedAdaptor):
                        bm = st.base_model
                        commit_fixed = getattr(bm, "commit_fixed_parameters_to_fit_", None)
                        if callable(commit_fixed):
                            commit_fixed()

            def commit_fit_parameters_to_fixed_(self):
                for st in self._o._seq_stages:
                    if isinstance(st, SegmentedAdaptor):
                        commit_fit = getattr(st.base_model, "commit_fit_parameters_to_fixed_", None)
                        if callable(commit_fit):
                            commit_fit()

            def _refresh_parameters_from_fixed(self):
                """Compatibility alias for fixed-to-fit synchronization."""
                self.commit_fixed_parameters_to_fit_()

            # Concatenate per‑stage analytic maps into a chain map
            # (concatenate per‑stage maps; autograd contributes identity; tags from the last stage only)
            def build_global_map_for_all_segments(self, all_segments: torch.Tensor, block_size: int):
                o = self._o
                gm_parts, dm_parts, tsop_off = [], [], 0
                last = len(o._seq_stages) - 1
                for i, (st, li_os, li_ts) in enumerate(zip(o._seq_stages, o._sizes_ostp, o._sizes_tsop)):
                    if isinstance(st, SegmentedAdaptor):
                        bm = st.base_model
                        bm.build_global_map_for_all_segments(all_segments, block_size)
                        gm = bm.all_global_map.to(torch.long) + tsop_off
                        dm = getattr(bm, "all_dimension_map", None)
                        if not isinstance(dm, torch.Tensor) or dm.numel() != gm.numel():
                            dm = torch.full_like(gm, -1, dtype=torch.long)
                        gm_parts.append(gm)
                        dm_parts.append(dm if i == last else torch.full_like(gm, -1, dtype=torch.long))
                        tsop_off += li_ts
                    else:
                        if li_os > 0:
                            gm = torch.arange(li_os, device=self.device, dtype=torch.long) + tsop_off
                            gm_parts.append(gm)
                            dm_parts.append(torch.full_like(gm, -1, dtype=torch.long))
                            tsop_off += li_ts
                self.all_global_map    = torch.cat(gm_parts) if gm_parts else torch.empty(0, dtype=torch.long, device=self.device)
                self.all_dimension_map = torch.cat(dm_parts) if dm_parts else torch.empty(0, dtype=torch.long, device=self.device)
                inv = torch.argsort(self.all_global_map, stable=True)
                self._perm_cache[block_size] = inv.to(self.device)

            # delegate unknown attrs to the final stage owner
            def __getattr__(self, name):
                last = self._o._seq_stages[-1]
                owner = last.base_model if isinstance(last, SegmentedAdaptor) else last
                return getattr(owner, name)

        self.base_model = _Composite(self)

    # Provider surface
    def num_parameters(self) -> int:
        return int(self._P)

    def parameters(self, recurse: bool = True):
        return self.base_model.parameters()

    def named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        seen = set()
        for i, st in enumerate(self._seq_stages):
            owner = st.base_model if isinstance(st, SegmentedAdaptor) else st
            if not isinstance(owner, torch.nn.Module): continue
            for name, p in owner.named_parameters():
                pid = id(p)
                if pid in seen and remove_duplicate: continue
                seen.add(pid)
                yield f"{prefix}stage{i}.{name}", p

    def named_buffers(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        seen = set()
        for i, st in enumerate(self._seq_stages):
            owner = st.base_model if isinstance(st, SegmentedAdaptor) else st
            if not isinstance(owner, torch.nn.Module): continue
            for name, b in owner.named_buffers():
                bid = id(b)
                if bid in seen and remove_duplicate: continue
                seen.add(bid)
                yield f"{prefix}stage{i}.{name}", b

    def extra_repr(self) -> str:
        rows = [f"stages = {len(self._seq_stages)},   P_total (OSTP) = {self._P}"]
        for i, (st, sz) in enumerate(zip(self._seq_stages, self._sizes_ostp)):
            rows.append(f"  ({i}) {st.__class__.__name__:<20}  P = {sz}")
        return "\n".join(rows)

    @property
    def device(self):
        try: return next(self.parameters()).device
        except StopIteration: return torch.device('cpu')

    # Forward hooks / passthroughs
    def pre_block(self, _theta: torch.Tensor, **kw) -> None:
        for st in self._seq_stages:
            if hasattr(st, "pre_block"): st.pre_block(_theta, **kw)

    def forward(self, x):
        for st in self._seq_stages:
            x = st(x)
        return x

    def _forward_until(self, idx, x):
        with torch.no_grad():
            for k in range(idx):
                x = self._seq_stages[k](x)
        return x

    # Internal helpers for analytic chain
    def _is_nonseparable(self) -> bool:
        if len(self._seq_stages) <= 1: return False
        if isinstance(self._seq_stages[-1], SegmentedAdaptor):
            O = int(self._seq_stages[-1].base_model.Nout_size)
        else:
            Nx0 = self._seq_stages[0].base_model.Nx_size if isinstance(self._seq_stages[0], SegmentedAdaptor) else 1
            try:
                dt = next(self.parameters()).dtype
            except StopIteration:
                dt = torch.float32
            x_probe = torch.zeros(1, Nx0, device=self.device, dtype=dt)
            O = int(self.forward(x_probe).shape[-1])
        if O <= 1: return False
        bm = self.base_model
        dmp = getattr(bm, "all_dimension_map", None)
        if not isinstance(dmp, torch.Tensor): return False
        return bool((dmp == -1).any().item())

    def _subspace_index(self, out_dim, device):
        if out_dim is None:
            return torch.arange(self._P, device=device, dtype=torch.long)
        dmp = self.base_model.all_dimension_map.to(device=device, dtype=torch.long)
        mask = (dmp == -1) | (dmp == int(out_dim))
        idx  = torch.nonzero(mask, as_tuple=False).flatten()
        if idx.numel() == 0:
            raise RuntimeError(f"SequentialAdaptor: empty subspace for out_dim={out_dim}")
        return idx

    def _row_weights(self, cache, out_dim, device):
        w_t = cache.get('sample_weights', None)
        s   = cache.get('row_weight_scalar', 1.0)
        if w_t is None: return None, float(s)
        if out_dim is None:
            return w_t.reshape(-1).to(device=device), 1.0
        else:
            if w_t.ndim == 2: w = w_t[:, int(out_dim)].to(device=device)
            else:             w = w_t.to(device=device)
            return w, 1.0

    def _wants_full_columns(self, cache, out_dim):
        return (out_dim is not None) and (int(cache['S'] * cache['Pseg']) == int(self._P))

    # Caches ----------------------------------------------------------------
    def build_cache(self, data, **kw):
        act, y, *_ = data
        caches, values = [], []
        for st in self._seq_stages:
            c = st.build_cache((act, y), **kw)
            caches.append(c)
            values.append(c['f'].detach())
            act = values[-1]

        # ensure composite maps
        bm = self.base_model
        if not hasattr(bm, "all_dimension_map") or not isinstance(bm.all_dimension_map, torch.Tensor) \
        or int(bm.all_dimension_map.numel()) != int(self._P):
            # choose S from first segmented stage; otherwise S=1
            S = 1
            for st in self._seq_stages:
                if isinstance(st, SegmentedAdaptor):
                    S = int(st.base_model.num_segments); break
            seg_all = torch.arange(S, device=self.device, dtype=torch.long)
            bm.build_global_map_for_all_segments(seg_all, int(seg_all.numel() or 1))

        O   = int(values[-1].shape[-1])
        dmp = bm.all_dimension_map.to(device=self.device, dtype=torch.long)
        base = int((dmp == -1).sum().item())
        col0 = int((dmp == 0).sum().item()) if O > 0 else 0
        nonsep = self._is_nonseparable()
        Pseg = int(self._P) if nonsep else (base + col0)

        return dict(
            x=data[0], y=y, f=values[-1],
            stage_caches=caches, stage_values=values,
            SegmentedModel=False, S=1, Pseg=Pseg, O=O,
        )

    @torch.no_grad()
    def spla_parameter_blocks(self, cache=None, solved_context=None):
        if not isinstance(cache, dict) or "stage_caches" not in cache:
            return []
        ctx = dict(solved_context or {})
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        total_parameters = int(ctx.get("total_parameters", self._P) or self._P)
        solve_n = int(ctx.get("solve_n", total_parameters) or total_parameters)
        blocks = []
        for i, (stage, stage_cache, stage_offset) in enumerate(
            zip(self._seq_stages, cache["stage_caches"], self._offsets)
        ):
            hook = getattr(stage, "spla_parameter_blocks", None)
            if not callable(hook):
                continue
            child_offset = provider_offset + int(stage_offset)
            child_ctx = {
                **ctx,
                "provider_offset": child_offset,
                "total_parameters": total_parameters,
                "solve_n": solve_n,
                "stage_key": (ctx.get("stage_key", ("sequential", id(self))), "stage", int(i)),
                "block_key_prefix": ("sequential_stage", child_offset, int(i)),
            }
            for block in hook(stage_cache, child_ctx) or []:
                if isinstance(block, dict):
                    tagged = dict(block)
                    tagged["metadata"] = {
                        **dict(block.get("metadata", {}) or {}),
                        "wrapper": "SequentialAdaptor",
                        "wrapper_provider_id": id(self),
                        "stage": int(i),
                        "stage_parameter_offset": int(stage_offset),
                    }
                    blocks.append(tagged)
                else:
                    blocks.append(block)
        return blocks

    @torch.no_grad()
    def spla_solver_blocks(self, cache=None, solved_context=None):
        return self.spla_parameter_blocks(cache, solved_context)

    @torch.no_grad()
    def spla_atomic_hinges(self, cache, solved_context=None):
        if not isinstance(cache, dict) or "stage_caches" not in cache:
            return [], {}
        ctx = dict(solved_context or {})
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        total_parameters = int(ctx.get("total_parameters", self._P) or self._P)
        solve_n = int(ctx.get("solve_n", total_parameters) or total_parameters)
        descriptors = []
        geometries = {}
        for i, (stage, stage_cache, stage_offset) in enumerate(
            zip(self._seq_stages, cache["stage_caches"], self._offsets)
        ):
            hook = getattr(stage, "spla_atomic_hinges", None)
            if not callable(hook):
                continue
            child_offset = provider_offset + int(stage_offset)
            child_ctx = {
                **ctx,
                "provider_offset": child_offset,
                "total_parameters": total_parameters,
                "solve_n": solve_n,
                "stage_key": (ctx.get("stage_key", ("sequential", id(self))), "stage", int(i)),
                "block_key_prefix": ("sequential_stage", child_offset, int(i)),
            }
            descs, geoms = hook(stage_cache, child_ctx)
            for desc in descs or []:
                descriptors.append(
                    replace(
                        desc,
                        metadata={
                            **dict(desc.metadata),
                            "wrapper": "SequentialAdaptor",
                            "wrapper_provider_id": id(self),
                            "stage": int(i),
                            "stage_parameter_offset": int(stage_offset),
                        },
                    )
                )
            geometries.update(geoms or {})
        return descriptors, geometries

    @torch.no_grad()
    def spla_selected_normal(
        self,
        cache,
        selected,
        *,
        out_dim=None,
        row_weight=None,
        row_weight_scalar=None,
        normalize: bool = False,
    ):
        return None

    def spla_cache_semantics(self, cache=None):
        children = []
        stage_caches = cache.get("stage_caches", []) if isinstance(cache, dict) else []
        for i, stage in enumerate(self._seq_stages):
            hook = getattr(stage, "spla_cache_semantics", None)
            stage_cache = stage_caches[i] if i < len(stage_caches) else None
            children.append(dict(hook(stage_cache) if callable(hook) else {"provider": type(stage).__name__}))
        return {
            "provider": type(self).__name__,
            "index_space": "sequential_stage_parameter_offsets",
            "children": tuple(children),
            "hooks": {
                "spla_atomic_hinges": callable(getattr(self, "spla_atomic_hinges", None)),
                "spla_solver_blocks": callable(getattr(self, "spla_solver_blocks", None)),
                "spla_selected_normal": False,
                "spla_selected_normal_unavailable_reason": "sequential_residual_requires_composite_selected_normal",
            },
        }

    def residuals(self, cache, *_ , track_grad=False):
        r = cache['y'] - cache['f']
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        x, y, *_ = data
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x); r = y - f
        return r if track_grad else r.detach()

    # Analytic dF/dx --------------------------------------------------------
    def grad(self, cache_or_x, out_dim: int | None = None):
        use_cache = isinstance(cache_or_x, dict)
        if use_cache:
            outer_cache = cache_or_x
            inner = outer_cache.get('_sequential_inner')
            if inner is None:
                acts, y = outer_cache['x'], outer_cache['y']; inner=[]
                for st in self._seq_stages:
                    ck = st.build_cache((acts, y)); inner.append(ck); acts = ck['f'].detach()
                outer_cache['_sequential_inner'] = inner
            x0 = outer_cache['x']
        else:
            x0 = cache_or_x; acts = x0; inner=[]
            for st in self._seq_stages:
                inner.append(acts); acts = st(acts)
        J_tot = None
        for st, ck in zip(self._seq_stages, inner):
            Jk = st.grad(ck, out_dim=None)
            J_tot = Jk if J_tot is None else torch.einsum('boi,bik->bok', Jk, J_tot)
        return J_tot[:, out_dim] if out_dim is not None else J_tot

    # ----------------------------------------------------------
    # projected trace of input Hessians (correctness-first path)
    # ----------------------------------------------------------
    def _trace_projection_for_output(self, cache, x, out_dim):
        B, Nx = int(x.shape[0]), int(x.shape[1])
        O = int(cache.get('O', getattr(cache.get('f', None), 'shape', [0, 1])[-1]))

        proj = cache.get('trace_projection', None)
        if proj is None:
            eye = torch.eye(Nx, device=x.device, dtype=x.dtype)
            return eye.view(1, Nx, Nx).expand(B, Nx, Nx)

        proj = torch.as_tensor(proj, device=x.device, dtype=x.dtype)
        if proj.ndim == 3:
            pass
        elif proj.ndim == 4:
            if proj.size(1) == 1:
                proj = proj[:, 0]
            elif proj.size(1) == O:
                proj = proj[:, int(out_dim)]
            else:
                raise RuntimeError(
                    f"trace_projection bad output axis {tuple(proj.shape)} for out_dim={out_dim} and O={O}"
                )
        else:
            raise RuntimeError(
                f"trace_projection must have shape (B,Nx,Nx) or (B,O,Nx,Nx); got {tuple(proj.shape)}"
            )

        if proj.shape != (B, Nx, Nx):
            raise RuntimeError(
                f"trace_projection bad shape {tuple(proj.shape)} for x with shape {tuple(x.shape)}"
            )
        return proj

    @staticmethod
    def _flatten_param_grads(params, grads, *, device, dtype):
        if not params:
            return torch.zeros(0, device=device, dtype=dtype)
        rows = []
        for p, g in zip(params, grads):
            rows.append((torch.zeros_like(p) if g is None else g).reshape(-1))
        return torch.cat(rows, dim=0)

    def _trace_param_grad_vector(self, scalar):
        rows = []
        device, dtype = scalar.device, scalar.dtype

        for st in self._seq_stages:
            if isinstance(st, SegmentedAdaptor):
                params = list(st.base_model.parameters())
                grads = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True) if params else ()
                g_tsop = self._flatten_param_grads(params, grads, device=device, dtype=dtype)
                rows.append(tsop_to_ostp(g_tsop, st.base_model))
            else:
                params = list(st.parameters())
                grads = torch.autograd.grad(scalar, params, retain_graph=True, allow_unused=True) if params else ()
                rows.append(self._flatten_param_grads(params, grads, device=device, dtype=dtype))

        return torch.cat(rows, dim=0) if rows else torch.zeros(0, device=device, dtype=dtype)

    def _trace_values_with_graph(self, cache, out_dim=None):
        if not self._trace_autograd_notice_shown:
            warnings.warn(
                "\033[35m[SequentialAdaptor] NOTE - projected-trace path is not optimized and passes through autograd.\033[0m",
                RuntimeWarning,
                stacklevel=2,
            )
            self._trace_autograd_notice_shown = True
        x = cache['x'].detach().clone().requires_grad_(True)
        f = self.forward(x)
        if f.ndim == 1:
            f = f.unsqueeze(-1)

        outputs = range(f.shape[1]) if out_dim is None else [int(out_dim)]
        vals = []
        for o in outputs:
            g = torch.autograd.grad(
                f[:, o].sum(), x, create_graph=True, retain_graph=True
            )[0]
            proj = self._trace_projection_for_output(cache, x, o)
            F = torch.einsum('bij,bj->bi', proj, g)

            div_terms = []
            for i in range(x.shape[1]):
                dFi_dx = torch.autograd.grad(
                    F[:, i].sum(), x, create_graph=True, retain_graph=True
                )[0]
                div_terms.append(dFi_dx[:, i])
            vals.append(torch.stack(div_terms, dim=-1).sum(dim=-1))

        if out_dim is None:
            return torch.stack(vals, dim=1)
        return vals[0]

    def _trace_param_jacobian(self, cache, out_dim=None):
        vals = self._trace_values_with_graph(cache, out_dim=out_dim)
        if out_dim is None:
            B, O = vals.shape
            rows = []
            for b in range(B):
                rows_b = []
                for o in range(O):
                    rows_b.append(self._trace_param_grad_vector(vals[b, o]))
                rows.append(torch.stack(rows_b, dim=0))
            return torch.stack(rows, dim=0)

        B = vals.shape[0]
        rows = [self._trace_param_grad_vector(vals[b]) for b in range(B)]
        return torch.stack(rows, dim=0)

    def _trace_sample_weights(self, cache, out_dim=None, *, device=None, dtype=None):
        w = cache.get('sample_weights', None)
        if w is None:
            return None

        x = cache['x']
        B = int(x.shape[0])
        O = int(cache['O'])
        device = x.device if device is None else device
        dtype = x.dtype if dtype is None else dtype

        w = torch.as_tensor(w, device=device, dtype=dtype)
        if out_dim is None:
            if w.ndim == 1 and w.numel() == B:
                return w.view(B, 1).expand(B, O)
            if w.ndim == 2 and w.size(0) == B and w.size(1) == 1:
                return w.expand(B, O)
            if w.ndim == 2 and w.size(0) == B and w.size(1) == O:
                return w
        else:
            if w.ndim == 1 and w.numel() == B:
                return w
            if w.ndim == 2 and w.size(0) == B and w.size(1) == 1:
                return w[:, 0]
            if w.ndim == 2 and w.size(0) == B and w.size(1) == O:
                return w[:, int(out_dim)]

        raise RuntimeError(
            f"Unexpected sample_weights shape {tuple(w.shape)} for B={B}, O={O}, out_dim={out_dim}"
        )

    def _trace_column_index(self, cache, out_dim, device):
        if out_dim is None or self._wants_full_columns(cache, out_dim):
            return None
        return self._subspace_index(out_dim, device)

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        return self._trace_values_with_graph(cache, out_dim=out_dim)

    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        J = self._trace_param_jacobian(cache, out_dim=out_dim)

        if out_dim is None:
            O = int(cache['O'])
            if torch.is_tensor(v) and v.ndim == 2 and v.size(0) == O:
                return torch.einsum('bop,op->bo', J, v)
            return torch.einsum('bop,p->bo', J, v.reshape(-1))

        v = v.reshape(-1)
        idx = self._trace_column_index(cache, out_dim, J.device)
        if idx is None:
            return J.matmul(v)
        if v.numel() == self._P:
            return J.matmul(v)
        return J.index_select(1, idx).matmul(v)

    def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        J = self._trace_param_jacobian(cache, out_dim=out_dim)

        if out_dim is None:
            w = w if w.ndim == 2 else w.view(-1, 1)
            return torch.einsum('bo,bop->op', w, J)

        w = w.reshape(-1)
        idx = self._trace_column_index(cache, out_dim, J.device)
        if idx is None:
            return J.t().matmul(w).unsqueeze(0)
        return J.index_select(1, idx).t().matmul(w).unsqueeze(0)

    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        if out_dim is None:
            J = self._trace_param_jacobian(cache, out_dim=None)
            w = self._trace_sample_weights(cache, out_dim=None, device=J.device, dtype=J.dtype)
            if w is None:
                return torch.einsum('bop,bop->op', J, J)
            return torch.einsum('bo,bop->op', w, J * J)

        J = self._trace_param_jacobian(cache, out_dim=out_dim)
        idx = self._trace_column_index(cache, out_dim, J.device)
        if idx is not None:
            J = J.index_select(1, idx)
        w = self._trace_sample_weights(cache, out_dim=out_dim, device=J.device, dtype=J.dtype)
        if w is None:
            d = torch.einsum('bp,bp->p', J, J)
        else:
            d = torch.einsum('b,bp->p', w, J * J)
        return d.unsqueeze(0)

    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        if out_dim is None:
            J = self._trace_param_jacobian(cache, out_dim=None)
            w = self._trace_sample_weights(cache, out_dim=None, device=J.device, dtype=J.dtype)
            if w is None:
                return torch.einsum('bop,boq->opq', J, J)
            return torch.einsum('bo,bop,boq->opq', w, J, J)

        J = self._trace_param_jacobian(cache, out_dim=out_dim)
        idx = self._trace_column_index(cache, out_dim, J.device)
        if idx is not None:
            J = J.index_select(1, idx)
        w = self._trace_sample_weights(cache, out_dim=out_dim, device=J.device, dtype=J.dtype)
        if w is None:
            H = torch.einsum('bp,bq->pq', J, J)
        else:
            H = torch.einsum('b,bp,bq->pq', w, J, J)
        return H.unsqueeze(0)

    # J·v -------------------------------------------------------------------
    def jvp(self, cache, v, out_dim=None):
        inner = cache.get('_sequential_inner')
        if inner is None:
            acts, y = cache['x'], cache['y']; inner = []
            for st in self._seq_stages:
                ck = st.build_cache((acts, y)); inner.append(ck)
                acts = ck['f'].detach()
            cache['_sequential_inner'] = inner

        # split v: full chain vs per‑output subspace (use dmp)
        if out_dim is None or v.numel() == self._P:
            split_sizes = self._sizes_ostp[:]
        else:
            dmp = self.base_model.all_dimension_map.to(v.device, dtype=torch.long)
            split_sizes = []
            for off, sz in zip(self._offsets, self._sizes_ostp):
                dm_k = dmp[off:off+sz]
                keep = (dm_k == -1) | (dm_k == int(out_dim))
                split_sizes.append(int(keep.sum().item()))
            assert sum(split_sizes) == v.numel(), "jvp: split size mismatch"
        v_blocks = v.split(split_sizes, dim=-1)

        tang = None
        nst  = len(self._seq_stages)
        for idx, (st, vk, ck, sz_stage) in enumerate(zip(self._seq_stages, v_blocks, inner, self._sizes_ostp)):
            last   = (idx == nst - 1)
            dv_par = None
            if vk.numel():
                if last and out_dim is not None and isinstance(st, SegmentedAdaptor):
                    O_k = int(ck['O'])
                    if O_k > 0:
                        if sz_stage % O_k != 0:
                            raise RuntimeError(f"jvp: stage OSTP size {sz_stage} not divisible by O_k={O_k}")
                        slice_len = sz_stage // O_k
                    else:
                        slice_len = sz_stage
                    beg = int(out_dim) * slice_len
                    dv_par = st.jvp(ck, vk[beg:beg+slice_len].contiguous(), out_dim=int(out_dim))  # (B,)
                else:
                    dv_par = st.jvp(ck, vk, out_dim=int(out_dim) if (last and out_dim is not None) else None)  # (B,•)

            if tang is not None:
                if tang.ndim == 1: tang = tang.unsqueeze(1)
                Jx = self._get_J_in(st, ck)                         # (B,O_k,I_k)
                tang = torch.einsum('boi,bi->bo', Jx, tang)

            if last and out_dim is not None and dv_par is not None:
                tang_k = tang[:, int(out_dim)] if tang is not None else 0
                tang   = tang_k + dv_par
            else:
                if dv_par is not None: tang = dv_par if tang is None else tang + dv_par
        if out_dim is not None and tang.ndim == 2: tang = tang.squeeze(1)
        return tang

    # Jᵀ·w ------------------------------------------------------------------
    def vjp(self, cache, w, out_dim=None):
        inner = cache.get('_sequential_inner')
        if inner is None:
            acts, y = cache['x'], cache['y']; inner = []
            for st in self._seq_stages:
                ck = st.build_cache((acts, y)); inner.append(ck)
                acts = ck['f'].detach()
            cache['_sequential_inner'] = inner

        cot = w.squeeze(1) if (w.ndim == 2 and w.shape[1] == 1) else w
        rev_stages = list(zip(self._seq_stages, inner, self._sizes_ostp))[::-1]
        separable = not self._is_nonseparable()

        # non‑separable + all outputs → return (O_L, P_total)
        if out_dim is None and not separable:
            O_L = int(rev_stages[0][1]['O'])
            rows = []
            for k in range(O_L):
                cot_k = cot[:, k] if cot.ndim == 2 else cot.squeeze()
                stage_chunks = []
                cot_prev = None
                for ri, (st, ck, sz) in enumerate(rev_stages):
                    is_last_fwd = (ri == 0)
                    O_k = int(ck['O'])

                    # parameter gradient for this stage (row k)
                    if sz:
                        if is_last_fwd:
                            g_slice = st.vjp(ck, cot_k, out_dim=k)              # (1, slice_len) or (1,P_k)
                            if isinstance(st, SegmentedAdaptor):
                                slice_len = g_slice.shape[1]
                                offset    = k * slice_len
                                g_stage   = torch.nn.functional.pad(g_slice, (offset, sz - offset - slice_len))
                            else:
                                g_stage = g_slice
                        else:
                            cot_here = cot_prev                                 # (B, O_k)
                            if isinstance(st, SegmentedAdaptor):
                                g_block = st.vjp(ck, cot_here, out_dim=None)     # (O_k, S·Pseg)
                                if O_k > 0 and (sz % O_k) != 0:
                                    raise RuntimeError(f"vjp: stage OSTP size {sz} not divisible by O_k={O_k}")
                                g_stage = g_block.reshape(1, -1).contiguous()
                            else:
                                parts = []
                                for o in range(O_k):
                                    cot_col = cot_here[:, o]
                                    if torch.all(cot_col == 0): continue
                                    parts.append(st.vjp(ck, cot_col, out_dim=o)) # (1, P_k)
                                g_stage = (torch.sum(torch.cat(parts, 0), 0, keepdim=True)
                                        if parts else
                                        torch.zeros(1, sz, dtype=cot_here.dtype, device=cot_here.device))
                        stage_chunks.append(g_stage)

                    # propagate cotangent
                    Jx = self._get_J_in(st, ck)                                 # (B, O_k, I_prev)
                    if is_last_fwd:
                        one_hot = torch.nn.functional.one_hot(torch.tensor(k, device=cot_k.device), num_classes=O_L).to(cot_k.dtype)
                        cot_full = cot_k.unsqueeze(-1) * one_hot                # (B, O_L)
                    else:
                        cot_full = cot_prev
                    cot_prev = torch.einsum('boi,bo->bi', Jx, cot_full)         # (B, I_prev) == (B, O_{k-1})
                rows.append(torch.cat(stage_chunks[::-1], dim=-1))
            return torch.cat(rows, dim=0)

        # separable (or column-filtered)
        grads = []
        for ri, (st, ck, sz) in enumerate(rev_stages):
            is_last_fwd = (ri == 0)
            O_k = int(ck['O'])

            if is_last_fwd and out_dim is not None:
                cot_vec = cot.squeeze()
                one_hot = torch.nn.functional.one_hot(torch.tensor(out_dim, device=cot.device), num_classes=O_k).to(cot.dtype)
                cot_full = cot_vec.unsqueeze(-1) * one_hot     # (B, O_k) with only column k
            else:
                cot_full = cot if cot.ndim == 2 else cot.unsqueeze(1)

            if sz:
                if is_last_fwd and out_dim is not None:
                    g_slice = st.vjp(ck, cot_vec, out_dim=out_dim)
                    if isinstance(st, SegmentedAdaptor):
                        slice_len = g_slice.shape[1]
                        offset    = int(out_dim) * slice_len
                        g_stage   = torch.nn.functional.pad(g_slice, (offset, sz - offset - slice_len))
                    else:
                        g_stage = g_slice
                else:
                    if isinstance(st, SegmentedAdaptor):
                        g_block = st.vjp(ck, cot_full, out_dim=None)    # (O_k, S·Pseg)
                        g_stage = g_block.reshape(1, -1)
                    else:
                        parts = []
                        for o in range(O_k):
                            cot_col = cot_full[:, o]
                            if torch.all(cot_col == 0): continue
                            parts.append(st.vjp(ck, cot_col, out_dim=o))         # (1, P_k)
                        g_stage = (torch.sum(torch.cat(parts, 0), 0, keepdim=True)
                                if parts else
                                torch.zeros(1, sz, dtype=cot_full.dtype, device=cot_full.device))
                grads.append(g_stage)

            if ri != len(rev_stages) - 1:
                Jx = self._get_J_in(st, ck)                                     # (B, O_k, I_k)
                cot = torch.einsum('boi,bo->bi', Jx, cot_full)                  # (B, I_k)
        return torch.cat(grads[::-1], dim=-1) if grads else cot.new_zeros(1, self._P)

    # ----------------------------------------------------------
    # helper - return ∂f_k / ∂y_{k-1} cached in c   (B, O_k, O_prev)
    # ----------------------------------------------------------
    @staticmethod
    def _get_J_in(stage, cache_stage):
        if 'J_in' not in cache_stage:
            cache_stage['J_in'] = stage.grad(cache_stage)
        return cache_stage['J_in']

    def _jacobian(self, cache, *, out_dim=None):
        """
        Build the explicit chain Jacobian when **all stages are SegmentedAdaptor**.
        Returns:
            (B, O_L, P_total) or (B, P_total) when out_dim is not None.
        """
        if not self._all_segmented:
            return None
        J_total = None
        for st, c in zip(self._seq_stages, cache['stage_caches']):
            # ∂f_k / ∂θ_k   from segmented stage (analytic, cached inside st)
            Jθ = st._get_jacobian(c)   # (B, O_k, P_k)
            if J_total is None:
                J_total = Jθ
                continue
            # chain rule: carry previous parameters through ∂f_k/∂y_{k-1}
            J_in = self._get_J_in(st, c)                  # (B, O_k, O_prev)
            J_prev = torch.einsum('bio,bop->bip', J_in, J_total)  # (B,O_k,P_prev)
            J_total = torch.cat((J_prev, Jθ), dim=-1)     # (B,O_k,P_accum)
        return J_total[:, out_dim] if out_dim is not None else J_total

    def diag(self, cache, out_dim=None):
        J = self._jacobian(cache, out_dim=out_dim)
        if J is not None:
            J = J.reshape(-1, J.size(-1))
            return (J.square()).sum(0).contiguous()
        # matrix-free with subspace handling
        Jm = self._jacobian(cache, out_dim=out_dim)  # (B,O,P) or None
        if Jm is not None and Jm.ndim == 3:
            Jk = Jm.reshape(-1, Jm.size(-1))
            return (Jk.square()).sum(0).contiguous()
        # fallback: select subspace if needed
        P = self._P if self._wants_full_columns(cache, out_dim) else int(self._subspace_index(out_dim, cache['x'].device).numel())
        eye = torch.eye(P, dtype=cache['x'].dtype, device=cache['x'].device)
        # weighed sum of squares via J·e_i
        colsq = []
        for i in range(P):
            vi = eye[i]
            Ji = self.jvp(cache, vi, out_dim=out_dim).reshape(-1)
            w, s = self._row_weights(cache, out_dim, Ji.device)
            if w is not None: colsq.append((Ji.square() * w).sum() * s)
            else:             colsq.append(Ji.square().sum() * s)
        return torch.stack(colsq)

    def hvp(self, cache, v, out_dim=None):
        return self.vjp(cache, self.jvp(cache, v, out_dim=out_dim), out_dim=out_dim).squeeze(0)

    def dense(self, cache, out_dim=None):
        J = self._jacobian(cache, out_dim=out_dim)
        if J is not None:
            J = J.reshape(-1, J.size(-1))
            return J.t().matmul(J).contiguous()
        # matrix-free assembly with weighting
        P = self._P if self._wants_full_columns(cache, out_dim) else int(self._subspace_index(out_dim, cache['x'].device).numel())
        eye = torch.eye(P, dtype=cache['x'].dtype, device=cache['x'].device)
        cols = []
        for i in range(P):
            vi = eye[i]
            Ji = self.jvp(cache, vi, out_dim=out_dim).reshape(-1)
            w, s = self._row_weights(cache, out_dim, Ji.device)
            if w is not None: Ji = Ji * w.sqrt()
            cols.append(Ji)
        Jk = torch.stack(cols, dim=1)  # (rows, P)
        H = Jk.t().matmul(Jk)
        if s != 1.0: H = H * s
        return H.contiguous()

    def prepare_epoch(self, epoch: int, *, device):
        residual_rows_changed = False
        for st in self._seq_stages:
            if hasattr(st, "prepare_epoch"):
                changed = st.prepare_epoch(epoch, device=device)
                residual_rows_changed = residual_rows_changed or (
                    provider_residual_rows_changed(st, changed)
                )
        # rebuild composite maps (respect any stage reordering/shuffle)
        # choose S from first segmented stage; otherwise S=1
        S = 1
        for st in self._seq_stages:
            if isinstance(st, SegmentedAdaptor):
                S = int(st.base_model.num_segments); break
        seg_all = torch.arange(S, device=device, dtype=torch.long)
        self.base_model.build_global_map_for_all_segments(seg_all, int(seg_all.numel() or 1))
        return residual_rows_changed

    def blocks(self, *_ , **__):
        dev = self.device; P = int(self._P)
        if P == 0:
            yield dict(
                segments=None,
                global_map=torch.empty(0, dtype=torch.long, device=dev),
                analytic_map=torch.empty(0, dtype=torch.long, device=dev),
                dimension_map=None,
                weight=1.0,
                owner=id(self),
            ); return
        bm = self.base_model
        # choose S from first segmented stage; otherwise S=1
        S = 1
        for st in self._seq_stages:
            if isinstance(st, SegmentedAdaptor):
                S = int(st.base_model.num_segments); break
        seg_all = torch.arange(S, device=dev, dtype=torch.long)
        bm.build_global_map_for_all_segments(seg_all, int(seg_all.numel() or 1))
        ana = bm.all_global_map.to(device=dev, dtype=torch.long)        # OSTP→TSOP
        dmp = getattr(bm, "all_dimension_map", None)
        if not isinstance(dmp, torch.Tensor) or dmp.numel() != ana.numel():
            dmp = torch.full((P,), -1, device=dev, dtype=torch.long)
        gmap = ana.clone()
        yield dict(
            segments=None,
            global_map=gmap,
            analytic_map=ana,
            dimension_map=dmp,
            param_idx=gmap,
            weight=1.0,
            owner=id(self),
        )

    def linear_refinement(self, residual_modules, device,
                        lam_LM: float, ridge_val: float = 1e-5):

        # ------------------------------------------------------ find last stage
        idx_last = max(i for i, st in enumerate(self._seq_stages)
                    if hasattr(st, "linear_refinement"))
        stage    = self._seq_stages[idx_last]

        # Build *temporary* residual-modules whose x = activations after stage0
        temp_resmods = []
        for rm in residual_modules:
            if rm.dataloader is None:
                continue

            class _TmpRM(type(rm)):      # lightweight wrapper
                def get_data_batch(self_inner, batch, device):
                    x_raw, y, y_sigma = rm.get_data_batch(batch, device)
                    x_mid = self._forward_until(idx_last, x_raw.to(device))
                    if y_sigma is not None:
                        return x_mid, y.to(device), y_sigma.to(device)
                    return x_mid, y.to(device), None

            tmp = _TmpRM(providers=[stage], dataloader=rm.dataloader, device=device)
            temp_resmods.append(tmp)

        idx_tsop, vals = stage.linear_refinement(
                temp_resmods, device, lam_LM, ridge_val)

        if idx_tsop is None:            # stage decided to skip the update
            return None, None

        # ---------------------------------------------------- stage‑TSOP -> chain‑TSOP
        # The stage returned indices in its own **TSOP**; the working vector is also TSOP.
        # Lift them into the chain’s TSOP by adding the per‑stage TSOP offset.
        tsop_off = int(sum(self._sizes_tsop[:idx_last]))
        idx_loc  = idx_tsop + tsop_off
        # Report indices in this provider’s TSOP, lifted into global coords by provider_offset.
        off = int(provider_offset.get(id(self), 0))
        return (off + idx_loc), vals
