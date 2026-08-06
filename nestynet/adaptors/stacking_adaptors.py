# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math
import warnings
from dataclasses import replace
from typing import Any, Dict

import torch
from torch.func import functional_call, vmap

from nestynet.adaptors.adaptors import LAProvider, SegmentedAdaptor
from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp


class SingleSegmentedAdaptor(torch.nn.Module, LAProvider):
    """
    A *transparent* wrapper around an existing `SegmentedAdaptor`.
    Every call is delegated verbatim to the inner adaptor so the
    outside world sees exactly the same behaviour and parameter order.

        x  ->  inner SegmentedAdaptor  ->  f(x)

    Contract under the LOCAL -> UNIVERSAL plan:
      * Blocks yielded by this wrapper keep the inner adaptor's **LOCAL** maps
        untouched; the **optimizer** performs the one-and-only lift via `provider_offset`.
      * We only retag `owner` so the optimizer can bind blocks back to *this* wrapper.
    """
    def __init__(self, inner: SegmentedAdaptor):
        super().__init__()
        self.inner = inner                # registered sub-module

        # handy shortcuts the optimiser and analytic code expect
        self.P          = inner.num_parameters()
        self.O          = inner.base_model.Nout_size
        self.base_model = inner.base_model
        self.model      = inner.model
        self._device    = next(inner.parameters()).device

    # ------------------------------------------------------------------
    # attribute delegation - everything we do *not* override ourselves
    # is fetched transparently from the inner adaptor
    # ------------------------------------------------------------------
    def __getattr__(self, name):
        # 1) ask PyTorch's own Module machinery
        try:
            return super().__getattr__(name)      # looks into _modules,
                                                   # _parameters, _buffers ...
        except AttributeError:
            pass                                  # not found - delegate

        # 2) delegate to the wrapped adaptor
        return getattr(self.inner, name)

    # ──────────── *all* public API methods are simple proxies ──────────

    # parameter queries -------------------------------------------------
    def num_parameters(self) -> int:
        return self.inner.num_parameters()

    def named_parameters(self, *a, **k):
        yield from self.inner.named_parameters(*a, **k)

    # ------------------------------------------------------------------
    # forward / residuals
    # ------------------------------------------------------------------
    def forward(self, x, *a, **k):
        return self.inner(x, *a, **k)

    def build_cache(self, data, **kw):
        return self.inner.build_cache(data, **kw)

    def residuals(self, *a, **k):
        return self.inner.residuals(*a, **k)

    def residuals_lm(self, *a, **k):
        return self.inner.residuals_lm(*a, **k)

    def residual_hessian_jvp_from_cache(self, *a, **k):
        fn = getattr(self.inner, "residual_hessian_jvp_from_cache", None)
        if callable(fn):
            return fn(*a, **k)
        return None

    # ------------------------------------------------------------------
    # analytic linear-algebra ops
    # ------------------------------------------------------------------
    def jvp     (self, *a, **k): return self.inner.jvp(*a, **k)
    def vjp     (self, *a, **k): return self.inner.vjp(*a, **k)
    def jacobian(self, *a, **k): return self.inner.jacobian(*a, **k)
    def diag    (self, *a, **k): return self.inner.diag(*a, **k)
    def dense   (self, *a, **k): return self.inner.dense(*a, **k)
    def grad    (self, *a, **k): return self.inner.grad(*a, **k)
    def grad_grad(self, *a, **k):return self.inner.grad_grad(*a, **k)

    # ------------------------------------------------------------------
    # optimiser plumbing
    # ------------------------------------------------------------------
    def pre_block(self, p_vec, **kw):
        return self.inner.pre_block(p_vec, **kw)

    def blocks(self, *args, **kwargs):
        """
        Re-export the inner adaptor's blocks *unchanged* (LOCAL maps),
        but retag ownership so the optimiser binds them to this wrapper.
        UNIVERSAL lifting happens inside the optimiser.
        """
        for blk in self.inner.blocks(*args, **kwargs):
            # Retag ownership to this wrapper (keep everything else LOCAL)
            if isinstance(blk, dict):
                b = dict(blk)
                b["owner"] = id(self)
                yield b
            else:
                try:
                    setattr(blk, "owner", id(self))
                except Exception:
                    pass
                yield blk

    def linear_refinement(self, *a, **k):
        return getattr(self.inner, "linear_refinement", lambda *_: (None, None))(*a, **k)

    def prepare_epoch(self, epoch: int, *, device):
        if hasattr(self.inner, "prepare_epoch"):
            self.inner.prepare_epoch(epoch, device=device)

    # convenience
    @property
    def device(self):
        return self._device

class DualSegmentedAdaptor(torch.nn.Module, LAProvider):
    """
    Two `SegmentedAdaptor` stages composed in series but **flattened**
    into a single parameter vector, supporting **N-dimensional output**.

        x -> stage0 (Nx -> Nmid) -> stage1 (Nmid -> O) -> f(x)

    Notes
    -----
    * The parameter order is **OSTP**:
        [ stage-0 params  |  stage-1 params ]
    * Analytic methods use the chain rule by delegating to the child adaptors.
    * Unlike DualSegmentedAdaptor (scalar output), this class supports O >= 1.

    Sign convention
    ---------------
    Segmented models (e.g. ``G_Model``) expose **forward-map** helpers
    (their ``analytic_*`` methods), whereas ``SegmentedAdaptor`` (and therefore
    this dual adaptor) exposes **residual-oriented** operators for r=y-f:

        jvp(cache, v) -> -(J_f · v),      vjp(cache, w) -> -(J_fᵀ · w)

    Internally we do all chain-rule algebra in **forward** semantics and apply a
    single leading minus at the end to return residual semantics. Do **not** add
    extra sign flips in adaptors built from ``SegmentedAdaptor``.

    Higher-order derivatives (inputs)
    ---------------------------------
    With g(x)=∇ₓf and the input Hessian Hₓf:
        ∇ₓ r = -g,    Hₓ r = -Hₓ f,    tr(Hₓ r) = - tr(Hₓ f).

    Gauss-Newton blocks over parameters use JᵀJ and are sign-invariant.
    """
    # ------------------------------------------------------------------
    # Capability flags: advertise that this provider's native batched kernels
    # (``jvp_multi``/``vjp_multi``/``normal_matvec``/``normal_matmat``) accept
    # the *composite* cache (SegmentedModel=False).  MatFreeJTJ gates its fast
    # paths on ``SegmentedModel OR <flag>``; the flag is what tells the operator
    # "this method exists AND understands this cache kind", so the single-model
    # crash-avoidance gate stays intact for composites that do NOT advertise it.
    normal_matvec_accepts_composite_cache = True
    normal_matmat_accepts_composite_cache = True
    jvp_multi_accepts_composite_cache     = True
    vjp_multi_accepts_composite_cache     = True

    # The composite `_Composite` base_model already aggregates both stages'
    # parameter tensors, so the optimizer's registration walk must NOT also
    # descend into the (stage0/stage1) child adaptors — doing so registers the
    # same tensors a second time and doubles total_parameters (e.g. 1792 -> 3584),
    # which breaks linear-constraint sizing and the constrained solve.
    _registration_terminal = True

    # The all-outputs stage-0 kernel (one einsum pass over the hidden
    # channels) beats the per-channel GEMM loop only for small direction
    # counts: measured crossover on the paper-scale dual (B=2000, Nmid=5,
    # seg16, 1 CPU thread) is R~8, with the largest win (~1.7x) at R=1 —
    # exactly the PCG matvec.  For sketch-sized blocks the loop's plain
    # GEMMs win, so the fast path is gated on R.
    _allout_fastpath_max_R = 4

    # ------------------------------------------------------------------
    def __init__(self, stage0: SegmentedAdaptor, stage1: SegmentedAdaptor):
        super().__init__()
        self._stage0, self._stage1 = stage0, stage1

        # Complex compositions need two optional safeguards that are inert for
        # ordinary real-valued stacks: a principal-log branch margin and an
        # exact inter-stage scaling-gauge retraction.
        self._complex_branch_guard_enabled = False
        self._complex_branch_guard_margin = 0.0
        self._complex_branch_guard_stages = ("stage0", "stage1")
        self._dual_hidden_gauge_retraction_enabled = False
        self._dual_hidden_gauge_target_rms = 1.0
        self._dual_hidden_gauge_min_rms = 1.0e-10
        self._dual_hidden_gauge_tolerance = 1.0e-6
        self._last_hidden_gauge_info = None

        # DualSegmentedAdaptor supports multi-dimensional output (O >= 1)
        self.P0 = stage0.num_parameters()
        self.P1 = stage1.num_parameters()
        self.P  = self.P0 + self.P1
        self.O  = stage1.base_model.Nout_size  # N-dimensional output
        self._device = next(stage0.parameters()).device

        self._analytic_map = None
        self._idx_cache0   = None
        self._idx_cache1   = None
        self._trace_probe_fallback_notice_shown = False

        # Provide Laplacian-trace GN blocks so PDESegmentedAdaptor can use them.
        # (Implemented below in terms of trace-JVP; exact Gauss-Newton.)

        # expose a *composite* base_model so the optimiser can sync
        class _Composite:
            """Exactly the surface the optimiser touches."""

            def __init__(self, outer):
                self._o = outer
                bm0 = outer._stage0.base_model
                bm1 = outer._stage1.base_model

                # Combine per-type sizes across both stages (accounting for outputs)
                O0 = int(getattr(bm0, 'Nout_size', 1))
                O1 = int(getattr(bm1, 'Nout_size', 1))

                Na0 = int(getattr(bm0, 'Na', 0)); Nb0 = int(getattr(bm0, 'Nb', 0))
                Nc0 = int(getattr(bm0, 'Nc', 0)); NK0 = int(getattr(bm0, 'NK', 0))
                Na1 = int(getattr(bm1, 'Na', 0)); Nb1 = int(getattr(bm1, 'Nb', 0))
                Nc1 = int(getattr(bm1, 'Nc', 0)); NK1 = int(getattr(bm1, 'NK', 0))

                # Report per-segment totals across *all outputs* of both stages
                self.Na  = O0*Na0 + O1*Na1
                self.Nb  = O0*Nb0 + O1*Nb1
                self.Nc  = O0*Nc0 + O1*Nc1
                self.NK  = O0*NK0 + O1*NK1
                self.Psm = self.Na + self.Nb + self.Nc + self.NK

                self._perm_cache: Dict[int, torch.Tensor] = {}

            # ---- helpers ---------------------------------------------------
            def _tsop_width(self, bm) -> int:
                # Prefer a live global_map if present; otherwise count parameters.
                gm = getattr(bm, "all_global_map", None)
                if isinstance(gm, torch.Tensor) and gm.numel() > 0:
                    return int(gm.max().item()) + 1
                return sum(p.numel() for p in bm.parameters())

            # Keep these as read-only properties so they always reflect stage-0’s live state
            @property
            def device(self):
                return self._o._stage0.base_model.device

            @property
            def dtype(self):
                return self._o._stage0.base_model.dtype

            @property
            def num_segments(self):
                return self._o._stage0.base_model.num_segments

            # ——— make the composite quack like a single segmented base model ———
            @property
            def num_parameters(self) -> int:
                # P = P0 + P1 from the outer DualSegmentedAdaptor
                return int(self._o.P)

            def get_parameters(self):
                """
                Return 4 lists of tensors (a_pieces, b_pieces, c_pieces, K_pieces)
                in **TSOP** for the *combined* (stage0 + stage1) model.
                """
                a0, b0, c0, K0 = self._o._stage0.base_model.get_parameters()
                a1, b1, c1, K1 = self._o._stage1.base_model.get_parameters()
                return (a0 + a1, b0 + b1, c0 + c1, K0 + K1)

            def _concat_seed_pieces(self, attr: str):
                bm0 = self._o._stage0.base_model
                bm1 = self._o._stage1.base_model
                return list(getattr(bm0, attr, ())) + list(getattr(bm1, attr, ()))

            @property
            def _seed_a(self):
                return self._concat_seed_pieces("_seed_a")

            @property
            def _seed_b(self):
                return self._concat_seed_pieces("_seed_b")

            @property
            def _seed_c(self):
                return self._concat_seed_pieces("_seed_c")

            @property
            def _seed_K(self):
                return self._concat_seed_pieces("_seed_K")

            def build_global_map_for_all_segments(self, all_segments: torch.Tensor, block_size: int):
                """
                Build a *combined* OSTP map so ostp_to_tsop(..., bm) works against the composite.
                """
                bm0 = self._o._stage0.base_model
                bm1 = self._o._stage1.base_model
                bm0.build_global_map_for_all_segments(all_segments, block_size)
                bm1.build_global_map_for_all_segments(all_segments, block_size)
                # Offset stage-1 by **TSOP width** of stage-0, not by P0 (OSTP length).
                tsop0 = self._tsop_width(bm0)
                self.all_global_map    = torch.cat([bm0.all_global_map,
                                                    bm1.all_global_map + tsop0])
                # Dimension map is only used for separability bookkeeping; safe to concat.
                self.all_dimension_map = torch.zeros_like(self.all_global_map, dtype=torch.long, device=self.device)
                # Keep a permutation for fast OSTP->TSOP if callers prefer that path.
                inv0 = torch.argsort(bm0.all_global_map, stable=True)
                inv1 = torch.argsort(bm1.all_global_map, stable=True) + tsop0
                self._perm_cache[block_size] = torch.cat([inv0, inv1]).to(self.device)

            @property
            def Nout_size(self):
                # scalar output at the composite level
                return self._o._stage1.base_model.Nout_size

            # --- ensure callers get the *composite* cache, not stage-0's ---
            def build_cache(self, data, **kw):
                # forwards any kwargs (including 'segments') to the outer
                return self._o.build_cache(data, **kw)

            # --------------------------------------------------------------
            # required by _refresh_NestyNet_params  ------------------------
            # --------------------------------------------------------------
            def set_fitting_parameters(self, a_idx, b_idx, c_idx, K_idx):
                """
                The dual adaptor emits fit lists in composite 'dimension-space':
                - Stage-0 entries are 0..(P0_type-1)
                - Stage-1 entries are (P0 + local_stage1_index)
                We split by threshold P0 and subtract P0 for stage-1 before forwarding.
                """
                P0 = int(self._o.P0)
                dev = self.device

                def _to_tensor(ids):
                    if ids is None:
                        return None
                    if isinstance(ids, slice):
                        if ids.step not in (None, 1):
                            raise ValueError("fit-index slices must have step 1")
                        return torch.arange(ids.start, ids.stop, device=dev, dtype=torch.long)
                    t = torch.as_tensor(ids, device=dev, dtype=torch.long)
                    return t if t.numel() else None

                def _split_deoffset(ids):
                    ids = _to_tensor(ids)
                    if ids is None:
                        return None, None
                    m1   = (ids >= P0)                  # stage-1 region is offset by +P0
                    ids0 = ids[~m1]
                    ids1 = ids[m1] - P0
                    if ids0.numel() == 0: ids0 = None
                    if ids1.numel() == 0: ids1 = None
                    return ids0, ids1

                a0, a1 = _split_deoffset(a_idx)
                b0, b1 = _split_deoffset(b_idx)
                c0, c1 = _split_deoffset(c_idx)
                k0, k1 = _split_deoffset(K_idx)

                # Forward stage-local per-type lists
                self._o._stage0.base_model.set_fitting_parameters(a0, b0, c0, k0)
                self._o._stage1.base_model.set_fitting_parameters(a1, b1, c1, k1)

            def set_active_segments(self, seg_ids: torch.Tensor):
                """Propagate segment selection to both stages."""
                self._o._stage0.base_model.set_active_segments(seg_ids)
                self._o._stage1.base_model.set_active_segments(seg_ids)

            # required by torch.nn.utils.vector_to_parameters --------------
            def parameters(self):
                yield from self._o._stage0.base_model.parameters()
                yield from self._o._stage1.base_model.parameters()

            # --------------------------------------------------------------
            # LM-specific helpers (already present) ------------------------
            # --------------------------------------------------------------
            def update_model_parameters(self, p_tsop: torch.Tensor):
                o = self._o
                # Split the incoming **TSOP** vector at the TSOP boundary.
                bm0 = o._stage0.base_model
                tsop0 = self._tsop_width(bm0)
                p0, p1 = p_tsop[:tsop0], p_tsop[tsop0:]
                o._stage0.base_model.update_model_parameters(p0)
                o._stage1.base_model.update_model_parameters(p1)

            def load_full_parameters_tsop_(self, p_tsop: torch.Tensor):
                """Atomically load both stages from one authoritative TSOP vector."""
                bm0 = self._o._stage0.base_model
                bm1 = self._o._stage1.base_model
                tsop0 = self._tsop_width(bm0)
                p0, p1 = p_tsop[:tsop0], p_tsop[tsop0:]
                for bm, values in ((bm0, p0), (bm1, p1)):
                    load_full = getattr(bm, "load_full_parameters_tsop_", None)
                    if callable(load_full):
                        load_full(values)
                    else:
                        bm.update_model_parameters(values)
                        bm.commit_fixed_parameters_to_fit_()

            def commit_fixed_parameters_to_fit_(self):
                for bm in (self._o._stage0.base_model, self._o._stage1.base_model):
                    bm.commit_fixed_parameters_to_fit_()

            def commit_fit_parameters_to_fixed_(self):
                for bm in (self._o._stage0.base_model, self._o._stage1.base_model):
                    bm.commit_fit_parameters_to_fixed_()

            def _refresh_parameters_from_fixed(self):
                """Compatibility alias for fixed-to-fit synchronization."""
                self.commit_fixed_parameters_to_fit_()

            def _ensure_perm(self, block_size: int) -> torch.Tensor:
                o = self._o
                cache = self._perm_cache
                if block_size in cache:
                    return cache[block_size]

                perm0 = o._stage0.base_model._ensure_perm(block_size)
                tsop0 = self._tsop_width(o._stage0.base_model)
                perm1 = o._stage1.base_model._ensure_perm(block_size) + tsop0
                cache[block_size] = torch.cat([perm0, perm1])
                return cache[block_size]

            # --------------------------------------------------------------
            # generic delegation to stay future-proof ----------------------
            # --------------------------------------------------------------
            def __getattr__(self, name):
                # Guard against recursion during deepcopy/pickle (when _o isn't set yet)
                # Only block dunder methods; single-underscore methods need delegation
                if name.startswith('__'):
                    raise AttributeError(name)
                # first try stage-0's base_model
                return getattr(self._o._stage0.base_model, name)

            # ----- Laplacian (trace of Hessian wrt x) on the composite -----
            def grad_grad_trace_from_cache(self, cache, out_dim=None):
                # delegate to the outer dual adaptor (uses the composite cache shape)
                return self._o.grad_grad_trace_from_cache(cache, out_dim)

            def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
                return self._o.grad_grad_trace_analytic_vjp_from_cache(cache, w, out_dim)

            def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
                return self._o.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim)

            def grad_grad_analytic_vjp_from_cache(self, cache, W4, out_dim=None):
                return self._o.grad_grad_analytic_vjp_from_cache(cache, W4, out_dim)

            def grad_grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
                return self._o.grad_grad_analytic_jacobian_from_cache(cache, out_dim)

            def grad_grad_diag_from_cache(self, cache, out_dim=None, input_dims=None):
                return self._o.grad_grad_diag_from_cache(cache, out_dim=out_dim, input_dims=input_dims)

            def grad_grad_diag_analytic_jvp_from_cache(self, cache, v, out_dim=None, input_dims=None):
                return self._o.grad_grad_diag_analytic_jvp_from_cache(
                    cache, v, out_dim=out_dim, input_dims=input_dims
                )

            def grad_grad_diag_analytic_vjp_from_cache(self, cache, w, out_dim=None, input_dims=None):
                return self._o.grad_grad_diag_analytic_vjp_from_cache(
                    cache, w, out_dim=out_dim, input_dims=input_dims
                )

            def grad_grad_diag_analytic_jacobian_from_cache(self, cache, out_dim=None, input_dims=None):
                return self._o.grad_grad_diag_analytic_jacobian_from_cache(
                    cache, out_dim=out_dim, input_dims=input_dims
                )

            # expose trace GN so _TraceKernelView.has_trace() is True
            def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
                return self._o.grad_grad_trace_analytic_Hessian_from_cache(cache, out_dim)

            def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
                return self._o.grad_grad_trace_analytic_Hessian_diag_from_cache(cache, out_dim)

            # function-level (forward) parameter ops for BC rows
            def analytic_vjp_from_cache(self, cache, v, out_dim=None):
                # forward VJP: J_f^T v  (outer .vjp is residual‑oriented: J_r^T v = −J_f^T v)
                return - self._o.vjp(cache, v, out_dim)
            def analytic_jvp_from_cache(self, cache, v, out_dim=None):
                # forward JVP: J_f · v   (outer .jvp is residual‑oriented: J_r v = −J_f v)
                return - self._o.jvp(cache, v, out_dim)

        self.base_model = _Composite(self)
        object.__setattr__(self, "model", self) # alternative to self.model = self that avoids circular references

    def __getstate__(self):
        """Pickle without the local composite helper, which is rebuilt on load."""

        try:
            state = torch.nn.Module.__getstate__(self)
        except Exception:
            state = dict(getattr(self, "__dict__", {}))
        state.pop("base_model", None)
        state.pop("model", None)
        return state

    def __setstate__(self, state):
        """Restore a pickled dual adaptor and rebuild its composite base model."""

        torch.nn.Module.__setstate__(self, state)
        stage0 = getattr(self, "_stage0")
        stage1 = getattr(self, "_stage1")
        safety = {
            name: getattr(self, name, None)
            for name in (
                "_complex_branch_guard_enabled",
                "_complex_branch_guard_margin",
                "_complex_branch_guard_stages",
                "_dual_hidden_gauge_retraction_enabled",
                "_dual_hidden_gauge_target_rms",
                "_dual_hidden_gauge_min_rms",
                "_dual_hidden_gauge_tolerance",
                "_last_hidden_gauge_info",
            )
        }
        self.__init__(stage0, stage1)
        for name, value in safety.items():
            if value is not None:
                setattr(self, name, value)

    # ------------------------------------------------------------------
    #  Required by LAProvider / optimiser
    # ------------------------------------------------------------------
    # parameter introspection --------------------------------------------------
    def num_parameters(self) -> int:
        return self.P

    def named_parameters(self, *a, **k):
        # Prefix child names so stateless.functional_call can locate them,
        # and drop zero-sized params so jvp/grad strict-mode won't complain.
        for n, p in self._stage0.named_parameters(*a, **k):
            if p is not None and p.numel() > 0:
                yield f"stage0.{n}", p
        for n, p in self._stage1.named_parameters(*a, **k):
            if p is not None and p.numel() > 0:
                yield f"stage1.{n}", p

    def __getattr__(self, name):
        try:
            return torch.nn.Module.__getattr__(self, name)
        except AttributeError:
            # Hide Hessian hooks we do NOT implement at the composite level
            if name in (
                "grad_grad_trace_analytic_Hessian_from_cache",
                "grad_grad_trace_analytic_Hessian_diag_from_cache",
                "grad_grad_analytic_Hessian_from_cache",
                "grad_grad_analytic_Hessian_diag_from_cache",
            ):
                raise AttributeError(name)
            return getattr(self._stage0, name)

    def named_buffers(self, *a, **k):  # checkpointing / state dict
        for n, b in self._stage0.named_buffers(*a, **k):
            yield f"stage0.{n}", b
        for n, b in self._stage1.named_buffers(*a, **k):
            yield f"stage1.{n}", b

    # Backward-compatible public stage access (many downstream call sites expect these names).
    @property
    def stage0(self):
        return self._stage0

    @property
    def stage1(self):
        return self._stage1

    def configure_complex_branch_guard(
        self,
        *,
        enabled: bool = True,
        margin: float | None = None,
        stages=("stage0", "stage1"),
    ):
        """Reject trial states too close to a complex SoftPlus branch cut.

        When ``margin`` is omitted, use a dtype-aware roundoff standoff:
        ``max(1e-8, 0.6*sqrt(eps_real))``.
        """
        if margin is None:
            try:
                dtype = next(self.parameters()).dtype
            except StopIteration:
                dtype = torch.float64
            if dtype in (torch.complex64, torch.float32):
                real_dtype = torch.float32
            else:
                real_dtype = torch.float64
            margin = max(1.0e-8, 0.6 * math.sqrt(torch.finfo(real_dtype).eps))
        margin = float(margin)
        if margin < 0.0 or not math.isfinite(margin):
            raise ValueError("complex branch margin must be finite and non-negative")
        stages = tuple(str(stage) for stage in stages)
        bad = [stage for stage in stages if stage not in {"stage0", "stage1"}]
        if bad:
            raise ValueError(f"unknown dual stage(s) for branch guard: {bad}")
        self._complex_branch_guard_enabled = bool(enabled)
        self._complex_branch_guard_margin = margin
        self._complex_branch_guard_stages = stages
        return self

    def configure_hidden_scaling_gauge(
        self,
        *,
        enabled: bool = True,
        target_rms: float = 1.0,
        min_rms: float = 1.0e-10,
        tolerance: float = 1.0e-6,
    ):
        """Configure exact hidden-channel scale/phase gauge retraction."""
        target_rms = float(target_rms)
        min_rms = float(min_rms)
        tolerance = float(tolerance)
        if target_rms <= 0.0 or not math.isfinite(target_rms):
            raise ValueError("hidden gauge target_rms must be finite and positive")
        if min_rms < 0.0 or not math.isfinite(min_rms):
            raise ValueError("hidden gauge min_rms must be finite and non-negative")
        if tolerance < 0.0 or not math.isfinite(tolerance):
            raise ValueError("hidden gauge tolerance must be finite and non-negative")
        self._dual_hidden_gauge_retraction_enabled = bool(enabled)
        self._dual_hidden_gauge_target_rms = target_rms
        self._dual_hidden_gauge_min_rms = min_rms
        self._dual_hidden_gauge_tolerance = tolerance
        return self

    def _complex_branch_guard_status(self, cache) -> dict[str, Any]:
        margin = float(self._complex_branch_guard_margin)
        stage_minima = {}
        for stage_name in self._complex_branch_guard_stages:
            stage_cache = cache.get(stage_name, None) if isinstance(cache, dict) else None
            if not isinstance(stage_cache, dict):
                continue
            value = stage_cache.get("complex_softplus_branch_min", None)
            if value is None:
                continue
            value_t = torch.as_tensor(value)
            stage_minima[stage_name] = float(value_t.detach().real.cpu().item())
        min_margin = min(stage_minima.values()) if stage_minima else float("inf")
        return {
            "enabled": bool(self._complex_branch_guard_enabled),
            "required_margin": margin,
            "minimum_margin": min_margin,
            "stage_minima": stage_minima,
            "safe": (not self._complex_branch_guard_enabled) or (math.isfinite(min_margin) and min_margin >= margin),
        }

    @torch.no_grad()
    def retract_hidden_scaling_gauge_(self) -> bool:
        """Fix the exact ``a0[m] ↔ K1[:,m]`` complex scale/phase gauge.

        For each hidden channel m we apply

            a0[m] <- c_m a0[m],   K1[:,m] <- K1[:,m] / c_m,

        choosing c_m so the stage-0 amplitude RMS is the configured target and
        its largest-magnitude amplitude is positive real.  The represented
        composite function is unchanged up to floating-point round-off.
        """
        if not bool(self._dual_hidden_gauge_retraction_enabled):
            return False

        bm0 = self._stage0.base_model
        bm1 = self._stage1.base_model
        O0 = int(getattr(bm0, "Nout_size", 0))
        Nmid = int(getattr(bm1, "Nx_size", 0))
        W0 = int(getattr(bm0, "seg_width", 0))
        W1 = int(getattr(bm1, "seg_width", 0))
        O1 = int(getattr(bm1, "Nout_size", 0))
        if O0 != Nmid or O0 <= 0 or W0 <= 0 or W1 <= 0:
            self._last_hidden_gauge_info = {"changed": False, "reason": "incompatible_stage_shapes"}
            return False
        if int(getattr(bm0, "a_size", 0)) != O0 * W0:
            self._last_hidden_gauge_info = {"changed": False, "reason": "nonstandard_stage0_amplitudes"}
            return False
        if int(getattr(bm1, "K_size", 0)) != O1 * Nmid * W1:
            self._last_hidden_gauge_info = {"changed": False, "reason": "nonstandard_stage1_kernels"}
            return False

        bm0.commit_fit_parameters_to_fixed_(groups=("a",))
        bm1.commit_fit_parameters_to_fixed_(groups=("K",))

        target = float(self._dual_hidden_gauge_target_rms)
        min_rms = float(self._dual_hidden_gauge_min_rms)
        tol = float(self._dual_hidden_gauge_tolerance)
        records = []
        changed = False
        for m in range(Nmid):
            amplitudes = torch.cat(
                [piece.view(O0, W0)[m].reshape(-1) for piece in bm0.a_pieces_fixed],
                dim=0,
            )
            rms = amplitudes.abs().square().mean().sqrt()
            if (not bool(torch.isfinite(rms).item())) or float(rms.item()) <= min_rms:
                records.append({"channel": m, "changed": False, "reason": "inactive", "rms": float(rms.item())})
                continue
            anchor_idx = int(amplitudes.abs().argmax().item())
            anchor = amplitudes[anchor_idx]
            anchor_abs = anchor.abs()
            if float(anchor_abs.item()) <= min_rms:
                records.append({"channel": m, "changed": False, "reason": "missing_anchor", "rms": float(rms.item())})
                continue

            phase = anchor.conj() / anchor_abs if anchor.is_complex() else torch.sign(anchor)
            if not anchor.is_complex() and float(phase.item()) == 0.0:
                phase = torch.ones_like(anchor)
            c = phase * (target / rms).to(dtype=anchor.dtype)
            deviation = float((c - torch.ones_like(c)).abs().item())
            if deviation <= tol:
                records.append({"channel": m, "changed": False, "rms": float(rms.item()), "factor_abs": float(c.abs().item())})
                continue
            if not bool(torch.isfinite(c.real).item()) or (c.is_complex() and not bool(torch.isfinite(c.imag).item())):
                records.append({"channel": m, "changed": False, "reason": "nonfinite_factor", "rms": float(rms.item())})
                continue

            for piece in bm0.a_pieces_fixed:
                piece.view(O0, W0)[m].mul_(c)
            for piece in bm1.K_pieces_fixed:
                piece.view(O1, Nmid, W1)[:, m, :].div_(c)
            changed = True
            records.append(
                {
                    "channel": m,
                    "changed": True,
                    "rms_before": float(rms.item()),
                    "factor_abs": float(c.abs().item()),
                    "factor_phase": float(torch.angle(c).item()) if c.is_complex() else 0.0,
                }
            )

        if changed:
            bm0.commit_fixed_parameters_to_fit_(groups=("a",))
            bm1.commit_fixed_parameters_to_fit_(groups=("K",))
        self._last_hidden_gauge_info = {"changed": bool(changed), "channels": records}
        return bool(changed)

    @torch.no_grad()
    def after_accepted_step_(self) -> bool:
        """Optimizer lifecycle hook for exact gauge retraction."""
        return self.retract_hidden_scaling_gauge_()

    def parameters(self, recurse: bool = True):
        """Delegate to base_model.parameters() to ensure consistent ordering with Jacobian columns."""
        return self.base_model.parameters()

    # Tell the registry we own exactly ONE base-model: the composite.
    def base_models(self):
        return [self.base_model]

    # Make the composite the primary pack for ordering/offset.
    def requests_primary(self, bm) -> bool:
        return bm is self.base_model

    # We expose OSTP to the optimiser; packing stays TSOP. Keep False.
    def output_major(self, bm) -> bool:
        return False

    # forward pass ------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._stage1(self._stage0(x))

    def residuals(self, cache, data=None, *, track_grad=False):
        """
        Default LS residual r = y - f(x)
        """
        status = cache.get("complex_branch_guard") if isinstance(cache, dict) else None
        if not isinstance(status, dict):
            status = self._complex_branch_guard_status(cache)
            if isinstance(cache, dict):
                cache["complex_branch_guard"] = status
        if not status["safe"]:
            stages = ", ".join(f"{k}={v:.3e}" for k, v in status["stage_minima"].items())
            raise FloatingPointError(
                "complex SoftPlus branch guard rejected the state: "
                f"minimum distance {status['minimum_margin']:.3e} < {status['required_margin']:.3e}"
                + (f" ({stages})" if stages else "")
            )
        x, y, *_ = (cache['x'], cache['y']) if data is None else data
        with torch.set_grad_enabled(track_grad):
            cached_f = cache.get("f", None) if isinstance(cache, dict) else None
            if track_grad:
                # Optimizer caches are commonly built under an outer no-grad
                # context. Preserve their numerically authoritative value while
                # attaching the derivative of a fresh composite forward pass.
                # The two values represent the same model state, but keeping the
                # cached evaluation avoids roundoff-driven LM trajectory changes.
                live_f = self.forward(x)
                f = live_f if cached_f is None else live_f + (cached_f - live_f).detach()
            else:
                f = cached_f
                if f is None:
                    f = self.forward(x)
            r = y - f
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        """
        Called during LM trial steps where `model_fn` is the candidate forward.
        """
        x, y = data
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)
        return r if track_grad else r.detach()

    def _exact_model_params(self):
        return list(self.base_model.parameters())

    def _stage_exact_segments(self, stage):
        if hasattr(stage, "_active_segments"):
            seg = stage._active_segments()
            if seg is not None:
                return seg
        bm = getattr(stage, "base_model", None)
        n_seg = int(getattr(bm, "num_segments", 0))
        return torch.arange(n_seg, device=self._device, dtype=torch.long)

    def _ensure_exact_global_map(self):
        seg0 = self._stage_exact_segments(self._stage0)
        seg1 = self._stage_exact_segments(self._stage1)
        bm0 = self._stage0.base_model
        bm1 = self._stage1.base_model
        if hasattr(bm0, "build_global_map_for_all_segments"):
            bm0.build_global_map_for_all_segments(seg0, int(max(1, seg0.numel())))
        if hasattr(bm1, "build_global_map_for_all_segments"):
            bm1.build_global_map_for_all_segments(seg1, int(max(1, seg1.numel())))

    def _provider_ostp_to_tsop(self, v_provider: torch.Tensor) -> torch.Tensor:
        self._ensure_exact_global_map()
        P = int(self.num_parameters())
        if v_provider.ndim not in (1, 2):
            raise RuntimeError(
                f"{type(self).__name__} expected exact-curvature direction with ndim 1 or 2, got {tuple(v_provider.shape)}"
            )
        if int(v_provider.shape[0]) != P:
            raise RuntimeError(
                f"{type(self).__name__} expected exact-curvature direction leading dim {P}, got {tuple(v_provider.shape)}"
            )
        if P == 0:
            return v_provider.clone()
        v0 = v_provider[: self.P0]
        v1 = v_provider[self.P0 :]
        v0_tsop = ostp_to_tsop(v0, self._stage0.base_model) if int(v0.numel()) else v0.clone()
        v1_tsop = ostp_to_tsop(v1, self._stage1.base_model) if int(v1.numel()) else v1.clone()
        return torch.cat([v0_tsop, v1_tsop], dim=0)

    def _tsop_to_provider_ostp(self, v_tsop: torch.Tensor) -> torch.Tensor:
        self._ensure_exact_global_map()
        P = int(self.num_parameters())
        if v_tsop.ndim not in (1, 2):
            raise RuntimeError(
                f"{type(self).__name__} expected TSOP vector/matrix with ndim 1 or 2, got {tuple(v_tsop.shape)}"
            )
        if int(v_tsop.shape[0]) != P:
            raise RuntimeError(
                f"{type(self).__name__} expected TSOP leading dim {P}, got {tuple(v_tsop.shape)}"
            )
        if P == 0:
            return v_tsop.clone()
        v0 = v_tsop[: self.P0]
        v1 = v_tsop[self.P0 :]
        v0_ostp = tsop_to_ostp(v0, self._stage0.base_model) if int(v0.numel()) else v0.clone()
        v1_ostp = tsop_to_ostp(v1, self._stage1.base_model) if int(v1.numel()) else v1.clone()
        return torch.cat([v0_ostp, v1_ostp], dim=0)

    def _exact_residuals_with_graph(self, cache):
        if isinstance(cache, dict):
            f = cache.get("f", None)
            y = cache.get("y", None)
            if torch.is_tensor(f) and torch.is_tensor(y) and bool(getattr(f, "requires_grad", False)):
                return y - f

        x = cache["x"]
        y = cache["y"]
        with torch.enable_grad():
            f = self.forward(x)
        return y - f

    def residual_hessian_jvp_from_cache(self, cache, v, *, correction_weights=None, out_dim=None):
        """Exact provider-space action of Σ_i c_i ∇²r_i on stage-major OSTP directions."""
        params = self._exact_model_params()
        if len(params) == 0:
            return torch.zeros_like(torch.as_tensor(v))

        v_provider = torch.as_tensor(v, device=params[0].device, dtype=params[0].dtype)
        if v_provider.ndim == 1:
            v_cols = v_provider.view(-1, 1)
            squeeze_out = True
        elif v_provider.ndim == 2:
            v_cols = v_provider
            squeeze_out = False
        else:
            raise RuntimeError(
                f"{type(self).__name__} expected 1D or 2D exact-curvature direction, got shape {tuple(v_provider.shape)}"
            )

        v_tsop = self._provider_ostp_to_tsop(v_cols)
        r = self._exact_residuals_with_graph(cache)
        if out_dim is not None:
            r = r[..., int(out_dim):int(out_dim) + 1]
        if not torch.is_tensor(r):
            return None

        if correction_weights is None:
            c = torch.ones_like(r)
        else:
            c = torch.as_tensor(correction_weights, device=r.device, dtype=r.dtype)
            if out_dim is not None and c.ndim >= 1 and int(c.shape[-1]) != 1:
                c = c[..., int(out_dim):int(out_dim) + 1]
            try:
                c = c.expand_as(r)
            except RuntimeError:
                c = c.reshape_as(r)

        scalar = (c * r).sum()
        if not bool(getattr(scalar, "requires_grad", False)):
            return torch.zeros_like(v_provider)

        first = torch.autograd.grad(
            scalar,
            params,
            create_graph=True,
            retain_graph=True,
            allow_unused=True,
        )
        hv_cols = []
        for j in range(int(v_cols.shape[1])):
            col = v_tsop[:, j]
            chunks = []
            off = 0
            for p in params:
                n = int(p.numel())
                chunks.append(col[off:off + n].reshape_as(p))
                off += n

            directional = None
            for g, dv in zip(first, chunks):
                if g is None:
                    continue
                term = (g * dv).sum()
                directional = term if directional is None else (directional + term)

            if directional is None or not bool(getattr(directional, "requires_grad", False)):
                hv_cols.append(torch.zeros_like(v_cols[:, j:j + 1]))
                continue

            second = torch.autograd.grad(
                directional,
                params,
                create_graph=False,
                retain_graph=True,
                allow_unused=True,
            )
            hv_tsop = torch.cat(
                [
                    (h if h is not None else torch.zeros_like(p)).reshape(-1)
                    for p, h in zip(params, second)
                ],
                dim=0,
            )
            hv_cols.append(self._tsop_to_provider_ostp(hv_tsop).reshape(-1, 1))

        hv = torch.cat(hv_cols, dim=1) if hv_cols else torch.zeros_like(v_cols)
        return hv[:, 0] if squeeze_out else hv

    def _as_tensor(self, cache_or_x):
        if isinstance(cache_or_x, torch.Tensor):
            return cache_or_x
        if isinstance(cache_or_x, dict):
            return cache_or_x['x']
        raise TypeError("expect tensor or cache dict")

    def grad(self, cache_or_x, out_dim=None, allow_unused=False):
        """
        Compute gradient ∇ₓf of the composite function f(x) = stage1(stage0(x)).
        Uses the chain rule: ∇ₓf = (∇ₕstage1) ⋅ (∇ₓstage0)

        allow_unused is accepted for API compatibility but not used.
        """
        with torch.no_grad():
            x = self._as_tensor(cache_or_x)
            h = self._stage0(x)                         # Intermediate activation (B, Nmid)

            # Grad of stage1 w.r.t. its input h
            g1 = self._stage1.grad(h)                   # (B, 1, Nmid)

            # Grad of stage0 w.r.t. its input x
            g0 = self._stage0.grad(x)                   # (B, Nmid, Nx)

            # Apply chain rule: (B, 1, Nmid) @ (B, Nmid, Nx) -> (B, 1, Nx)
            grad_f = torch.einsum('bon,bni->boi', g1, g0)

        return grad_f[:, out_dim] if out_dim is not None else grad_f

    def grad_grad(self, cache_or_x, out_dim=None, allow_unused=False):
        """
        Compute Hessian ∇²ₓf of the composite function f(x) = stage1(stage0(x)).
        Uses the chain rule: ∇²ₓf = (∇ₓh)ᵀ⋅(∇²ₕf)⋅(∇ₓh) + (∇ₕf)⋅(∇²ₓh)

        allow_unused is accepted for API compatibility but not used.
        """
        with torch.no_grad():
            x = self._as_tensor(cache_or_x)
            h = self._stage0(x)

            # --- First term: (∇ₓh)ᵀ⋅(∇²ₕf)⋅(∇ₓh) ---
            g0 = self._stage0.grad(x)                     # ∇ₓh, shape (B, Nmid, Nx)
            gg1 = self._stage1.grad_grad(h)               # ∇²ₕf, shape (B, 1, Nmid, Nmid)

            # einsum for (J₀ᵀ H₁ J₀)
            # tmp = (B, 1, Nx, Nmid)
            tmp = torch.einsum('bni,bojn->boij', g0, gg1)
            # hessian_term1 = (B, 1, Nx, Nx)
            hessian_term1 = torch.einsum('boin,bnj->boij', tmp, g0)


            # --- Second term: (∇ₕf)⋅(∇²ₓh) ---
            g1 = self._stage1.grad(h)                     # ∇ₕf, shape (B, 1, Nmid)
            gg0 = self._stage0.grad_grad(x)               # ∇²ₓh, shape (B, Nmid, Nx, Nx)

            # einsum for (J₁ H₀)
            # hessian_term2 = (B, 1, Nx, Nx)
            hessian_term2 = torch.einsum('bon,bnij->boij', g1, gg0)

            hessian_f = hessian_term1 + hessian_term2

        return hessian_f[:, out_dim] if out_dim is not None else hessian_f

    @staticmethod
    def _coerce_input_dims(cache_or_x, input_dims):
        return SegmentedAdaptor._coerce_input_dims(cache_or_x, input_dims)

    def _stage1_hessian_matvecs(self, cache1, V, output_ids):
        """Apply each selected stage-1 input Hessian to columns of ``V``.

        ``V`` is ``[B,Nmid,D]`` and the result is ``[B,O_proc,Nmid,D]``.
        Softplus segmented kernels use their rank-one representation and never
        allocate ``[B,O,Nmid,Nmid]``.
        """
        bm1 = self._stage1.base_model
        ids = [int(o) for o in output_ids]
        a, K, sigma = cache1.get('a'), cache1.get('K'), cache1.get('sigma')
        if (
            bool(getattr(bm1, 'uses_SoftPlus_activation', False))
            and torch.is_tensor(a) and a.ndim == 3
            and torch.is_tensor(K) and K.ndim == 4
            and torch.is_tensor(sigma) and sigma.ndim == 4
        ):
            idx = torch.as_tensor(ids, device=V.device, dtype=torch.long)
            a = a.index_select(0, idx)
            K = K.index_select(0, idx)
            sigma = sigma.index_select(1, idx)
            coeff = a.unsqueeze(0) * sigma * (1.0 - sigma)
            KV = torch.einsum('bmd,omws->bodws', V, K)
            return torch.einsum('bows,bodws,omws->bomd', coeff, KV, K).contiguous()

        if len(ids) == int(cache1.get('O', self.O)):
            H1 = self._stage1.grad_grad(cache1)
        else:
            pieces = [self._stage1.grad_grad(cache1, out_dim=o).unsqueeze(1) for o in ids]
            H1 = torch.cat(pieces, dim=1)
        if H1.ndim == 3:
            H1 = H1.unsqueeze(1)
        return torch.einsum('boij,bjd->boid', H1, V).contiguous()

    @staticmethod
    def _softplus_grad_from_cache(cache, out_dim=None):
        """Cached input-gradient for segmented SoftPlus leaves, or ``None``."""
        a = cache.get('a') if isinstance(cache, dict) else None
        K = cache.get('K') if isinstance(cache, dict) else None
        sigma = cache.get('sigma') if isinstance(cache, dict) else None
        if not (torch.is_tensor(a) and torch.is_tensor(K) and torch.is_tensor(sigma)):
            return None
        if a.ndim != 3 or K.ndim != 4 or sigma.ndim != 4:
            return None
        if out_dim is not None:
            o = int(out_dim)
            a = a[o:o + 1]
            K = K[o:o + 1]
            sigma = sigma[:, o:o + 1]
        return torch.einsum('ows,bows,omws->bom', a, sigma, K).contiguous()

    def _stage_grad_from_cache(self, stage, cache, out_dim=None):
        """Use cached SoftPlus factors for ∂stage/∂input; fall back to the adaptor."""
        bm = getattr(stage, 'base_model', None)
        if bool(getattr(bm, 'uses_SoftPlus_activation', False)):
            g = self._softplus_grad_from_cache(cache, out_dim=out_dim)
            if g is not None:
                return g
        g = stage.grad(cache, out_dim=out_dim)
        if g.ndim == 2:
            g = g.unsqueeze(1)
        return g

    def _trace_projection_is_identity(self, cache, out_dim=None):
        """True when cache has no projection, or only an identity projection."""
        x = cache['x']
        B, Nx = int(x.shape[0]), int(x.shape[1])
        O = int(cache.get('O', self.O))
        W = cache.get('trace_projection', cache.get('W', None))
        if W is None:
            return True
        W = torch.as_tensor(W, device=x.device, dtype=x.dtype)
        eye = torch.eye(Nx, device=x.device, dtype=x.dtype)
        if W.ndim == 3:
            if tuple(W.shape) != (B, Nx, Nx):
                return False
            return bool(torch.allclose(W, eye.expand(B, Nx, Nx)))
        if W.ndim != 4 or W.size(0) != B or W.size(-2) != Nx or W.size(-1) != Nx:
            return False
        if out_dim is not None:
            o = int(out_dim)
            if W.size(1) == 1:
                Wsel = W[:, 0]
            elif W.size(1) == O:
                Wsel = W[:, o]
            else:
                return False
            return bool(torch.allclose(Wsel, eye.expand(B, Nx, Nx)))
        if W.size(1) == 1:
            return bool(torch.allclose(W[:, 0], eye.expand(B, Nx, Nx)))
        if W.size(1) != O:
            return False
        return bool(torch.allclose(W, eye.view(1, 1, Nx, Nx).expand(B, O, Nx, Nx)))

    def _laplacian_trace_from_cache_fast(self, cache, out_dim=None):
        """Composite Laplacian trace using only cached first derivatives and native traces."""
        c0, c1 = cache['stage0'], cache['stage1']

        J0 = self._stage_grad_from_cache(self._stage0, c0, out_dim=None)
        if J0.ndim == 2:
            J0 = J0.unsqueeze(1)

        O_total = int(c1.get('O', self.O))
        output_ids = list(range(O_total)) if out_dim is None else [int(out_dim)]

        # tr(J0ᵀ H1_o J0) = Σ_d J0[:, :, d]ᵀ H1_o J0[:, :, d].
        # The helper uses the stage-1 rank-one Hessian representation when available.
        term1 = self._stage1_hessian_quadratic_forms(c1, J0, output_ids).sum(dim=-1)

        # Σ_k (∂u_o/∂h_k) Δh_k, with Δh_k coming from stage-0's native trace route.
        L0 = self._stage0.grad_grad_trace_from_cache(c0, out_dim=None)
        if L0.ndim == 1:
            L0 = L0.unsqueeze(1)

        g1 = self._stage_grad_from_cache(
            self._stage1, c1, out_dim=None if out_dim is None else int(out_dim)
        )
        if g1.ndim == 2:
            g1 = g1.unsqueeze(1)
        term2 = torch.einsum('boi,bi->bo', g1, L0)
        return (term1 + term2).contiguous()

    def _stage1_hessian_quadratic_forms(self, cache1, V, output_ids):
        """Return ``V_d.T H1 V_d`` as ``[B,O_proc,D]`` without dense H1 when possible."""
        bm1 = self._stage1.base_model
        ids = [int(o) for o in output_ids]
        a, K, sigma = cache1.get('a'), cache1.get('K'), cache1.get('sigma')
        if (
            bool(getattr(bm1, 'uses_SoftPlus_activation', False))
            and torch.is_tensor(a) and a.ndim == 3
            and torch.is_tensor(K) and K.ndim == 4 and int(K.size(1)) == int(V.size(1))
            and torch.is_tensor(sigma) and sigma.ndim == 4
        ):
            idx = torch.as_tensor(ids, device=V.device, dtype=torch.long)
            a = a.index_select(0, idx)
            K = K.index_select(0, idx)
            sigma = sigma.index_select(1, idx)
            coeff = a.unsqueeze(0) * sigma * (1.0 - sigma)
            KV = torch.einsum('bmd,omws->bodws', V, K)
            return torch.einsum('bows,bodws->bod', coeff, KV.square()).contiguous()

        contracted = getattr(bm1, 'weighted_trace_hessians_from_cache', None)
        if callable(contracted):
            B, _, D = V.shape
            rows = []
            for o in ids:
                cols = []
                for d in range(D):
                    vd = V[:, :, d]
                    Q = torch.einsum('bi,bj->bij', vd, vd)
                    col = contracted(cache1, Q, out_dim=o)
                    if col.ndim == 2 and int(col.size(1)) == 1:
                        col = col[:, 0]
                    if tuple(col.shape) != (B,):
                        raise RuntimeError(
                            f"stage1 weighted Hessian contraction returned {tuple(col.shape)}, expected {(B,)}"
                        )
                    cols.append(col)
                rows.append(torch.stack(cols, dim=-1).unsqueeze(1))
            return torch.cat(rows, dim=1).contiguous()

        HV = self._stage1_hessian_matvecs(cache1, V, ids)
        return torch.einsum('bid,boid->bod', V, HV).contiguous()

    def grad_grad_diag(self, cache_or_x, out_dim=None, input_dims=None, allow_unused=False):
        """Selected input-Hessian diagonal of the composite forward map."""
        if isinstance(cache_or_x, dict):
            return self.grad_grad_diag_from_cache(
                cache_or_x, out_dim=out_dim, input_dims=input_dims
            )

        with torch.no_grad():
            x = self._as_tensor(cache_or_x)
            y_dummy = x.new_zeros(x.shape[0], self.O)
            cache = self.build_cache((x, y_dummy))
            return self.grad_grad_diag_from_cache(
                cache, out_dim=out_dim, input_dims=input_dims
            )

    def grad_grad_diag_from_cache(self, cache, out_dim=None, input_dims=None):
        """Selected diagonal entries ``H_x[f]_{ii}`` without forming ``H_x[f]``."""
        if not isinstance(cache, dict) or 'stage0' not in cache or 'stage1' not in cache:
            raise TypeError("grad_grad_diag_from_cache expects a composite DualSegmentedAdaptor cache")
        dims = self._coerce_input_dims(cache, input_dims)
        c0, c1 = cache['stage0'], cache['stage1']
        J0 = self._stage0.grad(c0)
        if J0.ndim == 2:
            J0 = J0.unsqueeze(1)
        Jd = J0.index_select(-1, dims)
        H0d = self._stage0.grad_grad_diag_from_cache(c0, input_dims=dims)
        if H0d.ndim == 2:
            H0d = H0d.unsqueeze(1)

        O_total = int(c1.get('O', self.O))
        output_ids = list(range(O_total)) if out_dim is None else [int(out_dim)]
        if out_dim is None:
            g1 = self._stage1.grad(c1)
        else:
            g1 = self._stage1.grad(c1, out_dim=output_ids[0])
        if g1.ndim == 2:
            g1 = g1.unsqueeze(1)

        out = self._stage1_hessian_quadratic_forms(c1, Jd, output_ids)
        out = out + torch.einsum('boi,bid->bod', g1, H0d)
        return out if out_dim is None else out[:, 0]

    # ------------------------------------------------------------------
    #  Cache handling
    # ------------------------------------------------------------------
    def build_cache(self, data, **kw) -> Dict[str, Any]:
        """
        Build forward caches for both stages.

        * Stage-0: receives whatever extra kwargs the caller supplied.
        * Stage-1: is **never** given the caller's `segments` keyword
        (those IDs belong to stage-0's domain) but instead receives
        its own `int64` segment tensor constructed here.
        """
        # ---------------------------------------------------------- #
        # Unpack data and split kwargs                               #
        # ---------------------------------------------------------- #
        # support (x,y) or (x,y,y_sigma)
        if isinstance(data, (tuple, list)):
            if len(data) == 2:
                x, y = data
            elif len(data) == 3:
                x, y, _y_sigma = data[0], data[1], data[2]
            else:
                raise ValueError("data must be (x,y) or (x,y,y_sigma)")
        else:
            raise TypeError("data must be a tuple/list")

        # Keep a copy of kwargs for stage-0; remove any ‘segments' meant
        # for stage-0 before we forward to stage-1.
        kw1 = {k: v for k, v in kw.items() if k != "segments"}

        # ---------------------------------------------------------- #
        # Stage-0 cache                                              #
        # ---------------------------------------------------------- #
        kw0 = dict(kw)
        # For true ND (O>1), blocks() partitions by stage‑1 segments; do NOT leak those into stage‑0.
        # For scalar O==1, preserve DualSegmentedAdaptor behavior for strict parity.
        if self.O != 1 and hasattr(self, "_stage0_full_segments"):
            kw0["segments"] = self._stage0_full_segments
        c0  = self._stage0.build_cache((x, y), **kw0)
        h   = c0["f"]                                            # (B, Nmid)

        # ---------------------------------------------------------- #
        # Determine stage-1 segment tensor (always int64)            #
        # ---------------------------------------------------------- #
        seg1 = self._stage1._active_segments()
        if seg1 is None:
            n_seg1 = self._stage1.base_model.num_segments
            seg1   = torch.arange(n_seg1, device=self._device, dtype=torch.long)
        else:
            seg1 = seg1.to(dtype=torch.long).clone()

        # ---------------------------------------------------------- #
        # Stage-1 cache                                              #
        # ---------------------------------------------------------- #
        c1 = self._stage1.build_cache((h, y), segments=seg1, **kw1)

        # ---------------------------------------------------------- #
        # Composite cache dict returned to the optimiser             #
        # ---------------------------------------------------------- #
        out = dict(
            stage0 = c0,
            stage1 = c1,
            x      = x,
            y      = y,
            f      = c1["f"],          # final forward value
            SegmentedModel = False,
            S      = 1,
            Pseg   = self.P,
            O      = self.O,           # N-dimensional output
        )
        status = self._complex_branch_guard_status(out)
        out["complex_branch_guard"] = status
        out["complex_softplus_branch_min"] = status["minimum_margin"]
        return out

    @torch.no_grad()
    def spla_parameter_blocks(self, cache, solved_context=None):
        if not isinstance(cache, dict):
            return []
        c0 = cache.get("stage0", None)
        c1 = cache.get("stage1", None)
        if not isinstance(c0, dict) or not isinstance(c1, dict):
            return []
        ctx = solved_context if isinstance(solved_context, dict) else {}
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        total_parameters = int(ctx.get("total_parameters", self.P) or self.P)
        solve_n = int(ctx.get("solve_n", total_parameters) or total_parameters)
        blocks = []
        hook0 = getattr(self._stage0, "spla_parameter_blocks", None)
        if callable(hook0):
            blocks.extend(
                hook0(
                    c0,
                    {
                        "provider_offset": provider_offset,
                        "total_parameters": total_parameters,
                        "solve_n": solve_n,
                        "stage_key": ("dual", id(self), "inner"),
                    },
                )
                or []
            )
        hook1 = getattr(self._stage1, "spla_parameter_blocks", None)
        if callable(hook1):
            blocks.extend(
                hook1(
                    c1,
                    {
                        "provider_offset": provider_offset + int(self.P0),
                        "total_parameters": total_parameters,
                        "solve_n": solve_n,
                        "stage_key": ("dual", id(self), "outer"),
                    },
                )
                or []
            )
        return blocks

    @torch.no_grad()
    def spla_solver_blocks(self, cache=None, solved_context=None):
        return self.spla_parameter_blocks(cache, solved_context)

    @torch.no_grad()
    def spla_atomic_hinges(self, cache, solved_context=None):
        if not isinstance(cache, dict):
            return [], {}
        c0 = cache.get("stage0", None)
        c1 = cache.get("stage1", None)
        if not isinstance(c0, dict) or not isinstance(c1, dict):
            return [], {}
        ctx = solved_context if isinstance(solved_context, dict) else {}
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        stage_key = ctx.get("stage_key", ("dual", id(self)))
        total_parameters = int(ctx.get("total_parameters", self.P) or self.P)
        solve_n = int(ctx.get("solve_n", total_parameters) or total_parameters)

        descriptors = []
        geometries = {}

        hook0 = getattr(self._stage0, "spla_atomic_hinges", None)
        if callable(hook0):
            d0, g0 = hook0(
                c0,
                {
                    "provider_offset": provider_offset,
                    "total_parameters": total_parameters,
                    "solve_n": solve_n,
                    "stage_key": (stage_key, "inner"),
                    "block_key_prefix": ("dual_inner", provider_offset),
                },
            )
            for desc in d0 or []:
                descriptors.append(
                    replace(desc, metadata={**dict(desc.metadata), "layer": "inner", "dual_stage": 0})
                )
            geometries.update(g0 or {})

        hook1 = getattr(self._stage1, "spla_atomic_hinges", None)
        if callable(hook1):
            d1, g1 = hook1(
                c1,
                {
                    "provider_offset": provider_offset + int(self.P0),
                    "total_parameters": total_parameters,
                    "solve_n": solve_n,
                    "stage_key": (stage_key, "outer"),
                    "block_key_prefix": ("dual_outer", provider_offset + int(self.P0)),
                },
            )
            for desc in d1 or []:
                descriptors.append(
                    replace(desc, metadata={**dict(desc.metadata), "layer": "outer", "dual_stage": 1})
                )
            geometries.update(g1 or {})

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
        """Exact undamped selected-subspace normal  ``Zᵀ Jᵀ W J Z`` for the
        *composite* dual model, where ``Z = I[:, selected]`` selects columns of
        the composite parameter vector (OSTP ``[stage0 | stage1]``).

        This is the segment-native SPLA hard-route backend.  It is formed
        through the **full composite** ``jvp_multi`` (``JZ = -J_f Z``), so it
        captures the cross-stage hidden-interface coupling
        ``A01 = J0ᵀ Jhᵀ W J1`` — composing the child stages' selected-normals
        independently would silently drop that term.  Returns the *undamped*
        ``(h, h)`` block; the caller adds ``λ Zᵀ D Z`` and any column scaling.
        """
        if not isinstance(cache, dict):
            return None
        O = self.O
        if out_dim is None:
            if O != 1:
                # Multi-output composite selected-normal is not wired yet; return
                # None so the SPLA hard route falls back to its generic products.
                return None
            o = 0
        else:
            o = int(out_dim)
        dt = cache["f"].dtype
        idx = torch.as_tensor(selected, device=self._device, dtype=torch.long).reshape(-1)
        h = int(idx.numel())
        if h == 0:
            return torch.zeros(0, 0, device=self._device, dtype=dt)
        P = int(self.P)
        if bool(((idx < 0) | (idx >= P)).any()):
            raise IndexError("spla_selected_normal: selected index out of composite parameter bounds")

        # Zᵀ as (h, P): one selected unit direction per row -> jvp_multi gives JZ.
        Zt = torch.zeros(h, P, device=self._device, dtype=dt)
        Zt[torch.arange(h, device=self._device), idx] = 1
        JZ = self.jvp_multi(cache, Zt, out_dim=o)                 # (B, h) = -J_f Z (sign cancels below)

        w = self._composite_row_weight(cache, o, row_weight=row_weight, row_weight_scalar=row_weight_scalar)
        if torch.is_tensor(w):
            WJZ = w.reshape(-1, 1) * JZ
        elif w is not None:
            WJZ = float(w) * JZ
        else:
            WJZ = JZ

        M = JZ.conj().transpose(0, 1) @ WJZ                      # (h, h) = Zᵀ Jᵀ W J Z
        M = 0.5 * (M + M.conj().transpose(0, 1))                 # kill roundoff asymmetry (Hermitian PSD)
        if normalize:
            d = torch.sqrt(torch.clamp(M.diagonal().real, min=0.0))
            dinv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d)).to(M.dtype)
            M = dinv.view(-1, 1) * M * dinv.view(1, -1)
        return M

    def spla_cache_semantics(self, cache=None):
        c0 = cache.get("stage0", None) if isinstance(cache, dict) else None
        c1 = cache.get("stage1", None) if isinstance(cache, dict) else None
        h0 = getattr(self._stage0, "spla_cache_semantics", None)
        h1 = getattr(self._stage1, "spla_cache_semantics", None)
        return {
            "provider": type(self).__name__,
            "index_space": "dual_stage_parameter_offsets",
            "children": (
                dict(h0(c0) if callable(h0) else {"provider": type(self._stage0).__name__}),
                dict(h1(c1) if callable(h1) else {"provider": type(self._stage1).__name__}),
            ),
            "hooks": {
                "spla_atomic_hinges": callable(getattr(self, "spla_atomic_hinges", None)),
                "spla_solver_blocks": callable(getattr(self, "spla_solver_blocks", None)),
                "spla_hinge_columns": True,
                "spla_diag_jtj": True,
                "spla_selected_normal": True,
            },
        }

    @torch.no_grad()
    def spla_hinge_columns(self, cache, r, *, mode="curv", weight_residual=True):
        """
        Build a rank-r local basis capturing the dominant curvature subspace of
        the *composed* H := JᵀWJ, using only the composite jvp/vjp.

        The single-stage softplus gate modes have no direct analogue for a
        composed chain (gate geometry lives per stage, but sloppy directions
        can mix stages), so every requested mode uses the randomized range
        finder against the true composed curvature — candidates are measured
        through the chain rule, not through single-stage spectacles.

        Defining this explicitly also prevents ``__getattr__`` from silently
        forwarding the optimizer's call to stage-0 with the composite cache.
        Returns (Uloc, info) with Uloc of shape (P, r), or None.
        """
        P = int(self.num_parameters())
        r = int(min(max(r, 0), P))
        if r == 0:
            return None
        f = cache.get("f", None) if isinstance(cache, dict) else None
        if not torch.is_tensor(f):
            return None
        dev, dt = f.device, f.dtype
        B = int(f.shape[0])

        # Composite cache carries no top-level sample_weights; stage-1's child
        # cache holds them when the caller provided y_sigma.
        w1 = None
        c1 = cache.get("stage1", None)
        if weight_residual and isinstance(c1, dict):
            w1 = c1.get("sample_weights", None)

        def H_mv(v):
            if v.ndim == 2:
                return torch.stack([H_mv(v[:, j]) for j in range(v.shape[1])], dim=1)
            y = self.jvp(cache, v)                       # (B, O)
            if y.dim() == 1:
                y = y.unsqueeze(1)
            if torch.is_tensor(w1):
                y = y * w1.reshape(B, -1).to(dtype=y.dtype)
            n = y.numel()
            if n > 0:
                y = y / float(n)                          # per-batch mean, as in LM accumulation
            g = self.vjp(cache, y)                        # (O, P); stage-0 rows overlap across outputs
            return g.sum(dim=0)                          # (P,) = JᵀWJ·v (scaled)

        r_os = min(P, r + 4)
        Om = torch.randn(P, r_os, device=dev, dtype=dt)
        Y = H_mv(Om)
        Y = H_mv(Y)                                       # one power iteration
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        Uloc = Q[:, :r]
        if Uloc.shape[1] > 1:
            Uloc, _ = torch.linalg.qr(Uloc, mode="reduced")
        info = {"mode": "curv", "P": P, "r": int(Uloc.shape[1]), "requested_mode": str(mode)}
        return Uloc, info

    @torch.no_grad()
    def spla_diag_jtj(self, cache):
        """
        Provider-local diagonal ``(1/R)·diag(JᵀWJ)`` of the composed chain,
        matching the single-stage GN-accumulation convention (R = B·O).

        Defined explicitly so the optimizer's Jacobi-diagonal assembly does not
        fall through ``__getattr__`` to stage-0 with the composite cache.
        """
        if not isinstance(cache, dict) or not torch.is_tensor(cache.get("f", None)):
            return None
        d = self.diag(cache)                              # undamped diag(JᵀWJ), (P,)
        R = int(cache["f"].shape[0]) * int(self.O)
        if R > 0:
            d = d / float(R)
        return d

    # ------------------------------------------------------------------
    #  Jacobian-vector product
    # ------------------------------------------------------------------
    def jvp(self, cache, v: torch.Tensor, out_dim=None) -> torch.Tensor:
        O = self.O
        P1_per_out = self.P1 // O
        v0, v1 = v[:self.P0], v[self.P0:]

        # contributions via stage-0 parameters --------------------------
        dh = self._stage0.jvp(cache['stage0'], v0)                 # (B,Nmid)
        g1 = self._stage1.grad(cache['stage1'])                    # (B, O, Nmid)
        df0 = torch.einsum('bon,bn->bo', g1, dh)                  # (B, O)

        # via stage-1 parameters --------------------------------------
        # Child jvp with out_dim selected must be (B,); some leaf models
        # historically returned (B,1), which broadcasts (B,1,1)+(B,1) into a
        # silent (B,B,1) blow-up when summed below — coerce at the boundary.
        B = dh.shape[0]
        if out_dim is not None:
            # Only process output out_dim's parameters
            v1_slice = v1[out_dim*P1_per_out:(out_dim+1)*P1_per_out]
            df1 = self._stage1.jvp(cache['stage1'], v1_slice, out_dim=out_dim).reshape(B)  # (B,)
            df0 = df0[:, out_dim]                                              # (B,)
        else:
            # Process all outputs - need to call per-output and stack
            df1_parts = []
            for o in range(O):
                v1_slice = v1[o*P1_per_out:(o+1)*P1_per_out]
                df1_o = self._stage1.jvp(cache['stage1'], v1_slice, out_dim=o).reshape(B)  # (B,)
                df1_parts.append(df1_o)
            df1 = torch.stack(df1_parts, dim=1)                                # (B, O)

        return df0 + df1                                          # (B, O) or (B,)

    # ------------------------------------------------------------------
    #  Vector-Jacobian product
    # ------------------------------------------------------------------
    def vjp(self, cache, v: torch.Tensor, out_dim=None) -> torch.Tensor:
        """
        Compute J_r^T @ v where J_r is the residual Jacobian.

        For multi-output composite:
        - If out_dim is None: v has shape (B, O), compute full VJP returning (O, P)
        - If out_dim is set: v has shape (B,), compute VJP for that output only returning (1, P)
        """
        # Shape query
        if v is None:
            return torch.zeros(1, self.P, dtype=cache['f'].dtype, device=self._device)

        O = self.O
        B = v.shape[0] if v.dim() >= 1 else 1
        P1_per_out = self.P1 // O

        # Get gradient dh/dx for each output
        g1_h = self._stage1.grad(cache['stage1'])                      # (B, O, Nmid)

        if out_dim is not None:
            # Single output mode: v has shape (B,) for output out_dim
            if v.dim() == 1:
                v_o = v                                                # (B,)
            else:
                v_o = v.flatten()                                      # Ensure (B,)

            # Stage-1 VJP for this output only
            g1p_o = self._stage1.vjp(cache['stage1'], v_o, out_dim=out_dim)  # (1, P1_per_out)

            # Pad to full P1 size
            g1p = torch.zeros(1, self.P1, dtype=v.dtype, device=self._device)
            g1p[:, out_dim*P1_per_out:(out_dim+1)*P1_per_out] = g1p_o

            # Upstream for stage-0: v * (∂f_out_dim/∂h)
            # Keep scalar DualSegmentedAdaptor parity for complex inner products.
            upstream = v_o.unsqueeze(1) * g1_h[:, out_dim, :].conj()   # (B, 1) * (B, Nmid) = (B, Nmid)

            # Stage-0 parameters: VJP for the intermediate-output model
            g0_small = self._stage0.vjp(cache['stage0'], upstream)      # (Nmid, Pslice) or (1, P0)
            g0p = g0_small.reshape(1, -1).contiguous()                 # (1, P0)

            return torch.cat([g0p, g1p], dim=-1)                       # (1, P0 + P1)

        else:
            # Multi-output mode: v has shape (B, O)
            # For non-separable chains, return (O, P) with per-output gradients
            if v.dim() == 1:
                v = v.reshape(B, O)
            v_work = v                                                  # (B, O)

            # Compute VJP for each output separately
            rows = []
            for o in range(O):
                v_o = v_work[:, o]                                      # (B,)

                # Stage-1 VJP for this output only
                g1p_o = self._stage1.vjp(cache['stage1'], v_o, out_dim=o)  # (1, P1_per_out)

                # Pad to full P1 size
                g1p = torch.zeros(1, self.P1, dtype=v.dtype, device=self._device)
                g1p[:, o*P1_per_out:(o+1)*P1_per_out] = g1p_o

                # Upstream for stage-0: v_o * (∂f_o/∂h)
                # Keep scalar DualSegmentedAdaptor parity for complex inner products.
                upstream = v_o.unsqueeze(1) * g1_h[:, o, :].conj()      # (B, Nmid)

                # Stage-0 parameters: VJP for the intermediate-output model
                g0_small = self._stage0.vjp(cache['stage0'], upstream)  # (Nmid, Pslice) or (1, P0)
                g0p = g0_small.reshape(1, -1).contiguous()             # (1, P0)

                row = torch.cat([g0p, g1p], dim=-1)                    # (1, P)
                rows.append(row)

            return torch.cat(rows, dim=0)                              # (O, P)

    # ------------------------------------------------------------------
    #  Batched (multi-direction) composite kernels
    # ------------------------------------------------------------------
    #  These are the exact batched analogues of ``jvp``/``vjp`` above: the
    #  per-column stage calls become one batched call over the R directions,
    #  and the stage-0 contribution loops over the (small) hidden width Nmid
    #  rather than over R.  The child stage caches (cache['stage0'],
    #  cache['stage1']) are ordinary single-G_Model caches — they carry the
    #  'W' segment-width field — so the child batched kernels work directly;
    #  the composite cache's missing single-model fields are never touched.
    #
    #  Chain rule for  h = f0(x;θ0),  f = f1(h;θ1),  with V = [V0 | V1]:
    #      J V  = J_h (J_0 V0) + J_1 V1
    #      Jᵀ U = [ J_0ᵀ J_hᵀ U ;  J_1ᵀ U ]
    #  Signs follow the child residual-oriented kernels (jvp_multi=-J_f·V,
    #  vjp_multi=-J_fᵀ·U); composing them reproduces the residual convention
    #  with no extra flip, matching the scalar ``jvp``/``vjp`` column-for-column.
    # ------------------------------------------------------------------
    def _child_jvp_multi(self, stage, cache, V, out_dim):
        """Batched child JVP with a scalar-jvp column fallback for leaf models
        that lack batched kernels (e.g. P/T mixtures). Returns (B, R)."""
        try:
            return stage.jvp_multi(cache, V, out_dim=out_dim)
        except (AttributeError, NotImplementedError):
            cols = [stage.jvp(cache, V[j], out_dim=out_dim).reshape(-1)
                    for j in range(int(V.shape[0]))]
            return torch.stack(cols, dim=1)

    def _child_vjp_multi(self, stage, cache, U, out_dim):
        """Batched child VJP with a scalar-vjp column fallback. Returns (R, P_chunk)."""
        try:
            return stage.vjp_multi(cache, U, out_dim=out_dim)
        except (AttributeError, NotImplementedError):
            rows = [stage.vjp(cache, U[:, j].contiguous(), out_dim=out_dim).reshape(-1)
                    for j in range(int(U.shape[1]))]
            return torch.stack(rows, dim=0)

    def jvp_multi(self, cache, V: torch.Tensor, out_dim=None) -> torch.Tensor:
        """Batched residual JVP  ``-J·V`` for R direction-rows at once.

        Parameters
        ----------
        V : (R, P) tensor; each row is a parameter direction in OSTP order
            ``[stage-0 params | stage-1 params]``.
        out_dim : int or None; batched products need an explicit output (or a
            single-output model), matching the single-model kernel contract.

        Returns
        -------
        (B, R) tensor.
        """
        O = self.O
        if out_dim is None:
            if O != 1:
                raise NotImplementedError(
                    "DualSegmentedAdaptor.jvp_multi requires out_dim or a single-output model")
            out_dim = 0
        o = int(out_dim)
        c0, c1 = cache['stage0'], cache['stage1']
        R = int(V.shape[0])
        P0 = int(self.P0)
        P1_per_out = self.P1 // O

        # --- stage-1 parameters: direct batched JVP of output o ---
        V1o = V[:, P0 + o * P1_per_out : P0 + (o + 1) * P1_per_out]      # (R, P1_per_out)
        B = int(cache['f'].shape[0])
        # coerce to the (B, R) contract (see the scalar ``jvp`` boundary note)
        df1 = self._child_jvp_multi(self._stage1, c1, V1o.contiguous(), o).reshape(B, R)

        # --- stage-0 parameters: chain through the hidden interface ---
        g1 = self._stage1.grad(c1)                                       # (B, O, Nmid)
        if g1.dim() == 2:
            g1 = g1.unsqueeze(1)
        g1o = g1[:, o, :]                                                # (B, Nmid)
        Nmid = int(g1o.shape[1])
        chunk0 = P0 // Nmid
        V0 = V[:, :P0]
        # Fast path: all hidden channels in one batched kernel call instead
        # of the per-channel loop below (same math, one einsum pass).  Gated
        # on R: see _allout_fastpath_max_R.
        jvp_all = getattr(self._stage0, "jvp_multi_all", None)
        if callable(jvp_all) and R <= int(self._allout_fastpath_max_R):
            try:
                dh = jvp_all(c0, V0.reshape(R, Nmid, chunk0))            # (B, R, Nmid) = -J_{f0,m}·V0m
                return torch.einsum('bm,brm->br', g1o, dh) + df1         # (B, R)
            except (AttributeError, NotImplementedError):
                pass
        df0 = df1.new_zeros(df1.shape)
        for m in range(Nmid):
            V0m = V0[:, m * chunk0 : (m + 1) * chunk0].contiguous()      # (R, chunk0)
            dh_m = self._child_jvp_multi(self._stage0, c0, V0m, m)       # (B, R) = -J_{f0,m}·V0m
            df0 = df0 + g1o[:, m].unsqueeze(1) * dh_m
        return df0 + df1                                                 # (B, R)

    def vjp_multi(self, cache, U: torch.Tensor, out_dim=None) -> torch.Tensor:
        """Batched residual VJP  ``-Jᵀ·U`` for R columns at once.

        Parameters
        ----------
        U : (B, R) tensor; each column is a residual-space vector for output o.
        out_dim : int or None (see ``jvp_multi``).

        Returns
        -------
        (R, P) tensor packed as ``[stage-0 params | stage-1 params]``.
        """
        O = self.O
        if out_dim is None:
            if O != 1:
                raise NotImplementedError(
                    "DualSegmentedAdaptor.vjp_multi requires out_dim or a single-output model")
            out_dim = 0
        o = int(out_dim)
        c0, c1 = cache['stage0'], cache['stage1']
        if U.dim() == 1:
            U = U.reshape(-1, 1)
        R = int(U.shape[1])
        P0 = int(self.P0)
        P1 = int(self.P1)
        P1_per_out = P1 // O

        # --- stage-1 parameters ---
        G1o = self._child_vjp_multi(self._stage1, c1, U, o)              # (R, P1_per_out)
        G1 = U.new_zeros(R, P1)
        G1[:, o * P1_per_out : (o + 1) * P1_per_out] = G1o

        # --- stage-0 parameters via the hidden interface ---
        g1 = self._stage1.grad(c1)                                      # (B, O, Nmid)
        if g1.dim() == 2:
            g1 = g1.unsqueeze(1)
        g1o = g1[:, o, :]                                               # (B, Nmid)
        Nmid = int(g1o.shape[1])
        # Fast path: all hidden channels in one batched kernel call instead
        # of the per-channel loop below (same math, one einsum pass).  Gated
        # on R: see _allout_fastpath_max_R.
        vjp_all = getattr(self._stage0, "vjp_multi_all", None)
        if callable(vjp_all) and R <= int(self._allout_fastpath_max_R):
            try:
                # upstream for hidden output m:  U * conj(∂f_o/∂h_m)  (B, R, Nmid)
                U_all = U.unsqueeze(-1) * g1o.conj().unsqueeze(1)
                G0 = vjp_all(c0, U_all).reshape(R, P0)                 # (R, P0)
                return torch.cat([G0, G1], dim=1)                      # (R, P)
            except (AttributeError, NotImplementedError):
                pass
        G0_parts = []
        for m in range(Nmid):
            # upstream for hidden output m:  U * conj(∂f_o/∂h_m)   (B, R)
            upstream_m = U * g1o[:, m].conj().unsqueeze(1)
            G0_m = self._child_vjp_multi(self._stage0, c0, upstream_m, m)  # (R, chunk0)
            G0_parts.append(G0_m)
        G0 = torch.cat(G0_parts, dim=1)                                # (R, P0)
        return torch.cat([G0, G1], dim=1)                              # (R, P)

    def _composite_row_weight(self, cache, out_dim, row_weight=None, row_weight_scalar=None):
        """Resolve per-row weights to a (B,) tensor / scalar / None, matching
        the single-model ``_normal_row_weight`` contract."""
        x = cache['x']
        B = int(x.shape[0])
        if row_weight is not None:
            w = torch.as_tensor(row_weight, device=x.device, dtype=x.dtype)
            if w.ndim == 1:
                if int(w.numel()) != B:
                    raise NotImplementedError("row_weight length does not match batch size")
                return w.reshape(B)
            w = w.reshape(B, -1)
            if out_dim is not None:
                return w[:, int(out_dim)]
            if int(w.shape[1]) == 1:
                return w[:, 0]
            raise NotImplementedError("composite normal product requires out_dim for multi-output row weights")
        if row_weight_scalar is not None:
            return float(row_weight_scalar)
        return None

    def normal_matmat(self, cache, V: torch.Tensor, out_dim=None,
                      row_weight=None, row_weight_scalar=None) -> torch.Tensor:
        """Composite Gauss-Newton block product ``Jᵀ W J · V``.

        ``V`` has shape (P, R); returns (P, R).  Sign-invariant: the residual
        minus in ``jvp_multi``/``vjp_multi`` cancels, so this equals the dense
        ``Jᵀ W J V`` (with W the per-row weights) for the selected output.
        """
        if V.dim() == 1:
            return self.normal_matvec(
                cache, V, out_dim=out_dim,
                row_weight=row_weight, row_weight_scalar=row_weight_scalar).reshape(-1, 1)
        JV = self.jvp_multi(cache, V.t().contiguous(), out_dim=out_dim)          # (B, R) = -J·V
        w = self._composite_row_weight(cache, out_dim, row_weight, row_weight_scalar)
        if torch.is_tensor(w):
            JV = w.reshape(-1, 1) * JV
        elif w is not None:
            JV = float(w) * JV
        JTWJV = self.vjp_multi(cache, JV, out_dim=out_dim)                       # (R, P) = +Jᵀ W J V
        return JTWJV.t().contiguous()                                            # (P, R)

    def normal_matvec(self, cache, v: torch.Tensor, out_dim=None,
                      row_weight=None, row_weight_scalar=None) -> torch.Tensor:
        """Composite ``Jᵀ W J · v`` for a single direction (returns (P,))."""
        return self.normal_matmat(
            cache, v.reshape(-1, 1), out_dim=out_dim,
            row_weight=row_weight, row_weight_scalar=row_weight_scalar).reshape(-1)

    # ------------------------------------------------------------------
    #  Full Jacobian
    # ------------------------------------------------------------------
    def jacobian(self, cache, out_dim=None) -> torch.Tensor:
        """
        Returns (B, O, P) Jacobian where P = P0 + P1.

        In OSTP order, stage-0 and stage-1 parameters are organized by output:
        [ out0_params | out1_params | ... ]

        For row o, only out_o params in each stage are non-zero.

        Uses adaptor-level Jacobians so stage-0 can be generic (e.g. ConcatAdaptor).
        """
        # ---------------- stage-0 contribution ----------------
        # Generic adaptor Jacobian: either [B, M0, p0_col] (output-sparse)
        # or [B, M0, P0] (already full columns).
        J0 = self._stage0.jacobian(cache['stage0'])
        if J0.dim() == 2:
            J0 = J0.unsqueeze(1)

        g1_full = self._stage1.grad(cache['stage1'])  # [B, O, Nmid]
        if g1_full.dim() == 2:
            g1_full = g1_full.unsqueeze(1)

        c0 = cache.get('stage0', None)
        start = int(c0.get('param_out_start', 0)) if isinstance(c0, dict) else 0
        M0 = int(J0.size(1))
        g1 = g1_full[..., start:start + M0]
        if g1.size(-1) != M0:
            # Fallback for providers that do not use param_out_start.
            if g1_full.size(-1) == M0:
                g1 = g1_full
            else:
                raise RuntimeError(
                    f"DualSegmentedAdaptor.jacobian: stage0 row mismatch "
                    f"(M0={M0}, g1_last={g1_full.size(-1)}, start={start})."
                )

        B = int(J0.size(0))
        p0_col = int(J0.size(2))
        if p0_col == int(self.P0):
            # J0 already spans full stage-0 columns.
            Jp0 = torch.einsum('bon,bnp->bop', g1, J0)  # [B,O,P0]
        elif M0 * p0_col == int(self.P0):
            # Output-sparse block columns (SegmentedAdaptor-style).
            Jp0 = (J0.unsqueeze(1) * g1.unsqueeze(-1)).reshape(B, self.O, self.P0)
        elif hasattr(self._stage0, "_get_jacobian"):
            # Last-resort compatibility path.
            J0_full = self._stage0._get_jacobian(cache['stage0'])
            Jp0 = torch.einsum('bon,bnp->bop', g1_full, J0_full)
        else:
            raise RuntimeError(
                f"DualSegmentedAdaptor.jacobian: unsupported stage0 Jacobian shape "
                f"{tuple(J0.shape)} for P0={int(self.P0)}."
            )

        # ---------------- stage-1 contribution ----------------
        # Generic adaptor Jacobian: either [B, O, p1_col] (output-sparse)
        # or [B, O, P1] (already full columns).
        J1 = self._stage1.jacobian(cache['stage1'])
        if J1.dim() == 2:
            J1 = J1.unsqueeze(1)

        p1_col = int(J1.size(2))
        if p1_col == int(self.P1):
            J1_full = J1
        elif int(J1.size(1)) * p1_col == int(self.P1):
            J1_full = J1.new_zeros(J1.size(0), J1.size(1), self.P1)
            for o in range(int(J1.size(1))):
                s = o * p1_col
                J1_full[:, o, s:s + p1_col] = J1[:, o, :]
        elif hasattr(self._stage1, "_get_jacobian"):
            # Last-resort compatibility path.
            J1_full = self._stage1._get_jacobian(cache['stage1'])
        else:
            raise RuntimeError(
                f"DualSegmentedAdaptor.jacobian: unsupported stage1 Jacobian shape "
                f"{tuple(J1.shape)} for P1={int(self.P1)}."
            )

        J = torch.cat([Jp0, J1_full], dim=-1)  # [B,O,P]
        if out_dim is not None:
            return J[:, int(out_dim)]
        return J

    def diag(self, cache, out_dim=None):
        # J has shape (B, O, P) where P = P0 + P1
        J = self.jacobian(cache)                                   # (B, O, P)
        B, O, P = J.shape

        w = cache.get('sample_weights', None)                      # (B,), (B,1), or (B,O)
        if out_dim is not None:
            # only selected output row
            Jk = J[:, out_dim:out_dim + 1, :]                      # (B,1,P)
            if w is None:
                return (Jk.abs().square()).sum(dim=(0, 1)).contiguous()
            if torch.is_tensor(w):
                if w.dim() == 2 and w.size(1) == O:
                    w_use = w[:, out_dim]
                elif w.dim() == 2 and w.size(1) == 1:
                    w_use = w[:, 0]
                else:
                    w_use = w.reshape(-1)
                w_use = w_use.view(B, 1, 1)
                return (w_use * Jk.abs().square()).sum(dim=(0, 1)).contiguous()
            return (Jk.abs().square()).sum(dim=(0, 1)).contiguous()

        # all outputs
        if w is None:
            return (J.abs().square()).sum(dim=(0, 1)).contiguous()

        if torch.is_tensor(w):
            if w.dim() == 1:
                w_use = w.view(B, 1, 1)
            elif w.dim() == 2 and w.size(1) == 1:
                w_use = w.view(B, 1, 1)
            elif w.dim() == 2 and w.size(1) == O:
                w_use = w.view(B, O, 1)
            else:
                # conservative fallback when shape is unexpected
                w_use = w.reshape(B, -1)
                if w_use.size(1) == O:
                    w_use = w_use.view(B, O, 1)
                else:
                    w_use = w_use[:, :1].view(B, 1, 1)
            return (w_use * J.abs().square()).sum(dim=(0, 1)).contiguous()

        return (J.abs().square()).sum(dim=(0, 1)).contiguous()

    def dense(self, cache, out_dim=None) -> torch.Tensor:
        J = self.jacobian(cache)                                   # (B, O, P)
        B, O, P = J.shape
        w = cache.get('sample_weights', None)                      # (B,), (B,1), or (B,O)

        if out_dim is not None:
            Jk = J[:, out_dim:out_dim + 1, :].reshape(B, P)        # (B,P)
            if w is not None and torch.is_tensor(w):
                if w.dim() == 2 and w.size(1) == O:
                    w_use = w[:, out_dim].view(B, 1)
                elif w.dim() == 2 and w.size(1) == 1:
                    w_use = w[:, 0].view(B, 1)
                elif w.dim() == 1:
                    w_use = w.view(B, 1)
                else:
                    w_use = w.reshape(B, -1)[:, :1]
                return Jk.conj().t().matmul(w_use * Jk)            # Jᴴ W J
            return Jk.conj().t().matmul(Jk)                        # Jᴴ J

        J_flat = J.reshape(B * O, P)                               # (B*O,P)
        if w is not None and torch.is_tensor(w):
            if w.dim() == 1:
                w_use = w.view(B, 1).expand(B, O).reshape(B * O, 1)
            elif w.dim() == 2 and w.size(1) == 1:
                w_use = w.view(B, 1).expand(B, O).reshape(B * O, 1)
            elif w.dim() == 2 and w.size(1) == O:
                w_use = w.reshape(B * O, 1)
            else:
                w_tmp = w.reshape(B, -1)
                if w_tmp.size(1) == O:
                    w_use = w_tmp.reshape(B * O, 1)
                else:
                    w_use = w_tmp[:, :1].expand(B, O).reshape(B * O, 1)
            return J_flat.conj().t().matmul(w_use * J_flat)        # Jᴴ W J
        return J_flat.conj().t().matmul(J_flat)                    # Jᴴ J

    def _stage1_hessian_input_pullback(self, cache1, J0, output_ids):
        """Return ``J0.T @ (d H1 / d h) @ J0`` with its free ``h`` index.

        The result has shape ``[B, O_proc, Nx, Nx, Nmid]``.  For a
        Softplus ``G_Model`` stage this is assembled in one contraction.  Other
        kernels use their exact ``hessian_directional_derivative_from_cache``
        hook, batching all ``Nx**2`` projections when the hook supports it.
        """
        B, Nmid, Nx = J0.shape
        bm1 = self._stage1.base_model
        ids = [int(o) for o in output_ids]

        a = cache1.get("a", None)
        K = cache1.get("K", None)
        sigma = cache1.get("sigma", None)
        fast_softplus = (
            bool(getattr(bm1, "uses_SoftPlus_activation", False))
            and torch.is_tensor(a) and a.ndim == 3
            and torch.is_tensor(K) and K.ndim == 4 and int(K.size(1)) == Nmid
            and torch.is_tensor(sigma) and sigma.ndim == 4
        )
        if fast_softplus:
            idx = torch.as_tensor(ids, dtype=torch.long, device=J0.device)
            a_sel = a.index_select(0, idx)                    # [O,W,S]
            K_sel = K.index_select(0, idx)                    # [O,Nmid,W,S]
            sig = sigma.index_select(1, idx)                  # [B,O,W,S]
            sig2 = sig * (1.0 - sig) * (1.0 - 2.0 * sig)     # d/dz sigma'(z)
            V = torch.einsum("bim,oiws->bomws", J0, K_sel)   # [B,O,Nx,W,S]
            return torch.einsum(
                "bows,bomws,bonws,okws->bomnk",
                a_sel.unsqueeze(0) * sig2, V, V, K_sel,
            ).contiguous()

        fn = getattr(bm1, "hessian_directional_derivative_from_cache", None)
        if not callable(fn):
            raise NotImplementedError(
                "DualSegmentedAdaptor.grad_grad_analytic_jacobian_from_cache "
                "requires stage1.hessian_directional_derivative_from_cache "
                "unless stage1 is a Softplus segmented kernel."
            )

        nproj = Nx * Nx
        Q = torch.einsum("bim,bjn->bmnij", J0, J0).reshape(B, nproj, Nmid, Nmid)
        pulled = []
        for o in ids:
            T = None
            try:
                candidate = fn(cache1, Q, out_dim=o)
                if candidate.ndim == 2 and nproj == 1:
                    T = candidate.unsqueeze(1)
                elif candidate.ndim == 3 and int(candidate.size(1)) == nproj:
                    T = candidate
            except (IndexError, RuntimeError, TypeError, ValueError):
                T = None

            if T is None:
                pieces = []
                for r in range(nproj):
                    piece = fn(cache1, Q[:, r], out_dim=o)
                    if piece.ndim == 3 and int(piece.size(1)) == 1:
                        piece = piece[:, 0]
                    if piece.ndim != 2 or tuple(piece.shape) != (B, Nmid):
                        raise RuntimeError(
                            "stage1.hessian_directional_derivative_from_cache returned "
                            f"shape {tuple(piece.shape)}; expected {(B, Nmid)}."
                        )
                    pieces.append(piece)
                T = torch.stack(pieces, dim=1)

            if tuple(T.shape) != (B, nproj, Nmid):
                raise RuntimeError(
                    "stage1.hessian_directional_derivative_from_cache returned "
                    f"shape {tuple(T.shape)}; expected {(B, nproj, Nmid)}."
                )
            pulled.append(T.reshape(B, Nx, Nx, Nmid).unsqueeze(1))

        return torch.cat(pulled, dim=1).contiguous()

    def _stage1_rank1_hessian_parameter_jacobian(self, cache1, V, output_ids):
        """Return ``d_theta (V_d.T H1 V_d)`` for all columns of ``V``.

        The result is ``[B,O_proc,D,P1_out]``.  Softplus kernels use their
        rank-one Hessian representation; other kernels fall back to contracting
        their exact dense Hessian-Jacobian.
        """
        bm1 = self._stage1.base_model
        ids = [int(o) for o in output_ids]
        B, Nmid, D = V.shape
        a, K, sigma = cache1.get('a'), cache1.get('K'), cache1.get('sigma')
        if (
            bool(getattr(bm1, 'uses_SoftPlus_activation', False))
            and torch.is_tensor(a) and a.ndim == 3
            and torch.is_tensor(K) and K.ndim == 4 and int(K.size(1)) == Nmid
            and torch.is_tensor(sigma) and sigma.ndim == 4
        ):
            idx = torch.as_tensor(ids, device=V.device, dtype=torch.long)
            a = a.index_select(0, idx)
            K = K.index_select(0, idx)
            sigma = sigma.index_select(1, idx)
            h = cache1['x']
            W = int(cache1['W']); S = int(cache1['S']); Pseg = int(cache1['Pseg'])
            O_proc = len(ids)
            logp = sigma * (1.0 - sigma)
            sig2 = logp * (1.0 - 2.0 * sigma)
            KV = torch.einsum('bmd,omws->bodws', V, K)
            q = KV.square()

            J_a = (logp.unsqueeze(2) * q).permute(0, 1, 2, 4, 3).contiguous()
            J_b = ((a.unsqueeze(0).unsqueeze(2) * sig2.unsqueeze(2)) * q).permute(
                0, 1, 2, 4, 3
            ).contiguous()
            direct = 2.0 * torch.einsum(
                'bows,bodws,bmd->bodmws', a.unsqueeze(0) * logp, KV, V
            )
            chain = torch.einsum(
                'bows,bodws,bm->bodmws', a.unsqueeze(0) * sig2, q, h
            )
            J_K = (direct + chain).permute(0, 1, 2, 5, 3, 4).contiguous().view(
                B, O_proc, D, S, Nmid * W
            )
            return torch.cat((J_a, J_b, J_K), dim=-1).view(B, O_proc, D, S * Pseg)

        if len(ids) == int(cache1.get('O', self.O)):
            dH = bm1.grad_grad_analytic_jacobian_from_cache(cache1, out_dim=None)
        else:
            pieces = [
                bm1.grad_grad_analytic_jacobian_from_cache(cache1, out_dim=o).unsqueeze(1)
                for o in ids
            ]
            dH = torch.cat(pieces, dim=1)
        if dH.ndim == 4:
            dH = dH.unsqueeze(1)
        return torch.einsum('bid,boijp,bjd->bodp', V, dH, V).contiguous()

    def _stage1_rank1_hessian_input_gradient(self, cache1, V, output_ids):
        """Return ``grad_h (V_d.T H1 V_d)`` as ``[B,O_proc,Nmid,D]``."""
        bm1 = self._stage1.base_model
        ids = [int(o) for o in output_ids]
        B, Nmid, D = V.shape
        a, K, sigma = cache1.get('a'), cache1.get('K'), cache1.get('sigma')
        if (
            bool(getattr(bm1, 'uses_SoftPlus_activation', False))
            and torch.is_tensor(a) and a.ndim == 3
            and torch.is_tensor(K) and K.ndim == 4 and int(K.size(1)) == Nmid
            and torch.is_tensor(sigma) and sigma.ndim == 4
        ):
            idx = torch.as_tensor(ids, device=V.device, dtype=torch.long)
            a = a.index_select(0, idx)
            K = K.index_select(0, idx)
            sigma = sigma.index_select(1, idx)
            sig2 = sigma * (1.0 - sigma) * (1.0 - 2.0 * sigma)
            KV = torch.einsum('bmd,omws->bodws', V, K)
            return torch.einsum(
                'bows,bodws,omws->bomd', a.unsqueeze(0) * sig2, KV.square(), K
            ).contiguous()

        fn = getattr(bm1, 'hessian_directional_derivative_from_cache', None)
        if not callable(fn):
            raise NotImplementedError(
                "diagonal composite Hessian-Jacobian requires "
                "stage1.hessian_directional_derivative_from_cache"
            )
        rows = []
        for o in ids:
            cols = []
            for d in range(D):
                vd = V[:, :, d]
                Q = torch.einsum('bi,bj->bij', vd, vd)
                col = fn(cache1, Q, out_dim=o)
                if col.ndim == 3 and int(col.size(1)) == 1:
                    col = col[:, 0]
                if tuple(col.shape) != (B, Nmid):
                    raise RuntimeError(
                        f"stage1 Hessian directional derivative returned {tuple(col.shape)}, "
                        f"expected {(B, Nmid)}"
                    )
                cols.append(col)
            rows.append(torch.stack(cols, dim=-1).unsqueeze(1))
        return torch.cat(rows, dim=1).contiguous()

    def grad_grad_diag_analytic_jacobian_from_cache(self, cache, out_dim=None, input_dims=None):
        """Dense parameter Jacobian of selected composite Hessian diagonals.

        Shapes are ``[B,O,D,P]`` and ``[B,D,P]``.  For Softplus segmented
        stages the calculation is rank-one throughout and never materializes
        either ``[B,O,Nx,Nx]`` or ``[B,O,Nx,Nx,P]``.
        """
        with torch.no_grad():
            dims = self._coerce_input_dims(cache, input_dims)
            c0, c1 = cache['stage0'], cache['stage1']
            bm0, bm1 = self._stage0.base_model, self._stage1.base_model

            J0 = self._stage0.grad(c0)
            if J0.ndim == 2:
                J0 = J0.unsqueeze(1)
            Jd = J0.index_select(-1, dims)
            H0d = self._stage0.grad_grad_diag_from_cache(c0, input_dims=dims)
            if H0d.ndim == 2:
                H0d = H0d.unsqueeze(1)
            B, Nmid, D = Jd.shape

            O_total = int(c1.get('O', self.O))
            if out_dim is None:
                output_ids = list(range(O_total))
                g1 = self._stage1.grad(c1)
                dg1 = bm1.grad_analytic_jacobian_from_cache(c1, out_dim=None)
            else:
                o = int(out_dim)
                if not 0 <= o < O_total:
                    raise IndexError(f"out_dim={o} outside [0,{O_total})")
                output_ids = [o]
                g1 = self._stage1.grad(c1, out_dim=o)
                dg1 = bm1.grad_analytic_jacobian_from_cache(c1, out_dim=o)
            O_proc = len(output_ids)
            if g1.ndim == 2:
                g1 = g1.unsqueeze(1)
            if dg1.ndim == 3:
                dg1 = dg1.unsqueeze(1)
            p1 = int(dg1.size(-1))

            dh0 = bm0.analytic_jacobian_from_cache(c0, out_dim=None)
            dJ0 = bm0.grad_analytic_jacobian_from_cache(c0, out_dim=None)
            dH0d = self._stage0.grad_grad_diag_analytic_jacobian_from_cache(
                c0, out_dim=None, input_dims=dims
            )
            if dh0.ndim == 2:
                dh0 = dh0.unsqueeze(1)
            if dJ0.ndim == 3:
                dJ0 = dJ0.unsqueeze(1)
            if dH0d.ndim == 3:
                dH0d = dH0d.unsqueeze(1)
            dJd = dJ0.index_select(-2, dims)
            p0 = int(dh0.size(-1))
            if (
                tuple(dh0.shape[:2]) != (B, Nmid)
                or tuple(dJd.shape[:3]) != (B, Nmid, D)
                or tuple(dH0d.shape[:3]) != (B, Nmid, D)
                or int(dJd.size(-1)) != p0 or int(dH0d.size(-1)) != p0
            ):
                raise RuntimeError(
                    "stage0 diagonal derivative shapes are incompatible: "
                    f"dh={tuple(dh0.shape)}, dJ={tuple(dJd.shape)}, dHdiag={tuple(dH0d.shape)}"
                )

            H1_both = self._stage1_hessian_matvecs(
                c1, torch.cat((Jd, H0d), dim=-1), output_ids
            )
            H1Jd, H1H0d = H1_both[..., :D], H1_both[..., D:]

            # Stage-1 parameter block: H0_ii . dgrad + (J_i J_i^T) : dH1.
            R1 = torch.einsum('bid,boip->bodp', H0d, dg1)
            R1 = R1 + self._stage1_rank1_hessian_parameter_jacobian(c1, Jd, output_ids)
            R1_full = R1.new_zeros(B, O_proc, D, O_total * p1)
            for row, o in enumerate(output_ids):
                s = o * p1
                R1_full[:, row, :, s:s + p1] = R1[:, row]

            # Stage-0 block.
            T3 = self._stage1_rank1_hessian_input_gradient(c1, Jd, output_ids)
            lam = T3 + H1H0d
            A = 2.0 * H1Jd
            R0 = torch.einsum('boid,bip->bodip', lam, dh0)
            R0 = R0 + torch.einsum('boid,bidp->bodip', A, dJd)
            R0 = R0 + torch.einsum('boi,bidp->bodip', g1, dH0d)
            R0 = R0.reshape(B, O_proc, D, Nmid * p0)

            J = torch.cat((R0, R1_full), dim=-1).contiguous()
            return J if out_dim is None else J[:, 0]

    def grad_grad_diag_analytic_jvp_from_cache(self, cache, v, out_dim=None, input_dims=None):
        J = self.grad_grad_diag_analytic_jacobian_from_cache(
            cache, out_dim=out_dim, input_dims=input_dims
        )
        v = torch.as_tensor(v, device=J.device, dtype=J.dtype).reshape(-1)
        if int(J.size(-1)) != int(v.numel()):
            raise RuntimeError(
                f"diagonal-Hessian JVP expected direction width {J.size(-1)}, got {v.numel()}"
            )
        return torch.einsum('...p,p->...', J, v).contiguous()

    def grad_grad_diag_analytic_vjp_from_cache(self, cache, w, out_dim=None, input_dims=None):
        J = self.grad_grad_diag_analytic_jacobian_from_cache(
            cache, out_dim=out_dim, input_dims=input_dims
        )
        w = torch.as_tensor(w, device=J.device, dtype=J.dtype)
        if out_dim is not None:
            if w.ndim == 1 and J.size(1) == 1 and w.numel() == J.size(0):
                w = w.view(J.size(0), 1)
            if tuple(w.shape) != tuple(J.shape[:-1]):
                raise RuntimeError(
                    f"selected-output diagonal-Hessian VJP expected {tuple(J.shape[:-1])}, got {tuple(w.shape)}"
                )
            return torch.einsum('bd,bdp->p', w, J).view(1, -1).contiguous()

        if J.size(1) == 1 and w.ndim == 2 and tuple(w.shape) == (J.size(0), J.size(2)):
            w = w.unsqueeze(1)
        if tuple(w.shape) != tuple(J.shape[:-1]):
            raise RuntimeError(
                f"diagonal-Hessian VJP expected {tuple(J.shape[:-1])}, got {tuple(w.shape)}"
            )
        return torch.einsum('bod,bodp->op', w, J).contiguous()

    def grad_grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """Dense parameter Jacobian of the composite input Hessian.

        For ``f(x) = u(h(x))`` the input Hessian is

        ``H_f = J_h.T @ H_u @ J_h + sum_i grad(u)_i H_{h_i}``.

        This method differentiates both terms, including the dependence of
        ``grad(u)`` and ``H_u`` on ``h``.  The latter is the third-input-
        derivative leg that is easy to omit.  The result is in forward-map
        semantics and composite stage-major OSTP order.  Shapes are
        ``[B,O,Nx,Nx,P]`` when ``out_dim is None`` and ``[B,Nx,Nx,P]`` for a
        selected output.  The parameter width is cache-local, namely all
        stage-0 columns followed by the active stage-1 output blocks.
        """
        with torch.no_grad():
            c0, c1 = cache["stage0"], cache["stage1"]
            bm0, bm1 = self._stage0.base_model, self._stage1.base_model

            J0 = self._stage0.grad(c0)                  # [B,Nmid,Nx]
            H0 = self._stage0.grad_grad(c0)             # [B,Nmid,Nx,Nx]
            if J0.ndim == 2:
                J0 = J0.unsqueeze(1)
            if H0.ndim == 3:
                H0 = H0.unsqueeze(1)
            B, Nmid, Nx = J0.shape

            O_total = int(c1.get("O", self.O))
            if out_dim is None:
                output_ids = list(range(O_total))
            else:
                o = int(out_dim)
                if not 0 <= o < O_total:
                    raise IndexError(f"out_dim={o} outside [0,{O_total})")
                output_ids = [o]
            O_proc = len(output_ids)

            if out_dim is None:
                g1 = self._stage1.grad(c1)              # [B,O,Nmid]
                H1 = self._stage1.grad_grad(c1)         # [B,O,Nmid,Nmid]
            else:
                g1 = self._stage1.grad(c1, out_dim=output_ids[0])
                H1 = self._stage1.grad_grad(c1, out_dim=output_ids[0])
            if g1.ndim == 2:
                g1 = g1.unsqueeze(1)
            if H1.ndim == 3:
                H1 = H1.unsqueeze(1)

            dh0 = bm0.analytic_jacobian_from_cache(c0, out_dim=None)
            dJ0 = bm0.grad_analytic_jacobian_from_cache(c0, out_dim=None)
            dH0 = bm0.grad_grad_analytic_jacobian_from_cache(c0, out_dim=None)
            if dh0.ndim == 2:
                dh0 = dh0.unsqueeze(1)
            if dJ0.ndim == 3:
                dJ0 = dJ0.unsqueeze(1)
            if dH0.ndim == 4:
                dH0 = dH0.unsqueeze(1)
            p0 = int(dh0.size(-1))
            if (
                tuple(dh0.shape[:2]) != (B, Nmid)
                or tuple(dJ0.shape[:3]) != (B, Nmid, Nx)
                or tuple(dH0.shape[:4]) != (B, Nmid, Nx, Nx)
                or int(dJ0.size(-1)) != p0 or int(dH0.size(-1)) != p0
            ):
                raise RuntimeError(
                    "stage0 dense derivative shapes are incompatible: "
                    f"dh={tuple(dh0.shape)}, dJ={tuple(dJ0.shape)}, dH={tuple(dH0.shape)}."
                )

            if out_dim is None:
                dg1 = bm1.grad_analytic_jacobian_from_cache(c1, out_dim=None)
                dH1 = bm1.grad_grad_analytic_jacobian_from_cache(c1, out_dim=None)
            else:
                dg1 = bm1.grad_analytic_jacobian_from_cache(c1, out_dim=output_ids[0])
                dH1 = bm1.grad_grad_analytic_jacobian_from_cache(c1, out_dim=output_ids[0])
            if dg1.ndim == 3:
                dg1 = dg1.unsqueeze(1)
            if dH1.ndim == 4:
                dH1 = dH1.unsqueeze(1)
            p1 = int(dg1.size(-1))
            if (
                tuple(dg1.shape[:3]) != (B, O_proc, Nmid)
                or tuple(dH1.shape[:4]) != (B, O_proc, Nmid, Nmid)
                or int(dH1.size(-1)) != p1
            ):
                raise RuntimeError(
                    "stage1 dense derivative shapes are incompatible: "
                    f"dgrad={tuple(dg1.shape)}, dH={tuple(dH1.shape)}."
                )

            # Stage-1 parameters: J0^T (dH1) J0 + sum_i (dg1_i) H0_i.
            J_theta1_local = torch.einsum(
                "bim,boijq,bjn->bomnq", J0, dH1, J0
            )
            J_theta1_local.add_(torch.einsum("bimn,boiq->bomnq", H0, dg1))

            # Keep every active stage-1 output block in composite OSTP order.
            J_theta1 = J_theta1_local.new_zeros(B, O_proc, Nx, Nx, O_total * p1)
            for row, o in enumerate(output_ids):
                s = o * p1
                J_theta1[:, row, :, :, s:s + p1] = J_theta1_local[:, row]

            # Stage-0 parameters.  Each intermediate output owns one p0-wide
            # block, so retain [Nmid,p0] until the final OSTP flatten.
            H1J0 = torch.einsum("boij,bjn->boin", H1, J0)
            J0TH1 = torch.einsum("bim,boik->bokm", J0, H1)
            J_theta0 = torch.einsum("bkmp,bokn->bomnkp", dJ0, H1J0)
            J_theta0.add_(torch.einsum("bokm,bknp->bomnkp", J0TH1, dJ0))
            J_theta0.add_(torch.einsum("bok,bkmnp->bomnkp", g1, dH0))

            # h changes g1: (H1 dh) contracted with the stage-0 Hessians.
            via_g1 = torch.einsum("boik,bimn->bokmn", H1, H0)
            J_theta0.add_(torch.einsum("bokmn,bkp->bomnkp", via_g1, dh0))

            # h changes H1: the third input derivative of stage 1.
            via_H1 = self._stage1_hessian_input_pullback(c1, J0, output_ids)
            J_theta0.add_(torch.einsum("bomnk,bkp->bomnkp", via_H1, dh0))
            J_theta0 = J_theta0.reshape(B, O_proc, Nx, Nx, Nmid * p0)

            J = torch.cat([J_theta0, J_theta1], dim=-1).contiguous()
            return J if out_dim is None else J[:, 0]

    def _autograd_grad_grad_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Returns (B, 1, Nx, Nx): Hessian_x of the directional derivative (∂_θ f)·v.

        Input `v` is expected in **stage-major OSTP** order
        `[ stage0_OSTP | stage1_OSTP ]`.  Internally, this method maps OSTP -> TSOP
        to align tangents with `self.named_parameters()` before calling
        `functional_call(...)/jvp(...)`.  This keeps the public OSTP contract while
        using a module-level autograd implementation.
        """
        with torch.enable_grad():
            x = cache['x'].detach().requires_grad_(True)
            v = v.reshape(-1).to(dtype=x.dtype, device=x.device)

            # --- split incoming v (stage-major OSTP) into stage0 / stage1 blocks ---
            ps0 = list(self._stage0.base_model.parameters())
            ps1 = list(self._stage1.base_model.parameters())
            n0  = sum(p.numel() for p in ps0)
            n1  = sum(p.numel() for p in ps1)
            assert v.numel() == n0 + n1, \
                f"expected v size {n0+n1} (stage-major OSTP), got {v.numel()}"

            v0_ostp = v[:n0]
            v1_ostp = v[n0:]

            # Map each stage’s OSTP to that stage’s TSOP
            v0_tsop = ostp_to_tsop(v0_ostp, self._stage0.base_model)
            v1_tsop = ostp_to_tsop(v1_ostp, self._stage1.base_model)

            # For robust routing, match Parameter *objects* to their stage
            id0 = {id(p) for p in ps0}
            id1 = {id(p) for p in ps1}

            # Build primals and tangents in the *exact* order of self.named_parameters()
            items   = list(self.named_parameters())
            names   = [n for n, _ in items]
            primals = [p for _, p in items]
            splits  = []
            c0 = c1 = 0
            for p in primals:
                n = p.numel()
                if id(p) in id0:
                    splits.append(v0_tsop[c0:c0+n].view_as(p)); c0 += n
                elif id(p) in id1:
                    splits.append(v1_tsop[c1:c1+n].view_as(p)); c1 += n
                else:
                    # Non-base_model parameters, if any: zero tangent
                    splits.append(torch.zeros_like(p))
            # Safety: consumed all stage tangents
            assert c0 == v0_tsop.numel() and c1 == v1_tsop.numel()

            def f_params(*ps):
                pmap = {n: q for n, q in zip(names, ps)}
                return functional_call(self, pmap, (x,))

            # JVP over θ -> (f, (∂_θ f)·v)
            _, du = torch.autograd.functional.jvp(
                f_params, tuple(primals), tuple(splits), create_graph=True, strict=False
            )  # du: (B,1)

            # ∇_x du, then Hessian wrt x (componentwise to avoid large Jacobians)
            g = torch.autograd.grad(du, x, torch.ones_like(du), create_graph=True, retain_graph=True)[0]  # (B,Nx)
            rows = []
            for j in range(g.shape[-1]):
                Hj = torch.autograd.grad(g[..., j], x, torch.ones_like(g[..., j]),
                                        create_graph=True, retain_graph=True)[0]                       # (B,Nx)
                rows.append(Hj.unsqueeze(1))
            H = torch.cat(rows, dim=1).unsqueeze(1)  # (B,1,Nx,Nx)
            return H

    def grad_grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        x     = cache['x']
        B, Nx = x.shape
        if v is None:
            return torch.zeros(B, 1, Nx, Nx, dtype=x.dtype, device=self._device)

        if not getattr(self._stage1.base_model, 'uses_SoftPlus_activation', False):
            return self._autograd_grad_grad_jvp_from_cache(cache, v, out_dim)

        v = v.reshape(-1).to(dtype=x.dtype, device=self._device)

        # Split stage-major OSTP
        P0 = self.P0
        v0_flat, v1_flat = v[:P0], v[P0:]

        c0, c1 = cache['stage0'], cache['stage1']

        # ---- primitives ----
        J0 = self._stage0.grad(c0)              # (B, O0, Nx)
        if J0.dim() == 2: J0 = J0.unsqueeze(1) # safety for O0==1
        H0 = self._stage0.grad_grad(c0)         # (B, O0, Nx, Nx)
        H1 = self._stage1.grad_grad(c1)         # (B, 1, O0, O0)
        H1sq = H1[:, 0]                        # (B, O0, O0)
        g1  = self._stage1.grad(c1).squeeze(1)  # (B, O0)

        # Accumulator
        H_tot = x.new_zeros(B, Nx, Nx)

        # ---- stage-1 block:   J0ᵀ (dH1·v1) J0   +   Σ_k (dg1·v1)_k H0_k ----
        if v1_flat.numel():
            S1, Pseg1 = c1['S'], c1['Pseg']
            v1m = v1_flat.view(1, S1 * Pseg1)  # (O=1, S*Pseg)

            dH1 = self._stage1.base_model.grad_grad_analytic_jvp_from_cache(c1, v1m, out_dim=None)[:, 0]  # (B,O0,O0)
            dg1 = self._stage1.base_model.grad_analytic_jvp_from_cache     (c1, v1m, out_dim=None)[:, 0]  # (B,O0)

            term1 = torch.einsum('bim,bij,bjn->bmn', J0, dH1, J0)         # J0ᵀ(dH1)J0
            term2 = torch.einsum('boij,bo->bij',       H0,  dg1)          # Σ_k (dg1)_k H0_k
            H_tot = H_tot + term1 + term2

        # ---- stage-0 block: (J)+(H)+(T2)+(T3) ----
        if v0_flat.numel():
            O0, S0, Pseg0 = J0.shape[1], c0['S'], c0['Pseg']
            v0m = v0_flat.view(O0, S0 * Pseg0)                              # (O0, S*Pseg)

            dJ0 = self._stage0.base_model.grad_analytic_jvp_from_cache         (c0, v0m, out_dim=None)  # (B,O0,Nx)
            dH0 = self._stage0.base_model.grad_grad_analytic_jvp_from_cache    (c0, v0m, out_dim=None)  # (B,O0,Nx,Nx)
            dh  = - self._stage0.jvp(c0, v0m, out_dim=None)                                               # (B,O0)

            # (J): δJ0ᵀ H1 J0 + J0ᵀ H1 δJ0
            J_left  = torch.einsum('bim,bij,bjn->bmn', dJ0, H1sq, J0)
            J_right = torch.einsum('bim,bij,bjn->bmn', J0,  H1sq, dJ0)

            # (H): Σ_k g1_k · δH0_k
            H_leg = torch.einsum('boij,bo->bij', dH0, g1)

            # (T2): Σ_k (H1·dh)_k · H0_k
            dg1_via_h = torch.einsum('bij,bj->bi', H1sq, dh)                 # (B,O0)
            T2 = torch.einsum('boij,bo->bij', H0, dg1_via_h)

            # (T3): J0ᵀ( Σ_{w,s} a σ'' (dh·K) K Kᵀ ) J0  as a batched rank-1 sum
            a1     = c1['a'][0]                   # (W,S)
            K1     = c1['K'][0]                   # (O0,W,S)
            sigma1 = c1['sigma'][:, 0]            # (B,W,S)
            logp   = sigma1 * (1. - sigma1)
            sig2   = logp   * (1. - 2.*sigma1)    # σ''(z)  (B,W,S)

            # V[:, :, w, s] = J0ᵀ K[:,w,s]  and   bhk[:,w,s] = (dh · K[:,w,s])
            V   = torch.einsum('bjm,jws->bmws', J0, K1)   # (B,Nx,W,S)
            bhk = torch.einsum('bj,jws->bws',   dh, K1)   # (B,  ,W,S)

            weights = (a1.unsqueeze(0) * sig2) * bhk      # (B,W,S)
            T3 = torch.einsum('bws,bmws,bnws->bmn', weights, V, V)

            H_tot = H_tot + J_left + J_right + H_leg + T2 + T3

        # symmetry polish
        H_tot = 0.5 * (H_tot + H_tot.transpose(-1, -2))
        return H_tot.unsqueeze(1).contiguous()            # (B,1,Nx,Nx)

    def grad_grad_analytic_vjp_from_cache(self, cache, W4_x, out_dim=None):
        """
        Return ∂/∂θ ⟨W, H_f(x)⟩ in **stage-major OSTP**:
            [ stage-0 OSTP row | stage-1 OSTP row ]  ∈ ℝ^{1×(P₀+P₁)}.
        f(x) = u(h(x,θ₀),θ₁), with H_f = J₀ᵀ H₁ J₀ + Σ_k g₁,k H₀,k.

        Stage-1: ∂s/∂θ₁ = ⟨Q, ∂H₁/∂θ₁⟩ + (∂g₁/∂θ₁) · tr(W H₀_·), where Q := J₀ W J₀ᵀ.
        Stage-0: four legs —
        (J) via J₀:  ∂s/∂J₀ = H₁ J₀ W + H₁ᵀ J₀ Wᵀ  -> VJP through grad-model of h.
        (H) via H₀:  upstream W₀ = g₁ ⊗ W          -> VJP through Hessian-model of h.
        (T2) via g₁(h): u_h^T2 = H₁ᵀ tr(W H₀_·)    -> VJP through h.
        (T3) via H₁(h): u_h^T3 = ∂/∂h ⟨H₁(h), Q⟩   -> VJP through h.
        """
        c0, c1 = cache['stage0'], cache['stage1']

        # --- parse W ---
        if   W4_x.dim() == 4: Wb = W4_x[:, 0]       # (B,Nx,Nx) from (B,1,Nx,Nx)
        elif W4_x.dim() == 3: Wb = W4_x             # (B,Nx,Nx)
        else: raise ValueError("W4_x must be (B,1,Nx,Nx) or (B,Nx,Nx)")

        # --- primitives (all f-semantics) ---
        J0 = self._stage0.grad(c0)                   # (B,O0,Nx)
        if J0.dim() == 2: J0 = J0.unsqueeze(1)
        H0 = self._stage0.grad_grad(c0)              # (B,O0,Nx,Nx)
        H1 = self._stage1.grad_grad(c1)              # (B,1,O0,O0)
        g1 = self._stage1.grad(c1).squeeze(1)        # (B,O0)

        # =====================================================================
        # Stage-1 (already **OSTP** via adaptor/base model)
        # =====================================================================
        # Q := J₀ W J₀ᵀ
        J0W  = torch.einsum('bin,bnm->bim', J0, Wb)            # (B,O0,Nx)
        W4_h = torch.einsum('bin,bjn->bij', J0W, J0).unsqueeze(1)  # (B,1,O0,O0)

        g1_H1  = self._stage1.grad_grad_analytic_vjp_from_cache(c1, W4_h, out_dim)                 # (1,P1)
        tr_WH0     = (H0 * Wb.unsqueeze(1)).sum(dim=(-1, -2))                                         # (B,O0)
        g1_dir = self._stage1.grad_analytic_vjp_from_cache(c1, tr_WH0.unsqueeze(1), out_dim)       # (1,P1)

        # =====================================================================
        # Stage-0 (assemble a single **OSTP** row)
        # =====================================================================
        # (J) ∂s/∂J₀ = H₁ J₀ Wᵀ + H₁ᵀ J₀ W
        A1  = torch.einsum('boij,bjm->boim', H1,      J0)         # (B,1,O0,Nx) = (H1 J0)
        t1  = torch.einsum('boim,bnm->boin', A1,      Wb)         # (B,1,O0,Nx)  uses Wᵀ
        A2  = torch.einsum('boji,bjm->boim', H1,      J0)         # (B,1,O0,Nx) = (H1ᵀ J0)
        t2  = torch.einsum('boim,bmn->boin', A2,      Wb)         # (B,1,O0,Nx)  uses W
        V_J = (t1 + t2).squeeze(1)                                # (B,O0,Nx)

        # J-leg via adaptor VJP (base-model sign; adaptor handles segments & OSTP)
        g0_J = self._stage0.grad_analytic_vjp_from_cache(c0, V_J, out_dim=None) \
                .reshape(1, -1).contiguous()

        # (H) via H₀: W₀ = g₁ ⊗ W
        W4_0 = g1.unsqueeze(-1).unsqueeze(-1) * Wb.unsqueeze(1)  # (B,O0,Nx,Nx)
        g0_H_slices = self._stage0.base_model.grad_grad_analytic_vjp_from_cache(c0, W4_0, out_dim=None)  # (O0, S0*Pseg0)
        g0_H        = g0_H_slices.reshape(1, -1).contiguous()                                    # (1,P0)

        # (T2) via g₁(h): u_h^T2 = H₁ᵀ tr_WH0
        H1sq   = H1[:, 0]                                      # (B,O0,O0)
        u_h_T2 = torch.einsum('bji,bj->bi', H1sq, tr_WH0)      # (B,O0)

        # (T3) via H₁(h): u_h^T3 = ∂/∂h ⟨H₁(h), Q⟩  (analytic, no autograd)
        Q_det  = W4_h.detach().squeeze(1)                                      # (B,O0,O0), same Q = J0 W J0^T
        u_h_T3 = self._stage1.base_model.hessian_directional_derivative_from_cache(c1, Q_det)  # (B,1,O0) or (B,O0)
        if u_h_T3.dim() == 3 and u_h_T3.size(1) == 1: u_h_T3 = u_h_T3.squeeze(1)       # (B,O0)

        g0_T2 = - self._stage0.vjp(c0, u_h_T2, out_dim=None).reshape(1, -1).contiguous()
        g0_T3 = - self._stage0.vjp(c0, u_h_T3, out_dim=None).reshape(1, -1).contiguous()

        # --- assemble stage-major OSTP ---
        g0_total = g0_J + g0_H + g0_T2 + g0_T3                 # (1,P0)
        g1_total = g1_H1 + g1_dir                              # (1,P1)
        return torch.cat([g0_total, g1_total], dim=-1)         # (1, P0+P1)

    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        """
        tr(∇²_x f) for f(x) = stage1(stage0(x)).

        Returns:
          - out_dim is None: (B, O)
          - out_dim is set:  (B, 1)
        `cache` is the composite cache from DualSegmentedAdaptor.build_cache / build_cache.
        """
        if not isinstance(cache, dict) or 'stage0' not in cache or 'stage1' not in cache:
            raise TypeError("DualSegmentedAdaptor.grad_grad_trace_from_cache expects a COMPOSITE cache; "
                            "build it via adapt.base_model.build_cache(...) or adapt.build_cache(...).")

        # The overwhelmingly common PINN path is the unweighted Laplacian.  Do
        # not build the composite Hessian, and do not even build the child dense
        # Hessians: use
        #   Δ(u∘h) = tr(J_hᵀ H_u J_h) + ∇u·Δh.
        # Stage-1 supplies the quadratic Hessian contractions from its cached
        # rank-one representation, and stage-0 supplies Δh through its native
        # trace route.
        if self._trace_projection_is_identity(cache, out_dim=out_dim):
            return self._laplacian_trace_from_cache_fast(cache, out_dim=out_dim)

        # General projected trace fallback.  This keeps the previous behaviour
        # for non-identity projections, where off-diagonal W couples input axes.
        c0, c1 = cache['stage0'], cache['stage1']
        x = cache['x']
        B, Nx = x.shape

        J0 = self._stage_grad_from_cache(self._stage0, c0, out_dim=None)
        if J0.dim() == 2:
            J0 = J0.unsqueeze(1)

        H1 = self._stage1.grad_grad(c1)

        g1 = self._stage_grad_from_cache(self._stage1, c1, out_dim=None)
        if g1.dim() == 2:
            g1 = g1.unsqueeze(1)

        O = int(g1.shape[1])
        W = cache.get('trace_projection', cache.get('W', None))
        W = torch.as_tensor(W, device=x.device, dtype=x.dtype)
        if W.dim() == 3:
            W = W.unsqueeze(1)
        elif W.dim() != 4:
            raise RuntimeError(
                f"DualSegmentedAdaptor.grad_grad_trace_from_cache expected "
                f"trace_projection/W with shape (B,Nx,Nx) or (B,O,Nx,Nx); got {tuple(W.shape)}"
            )
        if W.shape[0] != B or W.shape[-2:] != (Nx, Nx):
            raise RuntimeError(
                f"DualSegmentedAdaptor.grad_grad_trace_from_cache got projection with shape {tuple(W.shape)} "
                f"for cache x with shape {tuple(x.shape)}"
            )
        if out_dim is None:
            if W.shape[1] == 1 and O > 1:
                W = W.expand(B, O, Nx, Nx)
            elif W.shape[1] != O:
                raise RuntimeError(
                    f"DualSegmentedAdaptor.grad_grad_trace_from_cache got projection with output axis "
                    f"{W.shape[1]} for O={O}"
                )
        else:
            o = int(out_dim)
            if W.shape[1] == 1:
                pass
            elif W.shape[1] == O:
                W = W[:, o:o + 1]
            else:
                raise RuntimeError(
                    f"DualSegmentedAdaptor.grad_grad_trace_from_cache got projection with output axis "
                    f"{W.shape[1]} for out_dim={out_dim} and O={O}"
                )

        term1 = torch.einsum('bim,buij,bjn,bumn->bu', J0, H1, J0, W)
        H0 = self._stage0.grad_grad(c0)
        trWH0 = torch.einsum('boij,buij->buo', H0, W)
        term2 = torch.einsum('buo,buo->bu', g1, trWH0)
        out = term1 + term2

        if out_dim is None:
            return out
        return out[:, out_dim:out_dim+1]

    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Returns (B, 1): trace over x of the Hessian_x of the directional derivative J_theta · v.
        Works on the *composite* cache produced by DualSegmentedAdaptor.build_cache.
        If cache contains a projection under ``trace_projection`` or ``W`` with
        shape (B,1,Nx,Nx), it computes a weighted trace: <W, H>.
        """
        H = self.grad_grad_analytic_jvp_from_cache(cache, v, out_dim)  # (B,1,Nx,Nx) or (B,1)

        # Already scalar? just return.
        if H.dim() == 2:
            # Ensure it is (B,1)
            assert H.size(1) == 1, f"expected (B,1), got {tuple(H.shape)}"
            return H

        # Weighted trace if a projection W is in the cache (e.g., Laplacian has identity W)
        W = cache.get('trace_projection', cache.get('W', None))
        if W is not None:
            # Normalize W to (B,1,Nx,Nx)
            if W.dim() == 3:
                W = W.unsqueeze(1)
            elif W.dim() != 4 or W.size(1) != 1:
                raise RuntimeError(f"cache['W'] has unexpected shape {tuple(W.shape)}; expected (B,1,Nx,Nx) or (B,Nx,Nx).")
            return (H * W).sum(dim=(-1, -2))  # (B,1)

        # Default: Laplacian trace (sum of diagonal over x-dims)
        return H.diagonal(0, -2, -1).sum(-1)  # (B,1)

    def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        """
        Weighted trace VJP over parameters.
        Input:
        - cache: composite cache produced by DualSegmentedAdaptor.build_cache
        - w: (B,) or (B,1) weights per sample
        Output:
        - (1, P0+P1) in the adaptor's **OSTP** order (same as vjp()).
        Implementation:
        - Convert the scalar weights 'w' into a (B,1,Nx,Nx) projection W4_x,
            using ``cache['trace_projection']`` or ``cache['W']`` if present,
            otherwise the identity on x.
        - Delegate to the general full-Hessian VJP.
        """
        # Normalize w -> (B,1)
        x = cache['x']
        B, Nx = x.shape[0], x.shape[1]
        if w.dim() == 1:
            w = w.unsqueeze(1)
        assert w.shape == (B, 1), f"expected (B,1) or (B,), got {tuple(w.shape)}"

        # Prefer any projection provided by the cache (e.g., Laplacian identity),
        # else use identity on x.
        Wc = cache.get('trace_projection', cache.get('W', None))  # expected (B,1,Nx,Nx) or (B,Nx,Nx)
        if Wc is not None:
            if Wc.dim() == 3:
                Wc = Wc.unsqueeze(1)
            assert Wc.shape[:2] == (B, 1) and Wc.shape[-2:] == (Nx, Nx), \
                f"trace projection bad shape {tuple(Wc.shape)}; expected (B,1,Nx,Nx) or (B,Nx,Nx)"
            W4_x = w.view(B,1,1,1) * Wc     # (B,1,Nx,Nx)
        else:
            I = torch.eye(Nx, device=x.device, dtype=x.dtype).view(1,1,Nx,Nx)  # (1,1,Nx,Nx)
            W4_x = w.view(B,1,1,1) * I                                        # (B,1,Nx,Nx) (broadcast)

        # Delegate to the general weighted Hessian VJP (already returns OSTP).
        return self.grad_grad_analytic_vjp_from_cache(cache, W4_x, out_dim)

    # -----------------------------
    #  Trace GN helpers (exact GN)
    # -----------------------------
    def _trace_projection_for_output(self, cache, out_dim=None):
        x = cache["x"]
        B, Nx = int(x.shape[0]), int(x.shape[1])
        proj = cache.get("trace_projection", cache.get("W", None))
        if proj is None:
            eye = torch.eye(Nx, device=x.device, dtype=x.dtype)
            return eye.unsqueeze(0).expand(B, Nx, Nx)

        proj = torch.as_tensor(proj, device=x.device, dtype=x.dtype)
        if proj.ndim == 3:
            Wb = proj
        elif proj.ndim == 4:
            if proj.size(0) != B or proj.size(-2) != Nx or proj.size(-1) != Nx:
                raise RuntimeError(
                    f"DualSegmentedAdaptor projected trace projection has shape {tuple(proj.shape)} "
                    f"for cache x with shape {tuple(x.shape)}"
                )
            if proj.size(1) == 1:
                Wb = proj[:, 0]
            else:
                if out_dim is None:
                    raise RuntimeError(
                        f"DualSegmentedAdaptor projected trace projection requires out_dim when "
                        f"projection has output axis {proj.size(1)}."
                    )
                Wb = proj[:, int(out_dim)]
        else:
            raise RuntimeError(
                f"DualSegmentedAdaptor projected trace projection must have shape "
                f"(B,Nx,Nx) or (B,O,Nx,Nx); got {tuple(proj.shape)}"
            )

        return 0.5 * (Wb + Wb.transpose(-1, -2))

    def _trace_row_weights(self, cache, rows, out_dim=None):
        sw = cache.get("sample_weights", None)
        if sw is None:
            return None

        B = int(rows.shape[0])
        O_proc = int(rows.shape[1]) if rows.dim() == 3 else 1
        O_total = int(self.O)
        w = torch.as_tensor(sw, device=rows.device, dtype=rows.dtype)

        if w.ndim == 1:
            return w.view(B, 1).expand(B, O_proc)
        if w.ndim == 2:
            if w.size(1) == 1:
                return w.expand(B, O_proc)
            if out_dim is None:
                if rows.dim() == 3 and w.size(1) == O_total:
                    return w
            else:
                if w.size(1) == O_total:
                    return w[:, int(out_dim):int(out_dim) + 1]
        return w.reshape(B, -1)[:, :O_proc]

    def _supports_fast_projected_trace_rows(self):
        bm0 = getattr(self._stage0, "base_model", None)
        bm1 = getattr(self._stage1, "base_model", None)
        req0 = (
            "analytic_jacobian_from_cache",
            "grad_analytic_jacobian_from_cache",
            "_projected_trace_row_jacobian_from_cache",
        )
        req1 = (
            "grad_analytic_jacobian_from_cache",
            "_projected_trace_row_jacobian_from_cache",
            "hessian_directional_derivative_from_cache",
        )
        return (
            bm0 is not None
            and bm1 is not None
            and all(callable(getattr(bm0, name, None)) for name in req0)
            and all(callable(getattr(bm1, name, None)) for name in req1)
        )

    def _warn_trace_probe_fallback(self):
        if self._trace_probe_fallback_notice_shown:
            return
        warnings.warn(
            "\033[35m[DualSegmentedAdaptor] NOTE - projected-trace dense/diag fallback is active; "
            "this path is not optimized and probes trace-JVP columns. The wrapped stage kernels "
            "should expose the projected-trace row-assembly primitives to avoid wasting computation.\033[0m",
            RuntimeWarning,
            stacklevel=2,
        )
        self._trace_probe_fallback_notice_shown = True

    def _projected_trace_row_jacobian_one(self, cache, out_dim=None):
        if not self._supports_fast_projected_trace_rows():
            raise NotImplementedError("Dual projected-trace row assembly is not supported for these stage kernels.")

        c0, c1 = cache["stage0"], cache["stage1"]
        x = cache["x"]
        B = int(x.shape[0])
        o = 0 if out_dim is None else int(out_dim)

        Wb = self._trace_projection_for_output(cache, out_dim=o)  # [B, Nx, Nx]

        # Stage-0 primitives h(x; alpha)
        J0 = self._stage0.grad(c0)                    # [B, O0, Nx]
        if J0.dim() == 2:
            J0 = J0.unsqueeze(1)
        H0 = self._stage0.grad_grad(c0)              # [B, O0, Nx, Nx]

        # Stage-1 primitives y(h; beta), selected output only.
        g1_all = self._stage1.grad(c1)               # [B, O, O0]
        if g1_all.dim() == 2:
            g1_all = g1_all.unsqueeze(1)
        H1_all = self._stage1.grad_grad(c1)          # [B, O, O0, O0]
        if H1_all.dim() == 3:
            H1_all = H1_all.unsqueeze(1)

        g1 = g1_all[:, o]                            # [B, O0]
        H1 = H1_all[:, o]                            # [B, O0, O0]
        H1 = 0.5 * (H1 + H1.transpose(-1, -2))

        tau = torch.einsum("buv,biuv->bi", Wb, H0)                   # [B, O0]
        S = torch.einsum("biu,buv,bjv->bij", J0, Wb, J0)             # [B, O0, O0]
        S = 0.5 * (S + S.transpose(-1, -2))

        # ---------------- stage-1 block ----------------
        # R^(1) = tau^T D_beta g1 + <S, D_beta H1>
        Dbg1 = self._stage1.base_model.grad_analytic_jacobian_from_cache(c1, out_dim=o)  # [B, O0, P1_out]
        R1_grad = torch.einsum("bi,bip->bp", tau, Dbg1)

        c1_proj = dict(c1)
        c1_proj["trace_projection"] = S
        R1_trace = self._stage1.base_model._projected_trace_row_jacobian_from_cache(c1_proj, out_dim=o)
        if R1_trace.dim() == 3:
            R1_trace = R1_trace[:, 0]
        R1_local = (R1_grad + R1_trace).contiguous()

        if self.O == 1:
            R1 = R1_local
        else:
            P1_per_out = int(self.P1 // self.O)
            R1 = x.new_zeros(B, int(self.P1))
            s1 = o * P1_per_out
            R1[:, s1:s1 + P1_per_out] = R1_local

        # ---------------- stage-0 block ----------------
        # R^(0) = lam^T D_alpha h + <A, D_alpha J0> + g1^T D_alpha tau
        T1_contract_S = self._stage1.base_model.hessian_directional_derivative_from_cache(c1, S, out_dim=o)
        if T1_contract_S.dim() == 3:
            T1_contract_S = T1_contract_S[:, 0]

        lam = T1_contract_S + torch.einsum("bij,bj->bi", H1, tau)         # [B, O0]
        A = 2.0 * torch.einsum("bij,bju,buv->biv", H1, J0, Wb)            # [B, O0, Nx]

        J_h0 = self._stage0.base_model.analytic_jacobian_from_cache(c0, out_dim=None)   # [B, O0, P0_out]
        J_grad0 = self._stage0.base_model.grad_analytic_jacobian_from_cache(c0, out_dim=None)  # [B, O0, Nx, P0_out]

        c0_proj = dict(c0)
        c0_proj["trace_projection"] = Wb
        J_tau0 = self._stage0.base_model._projected_trace_row_jacobian_from_cache(c0_proj, out_dim=None)  # [B, O0, P0_out]

        R0_local = (
            lam.unsqueeze(-1) * J_h0
            + torch.einsum("biu,biup->bip", A, J_grad0)
            + g1.unsqueeze(-1) * J_tau0
        )  # [B, O0, P0_out]
        R0 = R0_local.reshape(B, -1).contiguous()

        return torch.cat([R0, R1], dim=-1).contiguous()  # [B, P]

    def _projected_trace_row_jacobian_from_cache(self, cache, out_dim=None):
        if out_dim is not None or self.O == 1:
            return self._projected_trace_row_jacobian_one(cache, out_dim=out_dim)

        rows = [
            self._projected_trace_row_jacobian_one(cache, out_dim=o)
            for o in range(int(self.O))
        ]
        return torch.stack(rows, dim=1).contiguous()  # [B, O, P]

    def _grad_grad_trace_analytic_Hessian_diag_by_jvp(self, cache, out_dim=None):
        x = cache["x"]
        device, dtype = x.device, x.dtype
        P = int(self.P)
        if P == 0:
            return torch.zeros(0, device=device, dtype=dtype)

        CHUNK = 64
        diag = torch.empty(P, device=device, dtype=dtype)
        eyeP = torch.eye(P, device=device, dtype=dtype)

        def _jvp_cols(V):
            def _one(v):
                return self.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim).reshape(-1)
            Y = vmap(_one)(V)
            return (Y * Y).sum(dim=1)

        for s in range(0, P, CHUNK):
            e_cols = eyeP[s:s + CHUNK, :]
            diag[s:s + CHUNK] = _jvp_cols(e_cols)

        return diag.contiguous()

    def _grad_grad_trace_analytic_Hessian_by_jvp(self, cache, out_dim=None):
        x = cache["x"]
        device, dtype = x.device, x.dtype
        P = int(self.P)
        if P == 0:
            return torch.zeros(0, 0, device=device, dtype=dtype)

        CHUNK = 64
        eyeP = torch.eye(P, device=device, dtype=dtype)
        JTJ = torch.zeros(P, P, device=device, dtype=dtype)

        def _cols_to_Y(V):
            def _one(v):
                return self.grad_grad_trace_analytic_jvp_from_cache(cache, v, out_dim).reshape(-1)
            Y = vmap(_one)(V)
            return Y.t().contiguous()

        Ys = []
        spans = []
        for s in range(0, P, CHUNK):
            V = eyeP[s:s + CHUNK, :]
            Y = _cols_to_Y(V)
            Ys.append(Y)
            spans.append((s, s + Y.shape[1]))

        for i, (si0, si1) in enumerate(spans):
            Yi = Ys[i]
            for j in range(i + 1):
                sj0, sj1 = spans[j]
                Yj = Ys[j]
                blk = Yi.t().matmul(Yj)
                JTJ[si0:si1, sj0:sj1] = blk
                if i != j:
                    JTJ[sj0:sj1, si0:si1] = blk.t()

        return JTJ.contiguous()

    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Return diag(JᵀJ) for projected-trace rows.
        Prefers explicit row assembly; falls back to batched trace-JVP probing
        when the wrapped stages do not expose the needed fast primitives.
        """
        if self._supports_fast_projected_trace_rows():
            rows = self._projected_trace_row_jacobian_from_cache(cache, out_dim=out_dim)
            rows_use = rows.unsqueeze(1) if rows.dim() == 2 else rows
            w = self._trace_row_weights(cache, rows_use, out_dim=out_dim)
            if w is None:
                return (rows_use * rows_use).sum(dim=(0, 1)).contiguous()
            return torch.einsum("bo,boi,boi->i", w, rows_use, rows_use).contiguous()

        self._warn_trace_probe_fallback()
        return self._grad_grad_trace_analytic_Hessian_diag_by_jvp(cache, out_dim=out_dim)

    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Return JᵀJ for projected-trace rows.
        Prefers explicit row assembly; falls back to batched trace-JVP probing
        when the wrapped stages do not expose the needed fast primitives.
        """
        if self._supports_fast_projected_trace_rows():
            rows = self._projected_trace_row_jacobian_from_cache(cache, out_dim=out_dim)
            rows_use = rows.unsqueeze(1) if rows.dim() == 2 else rows
            w = self._trace_row_weights(cache, rows_use, out_dim=out_dim)
            if w is None:
                return torch.einsum("boi,boj->ij", rows_use, rows_use).contiguous()
            return torch.einsum("bo,boi,boj->ij", w, rows_use, rows_use).contiguous()

        self._warn_trace_probe_fallback()
        return self._grad_grad_trace_analytic_Hessian_by_jvp(cache, out_dim=out_dim)

    # Public residual-oriented (r = y - f) interfaces:
    def analytic_vjp_from_cache(self, cache, v, out_dim=None): return - self.vjp(cache, v, out_dim)
    def analytic_jvp_from_cache(self, cache, v, out_dim=None): return - self.jvp(cache, v, out_dim)
    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None): return self.diag(cache, out_dim)
    def analytic_Hessian_from_cache(self, cache, out_dim=None): return self.dense(cache, out_dim)
    # --- full Hessian JVP over parameters (safe autograd fallback for the composite) ---
    def grad_grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None): return self.analytic_Hessian_diag_from_cache(cache, out_dim)
    def grad_grad_analytic_Hessian_from_cache(self, cache, out_dim=None): return self.analytic_Hessian_from_cache(cache, out_dim)

    def grad_analytic_jacobian(self, x: torch.Tensor, segments=None) -> torch.Tensor:
        """
        ∂(∇_x u)/∂θ for the dual-segmented potential, in provider-external OSTP order.
        Returns [B, O, d, P0_total + P1_total], with P0_total = M * Pseg0 and P1_total = Pseg1.
        No residual sign here (Leapfrog flips to acceleration).
        """
        B, d = x.shape

        # Use a single segment set for both stages (caller can pass one in `segments`).
        if segments is not None:
            seg = segments.to(device=x.device, dtype=torch.long)
        else:
            seg = self._stage0._active_segments()
            if seg is None:
                seg = torch.arange(self._stage0.base_model.num_segments,
                                device=x.device, dtype=torch.long)

        y0 = torch.zeros(B, 1, dtype=x.dtype, device=x.device)

        # ----- Stage-0: h = f0(x; θ0) -----
        c0   = self._stage0.build_cache((x, y0), segments=seg)
        h    = c0["f"].squeeze(1)                                          # [B, M]
        Jx0  = self._stage0.grad(c0)                                        # [B, M, d]  or [B,1,M,d]
        if Jx0.dim() == 4:  # tolerate [B, 1, M, d]
            Jx0 = Jx0.squeeze(1)
        dJx0 = self._stage0.base_model.grad_analytic_jacobian(x, seg)       # [B, M, d, Pseg0] (per-output!)
        if dJx0.dim() == 5:  # tolerate [B, 1, M, d, Pseg0]
            dJx0 = dJx0.squeeze(1)

        # Value-level param-Jacobian for stage-0 features: ∂h/∂θ0 ∈ [B, M, Pseg0]
        if hasattr(self._stage0.base_model, "analytic_jacobian"):
            dh_dth0 = self._stage0.base_model.analytic_jacobian(x, seg)     # [B, M, Pseg0] or [B,1,M,Pseg0]
            if dh_dth0.dim() == 4:
                dh_dth0 = dh_dth0.squeeze(1)
        else:
            dh_dth0 = self._stage0.base_model.output_param_jacobian(x, seg) # [B, M, Pseg0] or [B,1,M,Pseg0]
            if dh_dth0.dim() == 4:
                dh_dth0 = dh_dth0.squeeze(1)

        # ----- Stage-1: u = f1(h; θ1) -----
        c1   = self._stage1.build_cache((h, y0), segments=seg)
        g1   = self._stage1.grad(c1)                                        # [B, O, M]
        H1   = self._stage1.grad_grad(c1)                                   # [B, O, M, M]
        dg1  = self._stage1.base_model.grad_analytic_jacobian(h, seg)       # [B, O, M, Pseg1]
        if g1.dim() == 2:    g1  = g1.unsqueeze(1)                         # -> [B, 1, M]
        if H1.dim() == 3:    H1  = H1.unsqueeze(1)                         # -> [B, 1, M, M]
        if dg1.dim() == 3:   dg1 = dg1.unsqueeze(1)                        # -> [B, 1, M, Pseg1]

        # Shared transpose
        Jx0T = Jx0.transpose(1, 2)                                         # [B, d, M]

        # ---- θ1 block: Jx0^T (∂g1/∂θ1)  -> [B, O, d, Pseg1]
        J_th1 = torch.einsum('bdm,bomp->bodp', Jx0T, dg1)

        # ---- θ0 block: KEEP the M-axis, flatten at the end
        # (B) direct leg: (∂Jx0/∂θ0)^T · g1  -> [B, O, d, M, Pseg0]
        term1_m = torch.einsum('bmdp,bom->bodmp', dJx0, g1)

        # (A) via h: ∂g1/∂θ0 = H1 · (∂h/∂θ0) -> [B, O, M, Pseg0], then multiply by Jx0^T
        tmp     = torch.einsum('bomk,bkp->bomp', H1, dh_dth0)              # [B, O, M, Pseg0]
        term2_m = torch.einsum('bdm,bomp->bodmp', Jx0T, tmp)               # [B, O, d, M, Pseg0]

        # Flatten the M-axis into the parameter axis: P0_total = M*Pseg0
        J_th0 = (term1_m + term2_m).reshape(B, g1.size(1), d, -1)          # [B, O, d, M*Pseg0]

        # Final composite block: [ P0_total | P1_total ]
        return torch.cat([J_th0, J_th1], dim=-1)                           # [B, O, d, P0+P1]

    # ------------------------------------------------------------------
    #  Parameter-blocking interface
    # ------------------------------------------------------------------
    def blocks(self, block_size: int | None = None, shuffle: bool = False):
        dev = self._device
        P0, P1, P = int(self.P0), int(self.P1), int(self.P)

        def _to_tensor(val, name: str):
            if val is None:
                return None
            if isinstance(val, slice):
                if val.step not in (None, 1):
                    raise ValueError(f"{name}: slice step must be 1, got {val.step}")
                return torch.arange(val.start, val.stop, device=dev, dtype=torch.long)
            return val if torch.is_tensor(val) else torch.as_tensor(val, device=dev, dtype=torch.long)

        def _cat(a, b, name: str):
            a = _to_tensor(a, name + "_a"); b = _to_tensor(b, name + "_b")
            if a is None and b is None: return None
            if a is None: return b
            if b is None: return a
            return torch.cat([a, b])

        # ------------------------------------------------------------------
        # Stage‑0: take a single full block and REQUIRE LOCAL maps
        # ------------------------------------------------------------------
        if not hasattr(self, "_stage0_full_block"):
            blk0_raw = next(self._stage0.blocks(block_size=None, shuffle=False))
            blk0 = {k: (_to_tensor(v, k) if (k.endswith("_map") or k.endswith("_indices") or k == "param_idx") else v)
                    for k, v in blk0_raw.items()}
            self._stage0_full_block    = blk0
            self._stage0_full_segments = blk0["segments"]
        blk0 = self._stage0_full_block

        am0 = _to_tensor(blk0.get("analytic_map", None), "analytic_map0")
        gm0 = _to_tensor(blk0.get("global_map",   None), "global_map0")
        if am0 is None or gm0 is None:
            raise RuntimeError("DualSegmentedAdaptor.blocks: stage‑0 must supply LOCAL analytic_map and global_map.")
        # Fail fast if child accidentally lifted to UNIVERSAL
        if int(am0.max()) >= P0 or int(gm0.max()) >= P0:
            raise RuntimeError("DualSegmentedAdaptor.blocks: child stage‑0 emitted non‑local maps.")

        # ------------------------------------------------------------------
        # Stage‑1: iterate Gauss–Seidel partitions; REQUIRE LOCAL maps
        # ------------------------------------------------------------------
        for blk1_raw in self._stage1.blocks(block_size=block_size, shuffle=shuffle):
            blk1 = {k: (_to_tensor(v, k) if (k.endswith("_map") or k.endswith("_indices") or k == "param_idx") else v)
                    for k, v in blk1_raw.items()}

            am1 = _to_tensor(blk1.get("analytic_map", None), "analytic_map1")
            gm1 = _to_tensor(blk1.get("global_map",   None), "global_map1")
            if am1 is None or gm1 is None:
                raise RuntimeError("DualSegmentedAdaptor.blocks: stage‑1 block must supply LOCAL analytic_map and global_map.")
            if int(am1.max()) >= P1 or int(gm1.max()) >= P1:
                raise RuntimeError("DualSegmentedAdaptor.blocks: child stage‑1 emitted non‑local maps.")

            # ------------------------------------------------------------------
            # Composite‑LOCAL maps (both in this provider’s local OSTP numbering)
            # Stage‑0 first, Stage‑1 shifted behind by +P0
            # ------------------------------------------------------------------
            # TSOP offset = stage‑0 TSOP width (not P0).  Full stage‑0 block guarantees gm0 covers all TSOP columns.
            tsop0 = (int(gm0.max().item()) + 1) if gm0.numel() else 0
            global_map   = torch.cat([gm0,        gm1 + tsop0]).contiguous()  # TSOP embedding
            analytic_map = torch.cat([am0,        am1 + self.P0]).contiguous()  # OSTP numbering

            if global_map.numel() != analytic_map.numel():
                raise RuntimeError("DualSegmentedAdaptor.blocks: global_map and analytic_map length mismatch.")
            if int(global_map.min()) < 0 or int(global_map.max()) >= P:
                raise RuntimeError("DualSegmentedAdaptor.blocks: composite global_map out of bounds.")
            if int(analytic_map.min()) < 0 or int(analytic_map.max()) >= P:
                raise RuntimeError("DualSegmentedAdaptor.blocks: composite analytic_map out of bounds.")

            # IMPORTANT: param_idx enumerates LOCAL columns exactly as the operator does.
            # Match SegmentedAdaptor: use LOCAL analytic_map here.
            param_idx = analytic_map
            mask = torch.zeros(P, dtype=torch.bool, device=dev); mask[param_idx] = True

            # Fit-index lists in composite “type space”: shift Stage‑1 by +P0
            def _shift_fit(ids):
                t = _to_tensor(ids, "fit_ids"); return None if t is None else (t + P0)
            a_fit = _cat(blk0.get("a_fit_indices", None), _shift_fit(blk1.get("a_fit_indices", None)), "a_fit_indices")
            b_fit = _cat(blk0.get("b_fit_indices", None), _shift_fit(blk1.get("b_fit_indices", None)), "b_fit_indices")
            c_fit = _cat(blk0.get("c_fit_indices", None), _shift_fit(blk1.get("c_fit_indices", None)), "c_fit_indices")
            K_fit = _cat(blk0.get("K_fit_indices", None), _shift_fit(blk1.get("K_fit_indices", None)), "K_fit_indices")

            if self.O == 1:
                # Strict scalar parity: keep all zeros when the composite is single-output.
                dimension_map = torch.zeros_like(analytic_map, dtype=torch.long, device=dev)
            else:
                # For multi-dimensional output:
                # - Stage-0 params influence ALL final outputs (through chain rule) -> dimension -1
                # - Stage-1 params: preserve their dimension_map
                dm0 = _to_tensor(blk0.get("dimension_map", None), "dimension_map0")
                dm1 = _to_tensor(blk1.get("dimension_map", None), "dimension_map1")
                if dm0 is None:
                    dm0 = torch.full((am0.numel(),), -1, dtype=torch.long, device=dev)
                else:
                    dm0 = torch.full_like(dm0, -1)
                if dm1 is None:
                    dm1 = torch.zeros((am1.numel(),), dtype=torch.long, device=dev)
                dimension_map = torch.cat([dm0, dm1]).contiguous()

            yield dict(
                owner         = id(self),
                # LOCAL (provider) fields — the optimiser lifts once in ResidualsModule.accumulate
                param_idx     = param_idx,          # LOCAL [0..P)
                analytic_map  = analytic_map,       # LOCAL OSTP→TSOP gather
                global_map    = global_map,         # LOCAL TSOP embedding columns
                dimension_map = dimension_map,      # LOCAL dimension ids (-1 for stage-0, output indices for stage-1)
                param_mask    = mask,
                a_fit_indices = a_fit, b_fit_indices = b_fit,
                c_fit_indices = c_fit, K_fit_indices = K_fit,
                segments      = blk1["segments"],   # Stage‑1 partition metadata
                weight        = blk1.get("weight", 1.0),
            )

    def pre_block(self, block=None, *, theta: torch.Tensor | None = None, **kw):
        """
        Compatibility pre-block hook.

        Supports both call styles:
          1) pre_block(block=ParamBlock|dict, theta=...)
          2) legacy pre_block(theta_vec, segments=...)
        """
        seg1 = kw.get("segments", None)
        theta_in = theta
        if torch.is_tensor(block):
            # Legacy signature: first positional argument is the local theta slice.
            theta_in = block
        elif isinstance(block, dict):
            seg1 = block.get("segments", seg1)
        elif block is not None:
            seg1 = getattr(block, "segments", seg1)

        # Stage-1 uses the current block segments.
        if seg1 is None:
            seg1 = self._stage1._active_segments()
        if seg1 is not None and not torch.is_tensor(seg1):
            seg1 = torch.as_tensor(seg1, device=self._device, dtype=torch.long)

        # Stage-0 always uses its full segment set (cached from blocks()).
        seg0 = getattr(self, "_stage0_full_segments", None)
        if seg0 is None:
            if hasattr(self._stage0, "_active_segments"):
                seg0 = self._stage0._active_segments()
            else:
                # Fallback for stage-0 wrappers (e.g. ConcatAdaptor) when blocks()
                # has not yet populated _stage0_full_segments.
                seg0 = seg1
        if seg0 is not None and not torch.is_tensor(seg0):
            seg0 = torch.as_tensor(seg0, device=self._device, dtype=torch.long)

        theta0 = theta1 = None
        if torch.is_tensor(theta_in):
            t = theta_in.reshape(-1)
            if t.numel() >= (self.P0 + self.P1):
                theta0 = t[:self.P0]
                theta1 = t[self.P0:self.P0 + self.P1]

        def _dispatch_pre_block(pr, segs, th):
            if not hasattr(pr, "pre_block"):
                getattr(pr, "pre_block_hook", lambda *_a, **_k: None)(th)
                return
            blk = {"segments": segs} if segs is not None else {}
            try:
                pr.pre_block(block=blk, theta=th)  # new API
            except TypeError:
                try:
                    pr.pre_block(block=blk)  # some providers ignore theta
                except TypeError:
                    try:
                        # Legacy API.
                        if segs is not None:
                            pr.pre_block(th, segments=segs)
                        else:
                            pr.pre_block(th)
                    except TypeError:
                        getattr(pr, "pre_block_hook", lambda *_a, **_k: None)(th)

        _dispatch_pre_block(self._stage0, seg0, theta0)
        _dispatch_pre_block(self._stage1, seg1, theta1)

    #  Make shuffling of the two inner stages visible to the wrapper
    def prepare_epoch(self, epoch: int, *, device: torch.device) -> None:
        # avoid double work
        if getattr(self, "_last_epoch_prepared", None) == epoch:
            return

        # propagate to the two child adaptors
        if hasattr(self._stage0, "prepare_epoch"):
            self._stage0.prepare_epoch(epoch, device=device)
        if hasattr(self._stage1, "prepare_epoch"):
            self._stage1.prepare_epoch(epoch, device=device)

        # invalidate cached maps - they depend on the children's order
        self._analytic_map = None
        self._idx_cache0   = None
        self._idx_cache1   = None

        self._last_epoch_prepared = epoch

    # ------------------------------------------------------------------
    #  Optional linear refinement - delegate to stage-1
    # ------------------------------------------------------------------
    def _linear_refinement_stage1_a_indices(self, device):
        base1 = self._stage1.base_model
        O1 = base1.Nout_size
        # a-channels per (segment, output): Na, not seg_width (they differ for
        # mixture models, e.g. P_Model has Na=1 logit but seg_width=Nx).
        W1 = int(getattr(base1, "Na", base1.seg_width))
        S1 = base1.num_segments

        segs = torch.arange(S1, device=device, dtype=torch.long)
        a_idx, *_ = base1.block_indices_for_segments(
            int(segs.min().item()), int(segs.max().item()) + 1, segments=segs
        )
        if a_idx is None or int(a_idx.numel()) == 0:
            return None
        if int(a_idx.numel()) != S1 * O1 * W1:
            # unexpected 'a' layout — refuse rather than misindex the permutation
            return None

        order = []
        for o in range(O1):
            for p in range(W1):
                for s in range(S1):
                    order.append(s * O1 * W1 + o * W1 + p)
        order_t = torch.tensor(order, device=device, dtype=torch.long)
        return int(self.P0) + a_idx.to(device=device, dtype=torch.long)[order_t]

    def _add_evidence_prior_to_stage1_linear_refinement(self, STS, STy, local_a_idx, residual_modules) -> int:
        """Add active segment-prior terms to the stage-1 linear ``a`` solve."""
        if local_a_idx is None or int(local_a_idx.numel()) == 0:
            return 0

        opt = None
        target_rm = None
        ctrl = None
        leaf_offset = 0
        for mod in residual_modules:
            candidate_opt = getattr(mod, "_parent", None)
            candidate_ctrl = getattr(candidate_opt, "evidence_controller", None)
            if candidate_ctrl is None:
                continue
            provider = getattr(candidate_ctrl, "data_provider", None)
            offset = 0
            if provider is not self:
                found_leaf = False
                leaves = getattr(provider, "leaf", ())
                slices = getattr(provider, "_slice", ())
                try:
                    leaf_items = list(leaves)
                except Exception:
                    leaf_items = []
                for i, leaf in enumerate(leaf_items):
                    if leaf is not self:
                        continue
                    try:
                        offset = int(slices[i].start)
                    except Exception:
                        offset = 0
                    found_leaf = True
                    break
                if not found_leaf:
                    continue
            opt = candidate_opt
            target_rm = mod
            ctrl = candidate_ctrl
            leaf_offset = offset
            break
        if ctrl is None or target_rm is None:
            return 0

        try:
            active_prior = list(ctrl._active_prior_segments())
        except Exception:
            active_prior = list(getattr(ctrl, "segment_maps", {}).keys())
        if not active_prior:
            return 0

        try:
            nres = int(getattr(ctrl, "objective_n_residuals", 0) or 0)
            data_den = float(target_rm._normalization_denominator(nres))
        except Exception:
            data_den = 1.0
        data_weight = float(getattr(target_rm, "weight", 1.0) or 1.0)
        data_scale = data_weight / max(float(data_den), torch.finfo(STS.real.dtype).tiny)
        prior_scale = float(getattr(ctrl, "objective_scale", 1.0) or 1.0)
        relative_prior_scale = prior_scale / data_scale if data_scale > 0.0 else 0.0
        if not math.isfinite(relative_prior_scale) or relative_prior_scale <= 0.0:
            return 0

        n_params = int(self.num_parameters())
        full_to_flat = torch.full((n_params,), -1, device=STS.device, dtype=torch.long)
        local_a_idx = local_a_idx.to(device=STS.device, dtype=torch.long)
        valid_a = (local_a_idx >= 0) & (local_a_idx < n_params)
        full_to_flat[local_a_idx[valid_a]] = torch.arange(
            int(local_a_idx.numel()), device=STS.device, dtype=torch.long
        )[valid_a]

        P = int(STS.shape[-1])
        zero_col = None
        added = 0
        for seg_idx in active_prior:
            seg = int(seg_idx)
            try:
                alpha = float(ctrl.segment_alpha(seg))
            except Exception:
                continue
            if not math.isfinite(alpha) or alpha <= 0.0:
                continue
            try:
                gmap = ctrl.segment_maps[seg].to(device=STS.device, dtype=torch.long) - int(leaf_offset)
                center = torch.as_tensor(ctrl.prior_center(seg), device=STS.device, dtype=STy.dtype).flatten()
                precision = torch.as_tensor(ctrl.prior_scale_diag(seg), device=STS.device, dtype=STS.real.dtype).flatten()
            except Exception:
                continue
            n = min(int(gmap.numel()), int(center.numel()), int(precision.numel()))
            if n <= 0:
                continue
            gmap = gmap[:n]
            in_range = (gmap >= 0) & (gmap < n_params)
            if not bool(in_range.any().item()):
                continue
            gmap = gmap[in_range]
            pos = full_to_flat.index_select(0, gmap)
            keep = pos >= 0
            if not bool(keep.any().item()):
                continue
            pos = pos[keep]
            coeff = (relative_prior_scale * alpha) * precision[:n][in_range][keep]
            finite = torch.isfinite(coeff) & (coeff > 0)
            if not bool(finite.any().item()):
                continue
            pos = pos[finite]
            coeff = coeff[finite].to(dtype=STS.dtype)
            center_vals = center[:n][in_range][keep][finite]

            out_idx = torch.div(pos, P, rounding_mode="floor")
            p_idx = pos - out_idx * P
            STS.index_put_((out_idx, p_idx, p_idx), coeff, accumulate=True)
            if zero_col is None or int(zero_col.numel()) != int(p_idx.numel()):
                zero_col = torch.zeros_like(p_idx)
            rhs = coeff.to(dtype=STy.dtype) * center_vals
            STy.index_put_((out_idx, p_idx, zero_col[: int(p_idx.numel())]), rhs, accumulate=True)
            added += int(pos.numel())

        if opt is not None:
            try:
                opt.state["linear_refinement_prior_terms"] = int(added)
            except Exception:
                pass
        return added

    def linear_refinement(self, residual_modules, device, lam_LM,
                          ridge_val: float = 1e-5):

        base1 = self._stage1.base_model          # convenience
        if base1.a_size == 0:                   # nothing to solve
            return None, None
        if not hasattr(base1, "add_to_NormEqAccum_a"):
            return None, None
        # Softmax-normalized PDF mixtures (P_Model/T_Model) are not linear in
        # their 'a' logits, so the stage-1 linear solve below would be the
        # wrong system.  The single-stage adaptor routes these to a dedicated
        # simplex refit; no dual-aware version (fixed h = stage0(x)) exists
        # yet, so skip refinement instead.
        can_pdf = getattr(self._stage1, "_can_refine_pdf_simplex_weights", None)
        if callable(can_pdf) and can_pdf():
            return None, None

        O1   = base1.Nout_size                  # = 1
        W1   = int(getattr(base1, "Na", base1.seg_width))  # a-channels per (segment, output)
        S1   = base1.num_segments
        P1   = W1 * S1                          # columns of the design matrix

        STS = torch.zeros(O1, P1, P1, device=device, dtype=base1.dtype)
        STy = torch.zeros(O1, P1, 1,  device=device, dtype=base1.dtype)

        # --------------------------------------------------------------
        # build normal equations with  h = stage0(x)  as the predictor
        # --------------------------------------------------------------
        with torch.no_grad():
            used_any = False
            for rm in residual_modules:
                if rm.dataloader is None:
                    continue
                for batch in rm.dataloader:
                    x, y, y_sigma = rm.get_data_batch(batch, device)

                    if x is None:
                        continue

                    used_any = True
                    h    = self._stage0(x)                      # (B , Nmid)

                    w_rows = None
                    if y_sigma is not None:
                        # Keep weights real even when h/y are complex; avoid torch.finfo(complex).
                        sig = torch.as_tensor(y_sigma, device=device)
                        if sig.is_complex():
                            sig = sig.abs()
                        real_dt = h.real.dtype if h.is_complex() else h.dtype
                        sig = sig.to(real_dt)

                        # Reduce extra dims to [B,O] RMS (e.g. [B,O,2] or [B,O,...]).
                        if sig.ndim >= 3:
                            sig = torch.sqrt((sig * sig).mean(dim=tuple(range(2, sig.ndim))))

                        B = h.size(0)
                        # Coerce/broadcast to (B,O1) so add_to_NormEqAccum_a sees 'bo' weights.
                        if sig.ndim == 0:
                            sig = sig.view(1, 1)
                        elif sig.ndim == 1:
                            if sig.numel() == B * O1:
                                sig = sig.view(B, O1)
                            elif sig.numel() == B:
                                sig = sig.view(B, 1)
                            elif sig.numel() == O1:
                                sig = sig.view(1, O1)
                        elif sig.ndim == 2 and sig.size(0) == B and sig.size(1) != O1:
                            # Common complex case when O1==1: sigma comes as [B,2] (re/im) -> RMS
                            sig = torch.sqrt((sig * sig).mean(dim=1, keepdim=True))

                        try:
                            sig = sig.expand(B, O1)
                        except RuntimeError:
                            # Incompatible sigma shape -> fall back to unweighted refinement
                            w_rows = None
                        else:
                            eps = torch.finfo(sig.dtype).eps
                            sig = sig.clamp_min(eps)
                            w_rows = sig.reciprocal().square().contiguous()

                    try:
                        base1.add_to_NormEqAccum_a(h, y, STS, STy, sample_weights=w_rows)
                    except TypeError:
                        base1.add_to_NormEqAccum_a(h, y, STS, STy)

        if not used_any:
            return None, None

        perm = self._linear_refinement_stage1_a_indices(device)
        if perm is None:
            return None, None
        self._add_evidence_prior_to_stage1_linear_refinement(STS, STy, perm, residual_modules)

        lam_ridge = max(ridge_val, lam_LM)
        I         = torch.eye(P1, device=device, dtype=base1.dtype)
        try:
            a_new = torch.linalg.solve(STS + lam_ridge * I, STy).squeeze(-1)  # (O1 , P1)
        except RuntimeError:            # singular -> skip refinement
            return None, None

        a_new_flat = a_new.flatten()    # (P1,)

        return perm, a_new_flat
