import torch, itertools
from typing import Sequence, List, Union, Callable, Dict, Any
from nestynet.adaptors.adaptors import LAProvider, SegmentedAdaptor
from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp
from nestynet.optimizer.registry import provider_offset
from contextlib import suppress

class SingleSegmentedAdaptor(torch.nn.Module, LAProvider):
    """
    A *transparent* wrapper around an existing `SegmentedAdaptor`.
    Every call is delegated verbatim to the inner adaptor so the
    outside world sees exactly the same behaviour and parameter order.

        x  ->  inner SegmentedAdaptor  ->  f(x)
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
    def pre_block_hook(self, p_vec, **kw):
        return self.inner.pre_block_hook(p_vec, **kw)

    def blocks(self, *args, **kwargs):
        """
        Re-export the *single* contiguous block belonging to `inner`,
        adjusting its global indices so the optimiser sees one seamless
        parameter vector.
        """
        off = provider_offset[id(self)]                 # start position for *this* wrapper
        provider_offset[id(self.inner)] = off           # tell optimiser where `inner` lives
        yield from self.inner.blocks(*args, **kwargs)

    # optional extras ---------------------------------------------------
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
    into a single parameter vector.  The outer world therefore sees the
    object as a vanilla SegmentedAdaptor.

        x -> stage0 (Nx -> Nmid) -> stage1 (Nmid -> 1) -> f(x)

    Notes
    -----
    * The parameter order is **OSTP**:
        [ stage-0 params  |  stage-1 params ]
    * All analytic methods are implemented with the chain rule by
      delegating to the child adaptors, so speed is comparable to the
      plain single-stage case.
    """
    # ------------------------------------------------------------------
    def __init__(self, stage0: SegmentedAdaptor, stage1: SegmentedAdaptor):
        super().__init__()
        self.stage0, self.stage1 = stage0, stage1

        if stage1.base_model.Nout_size != 1:
            raise ValueError("stage1 must be scalar-output (Nout_size == 1)")

        self.P0 = stage0.num_parameters()
        self.P1 = stage1.num_parameters()
        self.P  = self.P0 + self.P1
        self.O  = 1
        self._device = next(stage0.parameters()).device

        self._analytic_map = None
        self._idx_cache0   = None
        self._idx_cache1   = None

        # ─── expose a *composite* base_model so the optimiser can sync ───
        class _Composite:
            """Exactly the surface the optimiser touches."""

            def __init__(self, outer):
                self._o = outer
                self.device = outer._device
                self._perm_cache: Dict[int, torch.Tensor] = {}

            # dtype kept in sync with stage-0
            @property
            def dtype(self):
                return self._o.stage0.base_model.dtype

            @property
            def Nout_size(self):
                return stage1.base_model.Nout_size
    
            # --------------------------------------------------------------
            # required by _refresh_NestyNet_params  ------------------------
            # --------------------------------------------------------------
            def set_fitting_parameters(self, *args, **kwargs):
                # propagate *identical* request to both stages
                self._o.stage0.base_model.set_fitting_parameters(*args, **kwargs)
                self._o.stage1.base_model.set_fitting_parameters(*args, **kwargs)

            # required by torch.nn.utils.vector_to_parameters --------------
            def parameters(self):
                yield from self._o.stage0.base_model.parameters()
                yield from self._o.stage1.base_model.parameters()

            # --------------------------------------------------------------
            # LM-specific helpers (already present) ------------------------
            # --------------------------------------------------------------
            def update_model_parameters(self, p_tsop: torch.Tensor):
                o = self._o
                p0, p1 = p_tsop[:o.P0], p_tsop[o.P0:]
                o.stage0.base_model.update_model_parameters(p0)
                o.stage1.base_model.update_model_parameters(p1)

            def _ensure_perm(self, block_size: int) -> torch.Tensor:
                o = self._o
                cache = self._perm_cache
                if block_size in cache:
                    return cache[block_size]

                perm0 = o.stage0.base_model._ensure_perm(block_size)
                perm1 = o.stage1.base_model._ensure_perm(block_size) + o.P0
                cache[block_size] = torch.cat([perm0, perm1])
                return cache[block_size]

            # --------------------------------------------------------------
            # generic delegation to stay future-proof ----------------------
            # --------------------------------------------------------------
            def __getattr__(self, name):
                # first try stage-0's base_model
                return getattr(self._o.stage0.base_model, name)

        self.base_model = _Composite(self)
        object.__setattr__(self, "model", self) # alternative to self.model = self that avoids circular references

    # ------------------------------------------------------------------
    #  Required by LAProvider / optimiser
    # ------------------------------------------------------------------
    # parameter introspection --------------------------------------------------
    def num_parameters(self) -> int:
        return self.P

    def named_parameters(self, *a, **k):
        yield from self.stage0.named_parameters(*a, **k)
        yield from self.stage1.named_parameters(*a, **k)

    def __getattr__(self, name):
        try:                                   # let nn.Module resolve sub-modules,
            return torch.nn.Module.__getattr__(self, name)   # parameters, buffers...
        except AttributeError:                 # delegate everything else
            return getattr(self.stage0, name)
        
    def named_buffers(self, *a, **k):         # ensure checkpoints complete
        yield from self.stage0.named_buffers(*a, **k)
        yield from self.stage1.named_buffers(*a, **k)

    # forward pass ------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage1(self.stage0(x))

    def residuals(self, cache, data=None, *, track_grad=False):
        """
        Default LS residual r = y - f(x)
        """
        x, y = (cache['x'], cache['y']) if data is None else data
        with torch.set_grad_enabled(track_grad):
            r = y - self.forward(x)
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        """
        Called during LM trial steps where `model_fn` is the candidate forward.
        """
        x, y = data
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)
        return r if track_grad else r.detach()

    def _as_tensor(self, cache_or_x):
        if isinstance(cache_or_x, torch.Tensor):
            return cache_or_x
        if isinstance(cache_or_x, dict):
            return cache_or_x['x']
        raise TypeError("expect tensor or cache dict")

    def grad(self, cache_or_x, out_dim=None):
        """
        Compute gradient ∇ₓf of the composite function f(x) = stage1(stage0(x)).
        Uses the chain rule: ∇ₓf = (∇ₕstage1) ⋅ (∇ₓstage0)
        """
        with torch.no_grad():
            x = self._as_tensor(cache_or_x)
            h = self.stage0(x)                         # Intermediate activation (B, Nmid)

            # Grad of stage1 w.r.t. its input h
            g1 = self.stage1.grad(h)                   # (B, 1, Nmid)

            # Grad of stage0 w.r.t. its input x
            g0 = self.stage0.grad(x)                   # (B, Nmid, Nx)

            # Apply chain rule: (B, 1, Nmid) @ (B, Nmid, Nx) -> (B, 1, Nx)
            grad_f = torch.einsum('bon,bni->boi', g1, g0)

        return grad_f[:, out_dim] if out_dim is not None else grad_f

    def grad_grad(self, cache_or_x, out_dim=None):
        """
        Compute Hessian ∇²ₓf of the composite function f(x) = stage1(stage0(x)).
        Uses the chain rule: ∇²ₓf = (∇ₓh)ᵀ⋅(∇²ₕf)⋅(∇ₓh) + (∇ₕf)⋅(∇²ₓh)
        """
        with torch.no_grad():
            x = self._as_tensor(cache_or_x)
            h = self.stage0(x)

            # --- First term: (∇ₓh)ᵀ⋅(∇²ₕf)⋅(∇ₓh) ---
            g0 = self.stage0.grad(x)                     # ∇ₓh, shape (B, Nmid, Nx)
            gg1 = self.stage1.grad_grad(h)               # ∇²ₕf, shape (B, 1, Nmid, Nmid)
            
            # einsum for (J₀ᵀ H₁ J₀)
            # tmp = (B, 1, Nx, Nmid)
            tmp = torch.einsum('bni,bojn->boij', g0, gg1)
            # hessian_term1 = (B, 1, Nx, Nx)
            hessian_term1 = torch.einsum('boin,bnj->boij', tmp, g0)


            # --- Second term: (∇ₕf)⋅(∇²ₓh) ---
            g1 = self.stage1.grad(h)                     # ∇ₕf, shape (B, 1, Nmid)
            gg0 = self.stage0.grad_grad(x)               # ∇²ₓh, shape (B, Nmid, Nx, Nx)

            # einsum for (J₁ H₀)
            # hessian_term2 = (B, 1, Nx, Nx)
            hessian_term2 = torch.einsum('bon,bnij->boij', g1, gg0)

            hessian_f = hessian_term1 + hessian_term2

        return hessian_f[:, out_dim] if out_dim is not None else hessian_f
    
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
        x, y = data

        # Keep a copy of kwargs for stage-0; remove any ‘segments' meant
        # for stage-0 before we forward to stage-1.
        kw0 = kw.copy()
        kw1 = {k: v for k, v in kw.items() if k != "segments"}

        # ---------------------------------------------------------- #
        # Stage-0 cache                                              #
        # ---------------------------------------------------------- #
        kw0 = {k: v for k, v in kw.items() if k != "segments"}
        c0  = self.stage0.build_cache((x, y), **kw0)
        h   = c0["f"]                                            # (B, Nmid)

        # ---------------------------------------------------------- #
        # Determine stage-1 segment tensor (always int64)            #
        # ---------------------------------------------------------- #
        seg1 = self.stage1._active_segments()
        if seg1 is None:
            n_seg1 = self.stage1.base_model.num_segments
            seg1   = torch.arange(n_seg1, device=self._device, dtype=torch.long)
        else:
            seg1 = seg1.to(dtype=torch.long).clone()

        # ---------------------------------------------------------- #
        # Stage-1 cache                                              #
        # ---------------------------------------------------------- #
        c1 = self.stage1.build_cache((h, y), segments=seg1, **kw1)

        # ---------------------------------------------------------- #
        # Composite cache dict returned to the optimiser             #
        # ---------------------------------------------------------- #
        return dict(
            stage0 = c0,
            stage1 = c1,
            x      = x,
            y      = y,
            f      = c1["f"],          # final forward value
            SegmentedModel = False,
            S      = 1,
            Pseg   = self.P,
            O      = 1,
        )

    # ------------------------------------------------------------------
    #  Jacobian-vector product
    # ------------------------------------------------------------------
    def jvp(self, cache, v: torch.Tensor, out_dim=None) -> torch.Tensor:
        v0, v1 = v[:self.P0], v[self.P0:]

        # contributions via stage-0 parameters --------------------------
        dh = self.stage0.jvp(cache['stage0'], v0)                 # (B,Nmid)
        g1 = self.stage1.grad(cache['stage1'])                    # (B,1,Nmid)
        df0 = torch.einsum('bon,bn->bo', g1, dh)                  # (B,1)

        # via stage-1 parameters --------------------------------------
        df1 = self.stage1.jvp(cache['stage1'], v1)                # (B,1)

        return df0 + df1                                          # (B,1)

    # ------------------------------------------------------------------
    #  Vector-Jacobian product
    # ------------------------------------------------------------------
    def vjp(self, cache, v: torch.Tensor, out_dim=None) -> torch.Tensor:
        """
        v : (B,) or (B,1)  |  *None* (shape-query)  ➜  returns (1, P)
        """
        # shape-query call - just return a correctly-sized zero row
        if v is None:
            return torch.zeros(
                1, self.P,
                dtype=cache['f'].dtype,
                device=self._device,
            )

        if v.dim() == 1:
            v = v.unsqueeze(1)        # (B,1)

        # ---- stage-1 parameters -----------------------------------------
        g1p = self.stage1.vjp(cache['stage1'], v)                 # (1 , P1)

        # ---- back-prop through the intermediate activations --------------
        g1_h   = self.stage1.grad(cache['stage1']).squeeze(1)     # (B , Nmid)
        upstream = v * g1_h                                       # (B , Nmid)

        # stage-0: one row per intermediate output (Nmid , Pslice)
        g0_small = self.stage0.vjp(cache['stage0'], upstream)     # (Nmid , Pslice)

        O0          = self.stage0.base_model.Nout_size
        Pseg0       = self.stage0.base_model.Psm
        S0          = self.stage0.base_model.num_segments
        P_per_out0  = S0 * Pseg0                                  # = Pslice
        P0_total    = O0 * P_per_out0

        # embed every output-slice into its OSTP slot
        g0_full = g0_small.new_zeros(1, P0_total)                 # (1 , P0_total)
        for o in range(O0):
            beg = o * P_per_out0
            g0_full[0, beg:beg + P_per_out0] = g0_small[o]

        return torch.cat([g0_full, g1p], dim=-1)                  # (1 , P0+P1)

    # ------------------------------------------------------------------
    #  Full Jacobian
    # ------------------------------------------------------------------
    def jacobian(self, cache, out_dim=None) -> torch.Tensor:
        J0_small = self.stage0.jacobian(cache['stage0'])    # (B , Nmid , Pslice)
        J1 = self.stage1.jacobian(cache['stage1'])          # (B,1,P1)
        g1 = self.stage1.grad(cache['stage1'])              # (B,1,Nmid)

        # --- pad J0 into full OSTP ----------------------------------------
        B, Nmid, Pslice = J0_small.shape
        O0          = self.stage0.base_model.Nout_size
        Pseg0       = self.stage0.base_model.Psm
        S0          = self.stage0.base_model.num_segments
        P_per_out0  = S0 * Pseg0
        P0_total    = O0 * P_per_out0

        J0_full = J0_small.new_zeros(B, Nmid, P0_total)     # (B,Nmid,P0_total)
        for o in range(O0):
            beg = o * P_per_out0
            J0_full[:, o, beg:beg + P_per_out0] = J0_small[:, o]

        # via stage-0 parameters
        Jp0 = torch.einsum('bon,bnp->bop', g1, J0_full)     # (B,1,P0_total)

        return torch.cat([Jp0, J1], dim=-1)                 # (B,1,P)

    def diag(self, cache, *, out_dim=None):
        J = self.jacobian(cache, out_dim=out_dim)
        J = J.reshape(-1, J.size(-1))
        return (J.square()).sum(0)
    
    def dense(self, cache, out_dim=None) -> torch.Tensor:
        J = self.jacobian(cache)                            # (B,1,P)
        J = J.squeeze(1)                                    # (B,P)
        return J.t().matmul(J)                              # (P,P)

    # ------------------------------------------------------------------
    #  Parameter-blocking interface
    # ------------------------------------------------------------------
    def blocks(self,
            block_size: int | None = None,
            shuffle: bool = False):
        """
        Yield blocks that contain **all** Stage-0 parameters plus a Gauss-Seidel
        partition of Stage-1 parameters.

        The optimiser expects every map (`global_map`, `analytic_map`, ...) to be a
        tensor so it can call `.numel()`.  Some inner SegmentedAdaptors return
        `slice` objects; we convert those to explicit `torch.arange` tensors.
        """

        # ------------------------------------------------------------ #
        # Helper: ensure tensor                                          #
        # ------------------------------------------------------------ #
        def _to_tensor(val, name: str):
            if isinstance(val, slice):
                if val.step not in (None, 1):
                    raise ValueError(
                        f"{name}: slice step must be 1, got {val.step}"
                    )
                return torch.arange(val.start, val.stop,
                                    device=self._device, dtype=torch.long)
            return val

        def _cat(a, b, name):
            """
            Concatenate two optional tensors.  If one side is None, return the other;
            if both are None, return None.
            """
            a = _to_tensor(a, name + "_a")
            b = _to_tensor(b, name + "_b")
            if a is None and b is None:
                return None
            if a is None:
                return b
            if b is None:
                return a
            return torch.cat([a, b])

        # ------------------------------------------------------------ #
        # Register child offsets                                        #
        # ------------------------------------------------------------ #
        root_off = provider_offset[id(self)]
        provider_offset[id(self.stage0)] = root_off
        provider_offset[id(self.stage1)] = root_off + self.P0

        # ------------------------------------------------------------ #
        # Cache full Stage-0 block once, converting any slices          #
        # ------------------------------------------------------------ #
        if not hasattr(self, "_stage0_full_block"):
            blk0_raw = next(self.stage0.blocks(block_size=None, shuffle=False))

            blk0 = {}
            for k, v in blk0_raw.items():
                if k.endswith("_map") or k.endswith("_indices"):
                    blk0[k] = _to_tensor(v, k)
                else:
                    blk0[k] = v
            self._stage0_full_block    = blk0
            self._stage0_full_segments = blk0["segments"]

        blk0 = self._stage0_full_block  # shorthand

        for blk1_raw in self.stage1.blocks(block_size=block_size, shuffle=shuffle):

            blk1 = {k: _to_tensor(v, k) if k.endswith("_map") or k.endswith("_indices")
                    else v
                    for k, v in blk1_raw.items()}

            # Stage-0 duplicated in every block; Stage-1 comes straight from child
            analytic_map = torch.cat([blk0["analytic_map"],
                                      blk1["analytic_map"]])

            # allow either stage to omit global_map
            global_map   = _cat(blk0["global_map"],
                                blk1["global_map"],
                                "global_map")

            param_idx    = analytic_map.clone()

            # ---------- Stage-0 dimension IDs ----------------------------------
            dim0 = blk0["dimension_map"]
            if dim0 is None:
                dim0 = torch.arange(blk0["analytic_map"].numel(),
                                    device=self._device, dtype=torch.long)

            # ---------- Stage-1 dimension IDs  *make every entry unique* -------
            n0   = dim0.numel()                           # offset for Stage-1
            dim1 = blk1["dimension_map"]
            if dim1 is None:
                dim1 = torch.arange(blk1["analytic_map"].numel(),
                                    device=self._device, dtype=torch.long)
            dim1 = dim1 + n0                              # shift into global space

            dimension_map = torch.cat([dim0, dim1])       # len == analytic_map

            # ---------- update Stage-1 fit-index lists to the new ID space -----
            def _shift_fit_list(ids, offset):
                ids = _to_tensor(ids, "fit_ids")
                return None if ids is None else ids + offset

            a_fit_indices = _cat(blk0["a_fit_indices"],
                                 _shift_fit_list(blk1["a_fit_indices"], n0),
                                 "a_fit_indices")
            b_fit_indices = _cat(blk0["b_fit_indices"],
                                 _shift_fit_list(blk1["b_fit_indices"], n0),
                                 "b_fit_indices")
            c_fit_indices = _cat(blk0["c_fit_indices"],
                                 _shift_fit_list(blk1["c_fit_indices"], n0),
                                 "c_fit_indices")
            K_fit_indices = _cat(blk0["K_fit_indices"],
                                 _shift_fit_list(blk1["K_fit_indices"], n0),
                                 "K_fit_indices")

            mask = torch.zeros(self.P, dtype=torch.bool, device=self._device)
            mask[analytic_map] = True

            # ---------- emit the block ---------------------------------------
            yield dict(
                param_idx        = param_idx,
                analytic_map     = analytic_map,
                global_map       = global_map,
                dimension_map    = dimension_map,
                param_mask       = mask,
                a_fit_indices    = a_fit_indices,
                b_fit_indices    = b_fit_indices,
                c_fit_indices    = c_fit_indices,
                K_fit_indices    = K_fit_indices,
                segments         = blk1["segments"],     # Stage-1 only
                weight           = blk1.get("weight", 1.0)
            )

    def pre_block_hook(self, p_vec: torch.Tensor, **kw):
        p_vec0, p_vec1 = p_vec[:self.P0], p_vec[self.P0:]

        # split kwargs --------------------------------------------------------
        kw1 = kw                                     # includes 'segments' for Stage-1
        kw0 = {k: v for k, v in kw.items() if k != "segments"}  # strip for Stage-0

        self.stage0.pre_block_hook(p_vec0, **kw0)    # Stage-0 keeps its original cache
        self.stage1.pre_block_hook(p_vec1, **kw1)

    #  Make shuffling of the two inner stages visible to the wrapper
    def prepare_epoch(self, epoch: int, *, device: torch.device) -> None:
        # avoid double work
        if getattr(self, "_last_epoch_prepared", None) == epoch:
            return

        # propagate to the two child adaptors
        if hasattr(self.stage0, "prepare_epoch"):
            self.stage0.prepare_epoch(epoch, device=device)
        if hasattr(self.stage1, "prepare_epoch"):
            self.stage1.prepare_epoch(epoch, device=device)

        # invalidate cached maps - they depend on the children's order
        self._analytic_map = None
        self._idx_cache0   = None
        self._idx_cache1   = None

        self._last_epoch_prepared = epoch

    # ------------------------------------------------------------------
    #  Optional linear refinement - delegate to stage-1
    # ------------------------------------------------------------------
    def linear_refinement(self, residual_modules, device, lam_LM,
                          ridge_val: float = 1e-5):

        base1 = self.stage1.base_model          # convenience
        if base1.a_size == 0:                   # nothing to solve
            return None, None

        O1   = base1.Nout_size                  # = 1
        W1   = base1.seg_width
        S1   = base1.num_segments
        P1   = W1 * S1                          # columns of the design matrix

        STS = torch.zeros(O1, P1, P1, device=device, dtype=base1.dtype)
        STy = torch.zeros(O1, P1, 1,  device=device, dtype=base1.dtype)

        # --------------------------------------------------------------
        # build normal equations with  h = stage0(x)  as the predictor
        # --------------------------------------------------------------
        with torch.no_grad():
            for rm in residual_modules:
                if rm.dataloader is None:
                    continue
                for batch in rm.dataloader:
                    x, y = rm.get_data_batch(batch, device)
                    h    = self.stage0(x)                      # (B , Nmid)
                    base1.add_to_NormEqAccum_a(h, y, STS, STy)

        lam_ridge = max(ridge_val, lam_LM)
        I         = torch.eye(P1, device=device, dtype=base1.dtype)
        try:
            a_new = torch.linalg.solve(STS + lam_ridge * I, STy).squeeze(-1)  # (O1 , P1)
        except RuntimeError:            # singular -> skip refinement
            return None, None

        a_new_flat = a_new.flatten()    # (P1,)

        idx_multi = []
        for o in range(O1):
            for p in range(W1):
                for s in range(S1):
                    idx = o*W1 + s*W1*O1 + p
                    idx_multi.append(idx)

        perm = self.P0 + torch.tensor(idx_multi, device=device, dtype=torch.long)

        return perm, a_new_flat
        
class SequentialAdaptor(torch.nn.Module, LAProvider):
    """
    Note: The optimizer never stores an alternative copy of the parameters. 
    The only tensors the optimizer touches are the ones returned by the
    module's .parameters() iterator. Whatever those tensors' byte-ordering 
    is at registration time becomes the "global" ordering in the optimizer's
    flat vector p. So:
┌──────────────────────────┐
│  SequentialAdaptor       │  <- the object given to the optimiser
│  ┌ stage_0_managed_params│  nn.Parameter (OSTP for stage 0)
│  └ stage_1_managed_params│  nn.Parameter (OSTP for stage 1)
└──────────────────────────┘
       ^            ^
       │            │
       │            └─ copied into inner stage-1 just before every forward
       └─ copied into inner stage-0 just before every forward
    
    """
    def __init__(self, *stages: LAProvider):
        super().__init__()

        if len(stages) < 1:
            raise ValueError("SequentialAdaptor needs at least a stage")

        # We don't add original stages to self.stages (ModuleList) if we are fully managing their params.
        # Instead, we'll store the original stages for their methods, but parameters will be held by SequentialAdaptor.
        self._stages: tuple[LAProvider, ...] = tuple(stages) # Keep original instances for their methods

        self._managed_params_names = [] # To store the names of parameters we create

        self._sizes: list[int] = [] # Will store sizes of the managed parameter blocks

        base_off_SA = provider_offset.get(id(self), 0)
        provider_offset[id(self)] = base_off_SA
        
        current_offset_within_SA = 0

        for i, st_instance in enumerate(self._stages):

            # ------------------------------------------------------------------ #
            # (A) build a flat TSOP vector of the stage's *original* parameters
            # ------------------------------------------------------------------ #
            flat_TSOP = torch.empty(0, device='cpu')
            if isinstance(st_instance, torch.nn.Module):
                orig = [p.detach().clone() for p in st_instance.parameters()]
                if orig:
                    flat_TSOP = torch.nn.utils.parameters_to_vector(orig)

            param_for_this_stage_data = None
            current_stage_size        = 0

            # ------------------------------------------------------------------ #
            # (B) SegmentedAdaptor convert  TSOP -> OTSP
            # ------------------------------------------------------------------ #
            if isinstance(st_instance, SegmentedAdaptor) and flat_TSOP.numel():
                bm    = st_instance.base_model

                # convert *once* from the network's native TSOP to OSTP
                seg_all = torch.arange(bm.num_segments, device=bm.device)
                block_size = seg_all.numel()
                bm.build_global_map_for_all_segments(seg_all, block_size)            
                flat_OSTP = tsop_to_ostp(flat_TSOP, bm)

                st_instance._registered_output_major = True      # tell SA later code
                param_for_this_stage_data = flat_OSTP

                current_stage_size = st_instance.num_parameters()
                assert flat_OSTP.numel() == current_stage_size
                print(f"Stage {i} current_stage_size: {current_stage_size}")

            # ------------------------------------------------------------------ #
            # (C) non-segmented stage - keep its parameter order as is
            # ------------------------------------------------------------------ #
            elif flat_TSOP.numel():     # plain AutogradAdaptor etc.
                param_for_this_stage_data = flat_TSOP
                current_stage_size        = flat_TSOP.numel()

            # ------------------------------------------------------------------ #
            # (D) no parameters in this stage
            # ------------------------------------------------------------------ #
            else:
                current_stage_size = 0

            self._sizes.append(current_stage_size) # Populate self._sizes

            if param_for_this_stage_data is not None and param_for_this_stage_data.numel() > 0:
                param_name_for_this_stage = f"stage_{i}_managed_params"
                # Create and register the new nn.Parameter
                new_param = torch.nn.Parameter(param_for_this_stage_data)
                self.register_parameter(param_name_for_this_stage, new_param)
                self._managed_params_names.append(param_name_for_this_stage)
            
            provider_offset[id(st_instance)] = base_off_SA + current_offset_within_SA
            current_offset_within_SA += current_stage_size
        
        self._P = sum(self._sizes)
        # self._offsets is used for splitting p_vec. It should use self._sizes.
        self._offsets: list[int] = list(itertools.accumulate([0] + self._sizes))[:-1]

    def parameters(self, recurse: bool = True):
        # If recurse is False, nn.Module.parameters() with recurse=False
        # will yield only parameters registered directly on self (SequentialAdaptor).
        # These are our _managed_params_names.
        if not recurse:
            for name in self._managed_params_names:
                yield getattr(self, name)
            return # Explicit return to avoid falling through if _managed_params_names is empty

        for name in self._managed_params_names:
            yield getattr(self, name)

    def named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        # Similar logic to parameters()
        if not recurse:
            for name in self._managed_params_names:
                yield prefix + name, getattr(self, name)
            return

        # For recurse=True, we yield our managed parameters with their registered names. To be explicit:
        for name in self._managed_params_names:
            # Ensure the yielded name includes the prefix, if any.
            # If prefix is already part of 'name' due to how super calls, adjust.
            yield prefix + name, getattr(self, name)

    def num_parameters(self): # Should reflect the sum of managed parameters
        return self._P

    def extra_repr(self) -> str:               # <- PyTorch will call this
        """
        Returns a pretty string representation of the SequentialAdaptor's stages and their parameter sizes.
        """
        rows = [f"stages = {len(self._stages)},   P_total = {self._P}"]
        for i, (st, sz) in enumerate(zip(self._stages, self._sizes)):
            rows.append(f"  ({i}) {st.__class__.__name__:<20}  P = {sz}")
        return "\n".join(rows)
    
    def pre_block_hook(self, p_vec_full_SA: torch.Tensor, *, 
                       a_idx=None, b_idx=None, c_idx=None, K_idx=None) -> None:
        """
        Propagates the pre-block hook call to inner stages.

        The a_idx, b_idx, c_idx, K_idx are assumed to be OTSP-ordered indices *relative to a stage's
        own TSOP parameter space* if the hook is intended for a SegmentedAdaptor.
        """
        current_offset_in_SA = 0
        for i, st_instance in enumerate(self._stages):
            size_of_this_stage_managed_params = self._sizes[i]

            if size_of_this_stage_managed_params == 0: # Stage has no managed parameters
                if hasattr(st_instance, "pre_block_hook"):
                    pass
                continue

            # Extract the relevant slice from p_vec_full_SA for this stage.
            p_slice_managed_order = p_vec_full_SA[current_offset_in_SA : 
                                                  current_offset_in_SA + size_of_this_stage_managed_params]

            # ------------------------------------------------------------------ #
            # call the inner stage's hook - convert to TSOP **only** when
            # this stage is a SegmentedAdaptor whose parameters we store in OTSP
            # ------------------------------------------------------------------ #
            if hasattr(st_instance, "pre_block_hook"):

                p_hook = p_slice_managed_order            # default: pass through

                if getattr(st_instance, "_registered_output_major", False):
                    # ---- SegmentedAdaptor -> convert OTSP -> TSOP ----------------
                    bm   = st_instance.base_model
                    seg_all = torch.arange(bm.num_segments, device=bm.device)
                    block_size = seg_all.numel()
                    bm.build_global_map_for_all_segments(seg_all, block_size)            
                    p_hook = ostp_to_tsop(p_slice_managed_order, bm)

                # `a_idx`, `b_idx`, `K_idx` are already TSOP-based, so we can just       TODO: check this
                # forward them unchanged.
                # a_idx, b_idx, K_idx, _, _, _ = bm.block_indices_for_segments(0, bm.num_segments, seg_all) # TODO - remove
                # print(f"Calling pre_block_hook for stage {i} with a_idx={a_idx}, b_idx={b_idx}, K_idx={K_idx}") # TODO - remove
                st_instance.pre_block_hook(p_hook, a_idx=a_idx, b_idx=b_idx, c_idx=c_idx, K_idx=K_idx)
        
            current_offset_in_SA += size_of_this_stage_managed_params

    # ───────────────────────────────────────────────────── forward ─────
    def forward(self, x):
        for i in range(len(self._stages)):
            self._synchronize_internal_stage_parameters(i)
        for st in self._stages:
            x = st(x)
        return x

    def _inner_caches(self, cache, **kw):
        """
        Rebuild the per-stage caches *every* time - parameters may have changed
        since the last call.
        """
        act, y = cache['x'], cache['y']     # act := current activations
        caches = []

        for st in self._stages:
            c = st.build_cache((act, y), **kw)   # compute stage cache
            caches.append(c)
            act = c['f'].detach()               # next stage's input

        return caches
    
    # ───────────────────────────────────────────────────────────────
    #  Synchronise one inner stage with the wrapper's parameter block
    # ───────────────────────────────────────────────────────────────
    def _synchronize_internal_stage_parameters(self, idx: int) -> None:
        """
        Copy the wrapper's flat parameter slice for stage *idx* into the
        live tensors that the stage will read during its next forward pass.

        Handles
        • SegmentedAdaptor          (our analytic blocks)
        • plain torch.nn.Module     (autograd layers, MLPs, etc.)

        Nothing happens when the stage has zero managed parameters.
        """
        # how many parameters do we manage for this stage?
        n = self._sizes[idx]
        if n == 0:
            return                                           # nothing to do

        stage     = self._stages[idx]
        vec_block = getattr(self, f"stage_{idx}_managed_params")  # (n,) Parameter

        # -----------------------------------------------------------
        # 1.  Convert to the stage's *native* order when necessary
        # -----------------------------------------------------------
        if isinstance(stage, SegmentedAdaptor) and getattr(stage,
                                    "_registered_output_major", False):
            bm    = stage.base_model
            seg_all = torch.arange(bm.num_segments, device=bm.device)
            block_size = seg_all.numel()
            bm.build_global_map_for_all_segments(seg_all, block_size)            
            vec_native = ostp_to_tsop(vec_block, bm)
        else:
            vec_native = vec_block                               # already ok

        # -----------------------------------------------------------
        # 2.  Write into the live tensors
        # -----------------------------------------------------------
        with torch.no_grad():

            # ---- Analytic segmented stage ---------------------------------
            if isinstance(stage, SegmentedAdaptor):
                bm = stage.base_model                       # Segmented_Base_Model

                # (a) overwrite the fixed *buffers* used by analytic code
                bm.update_model_parameters(vec_native)

                # (b) and overwrite the Parameter tensors themselves
                torch.nn.utils.vector_to_parameters(vec_native, bm.parameters())

                # finally expose the full θ-vector so build_cache sees it
                bm.set_fitting_parameters(None, None, None, None)
                return

            # ---- Any other plain torch.nn.Module --------------------------
            # try to locate the actual nn.Module that owns the parameters
            target = None
            for attr in ("model", "module", "_model"):
                if hasattr(stage, attr):
                    target = getattr(stage, attr)
                    break
            if target is None or not isinstance(target, torch.nn.Module):
                target = stage

            torch.nn.utils.vector_to_parameters(vec_native, target.parameters())

    def _ensure_synced(self):
        # id(self.params[0]) is faster than storing a global counter
        if getattr(self, "_synced_with", None) is self.stage_0_managed_params:
            return
        for i in range(len(self._stages)):
            self._synchronize_internal_stage_parameters(i)
        # remember which tensor version we just synced from
        self._synced_with = self.stage_0_managed_params

    # --------------- caches --------------------------------------------
    def build_cache(self, data, **kw):
        for i in range(len(self._stages)):
            self._synchronize_internal_stage_parameters(i)
        act, y    = data
        for i, st in enumerate(self._stages):
            self._synchronize_internal_stage_parameters(i) # Synchronize before using stage st
            stage_cache = st.build_cache((act, y), **kw)
            act = stage_cache['f'].detach()

        return dict(
            x=data[0], y=y, f=act,
            SegmentedModel=False, S=1, Pseg=self._P,
            O=act.shape[-1] if act is not None else 1
        )

    def residuals(self, cache, *_ , track_grad=False):
        self._ensure_synced()       # <-- new
        r = cache['y'] - cache['f']
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        x, y = data
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            r = y - f
        return r if track_grad else r.detach()

    # ------------------------------------------------------------------
    # analytic gradient wrt network *inputs*  dF/dx
    # ------------------------------------------------------------------
    def grad(self, cache_or_x, out_dim: int | None = None):
        """
        Analytic Jacobian of the whole chain with respect to the *external*
        inputs x₀.

        Parameters
        ----------
        cache_or_x : dict | Tensor
            • dict  - the outer cache returned by .build_cache(..)  
              (fast path, re-uses per-stage caches already present);  
            • Tensor - raw input mini-batch  x₀  (slower, builds nothing).
        out_dim : int | None
            If given, returns only the gradient of that single final-output
            component.  Otherwise the full Jacobian is returned.

        Returns
        -------
        Tensor
            (B, O_final, N_in)            when out_dim is None  
            (B, N_in)                     when out_dim is int
        """
        # ---------- 0. decide operating mode --------------------------------
        use_cache = isinstance(cache_or_x, dict)

        if use_cache:
            outer_cache = cache_or_x
            # re-use / build the per-stage caches
            inner = outer_cache.get('_sequential_inner')
            if inner is None:
                acts, y = outer_cache['x'], outer_cache['y']
                inner = []
                for st in self._stages:
                    ck = st.build_cache((acts, y))
                    inner.append(ck)
                    acts = ck['f'].detach()
                outer_cache['_sequential_inner'] = inner
            x0 = outer_cache['x']
        else:
            # tensor-only mode ----------------------------------------------
            x0 = cache_or_x
            acts = x0
            inner = []
            for st in self._stages:        # we still need something to hand
                inner.append(acts)         # will pass tensor directly
                acts = st(acts)            # forward for next stage

        B     = x0.shape[0]                # mini-batch size
        N_in  = x0.shape[-1]               # input dimensionality
        J_tot = None                       # running Jacobian  (B, •, N_in)

        # ---------- 1. chain rule left-to-right -----------------------------
        for st, ck in zip(self._stages, inner):
            # per-stage Jacobian wrt its own inputs
            Jk = st.grad(ck, out_dim=None)
            # first stage - J_tot initialises to J₀
            if J_tot is None:
                J_tot = Jk                                                     # (B, O₀, N_in)
            else:
                # torch.einsum:  (B, O_k, I_k) × (B, I_k, N_in) -> (B, O_k, N_in)
                J_tot = torch.einsum('boi,bik->bok', Jk, J_tot)                # (B, O_k, N_in)

        # ---------- 2. optional single-column extraction --------------------
        if out_dim is not None:
            return J_tot[:, out_dim]                                           # (B, N_in)
        return J_tot                                                           # (B, O_L, N_in)

    # ----------------------------------------------------------------------
    #  SequentialAdaptor  ·  analytic J·v   (global OSTP, any out_dim)
    # ----------------------------------------------------------------------
    def jvp(self, cache, v, out_dim=None):
        """
        Analytic Jacobian-vector product  J·v  for the whole chain.

        Parameters
        ----------
        cache   : dict  - from build_cache(...)
        v       : 1-D tensor (P,) in the *global* param order
        out_dim : None -> return (B , O_L)     (all outputs)
                int  -> return (B ,)         (a single column k)

        Works for any mix of SegmentedAdaptor / vanilla modules provided
        every stage obeys:
            * jvp(..., out_dim=None)  -> (B , O_k)
            * jvp(..., out_dim=k)     -> (B ,)
        """
        # -------- 0. make / reuse per-stage caches -------------------------
        inner = cache.get('_sequential_inner')
        if inner is None:
            acts, y = cache['x'], cache['y']; inner = []
            for st in self._stages:
                ck = st.build_cache((acts, y)); inner.append(ck)
                acts = ck['f'].detach()
            cache['_sequential_inner'] = inner

        # -------- 1. split incoming δθ among stages -----------------------
        v_blocks = v.split(self._sizes, dim=-1)

        tang = None                                   # running input tangent
        nst  = len(self._stages)

        for idx, (st, vk, ck) in enumerate(zip(self._stages, v_blocks, inner)):
            last   = idx == nst - 1                  # is this the final stage?
            colarg = out_dim if last else None       # jvp column request

            # ---- (a) parameter contribution  (dF/dθ)·δθ ------------------
            dv_par = None
            if vk.numel():
                if last and colarg is not None and isinstance(st, SegmentedAdaptor):
                    # ▸ we need *only* the parameters of column `colarg`
                    O_k      = ck['O']                          # outputs of stage
                    slice_len = vk.numel() // O_k               # = S·P_seg
                    offset    = colarg * slice_len
                    vk_slice  = vk[offset : offset + slice_len] # length S·P_seg
                    dv_par    = st.jvp(ck, vk_slice, out_dim=colarg)  # (B,)
                else:
                    dv_par = st.jvp(ck, vk, out_dim=colarg)     # usual path

            # ---- (b) propagated input tangent  J_x·t_in ------------------
            if tang is not None:
                if tang.ndim == 1: tang = tang.unsqueeze(1)         # (B,)->(B,1)
                Jx = st.grad(ck)                                     # (B,O,I)
                tang = torch.einsum('boi,bi->bo', Jx, tang)          # (B,O_k)

            # ---- (c) combine parts ---------------------------------------
            if last and out_dim is not None and dv_par is not None:  # 1-col case
                tang_k = tang[:, out_dim] if tang is not None else 0 # (B,)
                tang   = tang_k + dv_par                             # (B,)
            else:
                if dv_par is not None: tang = dv_par if tang is None else tang + dv_par

        # -------- 2. clean final shape ------------------------------------
        if out_dim is not None and tang.ndim == 2: tang = tang.squeeze(1)
        return tang

    def vjp(self, cache, w, out_dim=None):
        """
        Vector-Jacobian product  Jᵀ·w  in global parameter order.

        • w shape:
            (B , O_L)            when out_dim is None
            (B ,)  or (B , 1)    when out_dim == k
        • return shape:  (1 , P_total)  (matches .parameters())
        """
        # ─────────────────── build / reuse per-stage caches ──────────────────
        inner = cache.get('_sequential_inner')
        if inner is None:
            acts, y = cache['x'], cache['y']; inner = []
            for st in self._stages:
                ck = st.build_cache((acts, y)); inner.append(ck)
                acts = ck['f'].detach()
            cache['_sequential_inner'] = inner

        # ────────────── initial cotangent at the network output ─────────────
        cot = w.squeeze(1) if (w.ndim == 2 and w.shape[1] == 1) else w  # (B,)│(B,O_L)

        grads = []                                   # parameter blocks
        rev_stages = list(zip(self._stages, inner, self._sizes))[::-1]

        for ri, (st, ck, sz) in enumerate(rev_stages):
            is_last_fwd = (ri == 0)                  # <- last stage in *forward* pass
            O_k = ck['O']                            # #outputs of this stage

            # ──────────────────────── prepare cot_full (B,O_k) ─────────────
            if is_last_fwd and out_dim is not None:
                cot_vec  = cot.squeeze()             # (B,)
                one_hot  = torch.nn.functional.one_hot(
                            torch.tensor(out_dim, device=cot.device),
                            num_classes=O_k                # (O_k,)
                        ).to(cot.dtype)                   # dtype match
                cot_full = cot_vec.unsqueeze(-1) * one_hot   # broadcasting, no in-place
            else:
                cot_full = cot if cot.ndim == 2 else cot.unsqueeze(1)

            # ─────────────────── gradient wrt this stage's parameters ───────
            if sz:                                   # (skip stages with no params)
                if is_last_fwd and out_dim is not None:
                    g_slice = st.vjp(ck, cot_vec, out_dim=out_dim)  # (1 , slice_len)

                    # ---------- segmented adaptor needs zero-padding -------
                    if isinstance(st, SegmentedAdaptor):
                        slice_len = g_slice.shape[1]                 # = S·Pseg
                        offset    = out_dim * slice_len              # start in OSTP

                        pad_left  = offset
                        pad_right = sz - offset - slice_len
                        g_stage   = torch.nn.functional.pad(g_slice, (pad_left, pad_right))   # (⋯, 1, sz)
                    else:
                        # generic adaptor already returns full-length row
                        g_stage = g_slice                            # (1 , sz)

                else:  # all outputs (out_dim is None) - same code for every stage
                    if isinstance(st, SegmentedAdaptor):
                        # SA.vjp returns (O_k , S·Pseg) -> flatten to (1 , sz)
                        g_block = st.vjp(ck, cot_full, out_dim=None)
                        g_stage = g_block.reshape(1, -1)
                    else:
                        # generic adaptor: sum column-wise gradients
                        parts = []
                        for o in range(O_k):
                            cot_col = cot_full[:, o]
                            if torch.all(cot_col == 0):               # skip zeros
                                continue
                            parts.append(st.vjp(ck, cot_col, out_dim=o))
                        g_stage = (torch.sum(torch.cat(parts, 0), 0, keepdim=True)
                                if parts else
                                torch.zeros(1, sz, dtype=cot_full.dtype,
                                            device=cot_full.device))
                grads.append(g_stage)

            # ───────────────────── propagate cotangent leftwards ───────────
            if ri != len(rev_stages) - 1:             # not at network input yet
                Jx  = st.grad(ck)                     # (B , O_k , I_k)
                if Jx.shape[1] != cot_full.shape[1]:
                    raise RuntimeError(f"cot/Jx mismatch in {st}: {Jx.shape} vs {cot_full.shape}")
                cot = torch.einsum('boi,bo->bi', Jx, cot_full)   # (B , I_k)

        # ─────────────────────── concatenate & return ───────────────────────
        return torch.cat(grads[::-1], dim=-1)          # (1 , P_total)

    @property
    def device(self): # Helper to get device
        if self._P > 0 and self._managed_params_names:
            first_param_name = self._managed_params_names[0]
            return getattr(self, first_param_name).device
        # Fallback or get from one of the _stages if they have a device attribute
        if self._stages:
             if hasattr(self._stages[0], 'device'):
                 return self._stages[0].device
             if isinstance(self._stages[0], torch.nn.Module):
                 try:
                     return next(self._stages[0].parameters()).device
                 except StopIteration:
                     pass # No parameters in first stage
        return torch.device('cpu') 

    def blocks(self, *_ , **__):
        """
        Yields one block covering all parameters of the SequentialAdaptor.
        analytic_map and global_map are identity maps for self._P parameters.
        dimension_map maps these parameters to the FINAL output dimensions of SequentialAdaptor.
        """
        dev = self.device # Get device once

        if self._P == 0: # No parameters
            yield dict(
                segments=None,
                global_map=torch.empty(0, dtype=torch.long, device=dev),
                analytic_map=torch.empty(0, dtype=torch.long, device=dev),
                dimension_map=None, # Or torch.empty(0, dtype=torch.long, device=dev) if preferred
                weight=1.0,
            )
            return

        # analytic_map and global_map are direct indices into SequentialAdaptor's p_vec
        final_analytic_map = torch.arange(self._P, device=dev, dtype=torch.long)
        final_global_map = torch.arange(self._P, device=dev, dtype=torch.long)

        # Construct dimension_map
        dim_map_parts = []
        current_offset = 0
        O_final = -1 # Will be set by the last stage's output dim

        for i, st_instance in enumerate(self._stages):
            size_st_managed = self._sizes[i] # Number of managed params for this stage
            if size_st_managed == 0:
                continue

            is_last_stage = (i == len(self._stages) - 1)
            
            # Get output dimensionality of current stage:
            O_st = -1
            if hasattr(st_instance, 'Nout_size'):
                O_st = st_instance.Nout_size
            elif isinstance(st_instance, SegmentedAdaptor):
                O_st = st_instance.base_model.Nout_size

            if is_last_stage:
                O_final = O_st # Output dim of last stage is O_final for SequentialAdaptor

            dim_map_for_this_stage_block = torch.full((size_st_managed,), -1, dtype=torch.long, device=dev) # Default

            if is_last_stage:
                if isinstance(st_instance, SegmentedAdaptor):
                    g_model = st_instance.base_model
                    S_st = g_model.num_segments
                    # O_st is already O_final here
                    
                    Psm_st = g_model.Psm # Params per (Segment, Output_of_this_stage)

                    if Psm_st == 0 and S_st > 0: # Should not happen if size_st_managed > 0
                        pass # All params map to -1 (already set)
                    elif S_st > 0 and O_final > 0 and Psm_st > 0 :
                        params_per_final_output_slice_in_OM = S_st * Psm_st
                        temp_dim_map_values = []
                        for o_idx in range(O_final):
                            temp_dim_map_values.extend([o_idx] * params_per_final_output_slice_in_OM)
                        
                        if len(temp_dim_map_values) == size_st_managed:
                            dim_map_for_this_stage_block = torch.tensor(temp_dim_map_values, dtype=torch.long, device=dev)
                        else:
                            print(f"Warning: Blocks dim_map size mismatch for last segmented stage {i}. "
                                  f"Calculated {len(temp_dim_map_values)} vs managed {size_st_managed}. Defaulting to -1.")
            
            dim_map_parts.append(dim_map_for_this_stage_block)
            current_offset += size_st_managed
        
        if dim_map_parts:
            final_dimension_map = torch.cat(dim_map_parts)
            if final_dimension_map.numel() != self._P:
                 raise RuntimeError(f"Blocks: Final dimension_map numel {final_dimension_map.numel()} != self._P {self._P}")
        elif self._P > 0 : # Has parameters, but dim_map_parts is empty (should not happen if logic is right)
            final_dimension_map = torch.full((self._P,), -1, dtype=torch.long, device=dev)
        else: # No parameters
            final_dimension_map = None

        yield dict(
            segments=None,
            global_map=final_global_map,
            analytic_map=final_analytic_map,
            dimension_map=final_dimension_map,
            weight=1.0,
        )

    # -------------------------------------------------------------
    # cheap analytic diagonal via jvp:  diag(JᵀJ) = [‖J·e_i‖²]  (no autograd)
    # -------------------------------------------------------------
    def diag(self, cache, *, out_dim=None):
        P      = self._P
        eye    = torch.eye(P, dtype=cache['x'].dtype, device=cache['x'].device)

        def _diag_i(v_i):
            jv = self.jvp(cache, v_i, out_dim=out_dim)
            return (jv ** 2).sum()

        D = torch.vmap(_diag_i)(eye)   # (P,)

        return D

    def hvp(self, cache, v, out_dim=None):
        """Gauss-Newton Hessian-vector product (Jᵀ J)·v."""
        return self.vjp(cache,
                        self.jvp(cache, v, out_dim=out_dim),
                        out_dim=out_dim).squeeze(0)

    # ─────────────────────────────── dense JTJ (Gauss-Newton) ──────────────
    def dense(self, cache, out_dim=None):
        """
        Build the *exact* Gauss-Newton matrix  H = Jᵀ J  for the current cache.

        * Works for any number of stages and any mix of segmented / normal
        adaptors because it re-uses the already-validated `jvp`/`vjp`.
        * If `out_dim` is not None we restrict to that single output column -
        this follows the optimiser's "column slicing” convention.
        * Cost:  `P` hvp calls  =>  **O(P·cost(jvp)+P·cost(vjp))**.
        """
        # 0. safety: everybody must provide analytic jvp / vjp
        if not hasattr(self, "jvp") or not hasattr(self, "vjp"):
            return None

        P       = self._P
        device  = cache['x'].device
        dtype   = cache['x'].dtype
        eye_P   = torch.eye(P, dtype=dtype, device=device)     # canonical basis

        # vectorised H·e_i  =  Jᵀ J · e_i
        #
        #    vmap over the basis -> (P, P) in one go, GPU-friendly
        #
        def _hvp_single(v_i):
            # forward-mode:      J · v_i         (B, O)   or (B,) when out_dim != None
            Jv = self.jvp(cache, v_i, out_dim=out_dim)
            # reverse-mode:      Jᵀ · (J·v_i)    (P,)
            return self.vjp(cache, Jv, out_dim=out_dim).squeeze(0)   # (P,)

        H_cols = torch.vmap(_hvp_single)(eye_P)    # (P, P)  — columns stacked
        return H_cols.T                            # make it (P, P) in the usual layout

    # ─────────────────────────────────── epoch hook passthrough ────────
    def prepare_epoch(self, epoch: int, *, device):
        for st in self._stages:
            if hasattr(st, "prepare_epoch"):
                st.prepare_epoch(epoch, device=device)

class SequentialSegmentedAdaptor(torch.nn.Module, LAProvider):
    """
    Faster variant of SequentialAdaptor, that only uses analytic SegmentedAdaptor
    sub-units. This allows us to build a single analytic Gauss-Newton
    matrix for the whole chain, which can be faster for direct_solve
    solutions of small-medium sized problems.
    """
    def __init__(self, *stages: LAProvider):
        super().__init__()

        if len(stages) < 1:
            raise ValueError("SequentialSegmentedAdaptor needs at least a stage")

        # We don't add original stages to self.stages (ModuleList) if we are fully managing their params.
        # Instead, we'll store the original stages for their methods, but parameters will be held by SequentialSegmentedAdaptor.
        self._stages: tuple[LAProvider, ...] = tuple(stages) # Keep original instances for their methods

        self._managed_params_names = [] # To store the names of parameters we create

        self._sizes: list[int] = [] # Will store sizes of the managed parameter blocks

        base_off_SA = provider_offset.get(id(self), 0)
        provider_offset[id(self)] = base_off_SA
        
        current_offset_within_SA = 0

        for i, st_instance in enumerate(self._stages):

            # ------------------------------------------------------------------ #
            # (A) build a flat TSOP vector of the stage's *original* parameters
            # ------------------------------------------------------------------ #
            flat_TSOP = torch.empty(0, device='cpu')
            if isinstance(st_instance, torch.nn.Module):
                orig = [p.detach().clone() for p in st_instance.parameters()]
                if orig:
                    flat_TSOP = torch.nn.utils.parameters_to_vector(orig)

            param_for_this_stage_data = None
            current_stage_size        = 0

            # ------------------------------------------------------------------ #
            # (B) SegmentedAdaptor convert  TSOP -> OTSP
            # ------------------------------------------------------------------ #
            if isinstance(st_instance, SegmentedAdaptor) and flat_TSOP.numel():
                bm    = st_instance.base_model

                # convert *once* from the network's native TSOP to OSTP
                seg_all = torch.arange(bm.num_segments, device=bm.device)
                block_size = seg_all.numel()
                bm.build_global_map_for_all_segments(seg_all, block_size)            
                flat_OSTP = tsop_to_ostp(flat_TSOP, bm)

                st_instance._registered_output_major = True      # tell SA later code
                param_for_this_stage_data = flat_OSTP

                current_stage_size = st_instance.num_parameters()
                assert flat_OSTP.numel() == current_stage_size
                print(f"Stage {i} current_stage_size: {current_stage_size}")

            # ------------------------------------------------------------------ #
            # (C) non-segmented stage - keep its parameter order as is
            # ------------------------------------------------------------------ #
            elif flat_TSOP.numel():     # plain AutogradAdaptor etc.
                param_for_this_stage_data = flat_TSOP
                current_stage_size        = flat_TSOP.numel()

            # ------------------------------------------------------------------ #
            # (D) no parameters in this stage
            # ------------------------------------------------------------------ #
            else:
                current_stage_size = 0

            self._sizes.append(current_stage_size) # Populate self._sizes

            if param_for_this_stage_data is not None and param_for_this_stage_data.numel() > 0:
                param_name_for_this_stage = f"stage_{i}_managed_params"
                # Create and register the new nn.Parameter
                new_param = torch.nn.Parameter(param_for_this_stage_data)
                self.register_parameter(param_name_for_this_stage, new_param)
                self._managed_params_names.append(param_name_for_this_stage)
            
            provider_offset[id(st_instance)] = base_off_SA + current_offset_within_SA
            current_offset_within_SA += current_stage_size
        
        self._P = sum(self._sizes)
        # self._offsets is used for splitting p_vec. It should use self._sizes.
        self._offsets: list[int] = list(itertools.accumulate([0] + self._sizes))[:-1]

    def parameters(self, recurse: bool = True):
        # If recurse is False, nn.Module.parameters() with recurse=False
        # will yield only parameters registered directly on self (SequentialSegmentedAdaptor).
        # These are our _managed_params_names.
        if not recurse:
            for name in self._managed_params_names:
                yield getattr(self, name)
            return # Explicit return to avoid falling through if _managed_params_names is empty

        for name in self._managed_params_names:
            yield getattr(self, name)

    def named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        # Similar logic to parameters()
        if not recurse:
            for name in self._managed_params_names:
                yield prefix + name, getattr(self, name)
            return

        # For recurse=True, we yield our managed parameters with their registered names. To be explicit:
        for name in self._managed_params_names:
            # Ensure the yielded name includes the prefix, if any.
            # If prefix is already part of 'name' due to how super calls, adjust.
            yield prefix + name, getattr(self, name)

    def num_parameters(self): # Should reflect the sum of managed parameters
        return self._P

    def extra_repr(self) -> str:               # <- PyTorch will call this
        """
        Returns a pretty string representation of the SequentialSegmentedAdaptor's stages and their parameter sizes.
        """
        rows = [f"stages = {len(self._stages)},   P_total = {self._P}"]
        for i, (st, sz) in enumerate(zip(self._stages, self._sizes)):
            rows.append(f"  ({i}) {st.__class__.__name__:<20}  P = {sz}")
        return "\n".join(rows)
    
    def pre_block_hook(self, p_vec_full_SA: torch.Tensor, *, 
                       a_idx=None, b_idx=None, c_idx=None, K_idx=None) -> None:
        """
        Propagates the pre-block hook call to inner stages.

        The a_idx, b_idx, c_idx, K_idx are assumed to be OTSP-ordered indices *relative to a stage's
        own TSOP parameter space* if the hook is intended for a SegmentedAdaptor.
        """
        current_offset_in_SA = 0
        for i, st_instance in enumerate(self._stages):
            size_of_this_stage_managed_params = self._sizes[i]

            if size_of_this_stage_managed_params == 0: # Stage has no managed parameters
                if hasattr(st_instance, "pre_block_hook"):
                    pass
                continue

            # Extract the relevant slice from p_vec_full_SA for this stage.
            p_slice_managed_order = p_vec_full_SA[current_offset_in_SA : 
                                                  current_offset_in_SA + size_of_this_stage_managed_params]

            # ------------------------------------------------------------------ #
            # call the inner stage's hook - convert to TSOP **only** when
            # this stage is a SegmentedAdaptor whose parameters we store in OTSP
            # ------------------------------------------------------------------ #
            if hasattr(st_instance, "pre_block_hook"):

                p_hook = p_slice_managed_order            # default: pass through

                if getattr(st_instance, "_registered_output_major", False):
                    # ---- SegmentedAdaptor -> convert OTSP -> TSOP ----------------
                    bm   = st_instance.base_model
                    seg_all = torch.arange(bm.num_segments, device=bm.device)
                    block_size = seg_all.numel()
                    bm.build_global_map_for_all_segments(seg_all, block_size)            
                    p_hook = ostp_to_tsop(p_slice_managed_order, bm)

                # `a_idx`, `b_idx`, `K_idx` are already TSOP-based, so we can just       TODO: check this
                # forward them unchanged.
                # a_idx, b_idx, K_idx, _, _, _ = bm.block_indices_for_segments(0, bm.num_segments, seg_all) # TODO - remove
                # print(f"Calling pre_block_hook for stage {i} with a_idx={a_idx}, b_idx={b_idx}, K_idx={K_idx}") # TODO - remove
                st_instance.pre_block_hook(p_hook, a_idx=a_idx, b_idx=b_idx, c_idx=c_idx, K_idx=K_idx)
        
            current_offset_in_SA += size_of_this_stage_managed_params

    # ───────────────────────────────────────────────────── forward ─────
    def forward(self, x):
        for i in range(len(self._stages)):
            self._synchronize_internal_stage_parameters(i)
        for st in self._stages:
            x = st(x)
        return x

    def _inner_caches(self, cache, **kw):
        """
        Rebuild the per-stage caches *every* time - parameters may have changed
        since the last call.
        """
        self._ensure_synced()
        act, y = cache['x'], cache['y']     # act := current activations
        caches = []

        for st in self._stages:
            c = st.build_cache((act, y), **kw)   # compute stage cache
            caches.append(c)
            act = c['f'].detach()               # next stage's input

        return caches
    
    # ───────────────────────────────────────────────────────────────
    #  Synchronise one inner stage with the wrapper's parameter block
    # ───────────────────────────────────────────────────────────────
    def _synchronize_internal_stage_parameters(self, idx: int) -> None:
        """
        Copy the wrapper's flat parameter slice for stage *idx* into the
        live tensors that the stage will read during its next forward pass.

        Handles
        • SegmentedAdaptor          (our analytic blocks)
        • plain torch.nn.Module     (autograd layers, MLPs, etc.)

        Nothing happens when the stage has zero managed parameters.
        """
        # how many parameters do we manage for this stage?
        n = self._sizes[idx]
        if n == 0:
            return                                           # nothing to do

        stage     = self._stages[idx]
        vec_block = getattr(self, f"stage_{idx}_managed_params")  # (n,) Parameter

        # -----------------------------------------------------------
        # 1.  Convert to the stage's *native* order when necessary
        # -----------------------------------------------------------
        if isinstance(stage, SegmentedAdaptor) and getattr(stage,
                                    "_registered_output_major", False):
            bm    = stage.base_model
            seg_all = torch.arange(bm.num_segments, device=bm.device)
            block_size = seg_all.numel()
            bm.build_global_map_for_all_segments(seg_all, block_size)            
            vec_native = ostp_to_tsop(vec_block, bm)
        else:
            vec_native = vec_block                               # already ok

        # -----------------------------------------------------------
        # 2.  Write into the live tensors
        # -----------------------------------------------------------
        with torch.no_grad():

            # ---- Analytic segmented stage ---------------------------------
            if isinstance(stage, SegmentedAdaptor):
                bm = stage.base_model                       # Segmented_Base_Model

                # (a) overwrite the fixed *buffers* used by analytic code
                bm.update_model_parameters(vec_native)

                # (b) and overwrite the Parameter tensors themselves
                torch.nn.utils.vector_to_parameters(vec_native, bm.parameters())

                # finally expose the full θ-vector so build_cache sees it
                bm.set_fitting_parameters(None, None, None, None)
                return

            # ---- Any other plain torch.nn.Module --------------------------
            # try to locate the actual nn.Module that owns the parameters
            target = None
            for attr in ("model", "module", "_model"):
                if hasattr(stage, attr):
                    target = getattr(stage, attr)
                    break
            if target is None or not isinstance(target, torch.nn.Module):
                target = stage

            torch.nn.utils.vector_to_parameters(vec_native, target.parameters())

    def _ensure_synced(self):
        # id(self.params[0]) is faster than storing a global counter
        if getattr(self, "_synced_with", None) is self.stage_0_managed_params:
            return
        for i in range(len(self._stages)):
            self._synchronize_internal_stage_parameters(i)
        # remember which tensor version we just synced from
        self._synced_with = self.stage_0_managed_params

    def _forward_until(self, idx, x):
        """Run stages 0 ... idx-1 in eval mode, return their output for x."""
        with torch.no_grad():
            for k in range(idx):
                x = self._stages[k](x)
        return x
    
    # --------------- caches --------------------------------------------
    def build_cache(self, data, **kw):
        self._ensure_synced()
        act, y   = data
        caches   = []          # per-stage caches (no J yet)
        values   = []          # forward outputs per stage

        for st in self._stages:
            c = st.build_cache((act, y), **kw)
            caches.append(c)
            values.append(c['f'].detach())
            act = values[-1]            # next stage's input

        return dict(
            x=data[0], y=y, f=values[-1],
            stage_caches   = caches,     # for lazy J
            stage_values   = values,     # forward values reused by diag/dense
            SegmentedModel=False, S=1, Pseg=self._P, O=values[-1].shape[-1],
        )

    def residuals(self, cache, *_ , track_grad=False):
        self._ensure_synced()       # <-- new
        r = cache['y'] - cache['f']
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        x, y = data
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            r = y - f
        return r if track_grad else r.detach()

    # ------------------------------------------------------------------
    # analytic gradient wrt network *inputs*  dF/dx
    # ------------------------------------------------------------------
    def grad(self, cache_or_x, out_dim: int | None = None):
        """
        Analytic Jacobian of the whole chain with respect to the *external*
        inputs x₀.

        Parameters
        ----------
        cache_or_x : dict | Tensor
            • dict  - the outer cache returned by .build_cache(..)  
              (fast path, re-uses per-stage caches already present);  
            • Tensor - raw input mini-batch  x₀  (slower, builds nothing).
        out_dim : int | None
            If given, returns only the gradient of that single final-output
            component.  Otherwise the full Jacobian is returned.

        Returns
        -------
        Tensor
            (B, O_final, N_in)            when out_dim is None  
            (B, N_in)                     when out_dim is int
        """
        # ---------- 0. decide operating mode --------------------------------
        use_cache = isinstance(cache_or_x, dict)

        if use_cache:
            outer_cache = cache_or_x
            # re-use / build the per-stage caches
            inner = outer_cache.get('_sequential_inner')
            if inner is None:
                acts, y = outer_cache['x'], outer_cache['y']
                inner = []
                for st in self._stages:
                    ck = st.build_cache((acts, y))
                    inner.append(ck)
                    acts = ck['f'].detach()
                outer_cache['_sequential_inner'] = inner
            x0 = outer_cache['x']
        else:
            # tensor-only mode ----------------------------------------------
            x0 = cache_or_x
            acts = x0
            inner = []
            for st in self._stages:        # we still need something to hand
                inner.append(acts)         # will pass tensor directly
                acts = st(acts)            # forward for next stage

        B     = x0.shape[0]                # mini-batch size
        N_in  = x0.shape[-1]               # input dimensionality
        J_tot = None                       # running Jacobian  (B, •, N_in)

        # ---------- 1. chain rule left-to-right -----------------------------
        for st, ck in zip(self._stages, inner):
            # per-stage Jacobian wrt its own inputs
            Jk = st.grad(ck, out_dim=None)
            # first stage - J_tot initialises to J₀
            if J_tot is None:
                J_tot = Jk                                                     # (B, O₀, N_in)
            else:
                # torch.einsum:  (B, O_k, I_k) × (B, I_k, N_in) -> (B, O_k, N_in)
                J_tot = torch.einsum('boi,bik->bok', Jk, J_tot)                # (B, O_k, N_in)

        # ---------- 2. optional single-column extraction --------------------
        if out_dim is not None:
            return J_tot[:, out_dim]                                           # (B, N_in)
        return J_tot                                                           # (B, O_L, N_in)

    # ----------------------------------------------------------------------
    #  SequentialSegmentedAdaptor  ·  analytic J·v   (global OSTP, any out_dim)
    # ----------------------------------------------------------------------
    def jvp(self, cache, v, out_dim=None):
        """
        Analytic Jacobian-vector product  J·v  for the whole chain.

        Parameters
        ----------
        cache   : dict  - from build_cache(...)
        v       : 1-D tensor (P,) in the *global* param order
        out_dim : None -> return (B , O_L)     (all outputs)
                int  -> return (B ,)         (a single column k)

        Works for any mix of SegmentedAdaptor / vanilla modules provided
        every stage obeys:
            * jvp(..., out_dim=None)  -> (B , O_k)
            * jvp(..., out_dim=k)     -> (B ,)
        """
        # -------- 0. make / reuse per-stage caches -------------------------
        inner = cache.get('_sequential_inner')
        if inner is None:
            acts, y = cache['x'], cache['y']; inner = []
            for st in self._stages:
                ck = st.build_cache((acts, y)); inner.append(ck)
                acts = ck['f'].detach()
            cache['_sequential_inner'] = inner

        # -------- 1. split incoming δθ among stages -----------------------
        v_blocks = v.split(self._sizes, dim=-1)

        tang = None                                   # running input tangent
        nst  = len(self._stages)

        for idx, (st, vk, ck) in enumerate(zip(self._stages, v_blocks, inner)):
            last   = idx == nst - 1                  # is this the final stage?
            colarg = out_dim if last else None       # jvp column request

            # ---- (a) parameter contribution  (dF/dθ)·δθ ------------------
            dv_par = None
            if vk.numel():
                if last and colarg is not None and isinstance(st, SegmentedAdaptor):
                    # ▸ we need *only* the parameters of column `colarg`
                    O_k      = ck['O']                          # outputs of stage
                    slice_len = vk.numel() // O_k               # = S·P_seg
                    offset    = colarg * slice_len
                    vk_slice  = vk[offset : offset + slice_len] # length S·P_seg
                    dv_par    = st.jvp(ck, vk_slice, out_dim=colarg)  # (B,)
                else:
                    dv_par = st.jvp(ck, vk, out_dim=colarg)     # usual path

            # ---- (b) propagated input tangent  J_x·t_in ------------------
            if tang is not None:
                if tang.ndim == 1: tang = tang.unsqueeze(1)         # (B,)->(B,1)
                Jx = st.grad(ck)                                     # (B,O,I)
                tang = torch.einsum('boi,bi->bo', Jx, tang)          # (B,O_k)

            # ---- (c) combine parts ---------------------------------------
            if last and out_dim is not None and dv_par is not None:  # 1-col case
                tang_k = tang[:, out_dim] if tang is not None else 0 # (B,)
                tang   = tang_k + dv_par                             # (B,)
            else:
                if dv_par is not None: tang = dv_par if tang is None else tang + dv_par

        # -------- 2. clean final shape ------------------------------------
        if out_dim is not None and tang.ndim == 2: tang = tang.squeeze(1)
        return tang

    def vjp(self, cache, w, out_dim=None):
        """
        Vector-Jacobian product  Jᵀ·w  in global parameter order.

        • w shape:
            (B , O_L)            when out_dim is None
            (B ,)  or (B , 1)    when out_dim == k
        • return shape:  (1 , P_total)  (matches .parameters())
        """
        # ─────────────────── build / reuse per-stage caches ──────────────────
        inner = cache.get('_sequential_inner')
        if inner is None:
            acts, y = cache['x'], cache['y']; inner = []
            for st in self._stages:
                ck = st.build_cache((acts, y)); inner.append(ck)
                acts = ck['f'].detach()
            cache['_sequential_inner'] = inner

        # ────────────── initial cotangent at the network output ─────────────
        cot = w.squeeze(1) if (w.ndim == 2 and w.shape[1] == 1) else w  # (B,)│(B,O_L)

        grads = []                                   # parameter blocks
        rev_stages = list(zip(self._stages, inner, self._sizes))[::-1]

        for ri, (st, ck, sz) in enumerate(rev_stages):
            is_last_fwd = (ri == 0)                  # <- last stage in *forward* pass
            O_k = ck['O']                            # #outputs of this stage

            # ──────────────────────── prepare cot_full (B,O_k) ─────────────
            if is_last_fwd and out_dim is not None:
                cot_vec  = cot.squeeze()             # (B,)
                one_hot  = torch.nn.functional.one_hot(
                            torch.tensor(out_dim, device=cot.device),
                            num_classes=O_k                # (O_k,)
                        ).to(cot.dtype)                   # dtype match
                cot_full = cot_vec.unsqueeze(-1) * one_hot   # broadcasting, no in-place
            else:
                cot_full = cot if cot.ndim == 2 else cot.unsqueeze(1)

            # ─────────────────── gradient wrt this stage's parameters ───────
            if sz:                                   # (skip stages with no params)
                if is_last_fwd and out_dim is not None:
                    g_slice = st.vjp(ck, cot_vec, out_dim=out_dim)  # (1 , slice_len)

                    # ---------- segmented adaptor needs zero-padding -------
                    if isinstance(st, SegmentedAdaptor):
                        slice_len = g_slice.shape[1]                 # = S·Pseg
                        offset    = out_dim * slice_len              # start in OSTP

                        pad_left  = offset
                        pad_right = sz - offset - slice_len
                        g_stage   = torch.nn.functional.pad(g_slice, (pad_left, pad_right))   # (⋯, 1, sz)
                    else:
                        # generic adaptor already returns full-length row
                        g_stage = g_slice                            # (1 , sz)

                else:  # all outputs (out_dim is None) - same code for every stage
                    if isinstance(st, SegmentedAdaptor):
                        # SA.vjp returns (O_k , S·Pseg) -> flatten to (1 , sz)
                        g_block = st.vjp(ck, cot_full, out_dim=None)
                        g_stage = g_block.reshape(1, -1)
                    else:
                        # generic adaptor: sum column-wise gradients
                        parts = []
                        for o in range(O_k):
                            cot_col = cot_full[:, o]
                            if torch.all(cot_col == 0):               # skip zeros
                                continue
                            parts.append(st.vjp(ck, cot_col, out_dim=o))
                        g_stage = (torch.sum(torch.cat(parts, 0), 0, keepdim=True)
                                if parts else
                                torch.zeros(1, sz, dtype=cot_full.dtype,
                                            device=cot_full.device))
                grads.append(g_stage)

            # ───────────────────── propagate cotangent leftwards ───────────
            if ri != len(rev_stages) - 1:             # not at network input yet
                Jx  = st.grad(ck)                     # (B , O_k , I_k)
                if Jx.shape[1] != cot_full.shape[1]:
                    raise RuntimeError(f"cot/Jx mismatch in {st}: {Jx.shape} vs {cot_full.shape}")

                # cot = torch.einsum('boi,bo->bi', Jx, cot_full)   # (B , I_k)

                if cot_full.ndim == 2:                     # usual vector case  (B , O)
                    #           cot(b,i) = Σ_o  Jx(b,o,i) * cot_full(b,o)
                    cot = torch.einsum('boi,bo->bi', Jx, cot_full)

                elif cot_full.ndim == 3 and cot_full.shape[-1] == Jx.shape[-1]:
                    # matrix-valued cotangent  (B , O , I)
                    #           cot(b,i) = Σ_o  Σ_j  Jx(b,o,i) * cot_full(b,o,j) * δ_{i,j}
                    #                     = Σ_o      Jx(b,o,i) * cot_full(b,o,i)
                    cot = (Jx * cot_full).sum(dim=1)       # (B , I)

                else:
                    raise RuntimeError(
                        f"Unrecognised cot_full shape {cot_full.shape} for Jx {Jx.shape}"
                    )

        # ─────────────────────── concatenate & return ───────────────────────
        return torch.cat(grads[::-1], dim=-1)          # (1 , P_total)

    @property
    def device(self): # Helper to get device
        if self._P > 0 and self._managed_params_names:
            first_param_name = self._managed_params_names[0]
            return getattr(self, first_param_name).device
        # Fallback or get from one of the _stages if they have a device attribute
        if self._stages:
             if hasattr(self._stages[0], 'device'):
                 return self._stages[0].device
             if isinstance(self._stages[0], torch.nn.Module):
                 try:
                     return next(self._stages[0].parameters()).device
                 except StopIteration:
                     pass # No parameters in first stage
        return torch.device('cpu') 

    def blocks(self, *_ , **__):
        """
        Yields one block covering all parameters of the SequentialSegmentedAdaptor.
        analytic_map and global_map are identity maps for self._P parameters.
        dimension_map maps these parameters to the FINAL output dimensions of SequentialSegmentedAdaptor.
        """
        dev = self.device # Get device once

        if self._P == 0: # No parameters
            yield dict(
                segments=None,
                global_map=torch.empty(0, dtype=torch.long, device=dev),
                analytic_map=torch.empty(0, dtype=torch.long, device=dev),
                dimension_map=None, # Or torch.empty(0, dtype=torch.long, device=dev) if preferred
                weight=1.0,
            )
            return

        # analytic_map and global_map are direct indices into SequentialSegmentedAdaptor's p_vec
        final_analytic_map = torch.arange(self._P, device=dev, dtype=torch.long)
        final_global_map = torch.arange(self._P, device=dev, dtype=torch.long)

        # Construct dimension_map
        dim_map_parts = []
        current_offset = 0
        O_final = -1 # Will be set by the last stage's output dim

        for i, st_instance in enumerate(self._stages):
            size_st_managed = self._sizes[i] # Number of managed params for this stage
            if size_st_managed == 0:
                continue

            is_last_stage = (i == len(self._stages) - 1)
            
            # Get output dimensionality of current stage:
            O_st = -1
            if hasattr(st_instance, 'Nout_size'):
                O_st = st_instance.Nout_size
            elif isinstance(st_instance, SegmentedAdaptor):
                O_st = st_instance.base_model.Nout_size

            if is_last_stage:
                O_final = O_st # Output dim of last stage is O_final for SequentialSegmentedAdaptor

            dim_map_for_this_stage_block = torch.full((size_st_managed,), -1, dtype=torch.long, device=dev) # Default

            if is_last_stage:
                if isinstance(st_instance, SegmentedAdaptor):
                    g_model = st_instance.base_model
                    S_st = g_model.num_segments
                    # O_st is already O_final here
                    
                    Psm_st = g_model.Psm # Params per (Segment, Output_of_this_stage)

                    if Psm_st == 0 and S_st > 0: # Should not happen if size_st_managed > 0
                        pass # All params map to -1 (already set)
                    elif S_st > 0 and O_final > 0 and Psm_st > 0 :
                        params_per_final_output_slice_in_OM = S_st * Psm_st
                        temp_dim_map_values = []
                        for o_idx in range(O_final):
                            temp_dim_map_values.extend([o_idx] * params_per_final_output_slice_in_OM)
                        
                        if len(temp_dim_map_values) == size_st_managed:
                            dim_map_for_this_stage_block = torch.tensor(temp_dim_map_values, dtype=torch.long, device=dev)
                        else:
                            print(f"Warning: Blocks dim_map size mismatch for last segmented stage {i}. "
                                  f"Calculated {len(temp_dim_map_values)} vs managed {size_st_managed}. Defaulting to -1.")
            
            dim_map_parts.append(dim_map_for_this_stage_block)
            current_offset += size_st_managed
        
        if dim_map_parts:
            final_dimension_map = torch.cat(dim_map_parts)
            if final_dimension_map.numel() != self._P:
                 raise RuntimeError(f"Blocks: Final dimension_map numel {final_dimension_map.numel()} != self._P {self._P}")
        elif self._P > 0 : # Has parameters, but dim_map_parts is empty (should not happen if logic is right)
            final_dimension_map = torch.full((self._P,), -1, dtype=torch.long, device=dev)
        else: # No parameters
            final_dimension_map = None

        yield dict(
            segments=None,
            global_map=final_global_map,
            analytic_map=final_analytic_map,
            dimension_map=final_dimension_map,
            weight=1.0,
        )

    # ----------------------------------------------------------
    # helper - return ∂f_k / ∂y_{k-1} cached in c
    # ----------------------------------------------------------
    @staticmethod
    def _get_J_in(stage, cache_stage):
        """
        Retrieve J_in = stage.grad(cache_stage) with lazy caching.
        Shape (B, O_k, O_prev).
        """
        if 'J_in' not in cache_stage:          # first request -> compute & cache
            cache_stage['J_in'] = stage.grad(cache_stage)
        return cache_stage['J_in']
    
    def _jacobian(self, cache, *, out_dim=None):
        """
        Build J once, computing each stage's analytic block lazily with
        SegmentedAdaptor._get_jacobian.
        """
        J_total = None                                     # (B, O_prev, P_prev)

        for st, c in zip(self._stages, cache['stage_caches']):
            # ---- ∂f_k / ∂θ_k  --------------------------------------------------
            if isinstance(st, SegmentedAdaptor):
                Jθ = st._get_jacobian(c)                   # (B, O_k, P_k)
            else:                                          # ordinary stage
                if 'jac' not in c:                         # autograd once
                    c['jac'] = st.grad(c)['jac']
                Jθ = c['jac']                              # (B, O_k, P_k)

            if J_total is None:                            # first stage
                J_total = Jθ
                continue

            # ---- ∂f_k / ∂y_{k-1}  (input Jacobian) -----------------------------
            J_in = self._get_J_in(st, c)                   # cached (B, O_k, O_prev)

            # chain rule for previous parameters
            J_prev = torch.einsum('bio,bop->bip', J_in, J_total)   # (B,O_k,P_prev)

            # concatenate new stage's parameters to the right
            J_total = torch.cat((J_prev, Jθ), dim=-1)              # (B,O_k,P_accum)

        return J_total[:, out_dim] if out_dim is not None else J_total

    def diag(self, cache, *, out_dim=None):
        J = self._jacobian(cache, out_dim=out_dim)  # (B,O,P) or (B,P)
        J = J.reshape(-1, J.size(-1))                                   # (B·O, P)
        diag_full = (J.square()).sum(0)                                 # (P,)
        return diag_full

    def hvp(self, cache, v, out_dim=None):
        """Gauss-Newton Hessian-vector product (Jᵀ J)·v."""
        return self.vjp(cache,
                        self.jvp(cache, v, out_dim=out_dim),
                        out_dim=out_dim).squeeze(0)
    
    # ─────────────────────────────── dense JTJ (Gauss-Newton) ──────────────
    def dense(self, cache, out_dim=None):
        J = self._jacobian(cache, out_dim=out_dim)
        J = J.reshape(-1, J.size(-1))            # (B·O, P)
        return J.t().matmul(J)                   # (P, P)

    # ─────────────────────────────────── epoch hook passthrough ────────
    def prepare_epoch(self, epoch: int, *, device):
        for st in self._stages:
            if hasattr(st, "prepare_epoch"):
                st.prepare_epoch(epoch, device=device)

    def linear_refinement(self, residual_modules, device,
                        lam_LM: float, ridge_val: float = 1e-5):
        self._ensure_synced()

        # ------------------------------------------------------ find last stage
        idx_last = max(i for i, st in enumerate(self._stages)
                    if hasattr(st, "linear_refinement"))
        stage    = self._stages[idx_last]

        # Build *temporary* residual-modules whose x = activations after stage0
        temp_resmods = []
        for rm in residual_modules:
            if rm.dataloader is None:
                continue

            class _TmpRM(type(rm)):      # lightweight wrapper
                def get_data_batch(self_inner, batch, device):
                    x_raw, y = rm.get_data_batch(batch, device)
                    x_mid = self._forward_until(idx_last, x_raw.to(device))
                    return x_mid, y.to(device)

            tmp = _TmpRM(providers=[stage], dataloader=rm.dataloader, device=device)
            temp_resmods.append(tmp)

        idx_tsop, vals = stage.linear_refinement(
                temp_resmods, device, lam_LM, ridge_val)

        if idx_tsop is None:            # stage decided to skip the update
            return None, None

        # ---------------------------------------------------- TSOP -> OSTP map
        # all_global_map : position = OSTP index, value = TSOP index
        gmap = stage.base_model.all_global_map
        inv  = torch.empty_like(gmap)     # inverse permutation
        inv[gmap] = torch.arange(gmap.numel(), device=gmap.device)

        idx_ostp = inv[idx_tsop]          # translate the slice we must update

        # -------------------------------------------------- write the values
        pblock = getattr(self, f"stage_{idx_last}_managed_params")  # nn.Parameter
        # print(f"{idx_ostp=}")
        with torch.no_grad():
            pblock[idx_ostp] = vals

        # --------------------------------------------------- inform optimiser
        idx_glob = idx_ostp + self._offsets[idx_last]

        self._synced_with = None          # force resync before next forward

        return idx_glob, vals

class DynamicsStageSequentialAdaptor(torch.nn.Module, LAProvider):
    @staticmethod
    def _find_segmented_provider(obj):
        """Walk .pot/.provider/.model until the first SegmentedAdaptor."""
        while obj is not None:
            if isinstance(obj, SegmentedAdaptor):
                return obj
            for attr in ("pot", "provider", "model", "module", "_model"):
                if hasattr(obj, attr):
                    obj = getattr(obj, attr)
                    break
            else:
                return None
        return None

    def __init__(self, *stages: LAProvider):
        super().__init__()

        if len(stages) < 1:
            raise ValueError("DynamicsSequentialAdaptor needs at least one stage")

        self._stages: tuple[LAProvider, ...] = tuple(stages)

        self._managed_params_names: list[str] = []
        self._sizes:  list[int] = []

        base_off_SA = provider_offset.get(id(self), 0)
        provider_offset[id(self)] = base_off_SA
        current_offset_within_SA = 0

        # ──────────────────────────────────────────────
        # stage 0  - the **only** trainable stage
        # ──────────────────────────────────────────────
        i = 0 # stage index of first stage
        st_instance = self._stages[0]
        if st_instance.num_parameters() == 0:
            raise RuntimeError("stage 0 must carry parameters")

        # ------------------------------------------------------------------ #
        # (A) build a flat TSOP vector of the stage's *original* parameters
        # ------------------------------------------------------------------ #
        flat_TSOP = torch.empty(0, device='cpu')
        if isinstance(st_instance, torch.nn.Module):
            orig = [p.detach().clone() for p in st_instance.parameters()]
            if orig:
                flat_TSOP = torch.nn.utils.parameters_to_vector(orig)

        param_for_this_stage_data = None
        current_stage_size        = 0

        # ------------------------------------------------------------------ #
        # (B) SegmentedAdaptor convert  TSOP -> OTSP
        # ------------------------------------------------------------------ #
        if isinstance(st_instance, SegmentedAdaptor) and flat_TSOP.numel():
            bm    = st_instance.base_model

            # convert *once* from the network's native TSOP to OSTP
            seg_all = torch.arange(bm.num_segments, device=bm.device)
            block_size = seg_all.numel()
            bm.build_global_map_for_all_segments(seg_all, block_size)            
            flat_OSTP = tsop_to_ostp(flat_TSOP, bm)

            st_instance._registered_output_major = True      # tell SA later code
            param_for_this_stage_data = flat_OSTP

            current_stage_size = st_instance.num_parameters()
            assert flat_OSTP.numel() == current_stage_size
            print(f"Stage {i} current_stage_size: {current_stage_size}")

        # ------------------------------------------------------------------ #
        # (C) non-segmented stage - keep its parameter order as is
        # ------------------------------------------------------------------ #
        elif flat_TSOP.numel():     # plain AutogradAdaptor etc.
            param_for_this_stage_data = flat_TSOP
            current_stage_size        = flat_TSOP.numel()

        # ------------------------------------------------------------------ #
        # (D) no parameters in this stage
        # ------------------------------------------------------------------ #
        else:
            current_stage_size = 0

        self._sizes.append(current_stage_size) # Populate self._sizes

        if param_for_this_stage_data is not None and param_for_this_stage_data.numel() > 0:
            param_name_for_this_stage = f"stage_{i}_managed_params"
            # Create and register the new nn.Parameter
            new_param = torch.nn.Parameter(param_for_this_stage_data)
            self.register_parameter(param_name_for_this_stage, new_param)
            self._managed_params_names.append(param_name_for_this_stage)
        
        provider_offset[id(st_instance)] = base_off_SA + current_offset_within_SA
        current_offset_within_SA += current_stage_size

        # ──────────────────────────────────────────────
        # stages 1 ... L-1  -  **frozen**
        # ──────────────────────────────────────────────
        for i, st in enumerate(self._stages[1:], start=1):
            if st.num_parameters():
                raise RuntimeError("Only stage 0 may be trainable in DSA")
            self._sizes.append(0)
            provider_offset[id(st)] = base_off_SA + current_offset_within_SA

        # global counts / offsets
        self._P       = sum(self._sizes)          # == P0
        self._offsets = list(itertools.accumulate([0]+self._sizes))[:-1]

        # 1-liner alias used by sync routine / blocks()
        self.stage_0_managed_params = getattr(self, "stage_0_managed_params")

    def parameters(self, recurse: bool = True):
        # If recurse is False, nn.Module.parameters() with recurse=False
        # will yield only parameters registered directly on self (SequentialSegmentedAdaptor).
        # These are our _managed_params_names.
        if not recurse:
            for name in self._managed_params_names:
                yield getattr(self, name)
            return # Explicit return to avoid falling through if _managed_params_names is empty

        for name in self._managed_params_names:
            yield getattr(self, name)

    def named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        # Similar logic to parameters()
        if not recurse:
            for name in self._managed_params_names:
                yield prefix + name, getattr(self, name)
            return

        # For recurse=True, we yield our managed parameters with their registered names. To be explicit:
        for name in self._managed_params_names:
            # Ensure the yielded name includes the prefix, if any.
            # If prefix is already part of 'name' due to how super calls, adjust.
            yield prefix + name, getattr(self, name)

    def num_parameters(self): # Should reflect the sum of managed parameters
        return self._P

    def blocks(self, *_ , **__):
        off  = provider_offset[id(self)]
        idx = torch.arange(self._P, device=self.stage_0_managed_params.device)
        yield dict(segments=None,
                   global_map   = off + idx,
                   analytic_map = off + idx,
                   dimension_map=None,
                   weight=1.0)

    def build_cache(self, data, **kw):
        """
        Tiny replacement for the full SequentialSegmentedAdaptor cache.

        We still pre-compute per-stage caches so that vjp/jvp/hvp do not have
        to rebuild them and (most important) so that `stage.grad()` receives a
        *real* cache dict, never `None`.
        """
        # make sure the live tensors reflect the current θ
        self._ensure_synced()

        x, y = data
        act  = x                       # running activation
        stage_caches, stage_values = [], []

        # ------------------------------------------------------------------ #
        # build each stage's own cache - exactly once
        # ------------------------------------------------------------------ #
        for st in self._stages:
            ck = st.build_cache((act, y), **kw)   # any kwargs just pass through
            stage_caches.append(ck)
            act = ck['f'].detach()               # next stage's input
            stage_values.append(act)

        # the outer cache only needs the keys that SequentialSegmentedAdaptor
        # accesses later (see its .vjp/.jvp/diag/dense/hvp implementations)
        return {
            'x'            : x,
            'y'            : y,
            'f'            : stage_values[-1],        # network output
            'stage_caches' : stage_caches,            # per-stage caches
            'stage_values' : stage_values,            # (used by .diag/.dense)
            'O'            : stage_values[-1].shape[-1],
            # the following three flags/members satisfy JTJOperator:
            'SegmentedModel': False,
            'S'             : 1,
            'Pseg'          : self._P,
        }

    def residuals(self, cache, *_ , track_grad=False):
        """
        r = y  -  f(x,θ)
        """
        r = cache['y'] - cache['f']
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        x, y = data
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            r = y - f
        return r if track_grad else r.detach()

    def _assign_vec_to_parameters(self, vec: torch.Tensor, params) -> None:
        """
        Functorch-safe replacement for `torch.nn.utils.vector_to_parameters`.
        Copies `vec` into the live Parameter tensors without touching
        `.data` or any other forbidden in-place mutation.
        """
        off = 0
        for p in params:
            n = p.numel()
            with torch.no_grad():
                p.copy_(vec[off:off + n].view_as(p))
            off += n

    def _ensure_synced(self) -> None:
        vec_opt  = self.stage_0_managed_params
        st0      = self._stages[0]
        segprov0 = self._find_segmented_provider(st0)

        vec_native = (
            ostp_to_tsop(vec_opt, segprov0.base_model)
            if segprov0 is not None
            and getattr(segprov0, "_registered_output_major", False)
            else vec_opt
        )

        if segprov0 is not None:
            bm = segprov0.base_model
            try:
                # The custom update method is the ONLY one we should call.
                # It is responsible for updating both buffers for analytic
                # code and the nn.Parameter tensors themselves.
                bm.update_model_parameters(vec_native)
                bm.set_fitting_parameters(None, None, None, None)
            except RuntimeError as e:
                if "mutate a captured Tensor" not in str(e):
                    raise
                # This path is for when `update_model_parameters` fails under functorch.
                # We assume a similar safe update method would be needed, or we
                # can use the parameter-copying helper.
                self._assign_vec_to_parameters(vec_native, bm.parameters())
        else:
            try:
                torch.nn.utils.vector_to_parameters(vec_native, st0.parameters())
            except RuntimeError as e:
                if "mutate a captured Tensor" not in str(e):
                    raise
                self._assign_vec_to_parameters(vec_native, st0.parameters())

    # ────────────────── forward ─────────────────────────────────────────
    def forward(self, x):
        self._ensure_synced()
        for st in self._stages:
            x = st(x)
        return x

    # ────────────────── J·v (parameter space only) ─────────────────────
    def jvp(self, cache, v, out_dim=None):
        """
        Chain-rule order:
            * propagate existing state tangent through J_x of the stage first
            * then add this stage's parameter contribution
        """
        self._ensure_synced()
        stage_caches = cache['stage_caches']
        v_blocks     = v.split(self._sizes, dim=-1)          # θ-slice per stage

        state_tang   = None                                  # tangent wrt inputs
        last_idx     = len(self._stages) - 1

        for idx, (st, vk, ck) in enumerate(zip(self._stages, v_blocks, stage_caches)):

            # (1) propagate any incoming state tangent through the stage
            if state_tang is not None:
                if state_tang.ndim == 1:                     # (B,)  -> (B,1)
                    state_tang = state_tang.unsqueeze(1)
                Jx = st.grad(ck)                             # (B , O , I)
                state_tang = torch.einsum('boi,bi->bo', Jx, state_tang)

            # (2) add parameter contribution of *this* stage
            if vk.numel():
                col = out_dim if idx == last_idx else None   # need column slice?
                dv_par = st.jvp(ck, vk, out_dim=col)         # (B,O) | (B,)

                # if a single column was requested, rebuild full O-vector
                if col is not None and dv_par.ndim == 1:
                    O_here  = ck['O']
                    one_hot = torch.nn.functional.one_hot(
                                torch.tensor(col, device=dv_par.device),
                                num_classes=O_here).to(dv_par.dtype)
                    dv_par = dv_par.unsqueeze(-1) * one_hot

                state_tang = dv_par if state_tang is None else state_tang + dv_par

        # (3) final column squeeze if caller asked for out_dim
        if out_dim is not None and state_tang.ndim == 2:
            state_tang = state_tang[:, out_dim]
        return state_tang

    # ────────────────── Jᵀ·w ───────────────────────────────────────────
    def vjp(self, cache, w, out_dim=None):
        self._ensure_synced()
        stage_caches = cache['stage_caches']

        # 1. Initialize the cotangent at the final output.
        cot = w

        # If a single output dimension is requested, construct the full one-hot cotangent.
        if out_dim is not None:
            if cot.ndim == 1:
                cot = cot.unsqueeze(-1)
            O_final = stage_caches[-1]['O']
            one_hot = torch.nn.functional.one_hot(
                torch.tensor(out_dim, device=cot.device), num_classes=O_final
            ).to(cot.dtype)
            cot = cot * one_hot

        # 2. Propagate full cotangent backward through stages L-1...1
        for idx in range(len(self._stages) - 1, 0, -1):
            st = self._stages[idx]
            ck = stage_caches[idx]
            Jx = st.grad(ck)
            cot = torch.einsum('boi,bo->bi', Jx, cot)

        # 3. Use the final propagated cotangent to get the parameter gradient.
        ck0 = stage_caches[0]
        g   = self._stages[0].vjp(ck0, cot, out_dim=None)     # (O , P/O)

        g = self._stages[0].vjp(ck0, cot, out_dim=None)

        if g is None:                                 # first stage gave nothing
            return cot.new_zeros(1, self._P)          # width-0 or full-width zeros

        if g.ndim > 1 and g.shape[0] > 1:
            g = g.sum(0, keepdim=True)
        return g

    # ----------------------------------------------------------
    # helper - return ∂f_k / ∂y_{k-1} cached in c
    # ----------------------------------------------------------
    @staticmethod
    def _get_J_in(stage, cache_stage):
        """
        Retrieve J_in = stage.grad(cache_stage) with lazy caching.
        Shape (B, O_k, O_prev).
        """
        if 'J_in' not in cache_stage:          # first request -> compute & cache
            cache_stage['J_in'] = stage.grad(cache_stage)
        return cache_stage['J_in']
    
    def _jacobian(self, cache, *, out_dim=None):
        """
        Build J once, computing each stage's analytic block lazily with
        SegmentedAdaptor._get_jacobian.
        """
        J_total = None                                     # (B, O_prev, P_prev)

        for st, c in zip(self._stages, cache['stage_caches']):
            # ---- ∂f_k / ∂θ_k  --------------------------------------------------
            if isinstance(st, SegmentedAdaptor):
                Jθ = st._get_jacobian(c)                   # (B, O_k, P_k)
            else:                                          # ordinary stage
                if 'jac' not in c:                         # autograd once
                    c['jac'] = st.grad(c)['jac']
                Jθ = c['jac']                              # (B, O_k, P_k)

            if J_total is None:                            # first stage
                J_total = Jθ
                continue

            # ---- ∂f_k / ∂y_{k-1}  (input Jacobian) -----------------------------
            J_in = self._get_J_in(st, c)                   # cached (B, O_k, O_prev)

            # chain rule for previous parameters
            J_prev = torch.einsum('bio,bop->bip', J_in, J_total)   # (B,O_k,P_prev)

            # concatenate new stage's parameters to the right
            J_total = torch.cat((J_prev, Jθ), dim=-1)              # (B,O_k,P_accum)

        return J_total[:, out_dim] if out_dim is not None else J_total

    def diag(self, cache, *, out_dim=None):
        J = self._jacobian(cache, out_dim=out_dim)  # (B,O,P) or (B,P)
        J = J.reshape(-1, J.size(-1))                                   # (B·O, P)
        diag_full = (J.square()).sum(0)                                 # (P,)
        return diag_full

    def hvp(self, cache, v, out_dim=None):
        """Gauss-Newton Hessian-vector product (Jᵀ J)·v."""
        return self.vjp(cache,
                        self.jvp(cache, v, out_dim=out_dim),
                        out_dim=out_dim).squeeze(0)
    
    # ─────────────────────────────── dense JTJ (Gauss-Newton) ──────────────
    def dense(self, cache, out_dim=None):
        J = self._jacobian_from_cache(cache, out_dim=out_dim)
        J = J.reshape(-1, J.size(-1))            # (B·O, P)
        return J.t().matmul(J)                   # (P, P)

class DynamicsSequentialAdaptor(torch.nn.Module, LAProvider):
    @staticmethod
    def _find_segmented_provider(obj):
        """Walk .pot/.provider/.model until the first SegmentedAdaptor."""
        while obj is not None:
            if isinstance(obj, SegmentedAdaptor):
                return obj
            for attr in ("pot", "provider", "model", "module", "_model"):
                if hasattr(obj, attr):
                    obj = getattr(obj, attr)
                    break
            else:
                return None
        return None

    def __init__(self, *stages: LAProvider):
        super().__init__()

        if len(stages) < 1:
            raise ValueError("DynamicsSequentialAdaptor needs at least one stage")

        self._stages: tuple[LAProvider, ...] = tuple(stages)

        self._managed_params_names: list[str] = []
        self._sizes:  list[int] = []

        base_off_SA = provider_offset.get(id(self), 0)
        provider_offset[id(self)] = base_off_SA
        current_offset_within_SA = 0

        # ──────────────────────────────────────────────
        # stage 0  - the **only** trainable stage
        # ──────────────────────────────────────────────
        i = 0 # stage index of first stage
        st_instance = self._stages[0]
        if st_instance.num_parameters() == 0:
            raise RuntimeError("stage 0 must carry parameters")

        # ------------------------------------------------------------------ #
        # (A) build a flat TSOP vector of the stage's *original* parameters
        # ------------------------------------------------------------------ #
        flat_TSOP = torch.empty(0, device='cpu')
        if isinstance(st_instance, torch.nn.Module):
            orig = [p.detach().clone() for p in st_instance.parameters()]
            if orig:
                flat_TSOP = torch.nn.utils.parameters_to_vector(orig)

        param_for_this_stage_data = None
        current_stage_size        = 0

        # ------------------------------------------------------------------ #
        # (B) SegmentedAdaptor convert  TSOP -> OTSP
        # ------------------------------------------------------------------ #
        if isinstance(st_instance, SegmentedAdaptor) and flat_TSOP.numel():
            bm    = st_instance.base_model

            # convert *once* from the network's native TSOP to OSTP
            seg_all = torch.arange(bm.num_segments, device=bm.device)
            block_size = seg_all.numel()
            bm.build_global_map_for_all_segments(seg_all, block_size)            
            flat_OSTP = tsop_to_ostp(flat_TSOP, bm)

            st_instance._registered_output_major = True      # tell SA later code
            param_for_this_stage_data = flat_OSTP

            current_stage_size = st_instance.num_parameters()
            assert flat_OSTP.numel() == current_stage_size
            print(f"Stage {i} current_stage_size: {current_stage_size}")

        # ------------------------------------------------------------------ #
        # (C) non-segmented stage - keep its parameter order as is
        # ------------------------------------------------------------------ #
        elif flat_TSOP.numel():     # plain AutogradAdaptor etc.
            param_for_this_stage_data = flat_TSOP
            current_stage_size        = flat_TSOP.numel()

        # ------------------------------------------------------------------ #
        # (D) no parameters in this stage
        # ------------------------------------------------------------------ #
        else:
            current_stage_size = 0

        self._sizes.append(current_stage_size) # Populate self._sizes

        if param_for_this_stage_data is not None and param_for_this_stage_data.numel() > 0:
            param_name_for_this_stage = f"stage_{i}_managed_params"
            # Create and register the new nn.Parameter
            new_param = torch.nn.Parameter(param_for_this_stage_data)
            self.register_parameter(param_name_for_this_stage, new_param)
            self._managed_params_names.append(param_name_for_this_stage)
        
        provider_offset[id(st_instance)] = base_off_SA + current_offset_within_SA
        current_offset_within_SA += current_stage_size

        # ──────────────────────────────────────────────
        # stages 1 ... L-1  -  **frozen**
        # ──────────────────────────────────────────────
        for i, st in enumerate(self._stages[1:], start=1):
            if st.num_parameters():
                raise RuntimeError("Only stage 0 may be trainable in DSA")
            self._sizes.append(0)
            provider_offset[id(st)] = base_off_SA + current_offset_within_SA

        # global counts / offsets
        self._P       = sum(self._sizes)          # == P0
        self._offsets = list(itertools.accumulate([0]+self._sizes))[:-1]

        # 1-liner alias used by sync routine / blocks()
        self.stage_0_managed_params = getattr(self, "stage_0_managed_params")

    def parameters(self, recurse: bool = True):
        # If recurse is False, nn.Module.parameters() with recurse=False
        # will yield only parameters registered directly on self (SequentialSegmentedAdaptor).
        # These are our _managed_params_names.
        if not recurse:
            for name in self._managed_params_names:
                yield getattr(self, name)
            return # Explicit return to avoid falling through if _managed_params_names is empty

        for name in self._managed_params_names:
            yield getattr(self, name)

    def named_parameters(self, prefix: str = '', recurse: bool = True, remove_duplicate: bool = True):
        # Similar logic to parameters()
        if not recurse:
            for name in self._managed_params_names:
                yield prefix + name, getattr(self, name)
            return

        # For recurse=True, we yield our managed parameters with their registered names. To be explicit:
        for name in self._managed_params_names:
            # Ensure the yielded name includes the prefix, if any.
            # If prefix is already part of 'name' due to how super calls, adjust.
            yield prefix + name, getattr(self, name)

    def num_parameters(self): # Should reflect the sum of managed parameters
        return self._P

    def pre_block_hook(self, p_vec, **kw):
        """
        Forward the optimiser's block-initialisation call to the *inner*
        SegmentedAdaptor (stage 0) so it can (re)install its training mask.
        """
        segprov0 = self._find_segmented_provider(self._stages[0])
        if segprov0 is None:
            return                                    # no segmented layer -> noop

        segprov0.segments = segprov0._active_segments()  # keep whatever trainer set

        # Pass everything through; SegmentedAdaptor has the fallback logic.
        segprov0.pre_block_hook(p_vec,
                                a_idx = kw.get("a_fit_indices"),
                                b_idx = kw.get("b_fit_indices"),
                                c_idx = kw.get("c_fit_indices"),
                                K_idx = kw.get("K_fit_indices"))
        
    def blocks_old(self, *_ , **__):
        off  = provider_offset[id(self)]
        idx = torch.arange(self._P, device=self.stage_0_managed_params.device)
        yield dict(segments=None,
                   global_map   = off + idx,
                   analytic_map = off + idx,
                   dimension_map=None,
                   weight=1.0)

    def blocks_new(self, *_, **__):
        """
        Yield **one** parameter-block description for stage-0.

        * If the inner SegmentedAdaptor is in incremental mode we keep
        only its currently-active a/b/c/K slices.

        * Otherwise we expose the whole parameter vector.

        The block uses OSTP (output-major) global ordering, so
        global_map and analytic_map are the same 1-D tensor.
        """
        # global offset of this DSA inside the optimiser's flat vector
        off = provider_offset[id(self)]

        # ------------------------------------------------------------
        # 1.  Which indices are active right now?
        # ------------------------------------------------------------
        segprov0 = self._find_segmented_provider(self._stages[0])
        if segprov0 is not None and hasattr(segprov0, "_current_indices"):
            a, b, c, K = segprov0._current_indices      # each either LongTensor or None
            # print(f"DSA blocks(): {a=}, {b=}, {K=}") # TODO: remove debug print
            bm = segprov0.base_model                    # need offsets for each sub-type

            # map local (per-sub-tensor) indices -> positions in the stage-0 vector
            idx_parts = []
            if a is not None: idx_parts.append(a + bm.offsets['a_fit'][0])
            if b is not None: idx_parts.append(b + bm.offsets['b_fit'][0])
            if c is not None: idx_parts.append(c + bm.offsets['c_fit'][0])
            if K is not None: idx_parts.append(K + bm.offsets['K_fit'][0])

            if idx_parts:                      # incremental -> only a subset is live
                rel_idx = torch.unique(torch.cat(idx_parts))
            else:                              # no slice recorded (shouldn't happen)
                rel_idx = torch.arange(self._P, device=self.stage_0_managed_params.device)
        else:
            # no segmented layer -> whole parameter vector is trainable
            rel_idx = torch.arange(self._P, device=self.stage_0_managed_params.device)

        # ------------------------------------------------------------
        # 2.  Emit the single block
        # ------------------------------------------------------------
        gidx = off + rel_idx                 # positions in the global OSTP vector
        gidx = torch.arange(torch.numel(gidx))
        # print(f"DSA blocks(): {gidx=}") # TODO: remove debug print
        yield dict(
            segments       = None,           # DSA isn't segmented itself
            global_map     = gidx,
            analytic_map   = gidx,           # same order
            dimension_map  = None,           # not needed (one output group)
            weight         = 1.0,
        )

    def blocks_try(self, *_, **__):
        """
        Yield **one** parameter-block description for stage-0.

        * If the inner SegmentedAdaptor is in incremental mode we keep
        only its currently-active a/b/c/K slices.

        * Otherwise we expose the whole parameter vector.

        The block uses OSTP (output-major) global ordering, so
        global_map and analytic_map are the same 1-D tensor.
        """
        # global offset of this DSA inside the optimiser's flat vector
        off = provider_offset[id(self)]

        # ------------------------------------------------------------
        # 1.  Which indices are active right now?
        # ------------------------------------------------------------
        segprov0 = self._find_segmented_provider(self._stages[0])
        if segprov0 is not None and hasattr(segprov0, "_current_indices"):
            a, b, c, K = segprov0._current_indices      # each either LongTensor or None
            # print(f"DSA blocks(): {a=}, {b=}, {K=}") # TODO: remove debug print
            bm = segprov0.base_model                    # need offsets for each sub-type

            # map local (per-sub-tensor) indices -> positions in the stage-0 vector
            idx_parts = []
            if a is not None: idx_parts.append(a + bm.offsets['a_fit'][0])
            if b is not None: idx_parts.append(b + bm.offsets['b_fit'][0])
            if c is not None: idx_parts.append(c + bm.offsets['c_fit'][0])
            if K is not None: idx_parts.append(K + bm.offsets['K_fit'][0])

            if idx_parts:                      # incremental -> only a subset is live
                rel_idx = torch.unique(torch.cat(idx_parts))
            else:                              # no slice recorded (shouldn't happen)
                rel_idx = torch.arange(self._P, device=self.stage_0_managed_params.device)
        else:
            # no segmented layer -> whole parameter vector is trainable
            rel_idx = torch.arange(self._P, device=self.stage_0_managed_params.device)

        # ------------------------------------------------------------
        # 2.  Emit the single block
        # ------------------------------------------------------------
        gidx = off + rel_idx                 # positions in the global OSTP vector
        gidx = torch.arange(torch.numel(gidx))
        # print(f"DSA blocks(): {gidx=}") # TODO: remove debug print
        yield dict(
            segments       = None,           # DSA isn't segmented itself
            global_map     = gidx,
            analytic_map   = gidx,           # same order
            dimension_map  = None,           # not needed (one output group)
            weight         = 1.0,
        )

    def blocks(self, *_ , **__):
        """
        Yield one block that contains **only those θ₀-entries that are
        active** in the current incremental phase.

        The order is

            [a_seg0 , b_seg0 , (c_seg0,) K_seg0 ,
            a_seg1 , b_seg1 , (c_seg1,) K_seg1 , ...]

        so that, for a single-output model with
            Na=2 , Nb=2 , NK=4         ->  Psm = 8
        the first phase (segment 0 only) produces indices

            rel_idx = tensor([0,1,2,3,4,5,6,7])

        and the optimiser's global indices are `off + rel_idx`.
        """
        # where this DSA begins in the optimiser's flat vector
        off = provider_offset[id(self)]

        # helpers from the inner SegmentedAdaptor / base model
        segprov0 = self._find_segmented_provider(self._stages[0])
        if segprov0 is None:
            # stage-0 is *not* segmented  ->  expose the full θ₀ vector
            rel_idx = torch.arange(self._P,
                                device=self.stage_0_managed_params.device)

        else:
            bm = segprov0.base_model                     # G_Model / P_Model ...

            Na, Nb, Nc, NK = bm.Na, bm.Nb, bm.Nc, bm.NK
            Psm             = bm.Psm                    # params per segment
            active_segs     = segprov0._active_segments().cpu().tolist()

            # which *types* are trainable in this phase?
            aidx, bidx, cidx, Kidx = segprov0._current_indices
            use_a = aidx is not None and aidx.numel() > 0
            use_b = bidx is not None and bidx.numel() > 0
            use_c = cidx is not None and cidx.numel() > 0
            use_K = Kidx is not None and Kidx.numel() > 0

            pieces = []
            for s in active_segs:                       # preserve segment order
                base = s * Psm
                if use_a:
                    pieces.append(torch.arange(base,           base+Na,
                                                device=self.stage_0_managed_params.device))
                if use_b:
                    pieces.append(torch.arange(base+Na,        base+Na+Nb,
                                                device=self.stage_0_managed_params.device))
                if use_c and Nc:                         # (c may be size 0)
                    pieces.append(torch.arange(base+Na+Nb,     base+Na+Nb+Nc,
                                                device=self.stage_0_managed_params.device))
                if use_K:
                    pieces.append(torch.arange(base+Na+Nb+Nc,  base+Psm,
                                                device=self.stage_0_managed_params.device))

            rel_idx = torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.long,
                                                                device=self.stage_0_managed_params.device)

        gidx = off + rel_idx                            # global OSTP positions
        # print(f"DSA blocks(): {gidx=}") # TODO: remove debug print
        yield dict(
            segments      = None,                       # DSA itself isn't segmented
            global_map    = gidx,
            analytic_map  = gidx,                       # same order/length as g
            dimension_map = None,                       # treated as one bucket
            weight        = 1.0,
        )

    def build_cache(self, data, **kw):
        """
        Tiny replacement for the full SequentialSegmentedAdaptor cache.

        We still pre-compute per-stage caches so that vjp/jvp/hvp do not have
        to rebuild them and (most important) so that `stage.grad()` receives a
        *real* cache dict, never `None`.
        """
        # make sure the live tensors reflect the current θ
        self._ensure_synced()

        x, y = data
        act  = x                       # running activation
        stage_caches, stage_values = [], []

        # ------------------------------------------------------------------ #
        # build each stage's own cache - exactly once
        # ------------------------------------------------------------------ #
        for st in self._stages:
            ck = st.build_cache((act, y), **kw)   # any kwargs just pass through
            stage_caches.append(ck)
            act = ck['f'].detach()               # next stage's input
            stage_values.append(act)

        segprov0 = self._find_segmented_provider(self._stages[0])
        if segprov0 is not None and hasattr(segprov0, "_current_indices"):
            a,b,c,K = segprov0._current_indices
            P_active = sum(0 if t is None else t.numel() for t in (a,b,c,K))
        else:
            P_active = self._P                       # fall-back = full length

        # # ── number of *currently trainable* parameters in stage 0 ──
        # P_active = stage_caches[0]['S'] * stage_caches[0]['Pseg']
        # print(f"DSA build_cache(): S: {stage_caches[0]['S']}        *************************************************************")
        # print(f"DSA build_cache(): Pseg: {stage_caches[0]['Pseg']}        *************************************************************")
        # print(f"DSA build_cache(): P_active: {P_active}        *************************************************************")

        # the outer cache only needs the keys that SequentialSegmentedAdaptor
        # accesses later (see its .vjp/.jvp/diag/dense/hvp implementations)
        return {
            'x'            : x,
            'y'            : y,
            'f'            : stage_values[-1],        # network output
            'stage_caches' : stage_caches,            # per-stage caches
            'stage_values' : stage_values,            # (used by .diag/.dense)
            'O'            : stage_values[-1].shape[-1],
            # the following three flags/members satisfy JTJOperator:
            'SegmentedModel': False,
            'S'             : 1,
            # 'Pseg'          : self._P,
            'Pseg'          : P_active,
        }

    def residuals(self, cache, *_ , track_grad=False):
        """
        r = y  -  f(x,θ)
        """
        r = cache['y'] - cache['f']
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        x, y = data
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            r = y - f
        return r if track_grad else r.detach()

    def _assign_vec_to_parameters(self, vec: torch.Tensor, params) -> None:
        """
        Functorch-safe replacement for `torch.nn.utils.vector_to_parameters`.
        Copies `vec` into the live Parameter tensors without touching
        `.data` or any other forbidden in-place mutation.
        """
        off = 0
        for p in params:
            n = p.numel()
            with torch.no_grad():
                p.copy_(vec[off:off + n].view_as(p))
            off += n

    def _ensure_synced(self) -> None:
        vec_opt  = self.stage_0_managed_params
        st0      = self._stages[0]
        segprov0 = self._find_segmented_provider(st0)

        vec_native = (
            ostp_to_tsop(vec_opt, segprov0.base_model)
            if segprov0 is not None
            and getattr(segprov0, "_registered_output_major", False)
            else vec_opt
        )

        if segprov0 is not None:
            bm = segprov0.base_model
            try:
                # The custom update method is the ONLY one we should call.
                # It is responsible for updating both buffers for analytic
                # code and the nn.Parameter tensors themselves.
                bm.update_model_parameters(vec_native)

                # RE-APPLY the training slice that segprov0 remembered
                idxs = getattr(segprov0, "_current_indices", (None,)*4)
                bm.set_fitting_parameters(*idxs)
                # print(f"DSA Updated {idxs}") # TODO: remove debug print
            except RuntimeError as e:
                if "mutate a captured Tensor" not in str(e):
                    raise
                # This path is for when `update_model_parameters` fails under functorch.
                # We assume a similar safe update method would be needed, or we
                # can use the parameter-copying helper.
                self._assign_vec_to_parameters(vec_native, bm.parameters())
        else:
            try:
                torch.nn.utils.vector_to_parameters(vec_native, st0.parameters())
            except RuntimeError as e:
                if "mutate a captured Tensor" not in str(e):
                    raise
                self._assign_vec_to_parameters(vec_native, st0.parameters())

    # ────────────────── forward ─────────────────────────────────────────
    def forward(self, x):
        self._ensure_synced()
        for st in self._stages:
            x = st(x)
        return x

    # ----------------------------------------------------------
    # cumulative state Jacobian of all frozen stages
    # ----------------------------------------------------------
    def _get_cumulative_J(self, cache):
        """
        Returns J_cum = Jx[L-1] · ... · Jx[1]
        Shape: (B , O_final , O0)   with  O0 = output dim of stage 0
        The product is computed only once per `cache` and then stored.
        """
        if 'J_cum' in cache:                       # already built
            return cache['J_cum']

        stage_caches = cache['stage_caches']
        # start with identity in the output space of stage 0
        B, O0 = stage_caches[0]['f'].shape
        J_cum = torch.eye(O0,
                          dtype=stage_caches[0]['f'].dtype,
                          device=stage_caches[0]['f'].device
                         ).expand(B, O0, O0)        # (B,O0,O0)

        # multiply *once* through all frozen stages
        for st, ck in zip(self._stages[1:], stage_caches[1:]):
            Jx = st.grad(ck)                       # (B , O , I)
            # batch-wise matmul   (B,O,I) · (B,I,O0) -> (B,O,O0)
            J_cum = torch.bmm(Jx, J_cum)

        cache['J_cum'] = J_cum                     # memoise
        return J_cum

    # ────────────────── J·v (parameter space only) ─────────────────────
    def jvp(self, cache, v, out_dim=None):
        """
        O(1) in N_steps after the first call for the given cache.
        Only stage 0 is trainable; later stages are folded into J_cum.
        """
        self._ensure_synced()

        # (a) parameter part from stage 0
        dv_par = self._stages[0].jvp(cache['stage_caches'][0], v, out_dim=None)  # (B , O0)

        # (b) push through entire frozen pipeline
        J_cum  = self._get_cumulative_J(cache)                # (B , O , O0)
        tang   = torch.einsum('boj,bj->bo', J_cum, dv_par)    # (B , O)

        # (c) optional single-column view
        if out_dim is not None:
            tang = tang[:, out_dim]

        return tang

    # ────────────────── Jᵀ·w ───────────────────────────────────────────
    def vjp(self, cache, w, out_dim=None):
        """
        O(1) in N_steps after the first call for the given cache.

        * Only stage 0 owns parameters  ->  gradient lives there.
        * The frozen pipeline 1 ... L-1 is represented by the cached
            J_cum  elem R^{B*O*Otheta}.
        """
        self._ensure_synced()

        # (a) build a full-length cotangent if caller asked for a single column
        if out_dim is not None:
            if w.ndim == 1:                                  # (B,) -> (B,1)
                w = w.unsqueeze(1)
            O_final = cache['stage_caches'][-1]['O']
            one_hot = torch.nn.functional.one_hot(
                        torch.tensor(out_dim, device=w.device),
                        num_classes=O_final).to(w.dtype)
            w = w * one_hot                                  # (B , O)

        # (b) send the cotangent back through frozen stages
        J_cum  = self._get_cumulative_J(cache)               # (B , O , Otheta)
        w_in   = torch.einsum('bo,boj->bj', w, J_cum)        # (B , Otheta)

        # (c) parameter-space gradient from the trainable stage 0
        g = self._stages[0].vjp(cache['stage_caches'][0], w_in, out_dim=None)    # (Otheta , P)

        # consolidate batch/output axis ->  shape (1 , P)
        if g is None:
            return w.new_zeros(1, self._P)

        if g.ndim > 1 and g.shape[0] > 1:
            g = g.sum(0, keepdim=True)

        return g

    # ----------------------------------------------------------
    # helper - return ∂f_k / ∂y_{k-1} cached in c
    # ----------------------------------------------------------
    @staticmethod
    def _get_J_in(stage, cache_stage):
        """
        Retrieve J_in = stage.grad(cache_stage) with lazy caching.
        Shape (B, O_k, O_prev).
        """
        if 'J_in' not in cache_stage:          # first request -> compute & cache
            cache_stage['J_in'] = stage.grad(cache_stage)
        return cache_stage['J_in']
    
    def _jacobian(self, cache, *, out_dim=None):
        Jx  = self._get_cumulative_J(cache)               # (B , O , O0)
        Jθ  = cache['stage_caches'][0]['jac']              # (B , O0 , P)

        J   = torch.einsum('boj,bjp->bop', Jx, Jθ)         # (B , O , P)
        return J[:, out_dim] if out_dim is not None else J

    def diag(self, cache, *, out_dim=None):
        # (1) pieces that are already cached
        Jx  = self._get_cumulative_J(cache)            # (B , O , O0)
        Jθ  = cache['stage_caches'][0]['jac']           # (B , O0 , P)

        # (2) contract O0 ->  einsum( 'boj,bjp->bop' )
        J_full = torch.einsum('boj,bjp->bop', Jx, Jθ)   # (B , O , P)

        if out_dim is not None:
            J_full = J_full[:, out_dim]                 # (B , P)

        # (3) square-sum over batch & output axes
        return (J_full.square()).sum(0, keepdim=True)   # (1 , P)

    # ----------------------------------------------------------
    # helper - batch-wise  Jxᵀ Jx   (B , O0 , O0)
    # ----------------------------------------------------------
    def _get_JtJ_x(self, cache):
        """
        Return   Jxᵀ Jx   for the frozen pipeline.
        Shape (B , O0 , O0).  Materialised only once per outer cache.
        """
        if 'JtJ_x' not in cache:
            Jx               = self._get_cumulative_J(cache)        # (B,O,O0)
            cache['JtJ_x']   = torch.einsum('boj,bok->bjk', Jx, Jx) # (B,O0,O0)
        return cache['JtJ_x']

    def hvp(self, cache, v, *, out_dim=None):
        """
        Gauss-Newton Hessian-vector product  (Jᵀ J)·v
        without ever building the full Jacobian.
        O(1) in # stages after the first cache build.
        """
        # Fast path = full-rank GN (out_dim is None)
        if out_dim is None:
            Jθ = cache['stage_caches'][0]['jac']             # (B , O0 , P)
            w  = torch.einsum('bop,p->bo', Jθ, v)            # (B , O0)
            y  = torch.einsum('boj,bj->bo', self._get_JtJ_x(cache), w)
            g  = torch.einsum('bop,bo->p', Jθ, y)            # (P ,)
            return g

        # Otherwise fall back to the generic-but-cheap formulation
        return self.vjp(cache,
                        self.jvp(cache, v, out_dim=out_dim),
                        out_dim=out_dim).squeeze(0)

    def _jacobian_from_cache(self, cache, *, out_dim=None):
        """Return J, computing it once per outer cache."""
        key = f'jac_{out_dim}' if out_dim is not None else 'jac_full'
        if key not in cache:
            Jx  = self._get_cumulative_J(cache)                # (B , O , O0)
            Jθ  = cache['stage_caches'][0]['jac']              # (B , O0 , P)
            J   = torch.einsum('boj,bjp->bop', Jx, Jθ)         # (B , O , P)
            cache[key] = J[:, out_dim] if out_dim is not None else J
        return cache[key]

    # ─────────────────────────────── dense JTJ (Gauss-Newton) ──────────────
    def dense(self, cache, *, out_dim=None):
        """
        Dense Gauss-Newton matrix  Jᵀ J  assembled without materialising J.
        """
        if out_dim is None:
            Jθ   = cache['stage_caches'][0]['jac']             # (B , O0 , P)
            JtJx = self._get_JtJ_x(cache)                      # (B , O0 , O0)

            tmp  = torch.einsum('bpi,bik->bpk',
                                Jθ.transpose(1, 2), JtJx)      # (B , P , O0)
            JTJ  = torch.einsum('bpk,bkp->bpp', tmp, Jθ)       # (B , P , P)
            return JTJ.sum(0)                                  # (P , P)

        # --- single-column fallback ----------------------------------
        J_col = self._jacobian_from_cache(cache, out_dim=out_dim)  # (B , P)
        J_flat = J_col.reshape(-1, J_col.size(-1))                 # (B , P)
        return J_flat.t().matmul(J_flat)                           # (P , P)

class CompositeSegmentedAdaptor(torch.nn.Module, LAProvider):  # 
    """
    Analytic adaptor that composes several **SegmentedAdaptor** instances
    according to a prefix expression (default) or a postfix (RPN) expression.
    Each non-callable token is a *column list* handled by the
    corresponding leaf-adaptor. This adaptor is very useful for discovering
    composite serabilities in datasets.

    Parameters
    ----------
    expression : Sequence[object]
        Post-fix expression (operands are **column-lists**, operators are
        `torch.add` / `torch.multiply`).
    leaves : Sequence[SegmentedAdaptor]
        *Every* element **must** be a `SegmentedAdaptor`.

    Note
    ----
    Building an explicit Gauss-Newton matrix for a composite expression
    needs O(P**2) forward passes. Therefore we should run the optimizer
    with LM_strategy='matfree'.
    """
    # ------------------------------------------------------------------
    def __init__(self,
                 expression: Sequence[object],
                 leaves    : Sequence[torch.nn.Module],
                 *, 
                 notation: str = 'prefix',
                 ):   # each must be LAProvider
        super().__init__()
        assert notation in ('prefix', 'postfix')

        # ---------- type / interface check ----------------------------
        bad = [i for i,l in enumerate(leaves) if not (isinstance(l, SegmentedAdaptor) or isinstance(l, DualSegmentedAdaptor))]
        if bad:
            idx_str = ", ".join(map(str, bad))
            raise TypeError(
                f"CompositeSegmentedAdaptor: all leaves must be "
                f"SegmentedAdaptor or DualSegmentedAdaptor instances; positions [{idx_str}] "
                f"are {', '.join(type(leaves[i]).__name__ for i in bad)}"
            )

        # --------------------------------------------------------------
        # each leaf must output exactly ONE scalar per sample
        # --------------------------------------------------------------
        multi = [i for i,l in enumerate(leaves)
                 if getattr(l.base_model, "Nout_size", 1) != 1]
        if multi:
            idx = ", ".join(map(str, multi))
            outs = ", ".join(str(leaves[i].base_model.Nout_size) for i in multi)
            raise ValueError(
                f"CompositeSegmentedAdaptor: leaves [{idx}] have "
                f"Nout_size {outs}; only scalar-output leaves are supported."
            )

        self.notation  = notation
        self.expr : List[object] = list(expression)
        self.leaf = torch.nn.ModuleList(leaves)

        # ------------------------------------------------------------------
        # validate postfix expression
        # ------------------------------------------------------------------
        valid_ops = {torch.add, torch.multiply}

        for idx, tok in enumerate(self.expr):
            if callable(tok):
                if tok not in valid_ops:
                    raise ValueError(
                        f"CompositeSegmentedAdaptor: unsupported operator "
                        f"at position {idx}: {tok}. "
                        f"Allowed: {', '.join(op.__name__ for op in valid_ops)}"
                    )
            else:
                # accept list/tuple/1-D tensor of ints
                if isinstance(tok, (list, tuple)):
                    if not all(isinstance(i, int) for i in tok):
                        raise TypeError(
                            f"Operand at position {idx} must be a list/tuple of "
                            f"ints; got {tok}"
                        )
                elif isinstance(tok, torch.Tensor):
                    ok_int = tok.dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
                    if (tok.dim() != 1) or (torch.is_floating_point(tok) or not ok_int):
                        raise TypeError(
                            f"Operand tensor at position {idx} must be 1-D integer; "
                            f"got shape {tok.shape} dtype {tok.dtype}"
                        )
                else:
                    raise TypeError(
                        f"Operand at position {idx} must be list, tuple or tensor "
                        f"of indices; got {type(tok).__name__}"
                    )

        # sanity
        n_leaves = sum(1 for tok in self.expr if not callable(tok))
        assert n_leaves == len(self.leaf), "token/leaf mismatch"

        # flat parameter slices ------------------------------------------------
        off = 0; self._slice=[]
        for m in self.leaf:
            n = m.num_parameters()
            self._slice.append(slice(off, off+n)); off += n
        self._total_params = off

        # extract some global constants from the first leaf
        self._device = next(self.leaf[0].parameters()).device
        self.O       = getattr(self.leaf[0], 'O', 1)   # #outputs per sample
        # Nx (number of original columns) can be > any leaf Nx
        cols_all = list(itertools.chain.from_iterable(
                            tok if not callable(tok) else []
                            for tok in self.expr))
        self.Nx   = max(cols_all)+1 if cols_all else 0

    # ──────────────────────────────────────────────────────────────
    # compatibility helpers:
    # ──────────────────────────────────────────────────────────────
    # model.expressions   (read-only alias)
    @property
    def expressions(self):
        """Back-compat: alias for ``self.expr`` expected by older code."""
        return self.expr

    # model.module_list   (list of *leaf* modules)
    @property
    def module_list(self):
        """
        Back-compat for code that iterates over sub-networks.
        Returns the underlying **unwrapped** leaf models (G_Model, ...).
        """
        mods = [leaf.base_model for leaf in self.leaf]   # scalar-output leaves
        return torch.nn.ModuleList(mods)
    
    # helpers -------------------------------------------------------
    def _iter_tokens(self):
        return self.expr if self.notation == 'postfix' else reversed(self.expr)

    def _split_dir(self, v):
        "slice a global vector into per-leaf chunks"
        if v is None: return [None]*len(self.leaf)
        return [v[s] for s in self._slice]

    def forward(self, x):
        st=[]
        # leaf index runs *forward* for postfix, *backward* for prefix
        step = 1 if self.notation == 'postfix' else -1
        li = 0 if self.notation == 'postfix' else len(self.leaf) - 1

        for tok in self._iter_tokens():
            if callable(tok):
                b,a = st.pop(), st.pop()
                st.append(tok(a,b))
            else:
                st.append(self.leaf[li](x[:, tok])); li += step
        return st[0]

    # -------- residuals used in JTJ assembly ------------------------------
    def residuals(self, cache, data=None, *, track_grad=False):
        # cache already holds x,y;  'data' comes only from the residuals_lm call
        x, y = (cache['x'], cache['y']) if data is None else data
        with torch.set_grad_enabled(track_grad):
            r = y - self.forward(x)
        return r if track_grad else r.detach()

    # -------- residuals with *external* model_fn (LM trial step) ----------
    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        x, y = data
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)
        return r if track_grad else r.detach()

    def grad(self, x):         return self._value_grad_grad(x, need_gg=False)[1]
    def grad_grad(self, x):    
        return self._value_grad_grad(x, need_gg=True )[2]

    def _value_grad_grad(self, x, *, need_gg):
        B, Nx, O = x.size(0), self.Nx, self.O
        st = []
        # leaf index runs *forward* for postfix, *backward* for prefix
        step = 1 if self.notation == 'postfix' else -1
        li = 0 if self.notation == 'postfix' else len(self.leaf) - 1

        for tok in self._iter_tokens():
            if callable(tok):
                (v2, g2, gg2) = st.pop()
                (v1, g1, gg1) = st.pop()

                if tok is torch.add:
                    v, g = v1 + v2, g1 + g2
                    gg = gg1 + gg2 if need_gg else None

                elif tok is torch.multiply:
                    v = v1 * v2
                    g = v2[..., None] * g1 + v1[..., None] * g2
                    # gg = (v2[..., None] * gg1 + v1[..., None] * gg2 + 2 * g1 * g2
                    #     if need_gg else None)

                    if need_gg:
                        outer =  g1.unsqueeze(-1) * g2.unsqueeze(-2)
                        outer += g2.unsqueeze(-1) * g1.unsqueeze(-2)
                        gg = (v2[..., None, None] * gg1 +
                              v1[..., None, None] * gg2 + outer)   
                    else:
                        gg = None                     

                st.append((v, g, gg))
                continue        # next token
            # --------------------------------------------------------- leaf
            leaf = self.leaf[li]; cols = tok
            v_leaf = leaf(x[:, cols])                     # [B, O]
            g_leaf = leaf.grad(x[:, cols])                # [B, O, len(cols)]
            gg_leaf = leaf.grad_grad(x[:, cols]) if need_gg else None

            g = torch.zeros(B, O, Nx, device=x.device, dtype=x.dtype)
            g[:, :, cols] = g_leaf

            gg = None
            if need_gg:
                # gg = torch.zeros_like(g)
                # gg[:, :, cols] = gg_leaf
                gg = torch.zeros(B, O, Nx, Nx, device=x.device, dtype=x.dtype)
                cols_t = torch.as_tensor(cols, device=x.device)
                gg[:, :, cols_t[:, None], cols_t] = gg_leaf

            st.append((v_leaf, g, gg))   # <- now inside the loop
            li += step                   #    so runs for every leaf

        return st[0]                      # (value, grad, grad_grad)

    def build_cache(self, data, **kw):
        x, y = data
        leaf_tokens = [tok for tok in self.expr if not callable(tok)]

        leaf_caches = []
        for cols, leaf in zip(leaf_tokens, self.leaf):
            c = leaf.build_cache((x[:, cols], y), **kw)
            # make sure each leaf exposes its J once so we do **not** call
            #    leaf.grad  inside every composite-level forward
            if not ('jac' in c):
                # (B, 1, P_leaf)
                c['jac'] = leaf.jacobian(c)
            leaf_caches.append(c)

        # ------------- composite-level cache --------------------------------
        return {
            'leaves': leaf_caches,
            'x':      x,
            'y':      y,
            # --- meta that JTJOperator expects ---
            'SegmentedModel': False,          # we look like a single block
            'S': 1,                           # one "segment”
            'Pseg': self.num_parameters(),    # ... containing all params
            'O':  self.O,                     # outputs per sample
            'f':  self.forward(x).detach(),
        }

    #  J v  -------------------------------------------------------------
    def jvp(self, cache, v, out_dim=None):
        vs     = self._split_dir(v)
        caches = cache['leaves']
        st     = []                              # left-to-right order
        # leaf index runs *forward* for postfix, *backward* for prefix
        step = 1 if self.notation == 'postfix' else -1
        li = 0 if self.notation == 'postfix' else len(self.leaf) - 1

        for tok in self._iter_tokens():
            if callable(tok):                            # combine two children
                (f2, jv2) = st.pop()
                (f1, jv1) = st.pop()
                st.append((
                    f1 * f2,
                    f2 * jv1 + f1 * jv2
                ))
                continue

            # ---------- leaf -------------------------------------------------
            jv_leaf = self.leaf[li].jvp(caches[li], vs[li], out_dim)

            if jv_leaf.ndim == 1:        # <<< ensure column shape B×1
                jv_leaf = jv_leaf.unsqueeze(1)

            st.append((caches[li]['f'], jv_leaf))
            li += step

        Jv = st[0][1]                    # B×1
        return Jv.squeeze(-1) if Jv.shape[-1] == 1 else Jv

    #  Jᵀ v  ------------------------------------------------------------
    def vjp(self, cache, v, out_dim=None):
        # optimiser sometimes calls with v=None just to learn parameter shapes
        if v is None:
            return torch.zeros(
                self.O, self.num_parameters(),
                dtype=cache['leaves'][0]['f'].dtype,
                device=self._device,
            )

        # make sure v has shape (B,O)
        if v.ndim == 1:
            v = v.unsqueeze(1)                  # [B,1]

        expr         = self.expr
        N            = len(expr)
        leaf_caches  = cache['leaves']
        n_leaves     = len(self.leaf)

        # ------------------------------------------------------------------
        # Pass 1 - forward sweep
        #  • build `value[idx]`  = forward value at node idx
        #  • build `left[idx]`, `right[idx]` child indices for operators
        #  • build `leaf_node_idx[pos]`  = node index where leaf *pos* sits
        # ------------------------------------------------------------------
        value   = [None] * N
        left    = [None] * N
        right   = [None] * N
        leaf_node_idx = [None] * n_leaves        # direct map

        stack   = []
        # leaf index runs *forward* for postfix, *backward* for prefix
        li   = 0 if self.notation == 'postfix' else len(self.leaf) - 1
        step = 1 if self.notation == 'postfix' else -1

        token_idx = (range(N) if self.notation == 'postfix' else reversed(range(N)))
        for idx in token_idx:
            tok = expr[idx]
            if callable(tok):                    # operator
                r_idx = stack.pop()
                l_idx = stack.pop()
                left[idx]  = l_idx
                right[idx] = r_idx
                value[idx] = tok(value[l_idx], value[r_idx])
            else:                                # operand  (column list)
                value[idx] = leaf_caches[li]['f']
                leaf_node_idx[li] = idx
                li += step
            stack.append(idx)

        root = stack.pop()                       # index of the root node

        # ------------------------------------------------------------------
        # Pass 2 - reverse sweep: propagate adjoints
        # ------------------------------------------------------------------
        adj = [None] * N
        adj[root] = v                            # seed with upstream vector

        idx_iter = range(N - 1, -1, -1) if self.notation == "postfix" else range(N)
        for idx in idx_iter:
            tok = expr[idx]
            bar = adj[idx]
            if bar is None or not callable(tok):
                continue
            l, r = left[idx], right[idx]
            if tok is torch.add:                 # ∂a = bar, ∂b = bar
                adj[l] = bar if adj[l] is None else adj[l] + bar
                adj[r] = bar if adj[r] is None else adj[r] + bar
            elif tok is torch.multiply:          # ∂a = b·bar, ∂b = a·bar
                adj_l = bar * value[r]
                adj_r = bar * value[l]
                adj[l] = adj_l if adj[l] is None else adj[l] + adj_l
                adj[r] = adj_r if adj[r] is None else adj[r] + adj_r

        # ------------------------------------------------------------------
        # Pass 3 - call each leaf-adaptor with its own adjoint, concatenate
        # ------------------------------------------------------------------
        outs = []
        for pos, leaf in enumerate(self.leaf):
            node_idx = leaf_node_idx[pos]        # O(1) lookup
            a        = adj[node_idx]             # guaranteed non-None
            outs.append(leaf.vjp(leaf_caches[pos], a, out_dim))

        return torch.cat(outs, dim=-1)           # OSTP order

    def _leaf_jacobian(self, cache_leaf, leaf_idx):
        J_loc = cache_leaf['jac']                      # (B,1,P_leaf)
        B, O, _ = J_loc.shape

        J = J_loc.new_zeros(B, O, self._total_params)

        s = self._slice[leaf_idx]                     # a *slice* object
        J[..., s] = J_loc                             # scatter in one line
        return J, cache_leaf['f']

    def jacobian(self, cache):
        stack = []

        step      = 1 if self.notation == 'postfix' else -1
        leaf_idx  = 0 if self.notation == 'postfix' else len(self.leaf) - 1
        tokens    = self.expr if self.notation == 'postfix' else reversed(self.expr)

        for tok in tokens:
            if callable(tok):                          # operator
                (v2, J2), (v1, J1) = stack.pop(), stack.pop()
                if tok is torch.add:
                    stack.append((v1+v2, J1+J2))
                else:                                  # multiply
                    v1e, v2e = v1.unsqueeze(-1), v2.unsqueeze(-1)
                    stack.append((v1*v2, v2e*J1 + v1e*J2))
                continue

            # -------- leaf ----------------------------------------------------
            cache_leaf = cache['leaves'][leaf_idx]
            J_leaf, v_leaf = self._leaf_jacobian(cache_leaf, leaf_idx)
            stack.append((v_leaf, J_leaf))

            leaf_idx += step                            # advance cursor

        return stack[0][1]                              # (B,O,P)

    #  diagonal of JᵀJ  -------------------------------------------------
    def _leaf_diag_sq(self, cache_leaf, leaf_idx):
        """
        Return
            * v_leaf   (B, O)   forward value of the leaf
            * d_leaf   (B, P_tot)  per-sample squared norms in global layout
        """
        # value --------------------------------------------------------------
        v_leaf = cache_leaf['f']                       # (B,O)

        # squared column-norms  Σ_o  J²  (still sample-wise)
        J_leaf = cache_leaf['jac']                     # (B,O,P_leaf)
        d_local = J_leaf.square().sum(1)               # (B,P_leaf)

        # scatter into the global P-vector once
        Ptot   = self._total_params
        d_leaf = J_leaf.new_zeros(J_leaf.size(0), Ptot)     # (B,P_tot)

        s = self._slice[leaf_idx]                      # slice object
        d_leaf[:, s] = d_local                         # in-place scatter
        return v_leaf, d_leaf

    def diag(self, cache, out_dim=None):
        """
        Exact diagonal of JᵀJ using propagation of per-sample squared norms.
        Complexity: O(B·P) additions/mults, *no* (B·P) tensor allocation.
        """
        tokens   = self.expr if self.notation == 'postfix' else reversed(self.expr)
        step     = 1 if self.notation == 'postfix' else -1
        leaf_idx = 0 if self.notation == 'postfix' else len(self.leaf) - 1

        stack = []                                      # holds (value, diag_sq)

        for tok in tokens:
            if callable(tok):                           # operator node
                (v2, d2), (v1, d1) = stack.pop(), stack.pop()

                if tok is torch.add:
                    v = v1 + v2
                    d = d1 + d2                         # element-wise

                else:                                   # multiply
                    s1 = (v2.square()).sum(-1, keepdim=True)  # (B,1)
                    s2 = (v1.square()).sum(-1, keepdim=True)
                    v  = v1 * v2
                    d  = s1 * d1 + s2 * d2              # broadcast over columns

                stack.append((v, d))
                continue

            # ------------------- leaf -----------------------------------------
            cache_leaf = cache['leaves'][leaf_idx]
            stack.append(self._leaf_diag_sq(cache_leaf, leaf_idx))
            leaf_idx += step

        # final diag = Σ_b  d_sq(b, :)
        diag_sq = stack[0][1].sum(0)                    # (P,)

        if out_dim is not None:                         # single output requested
            # We stored Σ_o inside the squared norms already, so nothing to slice.
            return diag_sq

        return diag_sq

    #  explicit JᵀJ  ----------------------------------------------------
    def dense(self, cache, out_dim=None):
        # J : (B,O,P)
        J = self.jacobian(cache)

        if out_dim is not None:                 # single output
            J = J[:, out_dim]                   # (B,P)
        else:                                   # all outputs - flatten B·O
            J = J.reshape(-1, J.size(-1))       # (B·O, P)

        return J.t().matmul(J)                  # (P,P)   *** NO unsqueeze ***

    #  required by optimiser -------------------------------
    def num_parameters(self): return self._total_params

    def named_parameters(self,*a,**k):
        for i,leaf in enumerate(self.leaf):
            for n,p in leaf.named_parameters(*a,**k):
                yield f"leaf{i}.{n}", p

    # ------------------------------------------------------------------
    #  optimiser callback  - slice-and-forward to each leaf ------------
    # ------------------------------------------------------------------
    def pre_block_hook(self, p_vec, *, a_idx=None, b_idx=None, c_idx=None, K_idx=None):
        """
        Split the optimiser's (possibly partial) `p_vec` and the three index
        arrays into per-leaf pieces, and forward the call **only** when a
        leaf owns at least one active parameter in this block.
        """
        offset = 0
        for leaf in self.leaf:
            P_leaf = leaf.num_parameters()
            if P_leaf == 0:
                continue

            # -------- slice of p_vec that belongs to this leaf ---------------
            p_leaf = p_vec[offset:offset + P_leaf]

            # -------- convert global indices -> local indices -----------------
            def _subset(idxs):
                if idxs is None:
                    return None
                mask = (idxs >= offset) & (idxs < offset + P_leaf)
                if not mask.any():
                    return None                      # nothing from this block
                return idxs[mask] - offset           # local analytic order

            a_sub, b_sub, c_sub, K_sub = map(_subset, (a_idx, b_idx, c_idx, K_idx))

            # -------- forward only if something is actually active -----------
            if any(x is not None for x in (a_sub, b_sub, c_sub, K_sub)):
                leaf.pre_block_hook(p_leaf,
                                    a_idx=a_sub,
                                    b_idx=b_sub,
                                    c_idx=c_sub,
                                    K_idx=K_sub)

            offset += P_leaf

    def blocks(self, *_ , shuffle: bool = False, **__):
        """
        Yield exactly **one** dict that covers *all* parameters of the
        composite, with correct analytic->global mapping.

        * global_map     : contiguous slice of length P at *provider_offset*
        * analytic_map   : OSTP order obtained by concatenating the leaves'
                        analytic maps.
        * dimension_map  : concatenated if leaves provide one, else None
        """
        off = provider_offset[id(self)]          # composite's global start
        P   = self._total_params
        dev = self._device

        # -------- build analytic_map & optional dimension_map -------------
        ana_parts, glob_parts, dim_parts = [], [], []
        cursor = 0
        for leaf in self.leaf:
            # --------------------------------------------------------------
            # 1) register the leaf's offset right away - BEFORE we create
            #    the generator returned by leaf.blocks()
            # --------------------------------------------------------------
            provider_offset[id(leaf)] = off + cursor      # register first

            #
            # --------------------------------------------------------------
            # 2) iterate over *all* blocks provided by the leaf
            # --------------------------------------------------------------
            for blk_leaf in leaf.blocks():
                ana = blk_leaf['analytic_map']
                if isinstance(ana, slice):
                    ana = torch.arange(ana.start, ana.stop, device=dev)
                ana_parts.append(ana)

                gmap = blk_leaf['global_map']
                if isinstance(gmap, slice):
                    gmap = torch.arange(gmap.start, gmap.stop, device=dev)
                glob_parts.append(gmap)

                dmap = blk_leaf.get('dimension_map')
                if dmap is not None:
                    dim_parts.append(dmap)

                cursor += ana.numel()                 # advance cursor

        assert cursor == P, "block construction mismatch"

        analytic_map  = torch.cat(ana_parts)
        global_map    = torch.cat(glob_parts)
        dimension_map = (torch.cat(dim_parts) if dim_parts else None)

        yield dict(
            segments       = None,
            global_map     = global_map,
            analytic_map   = analytic_map,
            dimension_map  = dimension_map,
            a_fit_indices  = None,
            b_fit_indices  = None,
            c_fit_indices  = None,
            K_fit_indices  = None,
            weight         = 1.0,
        )

    def linear_refinement(self, residual_modules, device, lam_LM, ridge_val=1e-5):
        """
        Delegate the call to the leaf that is *evaluated last* in the expression
        (i.e. the linear layer that sits closest to the data).

        Returns
        -------
        idx, new_vals : as produced by the delegated leaf, or (None, None) if no suitable leaf is found.
        """
        if not self.leaf:            # nothing to refine
            return None, None

        # Which leaf is evaluated last depends on the notation:
        leaf_idx = -1 if self.notation == "postfix" else 0
        leaf = self.leaf[leaf_idx]

        # Guard against leaves that do not implement `linear_refinement`
        if not hasattr(leaf, "linear_refinement"):
            return None, None

        # Pass the result back to the optimiser
        return leaf.linear_refinement(
            residual_modules, device, lam_LM, ridge_val=ridge_val
        )

class VarProAdaptor(LAProvider):
    """
    Wraps a *non-linear* network g(·;θ) whose output dim = `n_out`
    and eliminates a linear head  ŷ = [g(x;θ), 1] · beta
    (or without the bias term).

    Analytically provides residuals, vjp, jvp, diag, dense.
    """

    def __init__(self, seg_adaptor, *, bias=True, lambda_reg=0.):
        super().__init__()                                 # register as Module
        self.base   = seg_adaptor       # SegmentedAdaptor | AutogradAdaptor
        self.bias   = bias
        self.lam  = lambda_reg          # scalar OR callable(H_raw)->scalar

    def _P_loc(self, cache):
        return cache['S'] * cache['Pseg']

    # -------- helper: current λ --------------------------------------- #
    def _current_lam(self, H_raw):
        return self.lam(H_raw) if callable(self.lam) else self.lam

    # ------------------------------------------------------------------
    # delegation for parameters/buffers
    # ------------------------------------------------------------------
    named_parameters = lambda self,*a,**k: self.base.named_parameters(*a,**k)
    named_buffers    = lambda self,*a,**k: self.base.named_buffers   (*a,**k)
    num_parameters   = lambda self        : self.base.num_parameters()

    # -------- helper: design matrix ----------------------------------- #
    def _design(self, f):                       # f ≡ g(x;θ)  [B,n_out]
        if self.bias:
            ones = torch.ones(f.size(0), 1, device=f.device, dtype=f.dtype)
            return torch.cat([f, ones], 1)      # [B, n_out+1]
        return f

    # ------------------------------------------------------------------ #
    # cache (built once per LM step)                                     #
    # ------------------------------------------------------------------ #
    def build_cache(self, data, **kw):
        cache = self.base.build_cache(data, **kw)       # adds f, x, y
        X     = self._design(cache['f'])                # (B,p)

        H_raw = X.T @ X                                 # (p,p)
        lam   = self._current_lam(H_raw)
        H     = H_raw if lam == 0 else H_raw + lam*torch.diag(torch.diag(H_raw))

        beta  = torch.linalg.solve(H, X.T @ cache['y'])
        y_hat = X @ beta

        cache.update({'X': X, 'beta': beta, 'y_hat': y_hat,
                    'r': cache['y'] - y_hat, 'H': H,
                    'H_raw': H_raw, 'lam': lam})
        return cache

    # ------------------------------------------------------------------
    # residuals (matrix-free path) - must accept the extra placeholder
    # ------------------------------------------------------------------
    def residuals(self, cache, data_unused=None, *, track_grad=False):
        r = cache['r']
        return r if track_grad else r.detach()

    # ------------------------------------------------------------------
    # residuals_lm  (explicit-JTJ path, same signature as LossAdaptor)
    # ------------------------------------------------------------------
    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        """
        Called only by ExplicitJTJ fallback.  `model_fn(x)` already uses the
        correct parameters, so we can rebuild r on the fly.
        """
        x, y = data
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            X = self._design(f)
            H_raw = X.T @ X
            lam   = self._current_lam(H_raw)
            H     = H_raw if lam == 0 else H_raw + lam*torch.diag(torch.diag(H_raw))
            beta  = torch.linalg.solve(H, X.T @ y)
            y_hat = X @ beta
            r     = y - y_hat
        return r if track_grad else r.detach()

    # ------------------------------------------------------------------ #
    # analytic J · v  (includes dλ term)                                 #
    # ------------------------------------------------------------------ #
    def jvp(self, cache, v, out_dim=None):
        P_loc   = cache['S'] * cache['Pseg']
        n_out   = cache['O']                
        P_full  = P_loc * n_out             

        # ------------------------------------------------------------
        # 1.  Make sure v is the full OSTP-length vector *once*.
        # ------------------------------------------------------------
        if v.numel() == P_full:
            v_full = v                             # already padded
        else:                                      # length 450 -> pad
            v_full = v.new_zeros(P_full)
            if out_dim is None:                    # replicate into all slices
                for k in range(n_out):
                    v_full[k*P_loc:(k+1)*P_loc] = v
            else:                                  # single-output call
                v_full[out_dim*P_loc:(out_dim+1)*P_loc] = v

        # ------------------------------------------------------------
        # 2.  Proceed exactly as before
        # ------------------------------------------------------------
        # base.jvp returns the residual form  (−∂f/∂p)·v
        # Flip the sign once so that Jfv =  +∂f/∂p · v
        Jfv = -self.base.jvp(cache, v_full, None)
        if Jfv.dim() == 1:
            Jfv = Jfv.view_as(cache['f'])

        dX = torch.cat([Jfv,
                        Jfv.new_zeros(Jfv.size(0), 1)], 1) if self.bias else Jfv

        X, y, beta  = cache['X'], cache['y'], cache['beta']
        H_raw, H, lam = cache['H_raw'], cache['H'], cache['lam']

        dXTy   = dX.T @ y
        dH_raw = dX.T @ X + X.T @ dX

        # λ-term
        if callable(self.lam):
            H_req = H_raw.detach().clone().requires_grad_(True)
            with torch.enable_grad():
                lam_val = self.lam(H_req)
            grad_lam_H = torch.autograd.grad(lam_val, H_req,
                                             grad_outputs=torch.ones_like(lam_val))[0]
            dlam = (grad_lam_H * dH_raw).sum()
        else:
            dlam = 0.

        D   = torch.diag(torch.diag(H_raw))
        dH  = dH_raw + lam*torch.diag(torch.diag(dH_raw)) + dlam*D

        dBeta = torch.linalg.solve(H, dXTy - dH @ beta)
        Jy_v  = dX @ beta + X @ dBeta         # shape (B , Ny=1)

        # ----------------------------------------------------------------
        # Ignore out_dim: every call should see the same column vector.
        # ----------------------------------------------------------------
        # Residual r = y − ŷ  =>  J_r·v = −dŷ/dp·v
        return -Jy_v.squeeze(-1)               # always 1-D  (B,)

    # ------------------------------------------------------------------ #
    # analytic Jᵀ · w  (formula λ-consistent)                            #
    # ------------------------------------------------------------------ #
    def vjp(self, cache, w, out_dim=None):
        if out_dim is not None and w.dim() > 1: w = w[..., out_dim]
        if w.dim() == 1: w = w.unsqueeze(1)

        X, beta, r   = cache['X'], cache['beta'], cache['r']
        H_raw, H, lam = cache['H_raw'], cache['H'], cache['lam']
        p, n_y       = beta.shape
        n_out        = p-1 if self.bias else p

        w_expand = w @ (beta[:-1] if self.bias else beta).T
        g1 = self.base.vjp(cache, w_expand)

        z = X.T @ w
        u = torch.linalg.solve(H.T, z)
        coeff = r @ u.T - (X @ u) @ beta.T
        if self.bias: coeff = coeff[:, :n_out]
        g2 = self.base.vjp(cache, coeff)

        # ── extra λ-term (only if λ is callable) ─────────────────────────
        if callable(self.lam):
            D   = torch.diag(torch.diag(H_raw))
            tmp = X @ torch.linalg.solve(H, D @ beta)   # (B,n_y)
            s   = -(w * tmp).sum()                      # scalar

            # turn gradient tracking ON just for this block
            with torch.enable_grad():
                f      = cache['f'].detach().requires_grad_(True)
                X_tmp  = self._design(f)
                H_tmp  = X_tmp.T @ X_tmp
                lam_tmp= self.lam(H_tmp)
                grad_f = torch.autograd.grad(lam_tmp, f, retain_graph=False)[0]

            g3 = self.base.vjp(cache, s * grad_f.detach())
            return g1 + g2 + g3

        return g1 + g2

    # ----- diag / dense ----------------------------------------------
    # reuse Explicit/MF JTJ on top of vjp+jvp:
    def diag(self, cache, out_dim=None):
        P = self._P_loc(cache)              # 450, not 1350
        eye = torch.eye(P, device=cache['x'].device, dtype=cache['x'].dtype)
        return torch.stack([(self.jvp(cache, eye[i], out_dim)**2).sum()
                            for i in range(P)])

    def dense(self, cache, out_dim=None):
        P = self._P_loc(cache)
        eye = torch.eye(P, device=cache['x'].device, dtype=cache['x'].dtype)
        cols = [self.jvp(cache, eye[i], out_dim).reshape(-1) for i in range(P)]
        J = torch.stack(cols, 1)            # (R , P)
        return J.T @ J
    
    # ---------- how many non-linear parameters does this adaptor own? ------
    def num_parameters(self):
        return self.base.num_parameters()          # just delegate

    # ---------- expose parameter blocks to the optimiser ------------------
    def blocks(self, block_size=None, shuffle=False):
        # keep the provider_offset mapping consistent
        if id(self) in provider_offset and id(self.base) not in provider_offset:
            provider_offset[id(self.base)] = provider_offset[id(self)]

        # forward the underlying blocks but force dim_map = -1 (all-outputs)
        for blk in self.base.blocks(block_size, shuffle):
            dm = blk.get("dimension_map")
            if dm is not None:                         # None -> already coupled
                blk["dimension_map"] = dm.new_full(dm.shape, -1)
            yield blk

class LeapfrogStepAdaptor(torch.nn.Module, LAProvider):
    def __init__(self, pot: SegmentedAdaptor, h: float, *, trainable=True):
        super().__init__()
        
        self.pot, self.h = pot, h
        self.trainable = trainable

    # parameter interface
    def num_parameters(self):          return self.pot.num_parameters() if self.trainable else 0
    def parameters(self, *a, **k):     return self.pot.parameters(*a, **k) if self.trainable else ()
    def blocks(self,*a,**k):           yield from self.pot.blocks(*a, **k) if self.trainable else ()

    def named_parameters(self, *args, **kwargs):
        for n, p in self.pot.named_parameters(*args, **kwargs):
            yield "pot." + n, p          # now the full path is pot.model. ...

    def named_buffers(self, *args, **kwargs):
        for n, b in self.pot.named_buffers(*args, **kwargs):
            yield "pot." + n, b

    # ----- helpers ----------------------------------------------------
    def _acc(self, cache_or_x):                 # −∇Φ, returns (B,2)
        return -self.pot.grad(cache_or_x).squeeze(1)

    def _jac_param_acc(self, pot_cache):
        """
        Exact per-sample ∂a/∂θ     -  shape (B, 2, P)
        """
        x  = pot_cache['x']                       # (B,2)
        bm = self.pot.base_model                  # underlying G_Model

        segments = self.pot.segments
        if segments is None:                      # default: all segments
            segments = torch.arange(
                bm.num_segments, device=x.device, dtype=torch.long)

        # (B, 1, Nx=2, P)  - gradient of Φ wrt x and θ, in OSTP order
        dgrad = bm.grad_analytic_jacobian(x, segments).squeeze(1)  # (B,2,P)

        return -dgrad    # a = −∇Φ
    
    def _hessian_x(self, cache):
        # exact ∂a/∂x (includes off-diagonal terms)
        return -self.pot.grad_grad(cache).squeeze(1)    # shape (B,2,2)
    
    # ----- forward ----------------------------------------------------
    def forward(self, z):
        x, v = z[...,:2], z[...,2:]
        a0   = self._acc(x)                       # (B,2)
        v_h  = v + 0.5*self.h*a0
        x_n  = x + self.h*v_h
        a1   = self._acc(x_n)
        v_n  = v_h + 0.5*self.h*a1
        return torch.cat((x_n, v_n), -1)

    # ----- cache ------------------------------------------------------
    def build_cache(self, data, **kw):
        z, _ = data
        x, v = z[...,:2], z[...,2:]

        B = x.shape[0]
        y_dummy = torch.zeros(B, 1, dtype=x.dtype, device=x.device)

        # ---------- 1st force eval -----------------------------------
        c0 = self.pot.build_cache((x, y_dummy), **kw)

        # • gradient −∇Φ -------------------------------------------------
        if 'grad' not in c0:                              # not cached yet
            c0['grad'] = self.pot.grad(c0)                # (B,1,2)
        a0 = -c0['grad'].squeeze(1)                       # (B,2)

        # • Hessian ∂a/∂x -----------------------------------------------
        if 'grad_grad' not in c0:
            c0['grad_grad'] = self.pot.grad_grad(c0)      # (B,1,2,2)
        A0 = -c0['grad_grad'].squeeze(1)                  # (B,2,2)

        if self.trainable:                                # param-Jacobian once
            J0 = self._jac_param_acc(c0)                  # (B,2,P)

        v_h = v + 0.5 * self.h * a0
        x_n = x + self.h * v_h

        # ---------- 2nd force eval -----------------------------------
        c1 = self.pot.build_cache((x_n, y_dummy), **kw)

        if 'grad' not in c1:
            c1['grad'] = self.pot.grad(c1)
        a1 = -c1['grad'].squeeze(1)

        if 'grad_grad' not in c1:
            c1['grad_grad'] = self.pot.grad_grad(c1)
        A1 = -c1['grad_grad'].squeeze(1)

        if self.trainable:
            J1 = self._jac_param_acc(c1)                  # (B,2,P)

        # ------------------------------------------------------------
        # 2.  parameter Jacobian ∂z'/∂θ  (B,4,P)
        # -----------------------------------------------------------
        h2   = 0.5 * self.h
        if self.trainable:
            # --- position rows ------------------------------------------------
            Jpos   = (self.h * h2) * J0               # (B,2,P)

            # --- total derivative of a₁ wrt θ  (chain rule) -------------------
            J1_tot = J1 + torch.einsum('bij,bjp->bip', A1, Jpos)  # (B,2,P)

            # --- velocity rows -------------------------------------------------
            Jvel = h2 * (J0 + J1_tot)                 # (B,2,P)

            # --- assemble parameter block  (B,4,P) ----------------------------
            Jpar = torch.cat((Jpos, Jvel), 1)
        else:
            Jpar = z.new_empty(B, 4, 0)        
        # ----------  add to cache so Sequential adaptor finds it  ----------
        cache = dict(
            x=z,
            f=torch.cat((x_n, v_h + 0.5*self.h*a1), -1),
            v_half=v_h,
            pot0=c0, pot1=c1,
            O=4, S=1, Pseg=self.num_parameters(),
            jac=Jpar,          # ∂z'/∂θ
            J0=J0 if self.trainable else None,
            J1=J1 if self.trainable else None,
            H0=A0,  H1=A1     # store Hessians for reuse
        )
        return cache

    # ----- analytic ∂z'/∂z  (unchanged from earlier fix) ---------------
    def _state_jac(self, c):
        h, A0, A1 = self.h, c['H0'], c['H1']
        B = A0.shape[0]
        I = torch.eye(2, dtype=A0.dtype, device=A0.device).expand(B,2,2)
        dx_dx = I + 0.5*h*h*A0
        dx_dv = h*I
        dv_dx = 0.5*h*(A0 + A1 @ dx_dx)
        dv_dv = I + 0.5*h*h*A1
        return torch.cat((torch.cat((dx_dx, dx_dv),-1),
                          torch.cat((dv_dx, dv_dv),-1)), -2)

    def grad(self, c, *, out_dim=None):
        J = self._state_jac(c)              # (B , 4 , I)
        if out_dim is None:
            return J                        # (B , 4 , I)
        col = J[:, out_dim:out_dim+1]       # (B , 1 , I)   KEEP axis
        assert col.dim() == 3, col.shape
        return col

    # ----- analytic ∂z'/∂θ --------------------------------------------
    def _jacobian(self, c, *, out_dim=None):
        h2 = 0.5 * self.h
        J0 = c['J0'];   J1 = c['J1'];   A1 = c['H1']

        # --- position rows:  ∂x₁/∂θ = (h²/2) * ∂a₀/∂θ --------------------
        # This is correct as-is.
        Jpos = (self.h * h2) * J0                     # (B,2,P)

        # --- velocity rows: ∂v₁/∂θ = (h/2) * (∂a₀/∂θ + d(a₁)/dθ) ----------
        # FIX: Calculate the total derivative of a₁ w.r.t θ using the chain rule.
        # d(a₁)/dθ = (∂a/∂θ)|_{x₁} + (∂a/∂x)|_{x₁} * (∂x₁/∂θ)
        J1_total = J1 + torch.einsum('bij, bjp -> bip', A1, Jpos) # (B,2,P)
        Jvel = h2 * (J0 + J1_total)                   # (B,2,P)

        # --- combine and apply residual sign convention --------------------
        J = torch.cat((Jpos, Jvel), dim=1)           # (B,4,P)

        J = -J  # Sign flip for residual convention (J_r = -J_f)
        
        if out_dim is None:
            return J
        # keep the middle "output” axis so the shape is (B, 1, P)
        return J[:, out_dim:out_dim+1]

    def jvp(self, cache, v, *, out_dim=None):
        """
        Analytic JVP for one leap-frog stage.

        Accepts search directions `v` of shape
            • (P,)          - parameter-space probe
            • (B,I)         - one state-space vector per batch item
            • (B,I,K)       - K state vectors per batch item (*includes*
                            the optimiser's identity block with K = O)
        and returns                      (B,O)   or   (B,O,K)
        depending on `v`.
        """
        P = self.num_parameters()   # trainable parameters in this stage
        I = 4                       # state dimension   (x,y,vx,vy)

        # ---------- parameter-space direction --------------------------------
        if v.ndim == 1 and v.numel() == P:
            Jθ = self._jacobian(cache, out_dim=out_dim)   # (B,O,P) or (B,1,P)
            return (Jθ @ v).squeeze(-1)       # mat-vec   -> (B,O) or (B,1)->(B,)  sign flip to match Jacobian residual definition

        # ---------- state-space directions -----------------------------------
        Jx = self.grad(cache, out_dim=out_dim)             # (B,O,I) or (B,1,I)

        if v.ndim == 2 and v.shape[1] == I:                # (B,I)
            return -torch.einsum('boi,bi->bo', Jx, v)      # (B,O) or (B,1)       sign flip because of residual convention

        if v.ndim == 3 and v.shape[1] == I:                # (B,I,K)  — generic
            return -torch.einsum('boi,bik->bok', Jx, v)    # (B,O,K) or (B,1,K)   sign flip because of residual convention

        raise ValueError(f"jvp: unexpected v.shape {v.shape}")

    def vjp(self, cache, w, *, out_dim=None):
        J = self._jacobian(cache, out_dim=out_dim)

        if out_dim is not None:
            w = w if w.ndim == 2 else w.unsqueeze(1)  # (B , 1)
        assert J.dim() == 3, ("J wrong rank", J.shape)
        assert w.dim() == 2,  ("w wrong rank", w.shape)

        if out_dim is None:                             # w : (B,O)
            # keep the output axis (O) intact
            g = torch.einsum('bo,bop->op', w, J)        # (O,P)
            return g                                   # **(O,P)**    sign flip because of residual convention
        else:                                           # single column
            # w : (B,) or (B,1)  ->  ensure (B,1)
            if w.ndim == 1: w = w.unsqueeze(1)          # (B,1)
            g = torch.einsum('bo,bop->p', w, J)         # (P,)
            return g.unsqueeze(0)                      # **(1,P)**    sign flip because of residual convention

    def diag(self, c, out_dim=None):
        J = self._jacobian(c, out_dim)
        return (J.reshape(-1, J.size(-1)).square()).sum(0, keepdim=True)

