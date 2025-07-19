import torch, math
from typing import Protocol, Tuple
import nestynet
from nestynet.adaptors.adaptor_utils import _infer_device
from nestynet.optimizer.registry import provider_offset

class LAProvider(Protocol):
    """Interface for linear algebra providers to the LM optimizer."""
    def residuals(self, params, batch, track_grad=False) -> torch.Tensor: ...
    def grad(self, x) -> torch.Tensor: ...
    def vjp(self, cache, v, out_dim=None) -> torch.Tensor: ...      # optional
    def jvp(self, cache, v, out_dim=None) -> torch.Tensor: ...      # optional
    def diag(self, cache, out_dim=None)   -> torch.Tensor: ...      # optional
    def dense(self, cache, out_dim=None)  -> torch.Tensor: ...      # optional
    def pre_block_hook(self, p_vec: torch.Tensor, *, a_idx=None, b_idx=None, c_idx=None, K_idx=None) -> None: ...
    def blocks(self,
            block_size: int | None = None,   # None => provider chooses
            shuffle: bool = False):
        """
        Yield dictionaries that describe parameter blocks.

        *If `block_size` is None, the provider should choose an internally
        sensible value (e.g. its own `default_block_size_target`).*
        """
        yield dict(segments=None,
                   global_map=slice(None),
                   analytic_map=slice(None),
                   dimension_map=None)

class SegmentedAdaptor(torch.nn.Module, LAProvider):
    """
    --------------------------------------------------------------
    Parameter-ordering conventions for *all* SegmentedAdaptor APIs
    --------------------------------------------------------------

    Vector arguments / results
    ==========================
    * Every routine exposed directly here jvp, vjp, diag, dense
    expects its *input* vectors *and returns its *output* in OSTP order.
    """
    def __init__(self, model: nestynet.nets.Segmented_Base_Model, *, segments=None,
                 block_size_target: int | None = None,
                 shuffle_parameters: bool = False,
                 shuffle_frequency: int = 1,
                 force_autograd: bool = False):
        torch.nn.Module.__init__(self)
        LAProvider.__init__(self)
        self.model     = model
        # look for .model_attr_name, fall back to model itself
        self.base_model = getattr(model, getattr(model, "model_attr_name", ""), model)
        self.segments  = segments
        # pre-compute a safe device once
        self._device  = _infer_device(model, model.device)
        self._block_size_target = block_size_target
        self.shuffle_parameters = shuffle_parameters
        self.shuffle_frequency  = shuffle_frequency
        self.force_autograd     = force_autograd

        self._last_shuffled_all_segments: torch.Tensor | None = None
        self._last_epoch_prepared: int | None = None

    def pre_block_hook(self, p_vec, *, a_idx=None, b_idx=None, c_idx=None, K_idx=None):
        """
        Update internal segment state for the current block.
        Ensure the base model has the right nn.Parameter slices active.
        If the optimiser passes None (happens when this provider's block is
        skipped in the current iteration), rebuild the slices from self.segments.
        """
        assert p_vec.numel() == self.num_parameters(), \
        f"wrong slice length for {self}: got {p_vec.numel()} need {self.num_parameters()}"

        if a_idx is None or b_idx is None or K_idx is None:
            segs = self._active_segments()            # helper returns global ids
            a_idx, b_idx, c_idx, K_idx, *_ = \
                self.base_model.block_indices_for_segments(
                    segs.min().item(), segs.max().item() + 1, segments = segs)
            
        # single source-of-truth for which slices should be trainable:
        self._current_indices = (a_idx, b_idx, c_idx, K_idx)                  
        # print(f"SA pre_block_hook: segments {self.segments} ") # TODO: remove
        # print(f"SA pre_block_hook: a,b,K {a_idx}, {b_idx}, {K_idx}") # TODO: remove

        self.base_model.set_fitting_parameters(a_idx, b_idx, c_idx, K_idx)    # tell the base_model which subset of parameters are active

    # ---- torch API proxies -------------------------------------------
    def named_parameters(self, *args, **kwargs):
        for name, p in self.model.named_parameters(*args, **kwargs):
            yield "model." + name, p        # ‘model' is the registered sub-module

    def named_buffers(self, *args, **kwargs):
        for name, b in self.model.named_buffers(*args, **kwargs):
            yield "model." + name, b
    # -------------------------------------------------------------------

    def num_parameters(self) -> int:
        base = self.base_model            # G_Model / P_Model ...
        seg_size     = base.seg_size      # a+b+K *for one segment*
        num_segments = base.num_segments
        return int(seg_size * num_segments)
    
    def num_parameters_active(self) -> int:
        base = self.base_model            # G_Model / P_Model ...
        seg_size     = base.seg_size      # a+b+c+K *for one segment*
        return int(seg_size * self._active_segments().numel())
    
    def _active_segments(self) -> torch.Tensor:
        """
        Return the *global* segment indices that this adaptor currently exposes.
        """
        if self.segments is None:
            n = self.base_model.num_segments
            return torch.arange(n, device=self._device, dtype=torch.long)
        return self.segments          # already a LongTensor on the right device

    def build_cache(self, data, **kw):
        # --------------------------------------------------------
        # decide which segments to use
        seg_arg  = kw.get("segments", None)
        if seg_arg is None:                     # allow None
            seg_arg = self.segments             # may still be None
        if seg_arg is None:
            # For a segmented provider, 'segments is None' means "all active segments"
            # so default to “all segments” of the wrapped model.
            # This should only be invoked when checking for overlapping parameters, 
            # so it should not alter the actual segmented model calculation.
            seg_arg = torch.arange(
                getattr(self.model, self.model.model_attr_name).num_segments,
                device=self._device, dtype=torch.long)

        # seg_arg is now a tensor of indices
        x, y   = data
        cache  = getattr(self.model, self.model.model_attr_name)\
                 .build_forward_cache((x, y), seg_arg)
        cache["x"], cache["y"] = x, y
        return cache
    
    # special helper for dense JᵀJ construction in e.g. SequentialSegmentedAdaptor
    def _get_jacobian(self, cache_leaf, out_dim=None):
        key = f"jacobian_{out_dim}"
        if key in cache_leaf:
            return cache_leaf[key]

        # small analytic block
        J_small = self.jacobian(
            cache_leaf, out_dim=out_dim
        )                                              # (B,O,Psm)  or (B,1,Psm)

        if out_dim is not None:                       # single-output slice
            cache_leaf[key] = J_small
            return J_small

        # pad to global OSTP
        B, O, Psm = J_small.shape                     # Psm = S·Pseg
        P_full    = O * Psm
        J_big     = J_small.new_zeros(B, O, P_full)
        for o in range(O):
            start = o * Psm
            J_big[:, o, start:start + Psm] = J_small[:, o]

        cache_leaf[key] = J_big                      # (B,O,O·S·Pseg)
        return J_big
    
    # ------------------------------------------------------------------
    # forward, residuals, and gradients
    # ------------------------------------------------------------------
    def forward(self, x, *a, **k):
        return self.model(x, *a, **k)
    
    def residuals(self, cache, data, track_grad=False):
        x, y = cache['x'], cache['y']
        with torch.set_grad_enabled(track_grad):
            try:                                       # models that need y (VarPro inside)
                f = self.model(x, y=y)
            except TypeError:                          # pure-basis models
                f = self.model(x)
            r = y - f                                  # LS residual
        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, track_grad=False):
        x, y = data
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)            # LS default
        return r if track_grad else r.detach()

    def _as_tensor(self, cache_or_x):
        if isinstance(cache_or_x, torch.Tensor):
            return cache_or_x
        if isinstance(cache_or_x, dict):
            return cache_or_x['x']
        raise TypeError("expect tensor or cache dict")

    def grad(self, cache_or_x, out_dim=None):
        x = self._as_tensor(cache_or_x)
        J = self.base_model.grad(x)                  # (B,O,Nx)
        return J[:, out_dim] if out_dim is not None else J

    def grad_grad(self, cache_or_x, out_dim=None):
        x  = self._as_tensor(cache_or_x)
        JJ  = self.base_model.grad_grad(x)             # (B,O,Nx) _or_ (B,O,Nx,Nx)
        return JJ[:, out_dim] if out_dim is not None else JJ

    # ------------------------------------------------------------------
    # linear algebra routes straight to the analytic code, switching sign 
    # because of our convention that J_r = -J_f
    # ------------------------------------------------------------------
    # J_r·v = −J_f·v 
    def jvp(self, cache, v, out_dim=None):
        jfv = getattr(self.model, self.model.model_attr_name).analytic_jvp_from_cache(cache, v, out_dim)
        return -jfv

    # J_rᵀ·w = −J_fᵀ·w
    def vjp(self, cache, v, out_dim=None, **kwargs):
        g = getattr(self.model, self.model.model_attr_name).analytic_vjp_from_cache(
                cache, v, out_dim=out_dim, **kwargs)
        return -g if g.dim() == 2 else -g.unsqueeze(0)

    # ------------------------------------------------------------------
    #  JᵀJ and diagonal (in OSTP order)
    # ------------------------------------------------------------------
    def dense(self, cache, out_dim=None):
        return getattr(self.model, self.model.model_attr_name).analytic_Hessian_from_cache(cache, out_dim)

    def diag(self, cache, out_dim=None):
        # underlying segmented provider (e.g. G_Model / P_Model etc.)
        provider = getattr(self.model, self.model.model_attr_name)

        # native diagonal implementation available -> just forward
        if hasattr(provider, "analytic_Hessian_diag_from_cache"):
            return provider.analytic_Hessian_diag_from_cache(cache, out_dim=out_dim)

        # otherwise recycle the dense block and pick its diagonal
        H = provider.analytic_Hessian_from_cache(cache, out_dim=out_dim)
        diag_H = H.diagonal(dim1=-2, dim2=-1)        # (O,P)
        return diag_H

    # return −J_f  ->  J = ∂r/∂p     (because of residual convention)
    def jacobian(self, cache, out_dim=None):
        Jf = self.base_model.analytic_jacobian_from_cache(cache, out_dim=out_dim)
        return -Jf

    def grad_jvp(self, cache, v, out_dim=None):
        grad_jfv = getattr(self.model, self.model.model_attr_name).grad_analytic_jvp_from_cache(cache, v, out_dim)
        return -grad_jfv

    def grad_vjp(self, cache, v, out_dim=None, **kwargs):
        kwargs.pop("out_dim", None)
        g = getattr(self.model, self.model.model_attr_name).grad_analytic_vjp_from_cache(
                cache, v, out_dim=out_dim, **kwargs)
        return -g if g.dim() == 2 else -g.unsqueeze(0)

    def blocks(self, block_size: int | None = None, shuffle: bool = False):
        """
        Yield parameter blocks *only* for the segments in `self._active_segments()`.
        Each block dict now contains the correct a/b/c/K index lists so the
        optimiser can pass them straight into `pre_block_hook`.
        """
        seg_all = self._active_segments().clone()        # global IDs, e.g. [0,1,2,3,4]
        if shuffle:
            seg_all = seg_all[torch.randperm(seg_all.numel(), device=self._device)]

        block_size = block_size or self._block_size_target or seg_all.numel() or 1

        base   = self.base_model
        offset = provider_offset[id(self)]

        for blk_start in range(0, seg_all.numel(), block_size):
            segs = seg_all[blk_start : blk_start + block_size]   # still global IDs

            # build slices for exactly these segments
            a_idx, b_idx, c_idx, K_idx, g_map, ana_map, dim_map = \
                base.block_indices_for_segments(
                        segs.min().item(),
                        segs.max().item() + 1,
                        segments = segs)

            yield dict(
                segments          = segs,
                global_map        = offset + g_map,
                analytic_map      = offset + ana_map,
                dimension_map     = dim_map,
                a_fit_indices     = a_idx,        #  ← names the optimiser expects
                b_fit_indices     = b_idx,
                c_fit_indices     = c_idx,
                K_fit_indices     = K_idx,
                weight            = 1.0,
            )

    def prepare_epoch(self, epoch: int, *, device: torch.device) -> None:
        """
        * optionally shuffle segment order
        * (re)build global_map / dimension_map for the chosen order
        """
        if self._last_epoch_prepared == epoch:         # already done
            return

        base = self.base_model        # convenience alias

        # segment order (may be absent on non-segmented models)
        if hasattr(base, "block_shuffle_segments"):
            if (epoch % self.shuffle_frequency == 0) or (self._last_shuffled_all_segments is None):
                seg_all = base.block_shuffle_segments(device, self.shuffle_parameters)
                self._last_shuffled_all_segments = seg_all
            else:
                seg_all = self._last_shuffled_all_segments
        else:           # not a segmented model -> one pseudo-segment
            seg_all = torch.arange(1, device=device) * 0   # length-0 tensor

        # make the shuffled ordering visible to .blocks(); (self._active_segments() returns self.segments)
        self.segments = seg_all

        # global map (only if method exists)
        if hasattr(base, "build_global_map_for_all_segments"):
            block_size = (self._block_size_target or seg_all.numel() or 1)
            base.build_global_map_for_all_segments(seg_all, block_size)
            # print(f"SegmentedAdaptor.prepare_epoch: {seg_all}") # TODO: remove

        self._last_epoch_prepared = epoch

    def linear_refinement(self, residual_modules, device, lam_LM, ridge_val=1e-5):
        """
        Solve for 'a', write it back into the model, and *tell the caller*
        which global-parameter indices were modified.

        Returns
        -------
        tuple(idx, new_vals)   where
            idx       : 1-D LongTensor with global (OSTP) indices of *this*
                        provider's parameters inside the optimiser vector.
            new_vals  : 1-D Tensor with the same length containing the
                        freshly solved parameter values in OSTP order.
        """
        O = self.base_model.Nout_size
        P = self.base_model.seg_width * self.base_model.num_segments
        STS = torch.zeros(O, P, P, device=device, dtype=self.base_model.dtype)
        STy = torch.zeros(O, P, 1, device=device, dtype=self.base_model.dtype)

        for mod in residual_modules:
            if mod.dataloader is None:
                continue
            for batch in mod.dataloader:
                x, y = mod.get_data_batch(batch, device)
                if not hasattr(self.base_model, "add_to_NormEqAccum_a"):
                    # No normal equation accumulation method for this module
                    return None, None
                else:
                    self.base_model.add_to_NormEqAccum_a(x, y, STS, STy)

        try:
            lam_ridge = max(ridge_val, lam_LM)
            STS_reg = STS + lam_ridge * torch.eye(STS.size(-1), device=STS.device, dtype=STS.dtype)  # regularisation
            a_new = torch.linalg.solve(STS_reg, STy).squeeze(-1)
        except RuntimeError:
            return None, None                                     # singular so skip

        a_new_flat = a_new.flatten()                        # (O·P,)

        O  = self.base_model.Nout_size       # number of outputs
        S  = self.base_model.num_segments
        W  = self.base_model.seg_width

        idx_multi = []
        for o in range(O):
            for p in range(W):
                for s in range(S):
                    idx = o*W + s*W*O + p
                    idx_multi.append(idx)

        perm = torch.tensor(idx_multi, device=device, dtype=torch.long)

        return perm, a_new_flat

class AutogradAdaptor(torch.nn.Module, LAProvider):
    def __init__(self, net: torch.nn.Module):
        super().__init__()
        LAProvider.__init__(self)

        # register the wrapped network so its parameters live at "model.*"
        self.model = net

        # Cache an ordered list of parameter tensors so that the mapping
        # vec <-> pytree is deterministic.
        self._param_tup = tuple(self.model.parameters())
        self._P_total   = sum(p.numel() for p in self._param_tup)

        def _grad_fn(z: torch.Tensor) -> torch.Tensor:
            with torch.enable_grad():
                z = z.detach().requires_grad_(True)
                y = self.model(z)
                B, O_out = y.shape
                O_mid    = z.shape[1]
                J = z.new_zeros(B, O_out, O_mid)
                for o in range(O_out):
                    g = torch.autograd.grad(y[:, o].sum(), z, retain_graph=(o + 1 < O_out))[0]
                    J[:, o, :] = g
            return J

        # register as a bound method on the *instance* of the model
        setattr(self.model, "grad", _grad_fn)

    def pre_block_hook(self, p_vec, *, a_idx=None, b_idx=None, c_idx=None, K_idx=None):
        pass
    
    def num_parameters(self):
        return sum(p.numel() for _, p in self.named_parameters())

    # ------------------------------------------------------------------
    # forward - just run the wrapped network g(x;θ)
    # ------------------------------------------------------------------
    def forward(self, *args, **kwargs):
        """
        Return g(x;θ).

        Keeps AutogradAdaptor compatible with nn.Module so higher-level
        utilities such as torch.func.functional_call can treat the whole
        adaptor chain like a regular network.
        """
        return self.model(*args, **kwargs)
    
    # ----------------------------------------------------------------------
    # helpers to flatten / un-flatten a parameter PyTree -------------------
    # ----------------------------------------------------------------------
    def _tree_to_vec(self, params_ordered):
        """tuple[Tensor] -> (1D Tensor)  (keeps grad dtype / device)"""
        return torch.cat([p.reshape(-1) for p in params_ordered])

    def _vec_to_tree(self, vec, template_ordered):
        """(1D Tensor) -> tuple[Tensor] with the same shapes as template."""
        out, idx = [], 0
        for p in template_ordered:
            n = p.numel()
            out.append(vec[idx:idx+n].view_as(p))
            idx += n
        return tuple(out)

    # The forward cache ----------------------------------------------------
    def build_cache(self, data, **kw):
        x, y = data

        # 1) dummy call for shape-probing?
        if x is not None and x.numel() == 0:
            # figure out how many fitting parameters this net has
            Pseg = sum(p.numel() for _, p in self.model.named_parameters())
            # return a minimal cache with the required keys
            return {
                "SegmentedModel": False,
                "x": x, "y": y,
                "f": None, "r": None,
                "S": 1,            # non-segmented, so 1 block
                "Pseg": Pseg,      # total number of parameters
                "O": 1             # pretend one output dim
            }

        # 2) real batch: move to correct device/dtype **and enable grad now**
        param = next(self.model.parameters())
        x = x.to(device=param.device, dtype=param.dtype)
        y = y.to(device=param.device, dtype=param.dtype)
        if not x.requires_grad:
            # do this once, outside any functorch transform
            x = x.detach()                # make it a new leaf
            x.requires_grad_(True)

        # 3) normal forward + residual
        with torch.set_grad_enabled(True):
            f = self.model(x)
            r = y - f
            Pseg = sum(p.numel() for _, p in self.model.named_parameters())

        return {
            "SegmentedModel": False,
            "x": x, "y": y,
            "f": f, "r": r,
            "S": 1,
            "Pseg": Pseg,
            "O": r.shape[-1] if r is not None else 1
        }

    def residuals(self, cache, data, track_grad=False):          # used by make_operator
        return cache["r"]

    def residuals_lm(self, _p, model_fn, data, track_grad=False):
        x, y = data
        with torch.set_grad_enabled(track_grad):
            r = y - model_fn(x)
        return r if track_grad else r.detach()

    def grad(self, cache, out_dim=None):
        x = cache['x']
        # Outside vmap this is a no-op; inside vmap we never execute it
        if not x.requires_grad:
            x = x.detach().clone().requires_grad_(True)

        # local context - guarantees that autograd is on even if the caller is inside torch.no_grad()
        with torch.set_grad_enabled(True):
            if out_dim is not None:                       # one column
                return torch.autograd.grad(
                    self.model(x)[..., out_dim].sum(), x
                )[0]                                      # (B, I)

            # all outputs
            y = self.model(x)                             # (B, O)
            J_cols = [torch.autograd.grad(
                        y[..., k].sum(), x, retain_graph=True
                    )[0]                                # (B, I)
                    for k in range(y.shape[-1])]
            return torch.stack(J_cols, dim=1)             # (B, O, I)

    def jvp(self, cache, v, out_dim=None, **kw):
        """   J · v   """
        x, y  = cache["x"], cache["y"]
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}

        # current parameters (frozen leaf tensors)
        p_base = {k: p.detach() for k, p in self.model.named_parameters()}

        # tangent PyTree that mirrors p_base
        vec_leaf = self._vec_to_tree(v.flatten(), self._param_tup)
        p_tan    = {k: t for (k, _), t in zip(self.model.named_parameters(), vec_leaf)}

        # residuals as functional_call, returns 1-D
        def res_flat(pars):
            f = torch.func.functional_call(self.model, (pars, buffers), (x,))
            r = y - f
            if out_dim is not None:
                r = r[..., out_dim]
            return r.reshape(-1)

        _, jv = torch.func.jvp(res_flat, (p_base,), (p_tan,))
        return jv          # already flat.

    def vjp(self, cache, w, out_dim=None, **kw):
        """   Jᵀ · w   """

        x, y  = cache["x"], cache["y"]
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}

        p_base = {k: p.detach() for k, p in self.model.named_parameters()}

        def res_flat(pars):
            f = torch.func.functional_call(self.model, (pars, buffers), (x,))
            r = y - f
            if out_dim is not None:
                r = r[..., out_dim]
            return r.reshape(-1)

        _, vjp_fn = torch.func.vjp(res_flat, p_base)
        grad_tree = vjp_fn(w.reshape(-1))[0]      # dict -> grads

        grad_vec = self._tree_to_vec(
            [grad_tree[k] for k, _ in self.model.named_parameters()]
        )
        return grad_vec.unsqueeze(0)             # [1, P]

    def dense(self, cache, out_dim=None):
        """Returns (1, P, P) Gauss-Newton matrix"""
        x, y  = cache["x"], cache["y"]
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}
        p_base = {k: p.detach() for k, p in self.model.named_parameters()}

        def res_flat(pars):
            f = torch.func.functional_call(self.model, (pars, buffers), (x,))
            r = y - f
            if out_dim is not None:
                r = r[..., out_dim]
            return r.reshape(-1)

        J_cols = torch.func.jacrev(res_flat)(p_base)
        R      = res_flat(p_base).numel()
        cols   = [J_cols[k].reshape(R, -1) for k, _ in self.model.named_parameters()]
        J      = torch.cat(cols, dim=1)            # (R,P)
        H      = J.T @ J                           # (P,P)
        return H.unsqueeze(0)                      # (1,P,P)

    def blocks(self, *_, **__):
        offset = provider_offset[id(self)]   # capture from the registry
        g = torch.arange(self._P_total, device=self._param_tup[0].device)
        a = torch.arange(self._P_total, device=self._param_tup[0].device)
        yield dict(segments=None, global_map=offset+g, analytic_map=offset+a, dimension_map=None)    

class LossAdaptor(torch.nn.Module, LAProvider):
    """
    Decorates *one* existing LAProvider (SegmentedAdaptor, AutogradAdaptor, ...)
    with an element-wise residual transformation  r = φ(f,y).

        J_r =  (dphi/df) * J_f => {   J_r.v = S.(J_f.v)      (jvp)
                                  { J_r.T.w = J_f.T.(S.T.w)  (vjp)
        
    where
        S(f,y) = ∂φ/∂f  is the diagonal scaling

    All heavy linear-algebra (explicit JTJ, matrix-free JTJ) is already implemented 
    by our machinery for J_f; we only have to inject the diagonal scaling

    Parameters
    ----------
    base        : underlying LAProvider     (has analytic jvp/vjp/...)
    phi         : Callable(f,y) -> r        residual function
    dphi_df     : Callable(f,y) -> S        same shape as f  (∂φ/∂f)
    """
    def __init__(self, base, phi, dphi_df):
        torch.nn.Module.__init__(self)          # <- make it a real module
        self.base = base                        # the wrapped LAProvider
        self.phi  = phi
        self.Sfun = dphi_df

    def pre_block_hook(self, p_vec, *, a_idx=None, b_idx=None, c_idx=None, K_idx=None):
        pass
    
    # --------------------------------------------------------------- #
    # make attribute look-ups fall through to the wrapped provider    #
    # (so prefixes like  'P_Model'  resolve correctly)                #
    # --------------------------------------------------------------- #
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)

    # minimal forward pass - used only by functional_call
    def forward(self, x, *a, **k):
        # most LAProviders expose the underlying nn.Module as `.model`
        if hasattr(self.base, "model"):
            return self.base.model(x, *a, **k)
        # fall back: assume the provider itself is callable
        return self.base(x, *a, **k)

    # ---------------------------------------------------------------- #
    # bookkeeping helpers for the optimiser                            #
    # ---------------------------------------------------------------- #
    def named_parameters(self, *a, **k):  return self.base.named_parameters(*a, **k)
    def named_buffers   (self, *a, **k):  return self.base.named_buffers   (*a, **k)
    def num_parameters  (self)          : return self.base.num_parameters()

    # ------------------------------------------------------------------#
    # cache = base.cache  plus  f, S                                    #
    # ------------------------------------------------------------------#
    def build_cache(self, data, **kw):
        cache = self.base.build_cache(data, **kw)
        f, y       = cache['f'], cache['y']
        S          = self.Sfun(f, y)              # [B, O]
        cache.update(
            r              = self.phi(f, y),
            dphi_df        = S,                   # for jvp / vjp
            sample_weights = S**2                 # for analytic JTJ
        )
        return cache

    # ------------------------------------------------------------------#
    # residuals for matrix-free paths (cache is mandatory)               #
    # ------------------------------------------------------------------#
    def residuals(self, cache, data_unused=None, track_grad=False):
        r = cache['r']
        return r if track_grad else r.detach()

    # ------------------------------------------------------------------#
    # residuals_lm for explicit JᵀJ construction (no cache)              #
    # ------------------------------------------------------------------#
    def residuals_lm(self, _p_unused, model_fn, data, *, track_grad=False):
        """
        Signature must be  (p_dummy, model_fn, (x,y), track_grad=False)
        where `model_fn(x)` already uses the right parameters.
        """
        x, y = data
        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            r = self.phi(f, y)
        return r if track_grad else r.detach()

    grad = lambda self, cache, out_dim=None: self.base.grad(cache, out_dim)

    # ------------------------------------------------------------------#
    # analytic J·v  and  Jᵀ·w                                           #
    # ------------------------------------------------------------------#
    def jvp(self, cache, v, out_dim=None):
        # J_r v = S * (J_f v) = -S * (J_base * v)
        S   = cache['dphi_df']
        JfV = self.base.jvp(cache, v, out_dim)          # shape like f ...
        return -S * JfV

    def vjp(self, cache, w, out_dim=None):
        # Jᵀ w = J_fᵀ (Sᵀ w) = -J_baseᵀ (Sᵀ w)
        S   = cache['dphi_df']
        return -self.base.vjp(cache, S * w, out_dim)

    def dense(self, cache, out_dim=None):
        return self.base.dense(cache, out_dim)

    def diag (self, cache, out_dim=None):
        return self.base.diag (cache, out_dim)

    def blocks(self, block_size=None, shuffle=False):
        # make sure the wrapped adaptor is also registered
        if id(self.base) not in provider_offset and id(self) in provider_offset:
            provider_offset[id(self.base)] = provider_offset[id(self)]

        # now delegate
        yield from self.base.blocks(block_size, shuffle)

class ColinearityAvoidance(torch.nn.Module):
    """
    Adds residuals

        r_ij = √λ · (|cosθ_{ij}| - τ)

    for every pair of *segments* (i,j) that belong to the **same output
    channel** and whose cosine similarity exceeds the threshold ``τ``.

    Parameters
    ----------
    seg_adaptor : SegmentedAdaptor
        The adaptor whose K-pieces we want to keep angularly separated.
    lam_colin   : float
        Weight λ - set small (e.g. 1e-4 … 1e-2).
    tau         : float
        Similarity threshold τ (e.g. 0.90).  Only pairs with
        |cosθ| > τ receive a residual.
    """

    # ------------- construction --------------------------------------
    def __init__(self,
                 seg_adaptor,            # a SegmentedAdaptor instance
                 lam_colin: float = 1e-4,
                 tau: float = 0.90):
        super().__init__()
        self.A = seg_adaptor
        self.base_model   = seg_adaptor.base_model      # convenience
        self.device       = seg_adaptor._device
        self.dtype        = seg_adaptor.base_model.dtype

        self.lam_sqrt = float(math.sqrt(lam_colin))
        self.tau      = float(tau)
        self.eps      = 1.0e-12

        # --------------------------------------------------------------
        #  Build once – which parameter indices in the *global* OSTP
        #  vector belong to each K-piece?
        # --------------------------------------------------------------
        K_idxs_flat = []         # list[list[int]] with flattened index lists
        ana_map     = []         # concatenated analytic_map for *all* K params
        offset      = provider_offset[id(seg_adaptor)]

        for seg in range(self.base_model.num_segments):
            k_tensor = self.base_model.K_pieces[seg]     # tensor shape (O, Nx, W)
            idxs_seg = torch.arange(k_tensor.numel(),
                                    device=self.device) + len(ana_map)
            K_idxs_flat.append(idxs_seg)
            ana_map.extend(range(offset, offset + k_tensor.numel()))
            offset += k_tensor.numel()

        self._K_idxs_flat = K_idxs_flat                 # still list[Tensor]
        self.analytic_map = torch.tensor(ana_map, dtype=torch.long,
                                         device=self.device)
        # Optimiser bookkeeping
        self.global_map    = self.analytic_map
        self.dimension_map = torch.full_like(self.analytic_map, -1)  # -> affects all outputs

    # -------------------   LAProvider API   --------------------------
    def num_parameters(self) -> int:
        return self.analytic_map.numel()

    # no block splitting – whole provider is one block
    def blocks(self, *a, **k):
        yield dict(
            segments      = None,
            global_map    = self.global_map,
            analytic_map  = self.analytic_map,
            dimension_map = self.dimension_map,
            weight        = 1.0
        )

    def pre_block_hook(self, *a, **k):
        # parameters are always active – nothing to do
        return

    # -------------------   cache build   -----------------------------
    def build_cache(self, data_unused: Tuple[None, None], **kw):
        # Flatten every K-piece once
        K_flat  = [k.flatten() for k in self.base_model.K_pieces]
        K_norm  = [k.norm()+self.eps for k in K_flat]

        bad_pairs = []            # (seg_i, seg_j, cos, sign)
        for i in range(len(K_flat)):
            for j in range(i+1, len(K_flat)):
                cos_ij = (K_flat[i] @ K_flat[j]) / (K_norm[i]*K_norm[j])
                if abs(cos_ij) > self.tau:
                    bad_pairs.append((i, j, cos_ij))

        return dict(
            K_flat   = K_flat,
            K_norm   = K_norm,
            bad      = bad_pairs,
            O        = len(bad_pairs)          # #residuals
        )

    # -------------------   residuals   -------------------------------
    def residuals(self, cache, batch_unused=None, track_grad=False):
        if cache['O'] == 0:
            return torch.empty(0, dtype=self.dtype, device=self.device)
        r = [self.lam_sqrt*(abs(c)-self.tau) for _,_,c in cache['bad']]
        t = torch.stack(r)
        return t if track_grad else t.detach()

    residuals_lm = residuals          # identical signature for explicit JTJ

    # -------------------   Jacobian-vector products   ----------------
    def vjp(self, cache, w_row, out_dim=None):
        """
        LM always calls vjp with a weight row `w_row` that is 1.
        We therefore return the *full* gradient row for residual ``out_dim``.
        """
        seg_i, seg_j, c = cache['bad'][out_dim]
        k1, k2 = cache['K_flat'][seg_i], cache['K_flat'][seg_j]
        n1, n2 = cache['K_norm'][seg_i], cache['K_norm'][seg_j]

        # analytic ∂r/∂k
        g1 = (k2*n1 - c*k1) / (n1**3 * n2)
        g2 = (k1*n2 - c*k2) / (n2**3 * n1)
        g  = torch.cat([g1, g2]) * self.lam_sqrt          # (len(k1)+len(k2),)

        return g

    # jvp not needed by LM; provide stub
    def jvp(self, *a, **k):
        raise NotImplementedError("not required for LM path")

    # diagonal / dense Hessian not required – let optimiser fall back
    def diag (self, *a, **k):  raise NotImplementedError
    def dense(self, *a, **k):  raise NotImplementedError

