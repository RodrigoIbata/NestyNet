import torch
from typing import Protocol, Tuple, Sequence, Optional, Dict, Any, Callable, Union, List
from nestynet.adaptors.adaptors import LAProvider
from torch.utils.data import DataLoader
from nestynet.optimizer.registry import provider_offset
import psutil
from nestynet.optimizer import config as _cfg
from nestynet.adaptors.param_refresh import _refresh_NestyNet_params
import itertools

class JTJOperator(Protocol):
    """Interface for Gauss-Newton operators."""
    @property
    def shape(self) -> Tuple[int, int]: ...
    @property
    def has_dense(self) -> bool: ...
    def matvec(self, v: torch.Tensor) -> torch.Tensor: ...
    def diag(self)  -> torch.Tensor: ...
    def dense(self) -> torch.Tensor: ...

class ExplicitJTJ(JTJOperator):
    """
    Lazy dense Gauss-Newton block.

    We only build the full [P,P] Hessian once, the first time any of .dense(), .matvec() or .diag() is called.
    """
    def __init__(self, cache, model, residual_fn, out_dim, *, force_autograd=False, dimension_map=None, global_map=None, size_ok=True):
        self._cache          = cache
        self._model          = model
        self._res_fn         = residual_fn
        self._out_dim        = out_dim
        self._force_autograd = force_autograd
        self._size_ok        = size_ok
        if self._cache['SegmentedModel']:
            self._dimension_map  = dimension_map
            self._global_map     = global_map
        else:
            self._dimension_map = None
            self._global_map    = slice(None)

        # input data
        self._x, self._y     = cache['x'], cache['y']

        # parameter metadata
        items               = list(model.named_parameters())
        self._param_keys    = [k for k,_ in items]
        self._param_shapes  = [t.shape for _,t in items]
        self._param_sizes   = [t.numel() for _,t in items]
        self._cum_sizes     = torch.tensor([0] + self._param_sizes, device=self._x.device).cumsum(0)
        self._P             = self._cum_sizes[-1].item()

        # base leaves and buffers
        self._base_params   = {k: t.detach() for k,t in items}
        self._buffers_dict  = {k: b.detach() for k,b in model.named_buffers()}

        # map to the reduced sub-block
        if self._dimension_map is not None and self._out_dim is not None:
            mask = (self._dimension_map == self._out_dim)
            self._global_map_out_dim = self._global_map[mask]
        else:
            if self._cache['SegmentedModel']:
                self._global_map_out_dim = self._global_map
            else:
                self._global_map_out_dim = slice(None)

        # lazy slots
        self._H    = None
        self._diag = None

    @property
    def has_dense(self) -> bool:
        # “True” only if the constructor said the matrix would fit
        return self._size_ok

    def _build_dense(self):
        """Populate self._H and self._diag exactly once."""
        if self._H is not None:
            return

        cache, model, k = self._cache, self._model, self._out_dim

        if (not self._force_autograd and hasattr(model, "dense") and callable(model.dense)):
            H = model.dense(cache, out_dim=self._out_dim)
            if H.dim() == 3:
                H = H.sum(dim=0)   # some providers return (O, P, P); collapse the leading axis -> (P, P)

        elif (hasattr(model, "dense") and callable(model.dense)): # this used to be the autograd adaptor branch. TODO - merge with above
            H = model.dense(cache, out_dim=k)[0]  # shape (Pseg, Pseg)

        else:
            # Otherwise fall back to small-block autograd (jacrev -> JᵀJ)
            if not self._size_ok:
                assert False, "ExplicitJTJ: size of the dense matrix is too large to build it explicitly. Use matfree instead."

            # fresh leaves for autograd
            params_leaf = {k: p.clone().requires_grad_(True) for k,p in self._base_params.items()}
            buffers   = self._buffers_dict

            def _fwd(pars, inp):
                return torch.func.functional_call(model, (pars, buffers),(inp,))

            def residuals_flat(pars):
                r = self._res_fn(None, lambda _x: _fwd(pars, _x), (self._x, self._y), track_grad=True)
                if k is not None:
                    r = r[..., k]
                return r.reshape(-1)

            # build full Jacobian by columns
            J_tree   = torch.func.jacrev(residuals_flat)(params_leaf)
            R        = residuals_flat(params_leaf).numel()
            cols     = [t.reshape(R, -1) for t in J_tree.values()]

            # H = JᵀJ in analytic order, making the selection first
            J_analytic = torch.cat(cols, dim=1)[:, self._global_map_out_dim]   # (R,Pseg)
            H = J_analytic.T @ J_analytic                                      # (Pseg,Pseg)
            # print("ExplicitJTJ warning: SURPRISED WE'RE HERE.")

        # ---- finalise ------------------------------------------------------
        self._H    = H.contiguous()
        self._diag = torch.diag(self._H).clone()

    @property
    def shape(self):
        P = self._cache['S'] * self._cache['Pseg']
        return (P, P)

    def dense(self) -> torch.Tensor:
        self._build_dense()
        return self._H

    # We don't need matvec() for the explicit operator
    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        print("ExplicitJTJ warning: matvec() called on explicit JTJ operator. ******** Are you sure you want to do this? ********")
        self._build_dense()
        return self._H @ v

    def diag(self) -> torch.Tensor:
        if self._diag is None:
            if hasattr(self._model, "diag"):
                try:
                    self._diag = self._model.diag(self._cache, out_dim=self._out_dim)
                    if self._diag.dim() == 2:
                        self._diag = self._diag.sum(dim=0)    # some providers return (O, P); collapse the leading axis -> (P)
                    return self._diag
                except AttributeError:
                    pass
            self._build_dense()
        return self._diag
    
class MatFreeJTJ(JTJOperator):
    """
    Matrix-free Gauss-Newton operator:   v -> Jᵀ(J v)

    Parameters
    ----------
    cache        : dict               # from model.build_forward_cache()
    model        : nn.Module | object # must expose analytic vjp/jvp OR we fall back to autograd
    residual_fn  : Callable           # same fun_residuals you pass in your optimiser
    out_dim      : int | None         # None ⇒ all outputs at once
    dtype        : torch.dtype
    """
    def __init__(self, cache, model, residual_fn, out_dim=None, dtype=torch.float64, force_autograd=False, dimension_map=None, global_map=None):
        self._cache   = cache
        self._model   = model
        self._res_fn  = residual_fn
        self._out_dim = out_dim
        self._dtype   = dtype
        self._force_autograd = force_autograd
        if self._cache['SegmentedModel']:
            self._dimension_map = dimension_map
            self._global_map = global_map
        else:
            self._dimension_map = None
            self._global_map    = slice(None)

        # size of the parameter block ( = S * Pseg from the cache)
        self._P = cache['S'] * cache['Pseg']

        self._diag  = None          # don't do any work yet

        self._x, self._y = cache['x'], cache['y']

        self._param_items   = list(model.named_parameters())
        self._param_keys    = [k for k,_ in self._param_items]
        self._param_tensors = [t for _,t in self._param_items]
        self._param_shapes  = [t.shape  for t in self._param_tensors]
        self._param_sizes   = [t.numel() for t in self._param_tensors]
        self._cum_sizes     = torch.tensor([0] + self._param_sizes, device=self._x.device).cumsum(0)
        self._P_total       = self._cum_sizes[-1].item()                     #parameters

        # current parameter values in the same PyTree structure
        self._params_leaf = {k: t.detach() for k, t in model.named_parameters()}
        self._buffers_dict = {k: b.detach() for k, b in model.named_buffers()}
        
        if self._dimension_map is not None and self._out_dim is not None:
            mask = (self._dimension_map == self._out_dim)
            self._global_map_out_dim = self._global_map[mask]
        else:
            if self._cache['SegmentedModel']:
                self._global_map_out_dim = self._global_map
            else:
                self._global_map_out_dim = slice(None)

    @property
    def has_dense(self) -> bool:
        return False

    # ------------------------------------------------------------------ #
    # helpers                                                            #
    # ------------------------------------------------------------------ #

    def _flatten_params(self, tree):          # dict -> 1-D tensor
        return torch.cat([t.flatten() for t in tree.values()])

    def _unflatten(self, vec1d, param_keys, param_shapes, cum_sizes):
        out = {}
        for i, k in enumerate(param_keys):
            s, e = cum_sizes[i].item(), cum_sizes[i + 1].item()
            out[k] = vec1d[s:e].view(param_shapes[i])
        return out

    def _unflatten_to_dict(self, vec1d: torch.Tensor) -> dict:
        """vec1d -> {name: tensor.view(shape)} with SAME ordering as named_parameters()"""
        out = {}
        for i, key in enumerate(self._param_keys):
            s, e = self._cum_sizes[i].item(), self._cum_sizes[i+1].item()
            out[key] = vec1d[s:e].view(self._param_shapes[i])
        return out

    # helper to run the model under a different parameter PyTree
    def _model_with_par(self, par_dict, x_):
        return torch.func.functional_call(self._model, (par_dict, self._buffers_dict), (x_,))

    # closure returning *flattened* residuals
    def _residuals_flat(self, par_dict):
        r = self._res_fn(None, lambda inp: self._model_with_par(par_dict, inp), (self._x, self._y), track_grad=True) # keep graph
        if self._out_dim is not None:                # pick 1 output?
            r = r[..., self._out_dim]                # shape [B]
        return r.reshape(-1)                   # 1-D

    def _call(self, params_dict):
        """Functional model call with frozen buffers."""
        buffers = {k: b.detach() for k, b in self._model.named_buffers()}
        return lambda x_: torch.func.functional_call(
            self._model, (params_dict, buffers), (x_,))

    # ------------------------------------------------------------------ #
    # public API required by JTJOperator                                 #
    # ------------------------------------------------------------------ #

    @property
    def shape(self):
        return self._P, self._P
    
    def diag(self) -> torch.Tensor:
        """
        Return diag(JᵀJ) for the current cache, computing it only once.

        Priority
        --------
        1.  analytic_Hessian_diag_from_cache
        2.  analytic_Hessian_from_cache      (take its diagonal)
        3.  explicit JTJ (if PREFER_DENSE_DIAG and matrix fits)
        4.  autograd fallback  (_calc_diag_batched)
        """
        if self._diag is not None:                 # already cached
            return self._diag

        # ─────────────────────────── 1. analytic *diagonal* directly
        if (not self._force_autograd and
            hasattr(self._model, "diag")):
            try:
                d = self._model.diag(self._cache, out_dim=self._out_dim)
                if d.dim() == 2:                   # (ny, P) -> (P,)
                    d = d.sum(0)
                self._diag = d.contiguous()
                return self._diag
            except AttributeError:                 # provider declined -> try next
                pass

        # ─────────────────────────── 2. analytic *full* Hessian
        if (not self._force_autograd and hasattr(self._model, "dense")):
            try:
                H = self._model.dense(self._cache, out_dim=self._out_dim)
                if H is None:
                    raise AttributeError            # provider declined

                # H can be    * (P , P)          - already aggregated
                #             * (O , P , P)      - one (P,P) block per output dim
                if H.dim() == 3:                    # (O , P , P)
                    if self._out_dim is None:       # want all outputs, so sum
                        H = H.sum(dim=0)            # (P , P)
                    else:                           # provider ignored out_dim
                        H = H[self._out_dim]        # (P , P)

                self._diag = H.diagonal()
                return self._diag

            except AttributeError:
                pass

        # ─────────────────────────── 3. dense JTJ (explicit path)
        if _cfg.PREFER_DENSE_DIAG and self.explicit is not None:
            try:
                self._diag = self.explicit.diag()          # may raise AttributeError
                return self._diag
            except AttributeError:
                pass

        # ─────────────────────────── 4. autograd fallback (chunked)
        self._calc_diag_batched(diagonal_batch_size=64)                  # fills self._diag
        return self._diag


    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        cache, model, out_dim = self._cache, self._model, self._out_dim

        if (not self._force_autograd and 
            hasattr(model, "jvp") and callable(model.jvp) and
            hasattr(model, "vjp") and callable(model.vjp)):

            Jv   = model.jvp(cache, v, out_dim)
            JTJv = model.vjp(cache, Jv, out_dim).flatten()
            return JTJv

        elif (
            hasattr(model, "jvp") and callable(model.jvp) and
            hasattr(model, "vjp") and callable(model.vjp)):

            Jv   = model.jvp(cache, v, out_dim)
            JTJv = model.vjp(cache, Jv, out_dim).flatten()
            return JTJv

        # -------------- generic autograd fallback ----------------------

        # --- analytic-order  to  canonical-order -----------------
        p_global = torch.zeros(self._P_total, dtype=v.dtype, device=v.device)
        p_global[self._global_map_out_dim] = v                       # scatter

        # tangent PyTree that mirrors named_parameters -------
        tangent_dict = self._unflatten_to_dict(p_global)

        # J v  (forward-mode)
        _, Jv = torch.func.jvp(self._residuals_flat, (self._params_leaf,), (tangent_dict,))
                                
        # Jᵀ(J v)  (reverse-mode)
        _, vjp_fun = torch.func.vjp(self._residuals_flat, self._params_leaf)
        JTJv_dict = vjp_fun(Jv)[0]                 # PyTree
        
        # flatten & accumulate
        JTJv = torch.cat([t.flatten() for t in JTJv_dict.values()])[self._global_map_out_dim]

        return JTJv

    def _calc_diag_batched(self, diagonal_batch_size=None):
        """
        Returns diag(JᵀJ)  without building J explicitly.
        """
        P       = self._P             # ************************* NOTE number of parameters here **********

        for p in self._params_leaf.values():
            p.requires_grad_(True)
        params = self._params_leaf

        # ------------------- gather leaves ----------------------------------
        buffers = self._buffers_dict  # already detached in constructor

        # flattened residuals closure:
        def residuals_flat(par_dict):
            rvals = self._res_fn(None, lambda inp: torch.func.functional_call(self._model, (par_dict, buffers), (inp,)), (self._x, self._y), track_grad=True)
            return rvals.reshape(-1)

        def diag_entry(idx):
            vec = torch.nn.functional.one_hot(idx, P).to(self._x.dtype)
            tangent = self._unflatten_to_dict(vec)
            _, jv = torch.func.jvp(residuals_flat, (params,), (tangent,))
            return (jv.reshape(-1)**2).sum()

        # print(f">>> diag_batched   R={residuals_flat(params).numel()}  P={P}", flush=True)
        # Use vmap to compute all diagonal entries at once!
        indices = torch.arange(P, device=self._x.device)
        D_flat = torch.vmap(diag_entry)(indices)

        # reorder into preferred layout (global_map / dimension_map)
        if self._global_map is not None:
            D_flat = D_flat[self._global_map]

        mask = (self._dimension_map == self._out_dim)
        D = D_flat[mask]

        self._diag = D   # so that subsequent calls to .diag() return the cached value.
        return D

class HybridJTJ(JTJOperator):
    """
    Wrap **two** implementations that share the same forward cache:

        * .matfree  ->  MatFreeJTJ          (always present)
        * .explicit ->  ExplicitJTJ | None  (None when the dense matrix is impossible to build)

    .matvec() is from the **matrix-free** path.

        * .dense()        -> returns the P*P tensor       (if not too large)
    """
    __slots__ = ("matfree", "explicit", "_diag")

    def __init__(self, matfree: MatFreeJTJ, explicit: ExplicitJTJ | None):
        self.matfree  = matfree
        self.explicit = explicit
        self._diag    = None   # lazy

    @property
    def shape(self) -> tuple[int,int]:
        return self.matfree.shape    # (P,P)
    @property
    def has_dense(self) -> bool:
        return self.explicit is not None

    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        # always use the mat-free apply
        return self.matfree.matvec(v)

    def diag(self) -> torch.Tensor:
        # lazy compute-once
        if self._diag is None:
            use_dense = _cfg.PREFER_DENSE_DIAG and self.explicit is not None
            self._diag = (self.explicit.diag() if use_dense
                          else self.matfree.diag())
        return self._diag

    def dense(self) -> torch.Tensor | None:
        if self.explicit is None:
            return None
        try:
            return self.explicit.dense()
        except AttributeError:
            return None

class SumJTJ(JTJOperator):
    """v -> Σ_i op_i·v   with diag / dense support."""
    def __init__(self, ops): self.ops = ops
    @property
    def shape(self): return self.ops[0].shape
    @property
    def has_dense(self) -> bool:
        return all(op.has_dense for op in self.ops)
    def matvec(self, v):
        return torch.stack([op.matvec(v) for op in self.ops]).sum(0)
    def diag(self):
        return torch.stack([op.diag() for op in self.ops]).sum(0)
    def dense(self):
        mats = [op.dense() for op in self.ops]
        i=0
        for op in self.ops:
            i += 1
        return None if any(m is None for m in mats) else sum(mats)

class ShiftedJTJ(JTJOperator):
    """Embed a local JTJ operator into the global parameter space."""
    def __init__(self, inner: JTJOperator,
                 offset: int, P_total: int):
        self.inner   = inner
        self.offset  = offset
        self.P_total = P_total
        self.P_local = inner.shape[0]

    # -------------- JTJOperator API ----------------------------------
    @property
    def shape(self):
        return (self.P_total, self.P_total)
    @property
    def has_dense(self) -> bool:
        return self.inner.has_dense

    def matvec(self, v):
        if self.P_local == 0:
            return v.new_zeros(self.P_total)
        vl = v[self.offset:self.offset+self.P_local]
        out_local = self.inner.matvec(vl)
        out = v.new_zeros(self.P_total)
        out[self.offset:self.offset+self.P_local] = out_local
        return out

    def diag(self):
        # -------- nothing to contribute --------------------------------
        if self.P_local == 0:
            return torch.zeros(self.P_total,
                               dtype=self.inner.diag().dtype,
                               device=self.inner.diag().device)

        # -------- local diagonal ---------------------------------------
        d = self.inner.diag()            # could be (P_local,) or (ny,P_local)

        if d.dim() >= 2:                 # sum / squeeze leading axes
            d = d.sum(dim=0)             # now shape (P_local,)

        out = d.new_zeros(self.P_total)
        # print("ShiftedJTJ: diag() called, offset=", self.offset, "P_local=", self.P_local, "P_total=", self.P_total) # TODO: remove
        # print("ShiftedJTJ: diag() called, d.shape=", d.shape)
        out[self.offset : self.offset + self.P_local] = d
        return out
    
    def dense(self):
        if self.P_local == 0:
            return torch.zeros(self.P_total, self.P_total,
                            dtype=self.inner.dense().dtype,
                            device=self.inner.dense().device)
        Hloc = self.inner.dense()
        if Hloc is None:          # matrix-free path
            return None
        H = Hloc.new_zeros(self.P_total, self.P_total)
        s = slice(self.offset, self.offset+self.P_local)
        H[s, s] = Hloc
        return H
    
class WeightedJTJ(JTJOperator):
    """A·v  ->  w (A·v)   ;   H  ->  w H   ;   diag -> w diag"""
    def __init__(self, inner: JTJOperator, weight: float):
        self.inner = inner
        self.w = float(weight)

    @property
    def shape(self):   return self.inner.shape
    @property
    def has_dense(self) -> bool:
        return self.inner.has_dense
    def matvec(self, v):   return self.w * self.inner.matvec(v)
    def diag(self):        return self.w * self.inner.diag()
    def dense(self):
        H = self.inner.dense()
        return None if H is None else self.w * H

class BlockDiagJTJ(JTJOperator):
    """
    Block-diagonal operator made of equally-sized sub-operators.
    The k-th block lives on the slice  [k*P_loc : (k+1)*P_loc].
    """
    def __init__(self, sub_ops: list[JTJOperator]):
        self.sub_ops  = sub_ops
        self.n_blocks = len(sub_ops)
        self.P_loc    = sub_ops[0].shape[0]
        self.P_total  = self.n_blocks * self.P_loc

    # ---------------- JTJOperator interface -----------------
    @property
    def shape(self):            return (self.P_total, self.P_total)
    @property
    def has_dense(self):        return all(op.has_dense for op in self.sub_ops)

    # v  ->  JᵀJ v
    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        # (nb , P_loc) view of the incoming vector
        v_blocks = v.view(self.n_blocks, self.P_loc)

        out = torch.zeros_like(v_blocks)
        for k, op in enumerate(self.sub_ops):
            # every sub-operator lives on *its own* P_loc slice, so we can
            # call it directly – no need to build a full-length padded vector
            out[k] = op.matvec(v_blocks[k])

        return out.reshape(-1)

    # diag(JᵀJ)
    def diag(self) -> torch.Tensor:
        return torch.cat([op.diag() for op in self.sub_ops])

    # optional dense block (only if every sub-block has one)
    def dense(self) -> torch.Tensor | None:
        if not self.has_dense:
            return None
        mats = [op.dense() for op in self.sub_ops]
        return torch.block_diag(*mats)

class SliceJTJ(JTJOperator):
    """
    View onto a JTJ operator that keeps only the columns/rows indexed by *idx*.
    Cost is O(P_full) padding, but PCG now runs in the smaller space P_sub.
    """
    def __init__(self, inner: JTJOperator, idx: torch.Tensor):
        self.inner = inner
        self.idx   = idx.long()           # 1-D (P_sub,)
        self.P_sub = self.idx.numel()

    # --- JTJOperator API --------------------------
    @property
    def shape(self):        return (self.P_sub, self.P_sub)
    @property
    def has_dense(self):    return self.inner.has_dense

    def _pad(self, v_sub: torch.Tensor) -> torch.Tensor:
        full = v_sub.new_zeros(self.inner.shape[0])
        full[self.idx] = v_sub
        return full

    # v  →  JᵀJ v   (restricted)
    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        return self.inner.matvec(self._pad(v))[self.idx]

    def diag(self) -> torch.Tensor:
        return self.inner.diag()[self.idx]

    def dense(self) -> torch.Tensor | None:
        H = self.inner.dense()
        return None if H is None else H[self.idx][:, self.idx]

class ScaledJTJ(JTJOperator):
    """
    Wrap a Gauss–Newton block H so that the optimiser solves in a *scaled*
    parameter space:

        H' = S · H · S        with   S = diag(s_1 … s_P)

    Here `S` is passed as its diagonal (1-D tensor).  The wrapper is completely
    lazy: it never forms S or the dense H' unless the caller explicitly asks
    for `.dense()`, and even then only if the inner operator can supply a
    dense block.
    """
    __slots__ = ("inner", "S", "_dense")

    # ------------------------------------------------------------------ #
    # construction                                                       #
    # ------------------------------------------------------------------ #
    def __init__(self, inner: JTJOperator, S: torch.Tensor):
        if S.ndim != 1:
            raise ValueError("ScaledJTJ expects a 1-D tensor with the scaling "
                             "diagonal; got shape {}".format(tuple(S.shape)))
        if inner.shape[0] != S.numel():
            raise ValueError("Scaling vector has length {} but inner operator "
                             "acts on {} parameters"
                             .format(S.numel(), inner.shape[0]))
        self.inner = inner
        self.S = S   # keep original dtype / device
        self._dense = None          # filled on first .dense()

    # ------------------------------------------------------------------ #
    # JTJOperator interface                                              #
    # ------------------------------------------------------------------ #
    @property
    def shape(self) -> tuple[int, int]:
        return self.inner.shape

    @property
    def has_dense(self) -> bool:
        return self.inner.has_dense

    #  H'·v = S·H·(S·v)
    def matvec(self, v: torch.Tensor) -> torch.Tensor:
        return self.S * self.inner.matvec(self.S * v)

    #  diag(H') = s² ⊙ diag(H)
    def diag(self) -> torch.Tensor:
        return (self.S * self.S) * self.inner.diag()

    #  Dense block only if the underlying operator has one
    def dense(self) -> Optional[torch.Tensor]:
        if not self.inner.has_dense:
            return None
        if self._dense is None:
            H = self.inner.dense()               # (P,P)
            D = torch.diag(self.S)               # cheap – P×P but only once
            self._dense = D @ H @ D
        return self._dense

    # ------------------------------------------------------------------ #
    # nice to have                                                       #
    # ------------------------------------------------------------------ #
    def __repr__(self):
        return (f"ScaledJTJ(inner={self.inner!r}, "
                f"S=diag(len={self.S.numel()}))")

class SelectJTJ:
    """
    Restrict an existing JTJ operator to the sub‑vector p[sel].

    Parameters
    ----------
    op   : any JTJ operator (implements shape, has_dense, mv/matvec, diag)
    sel  : 1‑D LongTensor with the *local* column indices to keep
    """
    def __init__(self, op, sel: torch.Tensor):
        self.op   = op
        self.sel  = sel.to(dtype=torch.long)
        self._n   = self.sel.numel()
        self.shape = (self._n, self._n)          # public attribute expected

    # ------------------------------------------------------------------
    # Required by JTJOperator protocol
    # ------------------------------------------------------------------
    @property
    def has_dense(self) -> bool:
        return getattr(self.op, "has_dense", False)

    # matrix–vector product
    def mv(self, v: torch.Tensor) -> torch.Tensor:         # preferred name
        v_full = torch.zeros(self.op.shape[0],
                             dtype=v.dtype, device=v.device)
        v_full[self.sel] = v
        r_full = self.op.mv(v_full) if hasattr(self.op, "mv") else self.op.matvec(v_full)
        return r_full[self.sel]

    # alias for safety (some operators use .matvec)
    matvec = mv

    def diag(self) -> torch.Tensor:
        return self.op.diag()[self.sel]

    def dense(self) -> torch.Tensor:
        if not self.has_dense:
            raise RuntimeError("Dense form not available for inner operator")
        D = self.op.dense()
        return D[self.sel][:, self.sel]

    # keep torch device transfers transparent
    def to(self, *args, **kwargs):
        self.op = self.op.to(*args, **kwargs)
        return self

class ResidualsModule:
    """Container that groups *one or more* :class:`LAProvider` instances and an
    optional data loader into a single residual-loss term.

    The optimiser sees a sequence of *ResidualsModule* objects; each module is
    responsible for

    1. **Producing residual vectors** via :pyattr:`fun_residuals`, which the
       optimiser will call repeatedly during line-searches and Jacobian-vector
       products.
    2. **Providing parameter blocks** through :py:meth:`blocks`, so that the
       Levenberg-Marquardt routine can build Gauss-Newton sub-systems block-
       by-block.

    Parameters
    ----------
    providers:
        List of adaptor objects (analytic or autograd) that implement the
        :class:`LAProvider` protocol.  Each provider owns a disjoint subset of
        the global parameter vector and knows how to compute its own residuals
        and Jacobian products.
    dataloader:
        A *PyTorch* :class:`~torch.utils.data.DataLoader` producing ``(x, y)``
        batches **or** *``None``* for analytic/PDE providers that generate their
        own data internally.  Empirical-data modules iterate over the loader
        each LM epoch, analytic modules are called once per epoch with
        ``batch=None``.
    device:
        Target :class:`torch.device` on which residuals should be evaluated.
    weight:
        Scalar multiplier *w* applied to **both** the residuals *r* and the
        Gauss-Newton blocks *JᵀJ*.  Default is ``1.0``.
    can_cache:
        If *True* and the *dataloader* yields exactly **one** batch, the module
        will keep a detached copy of that batch on *device* to avoid repeated
        host->device copies.  Default is *False*.

    Attributes
    ----------
    fun_residuals:
        A curried function with signature ``(_p, _model, data, track_grad=False)
        -> Tensor`` matching what :class:`Predictive_LM_Optimizer` expects.  It
        simply delegates to :py:meth:`_fun_residuals` so that the optimiser can
        treat analytic and data-driven modules uniformly.

    Notes
    -----
    *ResidualsModule* is deliberately *light-weight*: it does **not** own any
    parameters itself.  All heavy linear-algebra lives inside the wrapped
    providers.  Thus multiple modules can reference the same provider if they
    wish to weigh the same residuals differently.
    """
    def __init__(
        self,
        providers: Sequence[LAProvider],
        dataloader: Optional[DataLoader],
        device: torch.device,
        *,
        weight: float = 1.0,
        can_cache: bool = False,
    ) -> None:

        self.providers  = providers
        self.dataloader = dataloader
        self.device     = device
        self.weight     = float(weight)
        self.can_cache  = bool(can_cache)
        self.x_cache = None
        self.y_cache = None

        # one-batch cache (populated lazily)
        self._cached_x, self._cached_y = None, None

        # public handle - the optimiser grabs this attribute directly
        self.fun_residuals = self._fun_residuals
    
    @staticmethod
    def make_operator(
        cache: Dict[str, Any],
        model: LAProvider,
        residual_fn: Callable[[Any, Callable[[torch.Tensor], torch.Tensor], Tuple[torch.Tensor, torch.Tensor], bool], torch.Tensor],
        out_dim: Optional[int] | None = None,
        *,
        device: torch.device,
        force_autograd: bool = False,
        dimension_map: Optional[torch.Tensor] = None,
        global_map: Union[slice, torch.Tensor, None] = None,
        mem_frac: float = 0.25,
        n_hard_max: int = 15_000,
    ) -> List[HybridJTJ]:
        """Build *HybridJTJ* operators (matrix-free + lazy explicit) for one provider.

        The returned list contains one operator per *output dimension* of the
        residual unless *out_dim* is given, in which case a list with exactly one
        element is returned.

        Parameters
        ----------
        cache
            Forward-cache returned by ``model.build_cache``.  Must include the
            fields ``'S'`` (segment multiplier), ``'Pseg'`` (parameters per
            segment) and ``'O'`` (number of output dimensions).
        model
            The provider object that produced *cache*.  Needs to implement at least
            analytic or autograd *jvp*/*vjp* pair for matrix-free multiplication.
        residual_fn
            Callback with *Levenberg-Marquardt* signature ``(p_dummy, model_fn,
            data, track_grad)`` used **only** by the *ExplicitJTJ* fallback when a
            dense Jacobian has to be built via autograd.
        out_dim, default=None
            Select a single output dimension.  ``None`` -> build one operator per
            dimension.
        device
            Compute device - used to decide whether the explicit JᵀJ fits into
            GPU/CPU memory.
        force_autograd, default=False
            If *True* skip any available analytic *jvp*/*vjp* and always fall back
            to autograd.
        dimension_map, global_map
            Book-keeping arrays required for segmented providers so that the global
            parameter ordering matches the optimiser's convention.  Forwarded to
            *MatFreeJTJ* / *ExplicitJTJ* constructors untouched.
        mem_frac, n_hard_max
            Heuristics controlling whether a *dense* JᵀJ is attempted.  The dense
            matrix is built only if its size "fits" *and* the provider exposes an
            analytic/explicit Hessian.

        Returns
        -------
        list[HybridJTJ]
            One *HybridJTJ* per processed output dimension.
        """

        P        = cache['S'] * cache['Pseg']
        itemsize = torch.finfo(torch.float64).bits // 8
        bytes_   = P*P*itemsize
        free     = (torch.cuda.mem_get_info(device)[0]
                    if device.type == "cuda"
                    else psutil.virtual_memory().available)
        size_ok  = (P <= n_hard_max) and (bytes_ < mem_frac*free)

        def _dual(k):
            # always create a lazy matrix-free operator
            mf = MatFreeJTJ(cache, model, residual_fn, k, force_autograd=force_autograd, dimension_map=dimension_map, global_map=global_map)

            # create a *lazy* dense operator
            expl = ExplicitJTJ(cache, model, residual_fn, k, force_autograd=force_autograd, dimension_map=dimension_map, global_map=global_map, size_ok=size_ok)

            return HybridJTJ(mf, expl)

        if out_dim is None:
            return [_dual(k) for k in range(cache['O'])]
        else:
            return [_dual(out_dim)]

    def get_data_batch(
        self,
        batch: Optional[Tuple[torch.Tensor, torch.Tensor]],
        device: torch.device,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Normalise a loader batch to 2-D ``(B, *)`` tensors and move to *device*.

        The returned tensors always have *requires_grad* set so that autograd
        Jacobians inside :class:`AutogradAdaptor` work even for analytic loss
        functions (e.g. cross-entropy).

        Caching is enabled only if *can_cache* is *True* **and** the loader has
        exactly one batch - determined via ``len(dataloader)``.  
        
        If *batch* is *None* we propagate ``(None, None)`` to indicate another 
        provider (e.g., PDE colocation points).
        """
        if batch is None:
            return None, None

        # If we already cached a single-batch run, just reuse it:
        if self.can_cache and self._cached_x is not None:
            return self._cached_x, self._cached_y

        x, y = batch
        x = x.to(device)
        y = y.to(device)

        x.requires_grad = True
        if y.dtype in (torch.float32, torch.float64, torch.float16,
                       torch.complex64, torch.complex128):
            y.requires_grad = True

        if x.dim() == 1:
            x = x.unsqueeze(0)
        elif x.dim() > 2:
            x = x.view(-1, x.size(-1))

        if y.dim() == 0:
            y = y.unsqueeze(0).unsqueeze(0)
        elif y.dim() == 1:
            y = y.unsqueeze(-1)
        elif y.dim() > 2:
            y = y.view(-1, y.size(-1))

        # Cache only if requested and there's exactly one batch in the loader
        if self.can_cache and self.dataloader is not None:
            try:
                if len(self.dataloader) == 1:
                    self._cached_x, self._cached_y = x, y
            except TypeError:
                # len() not supported -> don't cache
                pass

        return x, y

    # ------------------------------------------------------------------
    # Interface expected by *Predictive_LM_Optimizer*
    # ------------------------------------------------------------------
    def blocks(self, block_size: Optional[int] = None, shuffle: bool = False):
        """
        Yield dicts of the form produced by every inner adaptor's
        `blocks()` method, tagging each with this composite's `weight`.

        The optimiser receives a *single* stream from **all** residual modules
        so the order here is irrelevant.  Each yielded ``dict`` must at least
        contain the keys expected by
        :py:meth:`Predictive_LM_Optimizer._blockwise_lm_update`.
        """
        for pr in self.providers:                 # SegmentedAdaptor / AutogradAdaptor ...
            # each adaptor yields its own parameter blocks
            for blk in pr.blocks(block_size, shuffle):
                blk["weight"] = self.weight       # multiply g & JTJ later

                # attach the slice of the global dimension-map when the
                #        optimiser runs with  cfg.enforce_separable=True
                opt = getattr(self, "_parent", None)
                if opt is not None and getattr(opt, "_dimension_map_full", None) is not None:
                    off  = provider_offset[id(pr)]
                    P_pr = pr.num_parameters()
                    blk["dimension_map"] = opt._dimension_map_full[off : off + P_pr]

                yield blk

    # ------------------------------------------------------------------
    # Private helpers - the *Predictive_LM_Optimizer* calls fun_residuals
    # ------------------------------------------------------------------
    def _fun_residuals(
        self,
        _p_unused: Any,
        _model_unused: Any,
        data: Tuple[Optional[torch.Tensor], Optional[torch.Tensor]],
        *,
        track_grad: bool = False,
    ) -> torch.Tensor:
        """Concatenate the residual vectors of **all** inner providers.

        Parameters
        ----------
        data:
            Tuple ``(x, y)`` coming from :py:meth:`get_data_batch`.
        track_grad:
            If *True* the returned tensor keeps the computation graph; this is
            required when the optimiser wants to form a new Jacobian via
            autograd.  Otherwise the residuals are detached for memory safety.
        """
        x, y = data
        parts: List[torch.Tensor] = []
        for pr in self.providers:
            cache = pr.build_cache((x, y))
            r     = pr.residuals(cache, (x, y), track_grad=track_grad)
            parts.append(r.reshape(r.shape[0], -1))   # flatten last dims
        return torch.cat(parts, dim=1)                # (batch, ΣR_i)

    def accumulate(self, p, device, *, weight: float = 1.0, max_batches: int | None = None, **kw):
        """
        Return the contribution of **the one inner provider that owns the current block**.

        Parameters forwarded from _blockwise_lm_update:
            segments, global_map, analytic_map, dimension_map ...

        Output (g, ops, separable, analytic_map) has the same contract as ResidualsModule.accumulate.
        """
        segments       = kw.get("segments")
        dimension_map  = kw.get("dimension_map")   # slice injected above
        global_map     = kw.get("global_map")      # p_h indices for this block
        analytic_map   = kw.get("analytic_map")    # *provider* analytic->global map
        force_autograd = kw.get("force_autograd", False)

        # ------------------------------------------------------------------
        # 1)  Identify which inner provider owns this analytic_map
        # ------------------------------------------------------------------
        target_pr = None
        target_off = None
        for pr in self.providers:
            off  = provider_offset[id(pr)]
            P_pr = pr.num_parameters()
            if analytic_map is not None and analytic_map.numel():
                idx0 = int(analytic_map[0])
                if off <= idx0 < off + P_pr:
                    target_pr, target_off = pr, off
                    break
        if target_pr is None:
            # Should not happen, but to be safe: no contribution from this Composite
            return None, [], True, None

        # ------------------------------------------------------------------
        # 2)  Build cache, gradient, JTJ operators
        # ------------------------------------------------------------------
        # call provider hook now that parameters for this block are known
        p_local = p[analytic_map]    # exactly this provider's slice
        if hasattr(target_pr, "pre_block_hook"):
            # Get the full slice for this provider from the global p
            off = provider_offset[id(target_pr)]
            P_pr = target_pr.num_parameters()
            # print(f"HERE******************************* {target_pr=} {off=} {P_pr=}") # TODO: remove
            p_provider_slice = p[off:off+P_pr]
    
            target_pr.pre_block_hook(
                p_provider_slice,  # Pass the provider's full parameter slice TODO: is this correct or just "p" ?
                # p,
                # p_local,
                a_idx = kw.get("a_fit_indices"),
                b_idx = kw.get("b_fit_indices"),
                c_idx = kw.get("c_fit_indices"),
                K_idx = kw.get("K_fit_indices"))

        if self.dataloader is None:
            batch_iter = [None]                        # analytic/PDE provider
        else:
            if max_batches is None:                    # full data
                batch_iter = self.dataloader
            else:                                      # sub-sample
                batch_iter = itertools.islice(self.dataloader, max_batches)

        g_total   = None          # [ny , P_local]  will come from vjp
        ops_total = None          # list[list[JTJ]]
        separable = True

        for batch in batch_iter:
            data = self.get_data_batch(batch, device)
            x, y = data # TODO: remove this line if not needed
            cache_in = target_pr.build_cache(data, segments=segments)
            cache = cache_in.copy()
            cache.update({'inner': cache_in, 'adaptor': target_pr,
                        'f':     cache_in.get('f')})
            r = target_pr.residuals(cache, data, track_grad=True)

            g_loc = weight * target_pr.vjp(cache, r)        # [ny,P_local] or [1,P]
            g_loc = g_loc.squeeze(0)                        # -> [ny,P] or [P]

            # drop parameters that are not in this sub-block
            param_mask = kw.get("param_mask", None)
            if param_mask is not None:
                g_loc = g_loc[..., param_mask]              # (ny , P_sub)

            g_total = g_loc if g_total is None else g_total + g_loc

            # print(f">>> ResidualsModule.accumulate: {g_total.shape=}")

            ops = self.make_operator(               # make_operator returns list[HybridJTJ] (one per out-dim)
                    cache, target_pr, target_pr.residuals_lm,
                    out_dim=None, device=device,
                    force_autograd=force_autograd,
                    dimension_map=dimension_map,
                    global_map    = global_map)
            
            # if param_mask is not None:
            #     # wrap every operator in a ShiftedJTJ that selects the same subset
            #     sel = torch.nonzero(param_mask, as_tuple=True)[0]
            #     P_sub = sel.numel()
            #     ops = [ ShiftedJTJ(op, offset=sel[0].item(), P_total=P_sub)
            #             for op in ops ]          # list[HybridJTJ] (per out-dim)
                
            if param_mask is not None:
                sel = torch.nonzero(param_mask, as_tuple=True)[0]
                ops = [SelectJTJ(op, sel)                 # crop
                    for op in ops ]                

            # print(f">>> ResidualsModule.accumulate: {global_map.shape} {analytic_map.shape}") 
            # print(f">>> ResidualsModule.accumulate: {dimension_map.shape} {global_map.shape} {analytic_map.shape}") 
            # print(f">>> ResidualsModule.accumulate: {global_map.shape=}")
            # print(f">>> ResidualsModule.accumulate: {analytic_map.shape=}")
            # print(f">>> ResidualsModule.accumulate: {global_map=}")
            # print(f">>> ResidualsModule.accumulate: {dimension_map=}")

            if ops_total is None:
                ops_total = [[] for _ in range(len(ops))]
            for k, op in enumerate(ops):
                # embed once using *the operator's real length*
                ops_total[k].append(ShiftedJTJ(WeightedJTJ(op, weight), offset = 0, P_total = op.shape[0]))

            # ---------- decide separability from dimension_map ----------
            dim_map_for_provider_block = kw.get("dimension_map")

            # A block is separable  <=>  every parameter in it influences
            # **at most one** output.  In the dimension-map this means:
            #     * exactly one distinct value  (0, 1, …)
            #     * and *no* “-1” marker.
            if dim_map_for_provider_block is None:
                separable_local = False
            else:
                dm  = dim_map_for_provider_block          # alias
                unique_d = torch.unique(dm[dm != -1])     # strip the coupled flag
                separable_local = unique_d.numel() == 1

            separable &= separable_local

        # ─────────────────── collapse coupled VarPro block ──────────────────
        if not separable and g_total.dim() > 1:
            ny, P_loc = g_total.shape
            g_total   = g_total.reshape(1, ny * P_loc)

            # keep ONE HybridJTJ per output dimension
            sub_ops = []
            for k in range(ny):                     # ops_total[k] = list[ShiftedJTJ]
                w = ops_total[k][0].inner           # WeightedJTJ
                sub_ops.append(w)

            block_op = BlockDiagJTJ(sub_ops)

            # *** build a fresh wrapper that matches the longer diagonal ***
            wrapped  = WeightedJTJ(block_op, weight)
            ops_total = [[ShiftedJTJ(wrapped, offset=0,
                                    P_total=block_op.shape[0])]]

        # put gradient back in 2-D form expected by _blockwise (ny, P_local)
        if g_total is None:
            return None, [], True, None
        if g_total.dim() == 1:
            g_total = g_total.unsqueeze(0)   # ny==1 row for this provider if 1-D

        # print(f">>> ResidualsModule.accumulate: {analytic_map.shape=}")
        return g_total, ops_total, separable, analytic_map

    @torch.no_grad()
    def eval_batch(
        self,
        p_vec: torch.Tensor,
        x: torch.Tensor,
        y: torch.Tensor | None = None,
        *,
        return_residuals: bool = True,
        track_grad: bool = False,
    ) -> torch.Tensor:
        """
        Evaluate this module on a *single* batch.

        Parameters
        ----------
        p_vec
            Flattened parameter vector (the one you keep in the optimiser).
        x, y
            Batch tensors exactly as produced by your loader.  ``y`` can be
            *None* if you only want the model outputs.
        return_residuals
            ``True`` -> return residuals  (y - ŷ)  
            ``False`` -> return predictions ŷ
        track_grad
            Whether to keep the computation graph.

        Returns
        -------
        torch.Tensor
            Shape (batch, Σ R_i) - either residuals or predictions.
        """
        # 1) copy parameters into live nn.Module & providers
        self._parent.copy_into_params(self._parent.params, p_vec)
        for pr in self.providers:
            _refresh_NestyNet_params(pr, p_vec)

        # 2) normalise batch the same way _fun_residuals does
        x_b, y_b = self.get_data_batch((x, y), self.device)

        parts = []
        for pr in self.providers:
            cache = pr.build_cache((x_b, y_b))
            f     = cache.get("y_hat", None) or pr.forward(x_b)  # ŷ

            if return_residuals:
                if y_b is None:
                    raise ValueError("Need y to compute residuals.")
                r = y_b - f
                parts.append(r.reshape(r.shape[0], -1))
            else:
                parts.append(f.reshape(f.shape[0], -1))

        return torch.cat(parts, dim=1)         # (B, ΣR_i or Σŷ_i)

def compute_total_loss(
    residual_modules: Sequence[ResidualsModule],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """
    Accumulate the weighted mean-squared residual over a collection of
    :class:`ResidualsModule` objects.

    Works for mixed analytic / autograd providers and for both empirical-data 
    and analytic-PDE modules.

    Parameters
    ----------
    residual_modules :
        Iterable of residual-module instances contributing to the global loss.
    dtype :
        Desired floating-point precision of the output tensor.
    device :
        Target device on which the accumulation is performed.

    Returns
    -------
    torch.Tensor
        A zero-dimensional tensor on *device* holding the total loss.
    """
    total = torch.tensor(0.0, dtype=dtype, device=device)

    for rm in residual_modules:                 # ResidualsModule
        for pr in rm.providers:                 # SegmentedAdaptor, AutogradAdaptor, ...

            if rm.dataloader is not None:       # empirical data
                for batch in rm.dataloader:
                    x, y = rm.get_data_batch(batch, device)
                    r = pr.residuals(pr.build_cache((x, y)), (x, y))
                    total += rm.weight * (r**2).mean()
            else:                               # analytic / PDE
                # cache already inside provider
                r = pr.residuals(pr.build_cache((None, None)), None)
                total += rm.weight * (r**2).mean()

    return total
