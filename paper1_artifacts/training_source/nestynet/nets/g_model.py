# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch
import torch.nn.functional as F

from nestynet.utils.fast_syrk import syrk_gram
from nestynet.utils.softplus_integrals import polylog_neg_exp, softplus_antiderivative

from .base import Segmented_Base_Model
from .builder import register


@register
class G_Model(Segmented_Base_Model):
    # This model populates cache['sigma'] and implements the analytic curvature helpers used by some adaptors.
    _flag_overrides = dict(uses_SoftPlus_activation=True)
    """
    The simple G_Model

    G(x) = a_i * Softplus( sum_{j=1}^{Nx_size} K_{ij} * x_j + b_i )

    provides comprehensive analytic derivatives up to second order,
    with specialized trace-optimized methods for PDE applications
    where we need Laplacian operations (∇²u = tr(∂²u/∂x²)).

    The model has the following *analytic* derivatives methods:

    Basic Derivatives (Direct computation)

    - grad(self, x) - First derivative (∂u/∂x)
    - grad_grad(self, x) - Second derivative (∂²u/∂x²)

    Jacobian Methods

    - analytic_jacobian(self, x, segments) - Jacobian matrix
    computation
    - grad_analytic_jacobian(self, x, segments) - Gradient of
    Jacobian
    - analytic_jacobian_from_cache(self, cache, out_dim=None) -
    Cached Jacobian

    First-order JVP/VJP (Jacobian-Vector Products)

    - analytic_jvp_from_cache(self, cache, v, out_dim=None) - J·v product
    - analytic_vjp_from_cache(self, cache, v, out_dim=None) - J^T·v product

    First-order Hessian Methods

    - analytic_Hessian_from_cache(self, cache, out_dim=None) - Full Hessian matrix
    - analytic_Hessian_diag_from_cache(self, cache, out_dim=None) - Hessian diagonal


    Gradient-based JVP/VJP (First derivative products)

    - grad_analytic_jvp_from_cache(self, cache, v, out_dim=None) - (∂u/∂x)·v products
    - grad_analytic_vjp_from_cache(self, cache, v, out_dim=None) - (∂u/∂x)^T·v products

    Gradient-based Hessian Methods

    - grad_analytic_Hessian_from_cache(self, cache, out_dim=None) - Hessian of gradients
    - grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None) - Diagonal of gradient Hessian

    Second-order JVP/VJP (Second derivative products)

    - grad_grad_analytic_jvp_from_cache(self, cache, v, out_dim=None) - (∂²u/∂x²)·v products
    - grad_grad_analytic_vjp_from_cache(self, cache, w, out_dim=None) - (∂²u/∂x²)^T·w products

    Second-order Hessian Methods

    - grad_grad_analytic_jacobian_from_cache(self, cache, out_dim=None) - Jacobian of the input-Hessian map
    - grad_grad_analytic_Hessian_from_cache(self, cache, out_dim=None) - Hessian of second derivatives
    - grad_grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None) - Diagonal of second-derivative Hessian

    Selected input-Hessian diagonal methods

    - grad_grad_diag_from_cache(self, cache, out_dim=None, input_dims=None) - Selected H_x[f] diagonal
    - grad_grad_diag_analytic_jacobian_from_cache(...) - Parameter Jacobian of selected diagonal entries
    - grad_grad_diag_analytic_jvp_from_cache(...) - Selected-diagonal parameter JVP
    - grad_grad_diag_analytic_vjp_from_cache(...) - Selected-diagonal parameter VJP

    Trace-optimized Methods (for Laplacian/trace operations)

    - grad_grad_trace_from_cache(self, cache, out_dim=None) - Trace of second derivatives (Laplacian)
    - grad_grad_trace_analytic_jacobian_from_cache(self, cache, out_dim=None) - Jacobian of the trace map
    - grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None) - Trace JVP
    - grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None) - Trace VJP
    - grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None) - Hessian of trace
    - grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None) - Diagonal of trace Hessian


    Sign convention (residual vs forward map)
    -----------------------------------------
    We work with the residual r(x,θ) = y - f(x,θ). Consequently
        J_r = ∂r/∂(·) = -J_f,   ∂r/∂θ = -∂f/∂θ,   and (w.r.t. inputs) H_r = -H_f.

    SegmentedAdaptor exposes two families of operators:

    1) Residual-semantics wrappers (a leading minus is applied)
    These match GN/LM solvers that expect residual Jacobians.
        jvp(cache, v)            → -(J_f · v)
        vjp(cache, w)            → -(J_fᵀ · w)
        grad_jvp(cache, V)       → -(J_{∂f/∂x} · V)          # x-Jacobian model
        grad_vjp(cache, U)       → -(J_{∂f/∂x})ᵀ · U

    2) Analytic f-semantics helpers (no sign change)
    These operate on derivatives of the forward map f (not the residual).
        grad_analytic_vjp_from_cache(cache, V)          → +(J_{∂f/∂x})ᵀ · V
        grad_grad_analytic_vjp_from_cache(cache, W)     → +VJP of the x-Hessian model
    (Likewise, any method named analytic_* is in f-semantics.)

    Second-order note:
    If residual-Hessian semantics are desired, pass -W (or negate the result):
        ⟨W, H_r⟩ = -⟨W, H_f⟩ = ⟨-W, H_f⟩.
    """

    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=None, a_piece_decay_factor=0.01):
        self.seg_width = Nx_size if seg_width is None else seg_width
        super().__init__(Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=self.seg_width, a_piece_decay_factor=a_piece_decay_factor)  # parent class initialization

    def _stacked_parameters(self):
        """Detached, memoized stacks of (a, b, K) over all segments.

        Shapes: a, b -> [Nout, W*S_tot]; K -> [Nout, Nx, W*S_tot].
        Cached against :meth:`_param_state_key`, so any in-place parameter
        mutation invalidates the memo.  The returned tensors carry no autograd
        graph; use them only on paths that never backpropagate through the
        parameters (loss-only cache builds, no-grad forward).
        """
        key = self._param_state_key()
        cacheable = all(item is None or item[1] is not None for item in key)
        cached = getattr(self, "_stacked_param_cache", None)
        if cacheable and cached is not None and cached[0] == key:
            return cached[1]
        context = torch.no_grad() if cacheable else torch.enable_grad()
        with context:
            a_p, b_p, _c_p, K_p = self.get_parameters()
            a = torch.stack(a_p, dim=-1).reshape(self.Nout_size, -1)
            b = torch.stack(b_p, dim=-1).reshape(self.Nout_size, -1)
            K = torch.stack(K_p, dim=-1).reshape(self.Nout_size, self.Nx_size, -1)
        out = (a, b, K)
        if cacheable:
            self._stacked_param_cache = (key, out)
        return out

    def build_cache(self, data, segments, need_derivatives=True):
        if isinstance(data, (tuple, list)):
            if len(data) == 2:
                x, y = data; y_sigma = None
            elif len(data) >= 3:
                x, y, y_sigma = data[0], data[1], data[2]
            else:
                raise ValueError("data must be (x,y) or (x,y,y_sigma)")
        else:
            raise TypeError("data must be a tuple/list")

        W, Nx   = self.seg_width, self.Nx_size
        seg_t   = torch.as_tensor(segments, device=x.device, dtype=torch.long)
        S       = len(segments)

        Pseg = W * (2 + Nx)

        # --- gather parameters only once ----------------------------------
        if need_derivatives:
            a_all, b_all, c_all, K_all = self.get_parameters()      # lists of len S_tot
            a = torch.stack(a_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t)
            b = torch.stack(b_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t)
            K = torch.stack(K_all, -1).reshape(self.Nout_size, Nx, W, -1).index_select(-1, seg_t)
        else:
            # loss-only cache: reuse the memoized (detached) parameter stacks
            a2, b2, K3 = self._stacked_parameters()
            a = a2.view(self.Nout_size, W, -1).index_select(-1, seg_t)
            b = b2.view(self.Nout_size, W, -1).index_select(-1, seg_t)
            K = K3.view(self.Nout_size, Nx, W, -1).index_select(-1, seg_t)

        O = a.shape[0]

        # --- forward pieces -----------------------------------------------
        x_flat = x.reshape(-1, Nx)                           # [B, Nx]
        z      = torch.einsum('bm,omws->bows', x_flat, K) + b
        # sigma (the sigmoid gate) is consumed only by derivative paths;
        # loss-only evaluations skip it.
        sigma  = torch.sigmoid(z) if need_derivatives else None
        soft   = self.act(z)

        G = torch.einsum('ows,bows->bo', a, soft)   # [B,O]

        cache = {
            'SegmentedModel': True,
            'S':     S,
            'Pseg':  Pseg,
            'W':     W,
            'O':     O,
            'segments': seg_t.contiguous(),
            'x':     x_flat.contiguous(),
            'y':     y.contiguous(),
            'a':     a.contiguous(),
            'b':     b.contiguous(),
            'K':     K.contiguous(),
            'soft':  soft.contiguous(),
            'f':     G.contiguous(),   # NOTE THIS IS CALLED f, NOT G, because it's the forward pass function
        }
        if sigma is not None:
            cache['sigma'] = sigma.contiguous()

        # Optional observational uncertainties -> target_sigma & sample_weights
        if y_sigma is not None:
            sig = torch.as_tensor(y_sigma, device=x_flat.device, dtype=x_flat.dtype)
            B = x_flat.size(0); Oproc = a.size(0)
            # normalize shapes to [B,O]
            if sig.ndim == 0:          sig = sig.expand(B, Oproc)
            elif sig.ndim == 1:        sig = sig.unsqueeze(-1).expand(B, Oproc)
            elif sig.ndim >= 3:        sig = torch.sqrt((sig*sig).mean(dim=tuple(range(2, sig.ndim))))
            # clamp for numerical safety
            eps = torch.finfo(sig.dtype).eps
            sig = sig.clamp_min(eps)
            cache['target_sigma']   = sig.contiguous()                # used by robust layer
            cache['sample_weights'] = (1.0 / (sig*sig)).contiguous()  # used by analytic H/diag

        return cache

    # Unpack a flat θ-direction into (δa, δb, δK) with OSTP-consistent shapes
    def _split_p(self, p_flat, *, W, S, Pseg, Nx, single_output: bool, O_dim_size: int):
        if single_output:                           # (S*Pseg,)
            pv = p_flat.view(S, Pseg)               # [S, Pseg]
            da, db, dKf = pv.split([W, W, W*Nx], dim=1)
            da = da.unsqueeze(0)                    # [1, S, W]
            db = db.unsqueeze(0)                    # [1, S, W]
            dK = dKf.view(S, Nx, W).unsqueeze(0)    # [1, S, Nx, W]
        else:                                       # (O, S*Pseg)
            pv = p_flat.view(O_dim_size, S, Pseg)   # [O, S, Pseg]
            da, db, dKf = pv.split([W, W, W*Nx], dim=2)
            dK = dKf.view(O_dim_size, S, Nx, W)     # [O, S, Nx, W]
        da = da.permute(0, 2, 1).contiguous()       # [O, W, S]
        db = db.permute(0, 2, 1).contiguous()       # [O, W, S]
        dK = dK.permute(0, 2, 3, 1).contiguous()    # [O, Nx, W, S]
        return da, db, dK

    def forward(self, x):
        if not torch.is_grad_enabled():
            # inference: reuse the memoized (detached) parameter stacks
            a, b, K = self._stacked_parameters()
        else:
            a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

            a = torch.stack(a_pieces, dim=-1)                   # [Nout_size*self.seg_width, num_segments]
            b = torch.stack(b_pieces, dim=-1)                   # [Nout_size*self.seg_width, num_segments]
            K = torch.stack(K_pieces, dim=-1)                   # [Nout_size*Nx_size*self.seg_width, num_segments]

            a = a.reshape(self.Nout_size, -1)                   # [Nout_size, seg_width*num_segments]
            b = b.reshape(self.Nout_size, -1)                   # [Nout_size, seg_width*num_segments]
            K = K.reshape(self.Nout_size, self.Nx_size, -1)     # [Nout_size, Nx_size, seg_width*num_segments]

        z = torch.einsum('...m,omw->...ow', x, K) + b       # [batch, Nout_size, seg_width*num_segments]
        softplus_z = self.act( z )                          # [batch, Nout_size, seg_width*num_segments]
        G = torch.einsum('ow,...ow->...o', a, softplus_z)   # [batch, Nout_size]

        return G

    # ------------------------------------------------------------------
    # Derivatives methods:
    # ------------------------------------------------------------------

    # First derivative wrt inputs: ∂f/∂x  [B,O,Nx]
    def grad(self, x):
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        b = torch.stack(b_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        K = torch.stack(K_pieces, dim=-1)                                        # [Nout_size*Nx_size*self.seg_width, num_segments]

        a = a.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        b = b.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        K = K.reshape(self.Nout_size, self.Nx_size, -1)                          # [Nout_size, Nx_size, seg_width*num_segments]

        sigmoid = self.dact( torch.einsum('...m,omw->...ow', x, K) + b )         # [batch, Nout_size, Nx_size*num_segments]
        a_sigmoid = torch.einsum('ow,...ow->...ow', a, sigmoid)                  # [batch, Nout_size, Nx_size*num_segments]
        grad_G = torch.einsum('omw,...ow->...om', K, a_sigmoid)                  # [batch, Nout_size, Nx_size]

        return grad_G

    # Second derivative wrt inputs (input Hessian): ∂²f/∂x²  [B,O,Nx,Nx]
    def grad_grad(self, x):
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)                                             # [Nout_size*self.seg_width, num_segments]
        b = torch.stack(b_pieces, dim=-1)                                             # [Nout_size*self.seg_width, num_segments]
        K = torch.stack(K_pieces, dim=-1)                                             # [Nout_size*Nx_size*self.seg_width, num_segments]

        a = a.reshape(self.Nout_size, -1)                                             # [Nout_size, seg_width*num_segments]
        b = b.reshape(self.Nout_size, -1)                                             # [Nout_size, seg_width*num_segments]
        K = K.reshape(self.Nout_size, self.Nx_size, -1)                               # [Nout_size, Nx_size, seg_width*num_segments]

        sigmoid = self.dact( torch.einsum('...m,omw->...ow', x, K) + b )              # [batch, Nout_size, seg_width*num_segments]
        a_dsigmoid = torch.einsum('ow,...ow,...ow->...ow', a, sigmoid, 1 - sigmoid)   # [batch, Nout_size, seg_width*num_segments]
        a_dsigmoid_Kt = torch.einsum('...ow,omw->...owm', a_dsigmoid, K)
        grad_grad_G = torch.einsum('okl,...olm->...okm', K, a_dsigmoid_Kt)            # i.e K.a*dsigmoid.K^T

        return grad_grad_G

    def _coerce_input_dims(self, input_dims, *, device):
        """Return a validated 1-D input-index tensor, preserving caller order."""
        Nx = int(self.Nx_size)
        if input_dims is None:
            return torch.arange(Nx, device=device, dtype=torch.long)
        if isinstance(input_dims, slice):
            return torch.arange(Nx, device=device, dtype=torch.long)[input_dims]
        dims = torch.as_tensor(input_dims, device=device, dtype=torch.long)
        if dims.ndim == 0:
            dims = dims.reshape(1)
        elif dims.ndim != 1:
            raise ValueError(f"input_dims must be an int, slice, or 1-D sequence; got shape {tuple(dims.shape)}")
        dims = torch.where(dims < 0, dims + Nx, dims)
        if bool(((dims < 0) | (dims >= Nx)).any()):
            raise IndexError(f"input_dims={dims.tolist()} outside [0,{Nx})")
        return dims.contiguous()

    def grad_grad_diag(self, x, input_dims=None):
        """Selected diagonal of the input Hessian, shaped ``[B,O,D]``."""
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()
        a = torch.stack(a_pieces, dim=-1).reshape(self.Nout_size, -1)
        b = torch.stack(b_pieces, dim=-1).reshape(self.Nout_size, -1)
        K = torch.stack(K_pieces, dim=-1).reshape(self.Nout_size, self.Nx_size, -1)
        dims = self._coerce_input_dims(input_dims, device=x.device)
        sigma = self.dact(torch.einsum('...m,omw->...ow', x, K) + b)
        coeff = a.unsqueeze(0) * sigma * (1.0 - sigma)
        Kd = K.index_select(1, dims)
        return torch.einsum('bow,odw->bod', coeff, Kd.square())

    def grad_grad_diag_from_cache(self, cache, out_dim=None, input_dims=None):
        """Selected diagonal of the cached input Hessian without forming it."""
        a, K, sigma = cache['a'], cache['K'], cache['sigma']
        dims = self._coerce_input_dims(input_dims, device=K.device)
        if out_dim is not None:
            o = int(out_dim)
            a, K, sigma = a[o:o + 1], K[o:o + 1], sigma[:, o:o + 1]
        Kd = K.index_select(1, dims)
        coeff = a.unsqueeze(0) * sigma * (1.0 - sigma)
        out = torch.einsum('bows,odws->bod', coeff, Kd.square()).to(self.dtype)
        return out if out_dim is None else out[:, 0]

    # ------------------------------------------------------------------
    # Parameter Jacobians (selected segments):
    # ------------------------------------------------------------------

    # Param-Jacobian J_{f,θ} for chosen segments (f‑semantics), packed OSTP  [B,O,S*Pseg]
    def analytic_jacobian(self, x, segments):
        with torch.no_grad():
            a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

            a_stack = torch.stack(a_pieces, dim=-1)                                  # [Nout_size*seg_width, num_segments]
            b_stack = torch.stack(b_pieces, dim=-1)                                  # [Nout_size*seg_width, num_segments]
            K_stack = torch.stack(K_pieces, dim=-1)                                  # [Nout_size*Nx_size*seg_width, num_segments]
            a_stack = a_stack.reshape(self.Nout_size, self.seg_width, -1)

            b = b_stack.reshape(self.Nout_size, -1)
            K = K_stack.reshape(self.Nout_size, self.Nx_size, -1)

            nlen = x.shape[0]

            # Forward pass pieces
            z = torch.einsum('...m,omw->...ow', x, K) + b                            # [nlen, Nout_size, seg_width*num_segments]
            z = z.reshape(nlen, self.Nout_size, self.seg_width, self.num_segments)   # [nlen, Nout_size, seg_width, num_segments]
            softplus_z = self.act(z)                                                 # [nlen, Nout_size, seg_width, num_segments]
            a_sigmoid_z = a_stack[None,...] * torch.sigmoid(z)                       # [nlen, Nout_size, seg_width, num_segments]

            # Gather slices for only the segments we want; this preserves order in 'segments'
            seg_t = torch.as_tensor(segments, device=x.device, dtype=torch.long)

            # dG/da_seg:
            #   derivative wrt a_seg[j]: Softplus(z_seg[j]).
            dG_da_segs = softplus_z.index_select(dim=3, index=seg_t)                 # [nlen, Nout_size, seg_width, len(segments)]

            # dG/db_seg:
            #   derivative wrt b_seg[j]: a_seg[j]*sigmoid(z_seg[j]).
            dG_db_segs = a_sigmoid_z.index_select(dim=3, index=seg_t)                # [nlen, Nout_size, seg_width, len(segments)]

            # dG/dK_seg:
            #   derivative wrt K_seg[j,m]: x[m]*a_seg[j]*sigmoid(z_seg[j]). Doing the outer-product in one shot for the chosen segments
            dG_dK_segs = torch.einsum('...m,...ojn->...omjn', x, dG_db_segs)         # [nlen, Nout_size, self.Nx_size, seg_width, len(segments)]
            dG_dK_segs = dG_dK_segs.reshape(nlen, self.Nout_size, self.Nx_size*self.seg_width, len(segments))

            # --------------------------------------------------------------
            # Concatenate in *(O , Psm , S)* order and then just *permute*
            # to *(O , S , Psm)* before flattening.  That gives true **OSTP**:
            #   * outermost axis = output
            #   * next           = segment
            #   * innermost      = parameter-block
            # --------------------------------------------------------------
            dG_block = torch.cat([dG_da_segs, dG_db_segs, dG_dK_segs], dim=2)  # (nlen,O,Psm,S)
            dG_block = dG_block.permute(0, 1, 3, 2)                            # (nlen,O,S,Psm)
            dG_block = dG_block.reshape(nlen, self.Nout_size, -1)              # (nlen,O,S*Psm)

            return dG_block

    # Param-Jacobian J_{f,θ} from cache (f‑semantics), packed OSTP  [B,O,P] or [B,P]
    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Return the analytic Jacobian in **OSTP** column order.

        Parameters
        ----------
        cache : dict        # produced by build_cache
        out_dim : int | None
            * None  -> shape (B,  O, P)  with all outputs
            *  int  -> shape (B,      P)  for the selected output
        """
        # ------------- unpack shapes / tensors already in the cache --------
        x_flat  = cache['x']                    # (B, Nx)
        a       = cache['a']                    # (O, W, S)
        sigma   = cache['sigma']                # (B, O, W, S)
        soft    = cache['soft']                 # (B, O, W, S)

        B, Nx   = x_flat.shape
        O, W, S = a.shape
        Pseg    = W * (2 + self.Nx_size)        # parameters per segment
        Ptot    = S * Pseg

        # ------------------------------------------------------------------
        # 1. partials w.r.t. *a*, *b*, *K*  (all stay in OSTP layout)
        # ------------------------------------------------------------------
        # dG/da  : Softplus(z)
        dG_da = soft                                    # (B, O, W, S)

        # dG/db  : a * sigmoid(z)
        dG_db = sigma * a.unsqueeze(0)                  # (B, O, W, S)

        # dG/dK  : x[m] * a * sigmoid(z)
        # result (B, O, Nx, W, S) → reshape param axis Nx*W
        dG_dK = torch.einsum('bm,bows->bomws', x_flat, dG_db) \
                    .reshape(B, O, Nx * W, S)           # (B, O, Nx*W, S)

        # ------------------------------------------------------------------
        # 2. concatenate parameter blocks, permute to (B,O,S,Pseg), flatten
        # ------------------------------------------------------------------
        dG_block = torch.cat([dG_da, dG_db, dG_dK], dim=2)   # (B,O,Pseg,S)
        dG_block = dG_block.permute(0, 1, 3, 2)              # (B,O,S,Pseg)
        J_full   = dG_block.reshape(B, O, Ptot)              # (B,O,P)

        # ------------------------------------------------------------------
        # 3. select a single output if requested
        # ------------------------------------------------------------------
        if out_dim is not None:
            return J_full[:, out_dim]             # (B,P)
        return J_full                                        # (B,O,P)

    @torch.no_grad()
    def segment_block_normal_from_cache(self, cache, *, normalize: bool = True):
        """
        Return exact per-(output, segment) normal-equation blocks.

        The blocks are in OSTP order and have shape ``[O, S, Pseg, Pseg]``,
        where ``S`` is the number of cached segments.  Row weights from
        ``sample_weights`` and a uniform ``row_weight_scalar`` are included so
        the result matches the Gauss-Newton operator used by LM/SPLA.
        """
        x_flat = cache['x']
        a = cache['a']
        sigma = cache['sigma']
        soft = cache['soft']
        B, Nx = int(x_flat.shape[0]), int(x_flat.shape[1])
        O, W, S_model = map(int, a.shape)
        S = int(cache.get("S", 0) or 0)
        Pseg = int(cache.get("Pseg", 0) or 0)
        if B <= 0 or O <= 0 or S <= 0 or S_model != S or Pseg <= 0 or Pseg != W * (2 + Nx):
            return None

        w = cache.get("sample_weights", None)
        if torch.is_tensor(w):
            w_bO = torch.as_tensor(w, device=x_flat.device, dtype=x_flat.dtype)
            if w_bO.ndim == 1:
                w_bO = w_bO[:, None]
            else:
                w_bO = w_bO.reshape(B, -1)
            if int(w_bO.shape[0]) != B:
                return None
            if int(w_bO.shape[1]) == 1 and O != 1:
                w_bO = w_bO.expand(B, O)
            elif int(w_bO.shape[1]) != O:
                return None
        else:
            w_bO = torch.ones(B, O, device=x_flat.device, dtype=x_flat.dtype)

        row_scalar = cache.get("row_weight_scalar", None)
        if row_scalar is not None:
            try:
                w_bO = w_bO * float(row_scalar)
            except Exception:
                return None

        blocks = torch.zeros(O, S, Pseg, Pseg, device=x_flat.device, dtype=x_flat.dtype)
        asig = a.unsqueeze(0) * sigma
        chunk = int(cache.get("segment_block_chunk_rows", 0) or 512)
        chunk = max(1, min(B, chunk))
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            xb = x_flat[b0:b1]
            soft_b = soft[b0:b1]
            asig_b = asig[b0:b1]
            wb = w_bO[b0:b1]
            da = soft_b.permute(1, 3, 0, 2).contiguous()
            db = asig_b.permute(1, 3, 0, 2).contiguous()
            dK = torch.einsum("bm,bows->osbmw", xb, asig_b).reshape(O, S, b1 - b0, Nx * W)
            phi = torch.cat((da, db, dK), dim=-1)
            blocks = blocks + torch.einsum("bo,osbp,osbq->ospq", wb, phi, phi)
        if normalize:
            blocks = blocks / float(max(1, B * O))

        segments = cache.get("segments", None)
        if torch.is_tensor(segments):
            seg_ids = segments.to(device=x_flat.device, dtype=torch.long).reshape(-1)
        else:
            seg_ids = torch.arange(S, device=x_flat.device, dtype=torch.long)
        if int(seg_ids.numel()) != S:
            return None

        return {
            "blocks": blocks.to(dtype=self.dtype).contiguous(),
            "segments": seg_ids.contiguous(),
            "Pseg": Pseg,
            "num_outputs": O,
            "normalized": bool(normalize),
        }

    def _selected_normal_weight(
        self,
        cache,
        out_dim,
        *,
        row_weight=None,
        row_weight_scalar=None,
    ):
        B = int(cache["x"].shape[0])
        O = int(cache.get("O", 1) or 1)
        if row_weight is not None:
            w = torch.as_tensor(row_weight, device=cache["x"].device, dtype=cache["x"].dtype)
            if w.ndim == 0:
                return w.reshape(1).expand(B)
            if w.ndim == 1:
                if int(w.numel()) == B:
                    return w.reshape(B)
                if int(w.numel()) == B * O:
                    return w.reshape(B, O)[:, int(out_dim)]
                raise NotImplementedError("row_weight length does not match selected-normal rows")
            w = w.reshape(B, -1)
            if int(w.shape[1]) == 1:
                return w[:, 0]
            if int(w.shape[1]) == O:
                return w[:, int(out_dim)]
            raise NotImplementedError("row_weight output dimension does not match selected-normal cache")
        if row_weight_scalar is not None:
            return float(row_weight_scalar)
        return None

    @torch.no_grad()
    def selected_normal_from_cache(
        self,
        cache,
        selected,
        out_dim=None,
        row_weight=None,
        row_weight_scalar=None,
        normalize: bool = False,
    ):
        """Return the selected principal normal block ``J_H^T W J_H``.

        ``selected`` is local to one output tile and packed in OSTP order.  The
        method is intentionally undamped and prior-free; callers add those terms
        at the optimizer layer.
        """
        x_flat = cache["x"]
        a = cache["a"]
        sigma = cache["sigma"]
        soft = cache["soft"]
        B, Nx = int(x_flat.shape[0]), int(x_flat.shape[1])
        O, W, S_model = map(int, a.shape)
        S = int(cache.get("S", 0) or 0)
        Pseg = int(cache.get("Pseg", 0) or 0)
        if B <= 0 or O <= 0 or S <= 0 or S_model != S or Pseg <= 0 or Pseg != W * (2 + Nx):
            return None
        if out_dim is None:
            if O != 1:
                raise NotImplementedError("selected_normal_from_cache requires out_dim for multi-output caches")
            out_dim = 0
        o = int(out_dim)
        if o < 0 or o >= O:
            raise IndexError(f"out_dim={o} out of range for O={O}")

        idx = torch.as_tensor(selected, device=x_flat.device, dtype=torch.long).reshape(-1)
        h = int(idx.numel())
        if h <= 0:
            return x_flat.new_zeros((0, 0), dtype=self.dtype)
        P_o = S * Pseg
        if bool(((idx < 0) | (idx >= P_o)).any().item()):
            raise IndexError("selected_normal indices out of bounds")

        seg = torch.div(idx, Pseg, rounding_mode="floor")
        rem = idx - seg * Pseg
        is_a = rem < W
        is_b = (rem >= W) & (rem < 2 * W)
        is_k = rem >= 2 * W
        H = torch.zeros(h, h, device=x_flat.device, dtype=x_flat.dtype)
        w = self._selected_normal_weight(cache, o, row_weight=row_weight, row_weight_scalar=row_weight_scalar)
        chunk = int(cache.get("selected_normal_chunk_rows", cache.get("segment_block_chunk_rows", 0)) or 512)
        chunk = max(1, min(B, chunk))
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            phi = torch.empty(b1 - b0, h, device=x_flat.device, dtype=x_flat.dtype)
            if bool(is_a.any().item()):
                cols = torch.nonzero(is_a, as_tuple=False).flatten()
                s = seg.index_select(0, cols)
                ww = rem.index_select(0, cols)
                phi[:, cols] = soft[b0:b1, o, ww, s]
            if bool(is_b.any().item()):
                cols = torch.nonzero(is_b, as_tuple=False).flatten()
                s = seg.index_select(0, cols)
                ww = (rem.index_select(0, cols) - W)
                phi[:, cols] = a[o, ww, s].unsqueeze(0) * sigma[b0:b1, o, ww, s]
            if bool(is_k.any().item()):
                cols = torch.nonzero(is_k, as_tuple=False).flatten()
                s = seg.index_select(0, cols)
                krem = rem.index_select(0, cols) - 2 * W
                m = torch.div(krem, W, rounding_mode="floor")
                ww = krem - m * W
                phi[:, cols] = (
                    a[o, ww, s].unsqueeze(0)
                    * sigma[b0:b1, o, ww, s]
                    * x_flat[b0:b1].index_select(1, m)
                )
            if torch.is_tensor(w):
                wb = w[b0:b1].to(device=x_flat.device, dtype=x_flat.dtype).reshape(-1, 1)
                H = H + phi.mT @ (wb * phi)
            elif w is not None:
                H = H + float(w) * (phi.mT @ phi)
            else:
                H = H + phi.mT @ phi
        if normalize:
            H = H / float(max(1, B * O))
        return H.to(dtype=self.dtype).contiguous()

    # ∂/∂x of param-Jacobian: J_{∂f/∂x,θ} for chosen segments  [B,O,Nx,S*Pseg]
    def grad_analytic_jacobian(self, x, segments):
        # Contrary to previous methods, this will not accept any number of batch dimensions.
        # It will only accept a single batch dimension, and the input x must be of shape [batch_size, Nx_size].
        # Because of broadcasting, it would be a pain to natively support multiple batch dimensions. However, it is possible to
        # use the method with multiple batch dimensions by reshaping the input x to have a single batch dimension, and then reshape out at the end.
        with torch.no_grad():
            a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

            # Stack the piecewise parameters
            a_stack = torch.stack(a_pieces, dim=-1)                                       # [Nout_size*seg_width, num_segments]
            b_stack = torch.stack(b_pieces, dim=-1)                                       # [Nout_size*seg_width, num_segments]
            K_stack = torch.stack(K_pieces, dim=-1)                                       # [Nout_size*Nx_size*seg_width, num_segments]

            # Reshape
            a_stack = a_stack.reshape(self.Nout_size, self.seg_width, self.num_segments)
            b_stack = b_stack.reshape(self.Nout_size, self.seg_width, self.num_segments)
            K_stack = K_stack.reshape(self.Nout_size, self.Nx_size, self.seg_width, self.num_segments)

            nlen = x.shape[0]

            z = torch.einsum('bm,omws->bows', x, K_stack) + b_stack.unsqueeze(0)          # [nlen, Nout_size, seg_width, num_segments]
            logistic_z = self.dact(z)                                                     # [nlen, Nout_size, seg_width, num_segments]
            logistic_prime_z = logistic_z * (1 - logistic_z)

            # ======================
            # d(∂G/∂x) / d(a)
            # ======================
            # grad_G(b,o,m) = sum_w [K(o,m,w)* a(o,w)* sigma(z)]
            # => partial wrt a(o,w): K(o,m,w)* sigma(z)
            dGrad_da = (
                K_stack.unsqueeze(0)                                                      # [1, Nout, Nx_size, seg_width, num_segments]
            * logistic_z.unsqueeze(2)                                                     # [batch, Nout, 1, seg_width, num_segments]
            )                                                                             # [nlen, Nout, Nx_size, seg_width, num_segments]

            # ======================
            # d(∂G/∂x) / d(b)
            # ======================
            # partial wrt b(o,w): K(o,m,w)* a(o,w)* sigma'(z)
            dGrad_db = (
                K_stack.unsqueeze(0)                                                      # [1, Nout, Nx_size, seg_width, num_segments]
            * a_stack.unsqueeze(1).unsqueeze(0)                                           # [1, Nout, 1, seg_width, num_segments]
            * logistic_prime_z.unsqueeze(2)                                               # [batch, Nout, 1, seg_width, num_segments]
            )                                                                             # [nlen, Nout, Nx_size, seg_width, num_segments]

            # ======================
            # d(∂G/∂x) / d(K)
            # ======================
            #  (a) front factor wrt K(o,m,w): => delta_{m,m'} * a(o,w)*sigma(z)
            #  (b) chain rule wrt K inside sigma(z): => K(o,m,w)*a(o,w)*sigma'(z)* x(b,m)
            #  We keep Nx_size both for m (the gradient dimension) and m' (the parameter dimension).
            #  So we build a 6D shape: [batch, Nout, Nx_size_grad, Nx_size_param, seg_width, num_segments].

            # (a) front factor:  a(o,w)*sigma(z), then multiply by identity => delta_{m,m'}.
            term1 = a_stack.unsqueeze(0) * logistic_z                                     # [batch, Nout, seg_width, num_segments]
            term1 = term1.unsqueeze(2).unsqueeze(3)                                       # [batch, Nout, 1, 1, seg_width, num_segments]
            term1 = term1.expand(-1, -1, self.Nx_size, self.Nx_size, -1, -1)
            I = torch.eye(self.Nx_size, device=x.device, dtype=x.dtype).view(1,1,self.Nx_size,self.Nx_size,1,1)
            term1 = term1 * I                                                             # [batch, Nout, Nx_size_grad, Nx_size_param, seg_width, num_segments]

            # (b) chain-rule:  K(o,m,w)*a(o,w)*sigma'(z)* x(b,m).
            # before unsqueeze: shape => [batch, Nout, Nx_size_param, seg_width, num_segments]
            term2 = (
                (K_stack * a_stack.unsqueeze(1))                                          # [Nout, Nx_size_param, seg_width, num_segments]
                .unsqueeze(0)                                                             # [1, Nout, Nx_size_param, seg_width, num_segments]
                * logistic_prime_z.unsqueeze(2)                                           # [batch, Nout, 1, seg_width, num_segments]
            )                                                                             # [batch, Nout, Nx_size_param, seg_width, num_segments].
            # We want a dimension for Nx_size_grad at index=3:
            term2 = term2.unsqueeze(3)                                                    # [batch, Nout, Nx_size_param, 1, seg_width, num_segments]
            term2 = term2.expand(-1, -1, -1, self.Nx_size, -1, -1)                        # [batch, Nout, Nx_size_param, Nx_size_grad, seg_width, num_segments]
            # Multiply by x(b,m) across dimension=3 (the "grad index"):
            term2 = term2 * x[:, None, None, :, None, None]

            dGrad_dK_6D = term1 + term2                                                   # [batch, Nout, Nx_size_grad, Nx_size_param, seg_width, num_segments]

            # Finally flatten Nx_size_param and seg_width => Nx_size_param*seg_width
            dGrad_dK = dGrad_dK_6D.reshape(nlen, self.Nout_size, self.Nx_size, self.Nx_size*self.seg_width, self.num_segments)

            # index_select for the chosen segments
            seg_t = torch.as_tensor(segments, device=x.device, dtype=torch.long)
            dGrad_da_segs = dGrad_da.index_select(dim=4, index=seg_t)                     # [nlen, Nout, Nx_size, seg_width, len(segments)]
            dGrad_db_segs = dGrad_db.index_select(dim=4, index=seg_t)                     # same shape
            dGrad_dK_segs = dGrad_dK.index_select(dim=4, index=seg_t)                     # [nlen, Nout, Nx_size, Nx_size*seg_width, len(segments)]

            dGrad_block = torch.cat([dGrad_da_segs, dGrad_db_segs, dGrad_dK_segs], dim=3) # [nlen, Nout, Nx_size, seg_width + seg_width + Nx_size*seg_width, len(segments)]
            # Swap the last two dimensions to bring segments before parameter structure
            dGrad_block = dGrad_block.permute(0, 1, 2, 4, 3)                              # [nlen, Nout, Nx_size, len(segments), params_per_segment_total]
            # Reshape to flatten segment and parameter structure dimensions as [..., seg1_params, seg2_params, ...]
            dGrad_block = dGrad_block.reshape(nlen, self.Nout_size, self.Nx_size, -1)

            return dGrad_block                                                            # [nlen, Nout, Nx_size, nparams_per_Nout]

    def grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Return the analytic Jacobian of the input-gradient map in **OSTP** order.

        Parameters
        ----------
        cache : dict
            Produced by ``build_cache``.
        out_dim : int | None
            * None  -> shape ``(B, O, Nx, P)``
            * int   -> shape ``(B, Nx, P)`` for the selected output.
        """
        with torch.no_grad():
            Nx = self.Nx_size
            W = cache["W"]
            S = cache["S"]
            Pseg = cache["Pseg"]
            O_total = cache["O"]

            a_all = cache["a"]            # [O, W, S]
            K_all = cache["K"]            # [O, Nx, W, S]
            sigma_all = cache["sigma"]    # [B, O, W, S]
            logp_all = sigma_all * (1.0 - sigma_all)
            x = cache["x"]                # [B, Nx]
            B = x.size(0)

            if out_dim is not None:
                o = int(out_dim)
                o_slice = slice(o, o + 1)
                O_proc = 1
            else:
                o_slice = slice(None)
                O_proc = O_total

            a = a_all[o_slice]                # [O_proc, W, S]
            K = K_all[o_slice]                # [O_proc, Nx, W, S]
            sigma = sigma_all[:, o_slice]     # [B, O_proc, W, S]
            logp = logp_all[:, o_slice]       # [B, O_proc, W, S]

            # d(∇f)/da = K * sigma
            J_grad_a = K.unsqueeze(0) * sigma.unsqueeze(2)  # [B, O, Nx, W, S]

            # d(∇f)/db = K * a * sigma'
            J_grad_b = (
                K.unsqueeze(0)
                * a.unsqueeze(0).unsqueeze(2)
                * logp.unsqueeze(2)
            )  # [B, O, Nx, W, S]

            # d(∇f)/dK = a*sigma*I + K*a*sigma'*x
            eye_nx = torch.eye(Nx, device=x.device, dtype=x.dtype).view(1, 1, Nx, Nx, 1, 1)
            a_sig = a.unsqueeze(0).unsqueeze(2).unsqueeze(3) * sigma.unsqueeze(2).unsqueeze(3)
            J_grad_K_t1 = a_sig * eye_nx  # [B, O, Nx_grad, Nx_param, W, S]

            tmp = (
                K.unsqueeze(0)
                * a.unsqueeze(0).unsqueeze(2)
                * logp.unsqueeze(2)
            )  # [B, O, Nx_grad, W, S]
            J_grad_K_t2 = tmp.unsqueeze(3) * x.view(B, 1, 1, Nx, 1, 1)
            J_grad_K = J_grad_K_t1 + J_grad_K_t2

            # Pack in OSTP order: [segment][a | b | K_flat]
            J_grad_a = J_grad_a.permute(0, 1, 2, 4, 3).contiguous()  # [B, O, Nx, S, W]
            J_grad_b = J_grad_b.permute(0, 1, 2, 4, 3).contiguous()  # [B, O, Nx, S, W]
            J_grad_K = (
                J_grad_K.permute(0, 1, 2, 5, 3, 4)
                .contiguous()
                .view(B, O_proc, Nx, S, Nx * W)
            )  # [B, O, Nx, S, NxW]

            J_seg = torch.cat([J_grad_a, J_grad_b, J_grad_K], dim=-1)  # [B, O, Nx, S, Pseg]
            J_flat = J_seg.view(B, O_proc, Nx, S * Pseg).to(self.dtype)

            if out_dim is not None:
                return J_flat[:, 0]
            return J_flat

    # ------------------------------------------------------------------
    # First‑order JVP/VJP in parameter space (f‑semantics):
    # ------------------------------------------------------------------

    # Param JVP: (J_{f,θ} · v)  [B,O] or [B]
    # ------------------------------------------------------------------
    # Fused matfree kernels
    #
    # The jvp/vjp below are hot: in matfree LM mode they run once per PCG
    # iteration (thousands of times per step).  They are GEMV/GEMM-shaped
    # reformulations of the reference implementations further down
    # (analytic_jvp_from_cache_reference / analytic_vjp_from_cache_reference,
    # kept for parity tests and as documentation of the original math).
    # The product a*sigma is invariant for the lifetime of a cache (one LM
    # linearization point), so it is computed once and memoized inside the
    # cache dict — rebuilding the cache invalidates it automatically.
    # ------------------------------------------------------------------

    def _fused_matvec_views(self, cache, out_dim):
        """Memoized flattened views of cached activations for jvp/vjp.

        Returns ``(softR, asigR)`` where for ``out_dim=None`` the shapes are
        ``[B, O, W*S]`` and for an integer ``out_dim`` they are ``[B, W*S]``,
        with ``asigR = a * sigma`` reshaped the same way.
        """
        key = "_fused_views_all" if out_dim is None else f"_fused_views_{int(out_dim)}"
        views = cache.get(key)
        if views is not None:
            return views
        W, S = cache['W'], cache['S']
        a, soft, sigma = cache['a'], cache['soft'], cache['sigma']
        B = soft.shape[0]
        if out_dim is None:
            O = soft.shape[1]
            softR = soft.reshape(B, O, W * S)
            asigR = (a.unsqueeze(0) * sigma).reshape(B, O, W * S)
        else:
            o = int(out_dim)
            softR = soft[:, o].reshape(B, W * S)
            asigR = (a[o].unsqueeze(0) * sigma[:, o]).reshape(B, W * S)
        views = (softR, asigR)
        cache[key] = views
        return views

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product  J v  using a forward-cache.

        Parameters
        ----------
        cache : dict
            Returned by build_cache; must contain
            'S', 'Pseg', 'W', 'O', 'x', 'a', 'sigma', 'soft'.
        v : torch.Tensor
            Search direction.  Shape
                (S*Pseg,)                 if out_dim is an int, or
                (O, S*Pseg)               if out_dim is None.
        out_dim : int or None
            None   : compute J v for **all** output dimensions at once shape:  (B, O)
            int    : compute only that output dimension  result shape:  (B,)  (i.e. last dim squeezed)

        Returns
        -------
        torch.Tensor    J v   (see shapes above)
        """
        Nx = self.Nx_size
        S, Pseg, W = cache['S'], cache['Pseg'], cache['W']
        x = cache['x']                                            # [B, Nx]
        softR, asigR = self._fused_matvec_views(cache, out_dim)

        if out_dim is not None:
            da, db, dK = self._split_p(
                v, W=W, S=S, Pseg=Pseg, Nx=Nx,
                single_output=True, O_dim_size=1
            )
            daR = da.reshape(W * S)
            dbR = db.reshape(W * S)
            dKR = dK.reshape(Nx, W * S)
            t = dbR + x @ dKR                                     # [B, WS]
            return softR @ daR + torch.einsum('bp,bp->b', asigR, t)   # [B]

        O = softR.shape[1]
        da, db, dK = self._split_p(
            v, W=W, S=S, Pseg=Pseg, Nx=Nx,
            single_output=False, O_dim_size=O
        )
        daR = da.reshape(O, W * S)
        dbR = db.reshape(O, W * S)
        dKR = dK.reshape(O, Nx, W * S)
        t = dbR.unsqueeze(1) + torch.matmul(x, dKR)               # [O, B, WS]
        Jv = torch.einsum('bop,op->bo', softR, daR)
        Jv = Jv + torch.einsum('bop,obp->bo', asigR, t)
        return Jv                                                 # [B, O]

    def analytic_jvp_multi_from_cache(self, cache, V, out_dim=None):
        """Batched Jacobian-vector products  J V  for R directions at once.

        Parameters
        ----------
        V : torch.Tensor of shape (R, S*Pseg)
            One direction per row.
        out_dim : int or None
            Batched products are supported for an explicit output dimension
            (or single-output models); multi-output ``out_dim=None`` callers
            should fall back to looping ``analytic_jvp_from_cache``.

        Returns
        -------
        torch.Tensor of shape (B, R)
        """
        if out_dim is None:
            if int(cache['O']) != 1:
                raise NotImplementedError(
                    "analytic_jvp_multi_from_cache requires out_dim or a single-output model"
                )
            out_dim = 0
        Nx = self.Nx_size
        S, Pseg, W = cache['S'], cache['Pseg'], cache['W']
        x = cache['x']                                            # [B, Nx]
        softR, asigR = self._fused_matvec_views(cache, out_dim)   # [B, WS]
        R = V.shape[0]
        da, db, dK = self._split_p(
            V, W=W, S=S, Pseg=Pseg, Nx=Nx,
            single_output=False, O_dim_size=R
        )
        daR = da.reshape(R, W * S)
        dbR = db.reshape(R, W * S)
        dKR = dK.reshape(R, Nx, W * S)
        JV = softR @ daR.t() + asigR @ dbR.t()                    # [B, R]
        # K-term without the [R,B,WS] intermediate: contract p first.
        G = torch.einsum('bp,rmp->brm', asigR, dKR)               # [B, R, Nx]
        JV = JV + torch.einsum('bm,brm->br', x, G)
        return JV

    def analytic_jvp_multi_all_from_cache(self, cache, V):
        """Batched JVPs for R directions across ALL outputs at once.

        The batched analogue of looping
        ``analytic_jvp_multi_from_cache(cache, V[:, o], out_dim=o)`` over o —
        one einsum pass instead of O separate kernel calls.  Composite
        chain rules (e.g. the dual stack's hidden interface) are the intended
        caller.

        Parameters
        ----------
        V : torch.Tensor of shape (R, O, S*Pseg)
            ``V[r, o]`` is a parameter direction for output ``o``'s block.

        Returns
        -------
        torch.Tensor of shape (B, R, O) with entries ``(J_o · V[r, o])(b)``.
        """
        Nx = self.Nx_size
        S, Pseg, W = cache['S'], cache['Pseg'], cache['W']
        x = cache['x']                                            # [B, Nx]
        softR, asigR = self._fused_matvec_views(cache, None)      # [B, O, WS]
        R, O = V.shape[0], V.shape[1]
        da, db, dK = self._split_p(
            V.reshape(R * O, -1), W=W, S=S, Pseg=Pseg, Nx=Nx,
            single_output=False, O_dim_size=R * O
        )
        daR = da.reshape(R, O, W * S)
        dbR = db.reshape(R, O, W * S)
        dKR = dK.reshape(R, O, Nx, W * S)
        JV = torch.einsum('bop,rop->bro', softR, daR)
        JV = JV + torch.einsum('bop,rop->bro', asigR, dbR)
        # K-term with p contracted first (mirrors the single-output kernel).
        G = torch.einsum('bop,romp->brom', asigR, dKR)            # [B, R, O, Nx]
        JV = JV + torch.einsum('bm,brom->bro', x, G)
        return JV

    # Reference (pre-fusion) implementation — kept verbatim for parity tests
    # and as documentation of the original elementwise math.
    def analytic_jvp_from_cache_reference(self, cache, v, out_dim=None):
        """Reference implementation of analytic_jvp_from_cache (see fused version above)."""
        Nx    = self.Nx_size
        S     = cache['S'];  Pseg  = cache['Pseg']
        W     = cache['W'];  O_tot = cache['O']
        x     = cache['x']                  # [B, Nx]
        a_all = cache['a']                  # [O, W, S]
        soft  = cache['soft']               # [B, O, W, S]
        sigma = cache['sigma']              # [B, O, W, S]

        if out_dim is not None:
            o = int(out_dim)
            o_slice, O_proc, single = slice(o, o+1), 1, True
        else:
            o_slice, O_proc, single = slice(None), O_tot, False

        a      = a_all[o_slice]             # [O_proc, W, S]
        soft_s = soft[:, o_slice]           # [B, O_proc, W, S]
        sig_s  = sigma[:, o_slice]          # [B, O_proc, W, S]

        δa, δb, δK = self._split_p(
            v, W=W, S=S, Pseg=Pseg, Nx=Nx,
            single_output=single, O_dim_size=O_proc
        )                                   # δa/δb:[O_proc,W,S], δK:[O_proc,Nx,W,S]

        Jv  = (soft_s * δa).sum((-2, -1))                          # [B, O_proc]
        Jv += (a * sig_s * δb).sum((-2, -1))                       # [B, O_proc]
        Jv += (a * sig_s * torch.einsum('bm,omws->bows', x, δK)).sum((-2, -1))

        return Jv.squeeze(1) if out_dim is not None else Jv        # [B] or [B,O_proc]

    # Param VJP: (J_{f,θ}ᵀ · v) packed OSTP  [O,P] or [1,P]
    def analytic_vjp_from_cache(self, cache, v, out_dim=None):
        """
        Vector-Jacobian product  Jᵀ @ v  using a forward-cache.

        Parameters
        ----------
        cache : dict returned by build_cache
            Keys: 'x' [B,Nx], 'a' [O,W,S], 'sigma' [B,O,W,S], 'soft' [B,O,W,S]
        v : torch.Tensor
            Vector to multiply, shape  (..., Nout_size)  or  (...,) for a single output.
            Batch dimensions must match cache['x'].
        out_dim : int or None
            If None compute all outputs at once, else only that output index.

        Returns
        -------
        torch.Tensor
            Shape  (O_proc,  S*Pseg)   where  Pseg = W*(2+Nx).
            Packing order inside the last dimension:
            [a_seg1, b_seg1, K_seg1_flat,  a_seg2, b_seg2, …]
        """
        Nx = self.Nx_size
        S, Pseg, W = cache['S'], cache['Pseg'], cache['W']
        x = cache['x']                                            # [B, Nx]
        B = x.shape[0]
        softR, asigR = self._fused_matvec_views(cache, out_dim)

        if out_dim is not None:
            w = v.reshape(B)
            ga = w @ softR                                        # [WS]
            gw = asigR * w.unsqueeze(1)                           # [B, WS]
            gb = gw.sum(0)                                        # [WS]
            gK = x.t() @ gw                                       # [Nx, WS]
            ga_ = ga.view(W, S).t()                               # [S, W]
            gb_ = gb.view(W, S).t()
            gK_ = gK.view(Nx, W, S).permute(2, 0, 1).reshape(S, Nx * W)
            JTv = torch.cat((ga_, gb_, gK_), dim=-1).reshape(1, S * Pseg)
            return JTv.to(self.dtype)

        O = softR.shape[1]
        w = v.reshape(B, O)
        ga = torch.einsum('bo,bop->op', w, softR)                 # [O, WS]
        gw = asigR * w.unsqueeze(-1)                              # [B, O, WS]
        gb = gw.sum(0)                                            # [O, WS]
        gK = torch.einsum('bm,bop->omp', x, gw)                   # [O, Nx, WS]
        ga_ = ga.view(O, W, S).permute(0, 2, 1)
        gb_ = gb.view(O, W, S).permute(0, 2, 1)
        gK_ = gK.view(O, Nx, W, S).permute(0, 3, 1, 2).reshape(O, S, Nx * W)
        JTv = torch.cat((ga_, gb_, gK_), dim=-1).reshape(O, S * Pseg)
        return JTv.to(self.dtype)

    def analytic_vjp_multi_from_cache(self, cache, V, out_dim=None):
        """Batched vector-Jacobian products  Jᵀ V  for R vectors at once.

        Parameters
        ----------
        V : torch.Tensor of shape (B, R)
            One residual-space vector per column.
        out_dim : int or None
            Batched products are supported for an explicit output dimension
            (or single-output models); multi-output ``out_dim=None`` callers
            should fall back to looping ``analytic_vjp_from_cache``.

        Returns
        -------
        torch.Tensor of shape (R, S*Pseg) packed like analytic_vjp_from_cache.
        """
        if out_dim is None:
            if int(cache['O']) != 1:
                raise NotImplementedError(
                    "analytic_vjp_multi_from_cache requires out_dim or a single-output model"
                )
            out_dim = 0
        Nx = self.Nx_size
        S, Pseg, W = cache['S'], cache['Pseg'], cache['W']
        x = cache['x']                                            # [B, Nx]
        B = x.shape[0]
        softR, asigR = self._fused_matvec_views(cache, out_dim)   # [B, WS]
        Wm = V.reshape(B, -1)                                     # [B, R]
        R = Wm.shape[1]
        ga = Wm.t() @ softR                                       # [R, WS]
        gb = Wm.t() @ asigR                                       # [R, WS]
        # gK[r,m,p] = sum_b x[b,m] * asigR[b,p] * W[b,r]: contract b via one
        # GEMM over the small [B, Nx, R] outer product.
        XW = torch.einsum('bm,br->bmr', x, Wm)                    # [B, Nx, R]
        gK = torch.einsum('bmr,bp->rmp', XW, asigR)               # [R, Nx, WS]
        ga_ = ga.view(R, W, S).permute(0, 2, 1)
        gb_ = gb.view(R, W, S).permute(0, 2, 1)
        gK_ = gK.reshape(R, Nx, W, S).permute(0, 3, 1, 2).reshape(R, S, Nx * W)
        JTV = torch.cat((ga_, gb_, gK_), dim=-1).reshape(R, S * Pseg)
        return JTV.to(self.dtype)

    def analytic_vjp_multi_all_from_cache(self, cache, U):
        """Batched VJPs for R vectors across ALL outputs at once.

        The batched analogue of looping
        ``analytic_vjp_multi_from_cache(cache, U[..., o], out_dim=o)`` over o.
        Packing per output matches ``analytic_vjp_from_cache``.

        Parameters
        ----------
        U : torch.Tensor of shape (B, R, O)
            ``U[:, r, o]`` is a residual-space vector for output ``o``.

        Returns
        -------
        torch.Tensor of shape (R, O, S*Pseg) with rows ``J_oᵀ · U[:, r, o]``.
        """
        Nx = self.Nx_size
        S, Pseg, W = cache['S'], cache['Pseg'], cache['W']
        x = cache['x']                                            # [B, Nx]
        softR, asigR = self._fused_matvec_views(cache, None)      # [B, O, WS]
        R, O = U.shape[1], U.shape[2]
        ga = torch.einsum('bro,bop->rop', U, softR)               # [R, O, WS]
        gb = torch.einsum('bro,bop->rop', U, asigR)               # [R, O, WS]
        # gK[r,o,m,p] = sum_b x[b,m] U[b,r,o] asigR[b,o,p]: contract b via the
        # small [B, R, O, Nx] outer product (mirrors the single-output kernel).
        XU = torch.einsum('bm,bro->brom', x, U)                   # [B, R, O, Nx]
        gK = torch.einsum('brom,bop->romp', XU, asigR)            # [R, O, Nx, WS]
        ga_ = ga.view(R, O, W, S).permute(0, 1, 3, 2)             # [R, O, S, W]
        gb_ = gb.view(R, O, W, S).permute(0, 1, 3, 2)
        gK_ = gK.reshape(R, O, Nx, W, S).permute(0, 1, 4, 2, 3).reshape(R, O, S, Nx * W)
        return torch.cat((ga_, gb_, gK_), dim=-1).reshape(R, O, S * Pseg).to(self.dtype)

    def _normal_row_weight(self, cache, out_dim, row_weight=None, row_weight_scalar=None):
        B = int(cache['x'].shape[0])
        if row_weight is not None:
            w = torch.as_tensor(row_weight, device=cache['x'].device, dtype=cache['x'].dtype)
            if w.ndim == 1:
                if int(w.numel()) != B:
                    raise NotImplementedError("row_weight length does not match batch size")
                return w.reshape(B)
            w = w.reshape(B, -1)
            if out_dim is not None:
                return w[:, int(out_dim)]
            if int(w.shape[1]) == 1:
                return w[:, 0]
            raise NotImplementedError("normal_matvec requires out_dim for multi-output row weights")
        if row_weight_scalar is not None:
            return float(row_weight_scalar)
        return None

    def normal_matvec_from_cache(self, cache, v, out_dim=None, row_weight=None, row_weight_scalar=None):
        """Direct ``J_f^T W J_f v`` for one selected output.

        This fuses the G-model JVP and VJP algebra so the largest temporary is
        ``B x (Nx + 1)`` rather than ``B x (W*S)`` on the VJP side.
        """
        if out_dim is None:
            if int(cache['O']) != 1:
                raise NotImplementedError("normal_matvec_from_cache requires out_dim or a single-output cache")
            out_dim = 0
        Nx = self.Nx_size
        S, Pseg, W = cache['S'], cache['Pseg'], cache['W']
        x = cache['x']
        softR, asigR = self._fused_matvec_views(cache, out_dim)
        da, db, dK = self._split_p(
            v.reshape(-1), W=W, S=S, Pseg=Pseg, Nx=Nx,
            single_output=True, O_dim_size=1
        )
        daR = da.reshape(W * S)
        dbR = db.reshape(W * S)
        dKR = dK.reshape(Nx, W * S)

        C = torch.cat((dbR.reshape(-1, 1), dKR.t()), dim=1)
        T = asigR @ C
        u = softR @ daR + T[:, 0] + (x * T[:, 1:]).sum(dim=1)

        w = self._normal_row_weight(cache, out_dim, row_weight=row_weight, row_weight_scalar=row_weight_scalar)
        if torch.is_tensor(w):
            u = w * u
        elif w is not None:
            u = float(w) * u

        R = torch.cat((u.reshape(-1, 1), u.reshape(-1, 1) * x), dim=1)
        gout = asigR.t() @ R
        ga = softR.t() @ u
        gb = gout[:, 0]
        gK = gout[:, 1:].t()
        ga_ = ga.view(W, S).t()
        gb_ = gb.view(W, S).t()
        gK_ = gK.reshape(Nx, W, S).permute(2, 0, 1).reshape(S, Nx * W)
        return torch.cat((ga_, gb_, gK_), dim=-1).reshape(S * Pseg).to(self.dtype)

    def normal_matmat_from_cache(self, cache, V, out_dim=None, row_weight=None, row_weight_scalar=None):
        """Direct block product ``J_f^T W J_f V`` for one selected output."""
        if V.dim() == 1:
            return self.normal_matvec_from_cache(
                cache, V, out_dim=out_dim, row_weight=row_weight, row_weight_scalar=row_weight_scalar
            ).reshape(-1, 1)
        if out_dim is None:
            if int(cache['O']) != 1:
                raise NotImplementedError("normal_matmat_from_cache requires out_dim or a single-output cache")
            out_dim = 0
        Nx = self.Nx_size
        S, Pseg, W = cache['S'], cache['Pseg'], cache['W']
        x = cache['x']
        softR, asigR = self._fused_matvec_views(cache, out_dim)
        Vt = V.t().contiguous()
        Rhs = int(Vt.shape[0])
        da, db, dK = self._split_p(
            Vt, W=W, S=S, Pseg=Pseg, Nx=Nx,
            single_output=False, O_dim_size=Rhs
        )
        daR = da.reshape(Rhs, W * S)
        dbR = db.reshape(Rhs, W * S)
        dKR = dK.reshape(Rhs, Nx, W * S)

        U = softR @ daR.t() + asigR @ dbR.t()
        G = torch.einsum("bp,rmp->brm", asigR, dKR)
        U = U + torch.einsum("bm,brm->br", x, G)

        w = self._normal_row_weight(cache, out_dim, row_weight=row_weight, row_weight_scalar=row_weight_scalar)
        if torch.is_tensor(w):
            U = w.reshape(-1, 1) * U
        elif w is not None:
            U = float(w) * U

        ga = U.t() @ softR
        gb = U.t() @ asigR
        XU = torch.einsum("bm,br->bmr", x, U)
        gK = torch.einsum("bmr,bp->rmp", XU, asigR)
        ga_ = ga.view(Rhs, W, S).permute(0, 2, 1)
        gb_ = gb.view(Rhs, W, S).permute(0, 2, 1)
        gK_ = gK.reshape(Rhs, Nx, W, S).permute(0, 3, 1, 2).reshape(Rhs, S, Nx * W)
        return torch.cat((ga_, gb_, gK_), dim=-1).reshape(Rhs, S * Pseg).t().contiguous().to(self.dtype)

    # Reference (pre-fusion) implementation — kept verbatim for parity tests
    # and as documentation of the original elementwise math.
    def analytic_vjp_from_cache_reference(self, cache, v, out_dim=None):
        """Reference implementation of analytic_vjp_from_cache (see fused version above)."""
        # ---------- constants & shapes ------------------------------------
        Nx       = self.Nx_size

        S        = cache['S']
        Pseg     = cache['Pseg']
        W        = cache['W']
        x        = cache['x']          # [B, Nx]
        a        = cache['a']          # [O, W, S]
        sigma    = cache['sigma']      # [B, O, W, S]
        soft     = cache['soft']       # [B, O, W, S]

        B, O = sigma.shape[0], sigma.shape[1]

        # ---------- slice output dimension if requested -------------------
        if out_dim is not None:
            o_slice = slice(out_dim, out_dim + 1)
            O_proc  = 1
            v_flat  = v.reshape(B, 1)                                  # [B,1]
            a       = a[o_slice]                                       # [1,W,S]
            sigma   = sigma[:, o_slice]                                # [B,1,W,S]
            soft    = soft[:,  o_slice]                                # [B,1,W,S]
        else:
            O_proc  = O
            v_flat  = v.reshape(B, O_proc)                             # [B,O]

        # ---------- Jᵀ v  components --------------------------------------
        Ja = torch.einsum('bo,bows->ows', v_flat, soft)                # [O_proc,W,S]
        Jb = torch.einsum('bo,bows->ows', v_flat, sigma) * a           # [O_proc,W,S]
        JK = torch.einsum('bo,bm,bows->omws', v_flat, x, sigma) * a.unsqueeze(1)  # [O_proc,Nx,W,S]

        # ---------- pack to  (O_proc, S*Pseg) -----------------------------
        Ja = Ja.permute(0, 2, 1).contiguous()                          # [O_proc,S,W]
        Jb = Jb.permute(0, 2, 1).contiguous()
        JK = JK.permute(0, 3, 1, 2).contiguous().view(O_proc, S, Nx*W) # [O_proc,S,NxW]

        JTv = torch.cat((Ja, Jb, JK), dim=-1)                          # [O_proc,S,Pseg]
        return JTv.view(O_proc, S*Pseg).to(self.dtype)

    # ------------------------------------------------------------------
    # Gauss-Newton/LM in parameter space for f:
    # ------------------------------------------------------------------

    # Gauss–Newton/LM Hessian in θ for f: J_{f,θ}ᵀ J_{f,θ}  [O,P,P] or [1,P,P]
    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Build the *full* Gauss-Newton / LM Hessian block Jᵀ J from tensors already present in cache.

        Parameters
        ----------
        cache : dict               # produced by build_cache
        out_dim : int | None
            * None - all outputs   (O_proc = Nout_size)
            * k    - only output k (O_proc = 1)

        Returns
        -------
        H : torch.Tensor           # shape (O_proc, S*Pseg, S*Pseg) with Pseg = W*(2+Nx)
        """
        with torch.no_grad():
            # ---------- unpack cached tensors ----------
            W      = cache['W']           # seg width
            Nx     = self.Nx_size
            S      = cache['S']
            Pseg   = cache['Pseg']        # W*(2+Nx)
            a      = cache['a']           # [O, W, S]
            sigma  = cache['sigma']       # [B, O, W, S]
            soft   = cache['soft']        # [B, O, W, S]
            x_flat = cache['x']           # [B, Nx]

            O_tot  = a.size(0)

            # ---------- select outputs ----------
            if out_dim is None:
                o_slice = slice(None)
                O_proc  = O_tot
            else:
                o_slice = slice(out_dim, out_dim + 1)
                O_proc  = 1

            a      = a[o_slice]                 # [O_proc, W, S]
            sigma  = sigma[:, o_slice]          # [B, O_proc, W, S]
            soft   = soft[:, o_slice]           # [B, O_proc, W, S]

            B      = sigma.size(0)              # batch size

            # ---------- build per-sample Jacobian pieces --------------------
            # J_a  : soft                              [B, O, W, S]
            # J_b  : (a · sigma)                       [B, O, W, S]
            # J_K  : (x_m · a · sigma)  for each m     [B, O, Nx, W, S]

            J_a = soft                                            # [B,O,W,S]
            J_b = sigma * a.unsqueeze(0)                          # [B,O,W,S]

            # Compute J_K with one ein-sum:  (B,Nx) x (B,O,W,S) -> (B,O,Nx,W,S)
            J_K = torch.einsum('bm,bows->bomws', x_flat, sigma)   # [B,O,Nx,W,S]
            J_K.mul_(a.unsqueeze(1))                              # multiply by 'a'

            # ---------- reshape & concatenate -------------------------------
            # Put segment (S) first -> easier to flatten to [S*Pseg]

            # J_a , J_b  ->  [B,O,S,W]
            J_a = J_a.permute(0, 1, 3, 2).contiguous()
            J_b = J_b.permute(0, 1, 3, 2).contiguous()

            # J_K        ->  [B,O,S,Nx*W]
            J_K = J_K.permute(0, 1, 4, 2, 3).contiguous().view(B, O_proc, S, Nx * W)

            # now concatenate on the last dim:  [B,O,S, Pseg]
            J_seg = torch.cat([J_a, J_b, J_K], dim=-1)

            # finally flatten segments:          [B,O, S*Pseg]
            J_flat = J_seg.view(B, O_proc, S * Pseg)

            # ---------- accumulate H = Σ_b JᵀJ -------------------------------
            # einsum over batch:  (B,O,i)ᵀ · (B,O,j)  ->  (O,i,j)
            sw = cache.get('sample_weights')
            if sw is None:                                                          # w -> [B, O] or [B]
                # JᵀJ via BLAS syrk (half the GEMM FLOPs, exactly symmetric);
                # falls back to a plain GEMM when syrk is unavailable.
                if O_proc == 1:
                    Jm = J_flat.reshape(B, -1)
                    H = syrk_gram(Jm)
                    if H is None:
                        H = Jm.transpose(0, 1) @ Jm
                    H = H.unsqueeze(0)                                              # [1, P, P]
                else:
                    H = torch.bmm(J_flat.permute(1, 2, 0), J_flat.permute(1, 0, 2))  # [O_proc, P, P]
            else:                                                                   # w -> [B, O]
                sw = torch.as_tensor(sw, device=J_flat.device, dtype=J_flat.dtype)
                if out_dim is None and sw.ndim == 2 and sw.size(1) == O_tot:        # [B,O]
                    w = sw
                elif out_dim is not None and sw.ndim == 2 and sw.size(1) == O_tot:
                    w = sw[:, out_dim:out_dim+1]                                    # [B,1]
                else:                                                               # [B] or [B,1]
                    w = sw if sw.ndim == 2 else sw[:, None]                         # [B,1]
                H = torch.einsum('by,byi,byj->yij', w, J_flat, J_flat)

            return H.to(self.dtype)

    def analytic_normal_equations_from_cache(self, cache, rhs, out_dim=None):
        """
        Fused ``J^T rhs``, ``J^T W J`` and diagonal from one cached Jacobian.

        This is a performance helper for cached multi-batch direct solves.  It
        keeps the public derivative API unchanged while avoiding three separate
        reconstructions of the same per-sample Jacobian pieces.
        """
        with torch.no_grad():
            W = cache['W']
            Nx = self.Nx_size
            S = cache['S']
            Pseg = cache['Pseg']
            a = cache['a']
            sigma = cache['sigma']
            soft = cache['soft']
            x_flat = cache['x']

            O_tot = a.size(0)
            if out_dim is None:
                o_slice = slice(None)
                O_proc = O_tot
            else:
                o_slice = slice(out_dim, out_dim + 1)
                O_proc = 1

            a = a[o_slice]
            sigma = sigma[:, o_slice]
            soft = soft[:, o_slice]

            B = sigma.size(0)
            rhs_flat = torch.as_tensor(rhs, device=x_flat.device, dtype=x_flat.dtype).reshape(B, O_proc)

            J_a = soft
            J_b = sigma * a.unsqueeze(0)
            J_K = torch.einsum('bm,bows->bomws', x_flat, sigma)
            J_K.mul_(a.unsqueeze(1))

            J_a = J_a.permute(0, 1, 3, 2).contiguous()
            J_b = J_b.permute(0, 1, 3, 2).contiguous()
            J_K = J_K.permute(0, 1, 4, 2, 3).contiguous().view(B, O_proc, S, Nx * W)
            J_flat = torch.cat([J_a, J_b, J_K], dim=-1).view(B, O_proc, S * Pseg)

            JTrhs = torch.einsum('bo,boi->oi', rhs_flat, J_flat)

            sw = cache.get('sample_weights')
            if sw is None:
                if O_proc == 1:
                    Jm = J_flat.reshape(B, -1)
                    H = syrk_gram(Jm)
                    if H is None:
                        H = Jm.transpose(0, 1) @ Jm
                    H = H.unsqueeze(0)
                else:
                    H = torch.bmm(J_flat.permute(1, 2, 0), J_flat.permute(1, 0, 2))
            else:
                sw = torch.as_tensor(sw, device=J_flat.device, dtype=J_flat.dtype)
                if out_dim is None and sw.ndim == 2 and sw.size(1) == O_tot:
                    w = sw
                elif out_dim is not None and sw.ndim == 2 and sw.size(1) == O_tot:
                    w = sw[:, out_dim:out_dim + 1]
                else:
                    w = sw if sw.ndim == 2 else sw[:, None]
                H = torch.einsum('bo,boi,boj->oij', w, J_flat, J_flat)

            diag = torch.diagonal(H, dim1=-2, dim2=-1).contiguous()
            return JTrhs.to(self.dtype), H.to(self.dtype), diag.to(self.dtype)

    # Exact diagonal of Gauss–Newton/LM Hessian in θ for f  [O,P] or [1,P]
    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton / LM Hessian JᵀJ, re-using the tensors
        prefetched in `build_cache`.

        Parameters
        ----------
        cache : dict
            From `build_cache`.  Must contain 'x', 'a', 'sigma', 'soft' and
            (optionally) 'sample_weights'.
        out_dim : int | None
            * None - return all output dimensions  ->  (O,   S*Pseg)
            * k    - return only output k         ->  (1,   S*Pseg)

        Returns
        -------
        torch.Tensor
            Diagonal of H with the shapes described above, dtype identical to the
            network parameters.
        """
        # ----------------------------------------------------------- constants --
        Nx      = self.Nx_size
        S       = cache['S']
        W       = cache['W']
        Pseg    = cache['Pseg']            # W*(2+Nx)

        a       = cache['a']               # [O, W, S]
        sigma   = cache['sigma']           # [B, O, W, S]
        soft    = cache['soft']            # [B, O, W, S]
        x_flat  = cache['x']               # [B, Nx]
        w       = cache.get('sample_weights')   # None | [B] | [B,O]

        B, Otot = sigma.size(0), sigma.size(1)

        # --------------------------------------------------- select outputs ----
        if out_dim is not None:                 # only one output
            o_slc  = slice(out_dim, out_dim + 1)
            a      = a[o_slc]                              # [1,W,S]
            sigma  = sigma[:, o_slc]                       # [B,1,W,S]
            soft   = soft[:,  o_slc]                       # [B,1,W,S]
            if isinstance(w, torch.Tensor) and w.ndim == 2:
                w = w[..., o_slc]                          # [B,1]
            Oproc = 1
        else:                                              # all outputs
            Oproc = Otot

        # ------------------------------------------------ weights --------------
        if w is None:
            w_bO  = torch.ones((B, Oproc), device=x_flat.device, dtype=x_flat.dtype)
        elif w.ndim == 1:                                  # [B]
            w_bO  = w[:, None]                             # broadcast to (B,1)
        else:                                              # [B,O]
            w_bO  = w                                      # already (B,O)

        # reshape helpers -------------------------------------------------------
        def _wsq(t):                                       # weighted square & sum
            # t shape matches sigma / soft:  [B,O,W,S]  or broadcastable to it
            sq = t**2
            if w_bO.ndim == 2: sq = sq * w_bO[..., None, None]
            return sq.sum(dim=0)                           # -> [O,W,S]

        # (1) a-parameters -------------------------------------------------------
        #   J_a = soft
        diag_a = _wsq(soft)                                # [O,W,S]

        # (2) b-parameters -------------------------------------------------------
        #   J_b = a * sigma
        diag_b = _wsq(a.unsqueeze(0) * sigma)              # [O,W,S]

        # (3) K-parameters -------------------------------------------------------
        #   J_K(…,m) = x_m * a * sigma
        #             ⇒ square term = x_m² * (a*sigma)²
        term2   = (a.unsqueeze(0) * sigma)**2              # [B,O,W,S]
        if w_bO.ndim == 2: term2 = term2 * w_bO[..., None, None]
        xsq     = (x_flat**2)                              # [B,Nx]
        diag_K  = torch.einsum('bm,bows->omws', xsq, term2)  # [O,Nx,W,S]

        # ------------------------------------------------- pack & return -------
        diag_a = diag_a.permute(0, 2, 1).contiguous()           # [O,S,W]
        diag_b = diag_b.permute(0, 2, 1).contiguous()
        diag_K = diag_K.permute(0, 3, 1, 2).contiguous()        # [O,S,Nx,W]
        diag_K = diag_K.view(Oproc, S, Nx*W)                    # [O,S,NxW]

        diag = torch.cat((diag_a, diag_b, diag_K), dim=-1)      # [O,S,Pseg]
        return diag.view(Oproc, S*Pseg).to(self.dtype)

    # ------------------------------------------------------------------
    # Gradient model (∂f/∂x) in parameter space:
    # ------------------------------------------------------------------

    # Param JVP for gradient model: (J_{∂f/∂x,θ} · v)  [B,O,Nx] or [B,Nx]
    def grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product for the gradient: J_grad @ v using a forward-cache.

        Parameters
        ----------
        cache : dict
            Returned by build_cache; must contain necessary tensors.
            Requires: 'W', 'S', 'Pseg', 'O', 'x', 'a', 'K', 'sigma'.
        v : torch.Tensor
            Search direction (tangent vector). Shape:
                (S*Pseg,)           if out_dim is an int, OR
                (O, S*Pseg)         if out_dim is None.
        out_dim : int or None
            None: Compute Jv for all output dimensions. Result shape: [B, O, Nx].
            int:  Compute for a single output dimension. Result shape: [B, Nx].

        Returns
        -------
        torch.Tensor
            J_grad @ v. Shape depends on out_dim.
        """
        with torch.no_grad():
            # ----- cached tensors & constants ---------------------------------
            Nx      = self.Nx_size
            W       = cache['W']            # seg-width
            S       = cache['S']            # #segments in this block
            Pseg    = cache['Pseg']         # W*(2+Nx)
            O_total = cache['O']            # Total number of outputs from cache

            a_all   = cache['a']            # [O,      W, S]
            K_all   = cache['K']            # [O,  Nx, W, S]
            sigma_all = cache['sigma']      # [B,  O,  W, S]
            logp_all = sigma_all * (1. - sigma_all) # σ′(z)
            x       = cache['x']            # [B, Nx]

            sigma_all.shape[0]

            # ----- Slice output dim & unpack v ------------------------------
            if out_dim is not None:
                o = int(out_dim); o_slice = slice(o, o+1); O_proc = 1; single_output = True
                δa_slice, δb_slice, δK_slice = self._split_p(
                    v, W=W, S=S, Pseg=Pseg, Nx=Nx, single_output=single_output, O_dim_size=O_proc
                )
            else:
                o_slice = slice(None); O_proc = O_total; single_output = False
                δa_slice, δb_slice, δK_slice = self._split_p(
                    v, W=W, S=S, Pseg=Pseg, Nx=Nx, single_output=single_output, O_dim_size=O_proc
                )

            # ----- Restrict cached tensors (views) --------------------------
            a_slice     = a_all[o_slice]            # [O_proc, W, S]
            K_slice     = K_all[o_slice]            # [O_proc, Nx, W, S]
            sigma_slice = sigma_all[:, o_slice]     # [B, O_proc, W, S]
            logp_slice  = logp_all[:, o_slice]      # [B, O_proc, W, S]

            # ----- Term from δa ---------------------------------------------
            # term_a(b,o,m) = Σ_{w,s} K(o,m,w,s) * σ(b,o,w,s) * δa(o,w,s)
            term_a = torch.einsum('omws, bows, ows -> bom',
                                  K_slice, sigma_slice, δa_slice)

            # ----- Term from δb (Chain Rule) --------------------------------
            # term_b(b,o,m) = Σ_{w,s} K(o,m,w,s) * a(o,w,s) * σ'(b,o,w,s) * δb(o,w,s)
            term_b = torch.einsum('omws, ows, bows, ows -> bom',
                                  K_slice, a_slice, logp_slice, δb_slice)

            # ----- Terms from δK ---------------------------------------------
            # Term 1 (Direct)
            # term_k1(b,o,m) = Σ_{w,s} a(o,w,s) * σ(b,o,w,s) * δK(o,m,w,s)
            term_k1 = torch.einsum('ows, bows, omws -> bom',
                                   a_slice, sigma_slice, δK_slice)

            # Term 2 (Chain Rule)
            # δz(b,o,w,s) = Σ_{m'} x(b,m') * δK(o,m',w,s)
            delta_z = torch.einsum('bm, omws -> bows', x, δK_slice) # [B, O_proc, W, S]
            # δσ(b,o,w,s) = σ'(b,o,w,s) * δz(b,o,w,s)
            delta_sigma = logp_slice * delta_z                     # [B, O_proc, W, S]
            # term_k2(b,o,m) = Σ_{w,s} K(o,m,w,s) * a(o,w,s) * δσ(b,o,w,s)
            term_k2 = torch.einsum('omws, ows, bows -> bom',
                                   K_slice, a_slice, delta_sigma)

            # ----- Combine terms ---------------------------------------------
            Jv = term_a + term_b + term_k1 + term_k2    # [B, O_proc, Nx]

            # ----- Final formatting ------------------------------------------
            if single_output:
                Jv = Jv.squeeze(1) # Remove O_proc dimension -> [B, Nx]

            return Jv.to(self.dtype)

    # Param VJP for gradient model: (J_{∂f/∂x,θ}ᵀ · v) packed OSTP  [O,P] or [1,P]
    def grad_analytic_vjp_from_cache(self, cache, v, out_dim=None):
        """
        Vector-Jacobian product for the gradient model:

            grad_G(b,o,m) = Σ_{w,s}  K_{o,m,w,s} · a_{o,w,s} · σ(z_{b,o,w,s}),
            z   = x·K + b,          σ(z) = sigmoid(z).

        Parameters
        ----------
        cache : dict  -  returned by build_cache
        v     : tensor
            shape (B, O_proc, Nx) if out_dim is None
                (B, Nx)         otherwise.
        out_dim : int | None
            None ⇒ all outputs;  k ⇒ only that output.

        Returns
        -------
        g : tensor   shape (O_proc, S*Pseg)  with Pseg = W*(2+Nx)
        """
        with torch.no_grad():
            # ----- cached tensors & constants ---------------------------------
            Nx      = self.Nx_size
            W       = cache['W']            # seg-width
            S       = cache['S']            # #segments in this block
            Pseg    = cache['Pseg']         # W*(2+Nx)

            a       = cache['a']            # [O,      W, S]
            K       = cache['K']            # [O,  Nx, W, S]
            sigma   = cache['sigma']        # [B,  O,  W, S]
            logp    = sigma * (1. - sigma)  # σ′(z) = sigmoid_prime
            x       = cache['x']            # [B, Nx]

            B, O_total = sigma.shape[0], sigma.shape[1]

            # ----- slice one output if requested ------------------------------
            if out_dim is None:
                o_slice = slice(None)
                O_proc  = O_total
                v_t     = v.reshape(B, O_total, Nx)         # [B,O,Nx]
            else:
                o       = int(out_dim)
                o_slice = slice(o, o + 1)
                O_proc  = 1
                v_t     = v.reshape(B, 1, Nx)               # [B,1,Nx]

            # restrict cached tensors (views)
            a_slice = a[o_slice]              # [O_proc,      W, S]
            K_slice = K[o_slice]              # [O_proc,  Nx, W, S]
            sigma_slice = sigma[:, o_slice]   # [B,  O_proc,  W, S]
            logp_slice  = logp[:, o_slice]    # ditto

            # ----- Derivative w.r.t. a ---------------------------------------
            # g_a(o,w,s) = Σ_{b,m} v(b,o,m) * K(o,m,w,s) * σ(b,o,w,s)
            temp_K = torch.einsum('bom,omws->bows', v_t, K_slice)      # [B,O_proc,W,S]
            g_a = (temp_K * sigma_slice).sum(dim=0)                   # [O_proc,W,S]

            # ----- Derivative w.r.t. b ---------------------------------------
            # g_b(o,w,s) = Σ_{b,m} v(b,o,m) * K(o,m,w,s) * σ'(b,o,w,s) * a(o,w,s)
            g_b = (temp_K * logp_slice).sum(dim=0) * a_slice          # [O_proc,W,S]

            # ----- Derivative w.r.t. K ---------------------------------------
            # g_K = term1 + term2

            # # term 1 (Direct dependence): g_K(o,m,w,s) = Σ_b v(b,o,m) * a(o,w,s) * σ(b,o,w,s)
            # term1 = a_slice.unsqueeze(1) * torch.einsum('bom,bows->omws', v_t, sigma_slice) # [O_proc,Nx,W,S]

            # # term 2 (Chain Rule): g_K(o,m,w,s) = a(o,w,s) * Σ_b [ x(b,m) * σ'(b,o,w,s) * (Σ_{o_in,m_in} v(b,o_in,m_in) * K(o_in,m_in,w,s)) ]
            # # Note: K (full, not sliced) is used for the inner sum over o_in.
            # temp_vK = torch.einsum('bom,omws->bws', v_t, K_slice)          # [B,W,S] <- Uses K_slice, consistent with derivative index o'
            # inner_sum = torch.einsum('bm,bows,bws->omws', x, logp_slice, temp_vK) # [O_proc,Nx,W,S]
            # term2 = a_slice.unsqueeze(1) * inner_sum                      # [O_proc,Nx,W,S]


            # term 1 (direct): g_K_dir[o,m,w,s] = a[o,w,s] * Σ_b v[b,o,m] * σ[b,o,w,s]
            term1 = a_slice.unsqueeze(1) * torch.einsum('bom,bows->omws', v_t, sigma_slice)  # (O_proc,Nx,W,S)

            # term 2 (chain): g_K_ch[o,m',w,s] = a[o,w,s] * Σ_b x[b,m'] * σ'[b,o,w,s] * Σ_m v[b,o,m] * K[o,m,w,s]
            # FIX: keep 'o' — do NOT sum across outputs
            temp_vK = torch.einsum('bom,omws->bows', v_t, K_slice)                     # (B,O_proc,W,S)
            inner_sum = torch.einsum('bm,bows->omws', x, logp_slice * temp_vK)         # (O_proc,Nx,W,S)
            term2 = a_slice.unsqueeze(1) * inner_sum

            g_K = term1 + term2  # (O_proc,Nx,W,S)


            # ----- pack [a | b | K_flat] segment-by-segment ------------------
            g_a = g_a.permute(0, 2, 1).contiguous()                       # [O_proc,S,W]
            g_b = g_b.permute(0, 2, 1).contiguous()                       # [O_proc,S,W]
            g_K = g_K.permute(0, 3, 1, 2).contiguous().view(O_proc, S, Nx*W) # [O_proc,S,NxW]

            g_seg = torch.cat((g_a, g_b, g_K), dim=-1)                    # [O_proc,S,Pseg]
            g_out = g_seg.view(O_proc, S*Pseg).to(self.dtype)             # [O_proc, S*Pseg]

            return g_out

    # Gauss–Newton/LM Hessian in θ for gradient model: J_{∂f/∂x,θ}ᵀ J_{∂f/∂x,θ}  [O,P,P]/[1,P,P]
    def grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Build the Gauss-Newton Hessian approximation for the gradient model:
        H_grad = J_grad^T J_grad, where J_grad = d(grad_G)/d(params).

        Parameters
        ----------
        cache : dict               # produced by build_cache
        out_dim : int | None
            * None - all outputs   (O_proc = Nout_size from cache)
            * k    - only output k (O_proc = 1)

        Returns
        -------
        H : torch.Tensor           # shape (O_proc, S*Pseg, S*Pseg)
        """
        with torch.no_grad():
            # ----- cached tensors & constants ---------------------------------
            Nx      = self.Nx_size
            W       = cache['W']            # seg-width
            S       = cache['S']            # #segments in this block
            Pseg    = cache['Pseg']         # W*(2+Nx)
            O_total = cache['O']            # Total number of outputs from cache

            a_all   = cache['a']            # [O,      W, S]
            K_all   = cache['K']            # [O,  Nx, W, S]
            sigma_all = cache['sigma']      # [B,  O,  W, S]
            logp_all = sigma_all * (1. - sigma_all) # σ′(z)
            x       = cache['x']            # [B, Nx]

            B       = sigma_all.shape[0]

            # ----- Slice output dim ------------------------------------------
            if out_dim is not None:
                o       = int(out_dim)
                o_slice = slice(o, o + 1)
                O_proc  = 1
            else:
                o_slice = slice(None)
                O_proc  = O_total

            # ----- Restrict cached tensors (views) --------------------------
            a_slice     = a_all[o_slice]            # [O_proc, W, S]
            K_slice     = K_all[o_slice]            # [O_proc, Nx, W, S]
            sigma_slice = sigma_all[:, o_slice]     # [B, O_proc, W, S]
            logp_slice  = logp_all[:, o_slice]      # [B, O_proc, W, S]

            # ----- Calculate Jacobian Components ----------------------------
            # Target shapes generally: [B, O_proc, Nx, ParamDims...]

            # J_grad_a: d(grad_G_bom) / da_ows = K_omws * σ_bows
            # Target shape: [B, O_proc, Nx, W, S]
            J_grad_a = K_slice.unsqueeze(0) * sigma_slice.unsqueeze(2)

            # J_grad_b: d(grad_G_bom) / db_ows = K_omws * a_ows * σ'_bows
            # Target shape: [B, O_proc, Nx, W, S]
            # Corrected Broadcasting:
            J_grad_b = K_slice.unsqueeze(0) * a_slice.unsqueeze(0).unsqueeze(2) * logp_slice.unsqueeze(2)


            # J_grad_K: d(grad_G_bom) / dK_om'ws = Term1 + Term2
            # Target shape: [B, O_proc, Nx, Nx, W, S] (last 4 dims are params K_om'ws)

            # Term1 (Direct): a_ows * σ_bows * δ_mm'
            eye_nx = torch.eye(Nx, device=x.device, dtype=x.dtype).view(1, 1, Nx, Nx, 1, 1)
            # Shapes: a[1,O,1,1,W,S] * sigma[B,O,1,1,W,S] -> a_sig[B,O,1,1,W,S]
            a_sig = a_slice.unsqueeze(0).unsqueeze(2).unsqueeze(3) * sigma_slice.unsqueeze(2).unsqueeze(3)
            J_grad_K_t1 = a_sig * eye_nx # [B,O,1,1,W,S] * [1,1,Nx,Nx,1,1] -> [B,O,Nx,Nx,W,S]

            # Term2 (Chain): K_omws * a_ows * σ'_bows * x_bm'
            # Need factor K_{o,m,w,s} * a_{o,w,s} * σ'_{b,o,w,s} -> shape [B,O,Nx,W,S]
            # Use the same corrected broadcasting as for J_grad_b
            tmp_K_a_logp = K_slice.unsqueeze(0) * a_slice.unsqueeze(0).unsqueeze(2) * logp_slice.unsqueeze(2) # [B,O,Nx,W,S]
            # Multiply by x_bm' -> expand x to [B,1,1,Nx,1,1] and tmp_K_a_logp to [B,O,Nx,1,W,S]
            J_grad_K_t2 = tmp_K_a_logp.unsqueeze(3) * x.view(B, 1, 1, Nx, 1, 1) # [B,O,Nx,1,W,S]*[B,1,1,Nx,1,1] -> [B,O,Nx,Nx,W,S]

            J_grad_K = J_grad_K_t1 + J_grad_K_t2 # [B, O_proc, Nx, Nx, W, S]

            # ----- Reshape & Concatenate for Parameter Dimension -------------
            # Target: J_flat[B, O_proc, Nx, S*Pseg]

            # Reshape J_grad_a: [B,O,Nx,W,S] -> [B,O,Nx,S,W]
            J_grad_a = J_grad_a.permute(0, 1, 2, 4, 3).contiguous()
            # Reshape J_grad_b: [B,O,Nx,W,S] -> [B,O,Nx,S,W]
            J_grad_b = J_grad_b.permute(0, 1, 2, 4, 3).contiguous()

            # Reshape J_grad_K: [B,O,Nx,Nx,W,S] -> [B,O,Nx,S,Nx*W]
            J_grad_K = J_grad_K.permute(0, 1, 2, 5, 3, 4).contiguous() # B,O,Nx,S,Nx,W
            J_grad_K = J_grad_K.view(B, O_proc, Nx, S, Nx * W)

            # Concatenate along the parameter structure dimension (last dim)
            # Shapes are [B,O,Nx,S,W], [B,O,Nx,S,W], [B,O,Nx,S,Nx*W]
            J_seg = torch.cat([J_grad_a, J_grad_b, J_grad_K], dim=-1) # [B, O, Nx, S, Pseg]

            # Flatten Segment and Parameter dimensions
            # Target: [B, O_proc, Nx, S*Pseg]
            J_flat = J_seg.view(B, O_proc, Nx, S * Pseg) # Reshape by merging last two dims

            # ----- Accumulate H = Σ_b Σ_n w · JᵀJ ------------------------------
            # Optional per-sample/per-output/per-dimension weights:
            #   w ∈ { [B], [B,O_total], [B,Nx], [B,O_total,Nx] }
            sw = cache.get('sample_weights', None)
            if sw is None:
                # unweighted: H[o,i,j] = Σ_{b,n} J[b,o,n,i] J[b,o,n,j]
                H = torch.einsum('boni,bonj->oij', J_flat, J_flat)
            else:
                w = torch.as_tensor(sw, device=J_flat.device, dtype=J_flat.dtype)
                if   w.ndim == 1:                        # [B]
                    w_eff = w[:, None, None].expand(B, O_proc, Nx)
                elif w.ndim == 2 and w.size(1) == O_total:      # [B,O_total]
                    w_eff = w[:, slice(out_dim, out_dim+1) if out_dim is not None else slice(None), None] \
                            .expand(B, O_proc, Nx)
                elif w.ndim == 2 and w.size(1) == Nx:           # [B,Nx]
                    w_eff = w[:, None, :].expand(B, O_proc, Nx)
                elif w.ndim == 3 and w.size(1) == O_total and w.size(2) == Nx:  # [B,O_total,Nx]
                    w_eff = w[:, slice(out_dim, out_dim+1) if out_dim is not None else slice(None), :]
                else:
                    # assume already broadcastable to [B,O_proc,Nx]
                    w_eff = w
                H = torch.einsum('bon,boni,bonj->oij', w_eff, J_flat, J_flat)

            return H.to(self.dtype)

    # Diagonal of Gauss–Newton/LM Hessian in θ for gradient model  [O,P]/[1,P]
    def grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton Hessian for the gradient model, re-using tensors
        prefetched in `build_cache`.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain 'x', 'a', 'K', 'sigma' and
            (optionally) 'sample_weights'.
        out_dim : int | None
            * None - return all output dimensions  ->  (O,   S*Pseg)
            * k    - return only output k         ->  (1,   S*Pseg)

        Returns
        -------
        torch.Tensor
            Diagonal of H_grad with the shapes described above, dtype identical to the
            network parameters.
        """
        Nx = self.Nx_size
        S, W, Pseg, Otot = cache['S'], cache['W'], cache['Pseg'], cache['O']
        a_all, K_all = cache['a'], cache['K']                 # [O,W,S], [O,Nx,W,S]
        sigma_all = cache['sigma']                            # [B,O,W,S]
        logp_all  = sigma_all * (1. - sigma_all)              # [B,O,W,S]
        x         = cache['x']                                 # [B,Nx]
        B = sigma_all.size(0)

        if out_dim is not None:
            o_slc = slice(int(out_dim), int(out_dim)+1); Oproc = 1
        else:
            o_slc = slice(None); Oproc = Otot

        a   = a_all[o_slc]                                    # [O,W,S]
        K   = K_all[o_slc]                                    # [O,Nx,W,S]
        sig = sigma_all[:, o_slc]                             # [B,O,W,S]
        logp= logp_all[:,  o_slc]                             # [B,O,W,S]

        w = cache.get('sample_weights', None)
        if w is None:
            w_bON = x.new_ones(B, Oproc, Nx)
        else:
            if w.ndim == 1:                                   # [B]
                w_bON = w[:, None, None].to(x).expand(B, Oproc, Nx)
            elif w.ndim == 2:
                if w.size(1) == Otot: w_bON = w[:, o_slc].to(x)[..., None].expand(B, Oproc, Nx)   # [B,O]->[B,O,Nx]
                elif w.size(1) == Nx: w_bON = w[:, None, :].to(x).expand(B, Oproc, Nx)            # [B,Nx]->[B,O,Nx]
                else: w_bON = x.new_ones(B, Oproc, Nx)
            elif w.ndim == 3:
                if w.size(1) == Otot and w.size(2) == Nx: w_bON = w[:, o_slc, :].to(x)            # [B,O,Nx]
                elif w.size(1) == Oproc and w.size(2) == Nx: w_bON = w.to(x)
                else: w_bON = x.new_ones(B, Oproc, Nx)
            else:
                w_bON = x.new_ones(B, Oproc, Nx)

        K2 = K.pow(2)                                         # [O,Nx,W,S]
        sig2 = sig.pow(2)                                     # [B,O,W,S]
        a2   = a.pow(2)                                       # [O,W,S]
        logp2= logp.pow(2)                                    # [B,O,W,S]

        diag_a = torch.einsum('bom,bows,omws->ows', w_bON, sig2, K2)                        # [O,W,S]
        diag_b = torch.einsum('bom,bows,omws->ows', w_bON, (a2.unsqueeze(0)*logp2), K2)     # [O,W,S]

        a_sig2 = (a.unsqueeze(0)*sig).pow(2)                                                      # [B,O,W,S]
        diag_K_t1 = torch.einsum('bom,bows->omws', w_bON, a_sig2)                                 # [O,Nx,W,S]

        WK2 = torch.einsum('bom,omws->bows', w_bON, K2)                                           # [B,O,W,S]
        diag_K_t2 = torch.einsum('bm,bows->omws', x.pow(2), (a2.unsqueeze(0)*logp2)*WK2)          # [O,Nx,W,S]
        diag_K = diag_K_t1 + diag_K_t2

        diag_a = diag_a.permute(0,2,1).contiguous()                                               # [O,S,W]
        diag_b = diag_b.permute(0,2,1).contiguous()                                               # [O,S,W]
        diag_K = diag_K.permute(0,3,1,2).contiguous().view(Oproc, S, Nx*W)                        # [O,S,NxW]
        diag = torch.cat((diag_a, diag_b, diag_K), dim=-1).view(Oproc, S*Pseg)
        return diag.to(self.dtype)

    # ------------------------------------------------------------------
    # Selected diagonal of the input-Hessian map in parameter space:
    # ------------------------------------------------------------------

    def grad_grad_diag_analytic_jvp_from_cache(self, cache, v, out_dim=None, input_dims=None):
        """Parameter JVP of selected ``H_x[f]`` diagonal entries."""
        with torch.no_grad():
            W, S, Pseg, O_tot = cache['W'], cache['S'], cache['Pseg'], cache['O']
            x, a_all, K_all, sigma_all = cache['x'], cache['a'], cache['K'], cache['sigma']
            Nx = int(K_all.shape[1])
            dims = self._coerce_input_dims(input_dims, device=K_all.device)

            if out_dim is not None:
                o = int(out_dim); o_slice = slice(o, o + 1); O_proc = 1; single = True
            else:
                o_slice = slice(None); O_proc = O_tot; single = False

            a = a_all[o_slice]
            K = K_all[o_slice]
            sigma = sigma_all[:, o_slice]
            logp = sigma * (1.0 - sigma)
            sig2 = logp * (1.0 - 2.0 * sigma)
            da, db, dK = self._split_p(
                v, W=W, S=S, Pseg=Pseg, Nx=Nx, single_output=single, O_dim_size=O_proc
            )

            Kd = K.index_select(1, dims)
            dKd = dK.index_select(1, dims)
            Kd2 = Kd.square()
            dz = torch.einsum('bm,omws->bows', x, dK)

            out = torch.einsum('ows,bows,odws->bod', da, logp, Kd2)
            out = out + torch.einsum(
                'bows,odws->bod', (a.unsqueeze(0) * sig2) * db.unsqueeze(0), Kd2
            )
            out = out + 2.0 * torch.einsum(
                'bows,odws,odws->bod', a.unsqueeze(0) * logp, Kd, dKd
            )
            out = out + torch.einsum(
                'bows,odws->bod', (a.unsqueeze(0) * sig2) * dz, Kd2
            )
            out = out.to(self.dtype)
            return out if not single else out[:, 0]

    def grad_grad_diag_analytic_vjp_from_cache(self, cache, w, out_dim=None, input_dims=None):
        """Parameter VJP of selected ``H_x[f]`` diagonal entries, packed OSTP."""
        with torch.no_grad():
            W, S, Pseg, O_tot = cache['W'], cache['S'], cache['Pseg'], cache['O']
            x, a_all, K_all, sigma_all = cache['x'], cache['a'], cache['K'], cache['sigma']
            B, Nx = int(x.shape[0]), int(K_all.shape[1])
            dims = self._coerce_input_dims(input_dims, device=K_all.device)
            D = int(dims.numel())

            if out_dim is not None:
                o = int(out_dim); o_slice = slice(o, o + 1); O_proc = 1
                w = torch.as_tensor(w, device=x.device, dtype=x.dtype)
                if w.ndim == 1 and D == 1 and w.numel() == B:
                    w = w.view(B, 1, 1)
                elif w.ndim == 2 and tuple(w.shape) == (B, D):
                    w = w.unsqueeze(1)
                elif w.ndim == 3 and tuple(w.shape) == (B, 1, D):
                    pass
                else:
                    raise RuntimeError(
                        f"selected-output diagonal-Hessian VJP expected {(B, D)} or {(B, 1, D)}; got {tuple(w.shape)}"
                    )
            else:
                o_slice = slice(None); O_proc = O_tot
                w = torch.as_tensor(w, device=x.device, dtype=x.dtype)
                if w.ndim == 2 and O_proc == 1 and tuple(w.shape) == (B, D):
                    w = w.unsqueeze(1)
                elif w.ndim != 3 or tuple(w.shape) != (B, O_proc, D):
                    raise RuntimeError(
                        f"diagonal-Hessian VJP expected {(B, O_proc, D)}; got {tuple(w.shape)}"
                    )

            a = a_all[o_slice]
            K = K_all[o_slice]
            sigma = sigma_all[:, o_slice]
            logp = sigma * (1.0 - sigma)
            sig2 = logp * (1.0 - 2.0 * sigma)
            Kd = K.index_select(1, dims)
            Kd2 = Kd.square()

            weighted_k2 = torch.einsum('bod,odws->bows', w, Kd2)
            Ja = (weighted_k2 * logp).sum(dim=0)
            Jb = (weighted_k2 * sig2).sum(dim=0) * a

            w_full = x.new_zeros(B, O_proc, Nx)
            scatter_idx = dims.view(1, 1, D).expand(B, O_proc, D)
            w_full.scatter_add_(2, scatter_idx, w)
            JK_direct = 2.0 * torch.einsum(
                'bop,bows,opws->opws', w_full, a.unsqueeze(0) * logp, K
            )
            JK_chain = torch.einsum(
                'bp,bows->opws', x, (a.unsqueeze(0) * sig2) * weighted_k2
            )
            JK = JK_direct + JK_chain

            Ja = Ja.permute(0, 2, 1).contiguous()
            Jb = Jb.permute(0, 2, 1).contiguous()
            JK = JK.permute(0, 3, 1, 2).contiguous().view(O_proc, S, Nx * W)
            return torch.cat((Ja, Jb, JK), dim=-1).view(O_proc, S * Pseg).to(self.dtype)

    def grad_grad_diag_analytic_jacobian_from_cache(self, cache, out_dim=None, input_dims=None):
        """Dense parameter Jacobian of selected input-Hessian diagonal entries.

        Shapes are ``[B,O,D,P]`` for all outputs and ``[B,D,P]`` for a
        selected output.  No ``Nx x Nx`` Hessian or Hessian-Jacobian is built.
        """
        with torch.no_grad():
            Nx, W, S, Pseg, O_tot = self.Nx_size, cache['W'], cache['S'], cache['Pseg'], cache['O']
            a_all, K_all, sigma_all, x = cache['a'], cache['K'], cache['sigma'], cache['x']
            dims = self._coerce_input_dims(input_dims, device=K_all.device)
            D = int(dims.numel())

            if out_dim is None:
                o_slice, O_proc = slice(None), O_tot
            else:
                o = int(out_dim); o_slice, O_proc = slice(o, o + 1), 1

            a = a_all[o_slice]
            K = K_all[o_slice]
            sigma = sigma_all[:, o_slice]
            B = int(sigma.size(0))
            logp = sigma * (1.0 - sigma)
            sig2 = logp * (1.0 - 2.0 * sigma)
            Kd = K.index_select(1, dims)
            Kd2 = Kd.square()

            J_a = torch.einsum('bows,odws->bodws', logp, Kd2)
            J_b = torch.einsum('bows,odws,ows->bodws', sig2, Kd2, a)

            selector = torch.nn.functional.one_hot(dims, num_classes=Nx).to(dtype=x.dtype)
            direct = 2.0 * torch.einsum(
                'bows,odws,dp->bodpws', a.unsqueeze(0) * logp, Kd, selector
            )
            chain = torch.einsum(
                'bows,odws,bp->bodpws', a.unsqueeze(0) * sig2, Kd2, x
            )
            J_K = direct + chain

            J_a = J_a.permute(0, 1, 2, 4, 3).contiguous()
            J_b = J_b.permute(0, 1, 2, 4, 3).contiguous()
            J_K = J_K.permute(0, 1, 2, 5, 3, 4).contiguous().view(B, O_proc, D, S, Nx * W)
            J = torch.cat((J_a, J_b, J_K), dim=-1).view(B, O_proc, D, S * Pseg).to(self.dtype)
            return J if out_dim is None else J[:, 0]

    # ------------------------------------------------------------------
    # Input‑Hessian map (∂²f/∂x²) in parameter space:
    # ------------------------------------------------------------------

    # Param JVP for input-Hessian map: (J_{∂²f/∂x²,θ} · v)  [B,O,Nx,Nx]/[B,Nx,Nx]
    def grad_grad_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        import torch
        with torch.no_grad():
            W, S, Pseg, O_tot = cache['W'], cache['S'], cache['Pseg'], cache['O']
            x        = cache['x']        # [B, Nx]
            a_all    = cache['a']        # [O, W, S]
            K_all    = cache['K']        # [O, Nx, W, S]
            sigma    = cache['sigma']    # [B, O, W, S]  (σ)
            Nx       = K_all.shape[1]

            logp_all = sigma * (1. - sigma)            # σ'(z)
            sig2_all = logp_all * (1. - 2.*sigma)      # σ''(z)

            if out_dim is not None:
                o = int(out_dim); o_slice = slice(o, o+1); O_proc = 1; single = True
            else:
                o_slice = slice(None); O_proc = O_tot; single = False

            a     = a_all[o_slice]                     # [O_proc, W, S]
            K     = K_all[o_slice]                     # [O_proc, Nx, W, S]
            logp  = logp_all[:, o_slice]               # [B, O_proc, W, S]
            sig2  = sig2_all[:, o_slice]               # [B, O_proc, W, S]

            δa, δb, δK = self._split_p(
                v, W=W, S=S, Pseg=Pseg, Nx=Nx, single_output=single, O_dim_size=O_proc
            )                                          # [O_proc,W,S], [O_proc,W,S], [O_proc,Nx,W,S]

            t_a  = torch.einsum('ows, bows, omws, onws -> bonm', δa,                 logp, K, K)
            t_b  = torch.einsum('bows, omws, onws -> bonm',       (a.unsqueeze(0) * sig2) * δb, K, K)

            A_k  = a.unsqueeze(0) * logp                         # [B,O_proc,W,S]
            t_k1 = torch.einsum('bows, omws, onws -> bonm',      A_k,               δK, K)
            t_k2 = torch.einsum('bows, omws, onws -> bonm',      A_k,               K,  δK)

            δz   = torch.einsum('bm, omws -> bows',              x,                 δK)   # [B,O_proc,W,S]
            t_kc = torch.einsum('bows, omws, onws -> bonm',      (a.unsqueeze(0) * sig2) * δz, K, K)

            out  = t_a + t_b + t_k1 + t_k2 + t_kc                # [B, O_proc, Nx, Nx]
            return out if not single else out[:, 0]

    # Param VJP for input-Hessian map: (J_{∂²f/∂x²,θ}ᵀ · w) packed OSTP  [O,P]/[1,P]
    def grad_grad_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        import torch
        with torch.no_grad():
            W, S, Pseg, O_tot = cache['W'], cache['S'], cache['Pseg'], cache['O']
            x        = cache['x']        # [B, Nx]
            a_all    = cache['a']        # [O, W, S]
            K_all    = cache['K']        # [O, Nx, W, S]
            sigma    = cache['sigma']    # [B, O, W, S]  (σ(z))
            Nx       = K_all.shape[1]

            logp_all = sigma * (1. - sigma)            # σ'(z)
            sig2_all = logp_all * (1. - 2.*sigma)      # σ''(z)

            if out_dim is not None:
                o = int(out_dim); o_slice = slice(o, o+1); O_proc = 1
                w4 = w.view(x.shape[0], 1, Nx, Nx)     # [B,1,Nx,Nx]
            else:
                o_slice = slice(None); O_proc = O_tot
                w4 = w.view(x.shape[0], O_proc, Nx, Nx)  # [B,O,Nx,Nx]

            a    = a_all[o_slice]                      # [O,W,S]
            K    = K_all[o_slice]                      # [O,Nx,W,S]
            logp = logp_all[:, o_slice]                # [B,O,W,S]
            sig2 = sig2_all[:, o_slice]                # [B,O,W,S]

            # temp_KVK[b,o,w,s] = sum_{m,n} w[b,o,m,n] * K[o,m,w,s] * K[o,n,w,s]
            temp_KVK = torch.einsum('bonm,omws,onws->bows', w4, K, K)     # [B,O,W,S]

            # a-params:  sum_b σ'(z) * (w : K K^T)
            Ja = (temp_KVK * logp).sum(dim=0)                              # [O,W,S]

            # b-params:  sum_b a * σ''(z) * (w : K K^T)
            Jb = (temp_KVK * sig2).sum(dim=0) * a                          # [O,W,S]

            # K direct terms: sum_b a*σ' * [ (w·K)_m + (w^T·K)_n ]
            t1 = torch.einsum('bonm,onws->bomws', w4, K)                   # [B,O,Nx,W,S]  (m-path)
            t2 = torch.einsum('bonm,omws->bonws', w4, K)                   # [B,O,Nx,W,S]  (n-path)
            JK_direct = ((t1 + t2) * logp.unsqueeze(2) * a.unsqueeze(1)).sum(dim=0)  # [O,Nx,W,S]

            # K chain term via z: sum_b a*σ'' * x_p * (w : K K^T)
            chain = torch.einsum('bm,bows->bomws', x, (temp_KVK * sig2))   # [B,O,Nx,W,S]
            JK_chain = (chain * a.unsqueeze(1)).sum(dim=0)                 # [O,Nx,W,S]

            JK = JK_direct + JK_chain                                      # [O,Nx,W,S]

            # Pack to OSTP: [O, S, (W | W | Nx*W)] -> [O, S*Pseg]
            Ja = Ja.permute(0, 2, 1).contiguous()                           # [O,S,W]
            Jb = Jb.permute(0, 2, 1).contiguous()                           # [O,S,W]
            JK = JK.permute(0, 3, 1, 2).contiguous().view(O_proc, S, Nx*W)  # [O,S,NxW]
            return torch.cat((Ja, Jb, JK), dim=-1).view(O_proc, S*Pseg).to(self.dtype)

    # Param-Jacobian for input-Hessian map: J_{∂²f/∂x²,θ}  [B,O,Nx,Nx,P]/[B,Nx,Nx,P]
    def grad_grad_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Return the analytic Jacobian of the input-Hessian map in **OSTP** order.

        Parameters
        ----------
        cache : dict
            Produced by ``build_cache``.
        out_dim : int | None
            * None  -> shape ``(B, O, Nx, Nx, P)``
            * int   -> shape ``(B, Nx, Nx, P)`` for the selected output.
        """
        with torch.no_grad():
            Nx      = self.Nx_size
            W       = cache['W']
            S       = cache['S']
            Pseg    = cache['Pseg']
            O_total = cache['O']

            a_all     = cache['a']           # [O,      W, S]
            K_all     = cache['K']           # [O,  Nx, W, S]
            sigma_all = cache['sigma']       # [B,  O,  W, S]
            logp_all  = sigma_all * (1. - sigma_all)         # σ′(z)
            sig2_all  = logp_all * (1. - 2. * sigma_all)     # σ″(z)
            x         = cache['x']           # [B, Nx]
            B         = sigma_all.size(0)

            if out_dim is not None:
                o = int(out_dim)
                o_slice = slice(o, o + 1)
                O_proc = 1
            else:
                o_slice = slice(None)
                O_proc = O_total

            a    = a_all[o_slice]             # [O_proc, W, S]
            K    = K_all[o_slice]             # [O_proc, Nx, W, S]
            logp = logp_all[:, o_slice]       # [B, O_proc, W, S]
            sig2 = sig2_all[:, o_slice]       # [B, O_proc, W, S]

            # K_mn = K_m * K_n  -> [O_proc, Nx, Nx, W, S]
            K_mn = torch.einsum('omws,onws->omnws', K, K)

            # J_H_a[m,n; w,s]   = σ′ · K_m K_n
            J_H_a = torch.einsum('bows,omnws->bomnws', logp, K_mn)                 # [B,O,Nx,Nx,W,S]

            # J_H_b[m,n; w,s]   = a · σ″ · K_m K_n
            J_H_b = torch.einsum('bows,omnws,ows->bomnws', sig2, K_mn, a)          # [B,O,Nx,Nx,W,S]

            # J_H_K[m,n; p,w,s] = a·σ′ (δ_{mp} K_n + K_m δ_{np}) + a·σ″ x_p K_m K_n
            A_k   = a.unsqueeze(0) * logp                                           # [B,O,W,S]
            I     = torch.eye(Nx, device=x.device, dtype=x.dtype)                   # [Nx,Nx]
            J_K_t1 = torch.einsum('bows,onws,mp->bomnpws', A_k, K, I)               # [B,O,m,n,p,W,S]
            J_K_t2 = torch.einsum('bows,omws,np->bomnpws', A_k, K, I)               # [B,O,m,n,p,W,S]
            A_c    = a.unsqueeze(0) * sig2                                          # [B,O,W,S]
            J_K_tc = torch.einsum('bows,bp,omnws->bomnpws', A_c, x, K_mn)           # [B,O,m,n,p,W,S]
            J_H_K  = J_K_t1 + J_K_t2 + J_K_tc                                       # [B,O,Nx,Nx,Nx,W,S]

            # Pack in OSTP order: [segment][a | b | K_flat]
            J_a = J_H_a.permute(0, 1, 2, 3, 5, 4).contiguous()                      # [B,O,Nx,Nx,S,W]
            J_b = J_H_b.permute(0, 1, 2, 3, 5, 4).contiguous()                      # [B,O,Nx,Nx,S,W]
            J_K = (
                J_H_K.permute(0, 1, 2, 3, 6, 4, 5)
                .contiguous()
                .view(B, O_proc, Nx, Nx, S, Nx * W)
            )                                                                        # [B,O,Nx,Nx,S,NxW]

            J_seg = torch.cat([J_a, J_b, J_K], dim=-1)                              # [B,O,Nx,Nx,S,Pseg]
            J_flat = J_seg.view(B, O_proc, Nx, Nx, S * Pseg).to(self.dtype)         # [B,O,Nx,Nx,P]
            return J_flat if out_dim is None else J_flat[:, 0]

    # Gauss–Newton/LM Hessian in θ for input-Hessian map: JᵀJ  [O,P,P]/[1,P,P]
    def grad_grad_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Build the Gauss-Newton Hessian for the input-Hessian map:
        H = J_H^T J_H, where (J_H)_{mn,θ} = ∂H_{mn}/∂θ with H_{mn} = Σ a·σ'(z)·K_m K_n.

        Returns:
            H : torch.Tensor  (O_proc, S*Pseg, S*Pseg)
        """
        with torch.no_grad():
            Nx      = self.Nx_size
            W       = cache['W']
            S       = cache['S']
            Pseg    = cache['Pseg']          # W*(2+Nx)
            O_total = cache['O']

            a_all     = cache['a']           # [O,      W, S]
            K_all     = cache['K']           # [O,  Nx, W, S]
            sigma_all = cache['sigma']       # [B,  O,  W, S]   (σ)
            logp_all  = sigma_all * (1. - sigma_all)                # σ′(z)
            sig2_all  = logp_all * (1. - 2. * sigma_all)            # σ″(z)
            x         = cache['x']           # [B, Nx]
            B         = sigma_all.size(0)

            # ----- select outputs -----
            if out_dim is not None:
                o = int(out_dim); o_slice = slice(o, o+1); O_proc = 1
            else:
                o_slice = slice(None);       O_proc = O_total

            a     = a_all[o_slice]                 # [O_proc, W, S]
            K     = K_all[o_slice]                 # [O_proc, Nx, W, S]
            logp  = logp_all[:,  o_slice]          # [B, O_proc, W, S]
            sig2  = sig2_all[:,  o_slice]          # [B, O_proc, W, S]

            # K_mn = K_m * K_n  -> [O_proc, Nx, Nx, W, S]
            K_mn = torch.einsum('omws,onws->omnws', K, K)

            # ----- Jacobian blocks wrt (a, b, K) ---------------------------------
            # J_H_a[m,n; w,s]   = σ′ · K_m K_n
            J_H_a = torch.einsum('bows,omnws->bomnws', logp, K_mn)                   # [B,O,Nx,Nx,W,S]

            # J_H_b[m,n; w,s]   = a · σ″ · K_m K_n
            J_H_b = torch.einsum('bows,omnws,ows->bomnws', sig2, K_mn, a)            # [B,O,Nx,Nx,W,S]

            # J_H_K[m,n; p,w,s] = a·σ′ (δ_{mp} K_n + K_m δ_{np}) + a·σ″ x_p K_m K_n
            A_k   = (a.unsqueeze(0) * logp)                                          # [B,O,W,S]
            I     = torch.eye(Nx, device=x.device, dtype=x.dtype)                    # [Nx,Nx]
            # direct δ_{mp} K_n
            J_K_t1 = torch.einsum('bows,onws,mp->bomnpws', A_k, K, I)                # [B,O,m,n,p,W,S]
            # direct K_m δ_{np}
            J_K_t2 = torch.einsum('bows,omws,np->bomnpws', A_k, K, I)                # [B,O,m,n,p,W,S]
            # chain via σ′′ and x_p
            A_c    = (a.unsqueeze(0) * sig2)                                         # [B,O,W,S]
            J_K_tc = torch.einsum('bows,bp,omnws->bomnpws', A_c, x, K_mn)            # [B,O,m,n,p,W,S]
            J_H_K  = J_K_t1 + J_K_t2 + J_K_tc                                        # [B,O,Nx,Nx,Nx,W,S]

            # ----- reshape to [B,O,m,n,S,⋅] and concatenate along params ----------
            J_a = J_H_a.permute(0,1,2,3,5,4).contiguous()                             # [B,O,m,n,S,W]
            J_b = J_H_b.permute(0,1,2,3,5,4).contiguous()                             # [B,O,m,n,S,W]
            J_K = J_H_K.permute(0,1,2,3,6,4,5).contiguous().view(B, O_proc, Nx, Nx, S, Nx*W)
            J_seg = torch.cat([J_a, J_b, J_K], dim=-1)                                 # [B,O,m,n,S,Pseg]
            J_flat = J_seg.view(B, O_proc, Nx, Nx, S*Pseg)                              # [B,O,m,n,SP]

            # ----- weights -> w[b,o,m,n] ------------------------------------------
            sw = cache.get('sample_weights', None)
            if sw is None:
                w_bomn = torch.ones((B, O_proc, Nx, Nx), device=J_flat.device, dtype=J_flat.dtype)
            else:
                w = torch.as_tensor(sw, device=J_flat.device, dtype=J_flat.dtype)
                if w.ndim == 1:                               # [B]
                    w_bomn = w[:, None, None, None].expand(B, O_proc, Nx, Nx)
                elif w.ndim == 2:
                    if w.size(1) == O_total:                  # [B,O]
                        w_bomn = w[:, o_slice].unsqueeze(-1).unsqueeze(-1).expand(B, O_proc, Nx, Nx)
                    elif w.size(1) == Nx:                     # [B,Nx]
                        w_bomn = w[:, None, :, None].expand(B, O_proc, Nx, Nx)
                    else:
                        w_bomn = torch.ones((B, O_proc, Nx, Nx), device=J_flat.device, dtype=J_flat.dtype)
                elif w.ndim == 3:
                    if w.size(1) == O_total and w.size(2) == Nx:     # [B,O,Nx]
                        w_bomn = w[:, o_slice, :].unsqueeze(-1).expand(B, O_proc, Nx, Nx)
                    elif w.size(1) == Nx and w.size(2) == Nx:        # [B,Nx,Nx]
                        w_bomn = w[:, None, :, :].expand(B, O_proc, Nx, Nx)
                    else:                                            # fallback
                        w_bomn = torch.ones((B, O_proc, Nx, Nx), device=J_flat.device, dtype=J_flat.dtype)
                elif w.ndim == 4:
                    if w.size(1) == O_total and w.size(2) == Nx and w.size(3) == Nx:  # [B,O,Nx,Nx]
                        w_bomn = w[:, o_slice, :, :]
                    elif w.size(1) == O_proc and w.size(2) == Nx and w.size(3) == Nx: # [B,O_proc,Nx,Nx]
                        w_bomn = w
                    else:
                        w_bomn = torch.ones((B, O_proc, Nx, Nx), device=J_flat.device, dtype=J_flat.dtype)
                else:
                    w_bomn = torch.ones((B, O_proc, Nx, Nx), device=J_flat.device, dtype=J_flat.dtype)

            # ----- accumulate H = Σ_{b,m,n} w · JᵀJ --------------------------------
            H = torch.einsum('bomn, bomni, bomnj -> oij', w_bomn, J_flat, J_flat)      # [O_proc, SP, SP]
            return H.to(self.dtype)

    # Diagonal of Gauss–Newton/LM Hessian in θ for input-Hessian map  [O,P]/[1,P]
    def grad_grad_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton Hessian for the Hessian model, re-using tensors
        prefetched in `build_cache`.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain 'x', 'a', 'K', 'sigma' and
            (optionally) 'sample_weights'.
        out_dim : int | None
            * None - return all output dimensions  ->  (O,   S*Pseg)
            * k    - return only output k         ->  (1,   S*Pseg)

        Returns
        -------
        torch.Tensor
            Diagonal of H_hess with the shapes described above, dtype identical to the
            network parameters.
        """
        import torch
        with torch.no_grad():
            Nx = self.Nx_size
            S, W, Pseg, Otot = cache['S'], cache['W'], cache['Pseg'], cache['O']
            a_all, K_all = cache['a'], cache['K']                 # [O,W,S], [O,Nx,W,S]
            sigma_all = cache['sigma']                            # [B,O,W,S]
            logp_all  = sigma_all * (1. - sigma_all)              # σ′(z) -> [B,O,W,S]
            sig2_all  = logp_all * (1. - 2.*sigma_all)            # σ″(z) -> [B,O,W,S]
            x         = cache['x']                                # [B,Nx]
            B         = sigma_all.size(0)

            if out_dim is not None:
                o_slc = slice(int(out_dim), int(out_dim)+1); Oproc = 1
            else:
                o_slc = slice(None); Oproc = Otot

            a    = a_all[o_slc]                                   # [O,W,S]
            K    = K_all[o_slc]                                   # [O,Nx,W,S]
            logp = logp_all[:,  o_slc]                            # [B,O,W,S]
            sig2 = sig2_all[:,  o_slc]                            # [B,O,W,S]

            # weights -> w[b,o,m,n]
            sw = cache.get('sample_weights', None)
            if sw is None:
                w_bomn = torch.ones((B, Oproc, Nx, Nx), device=x.device, dtype=x.dtype)
            else:
                w = torch.as_tensor(sw, device=x.device, dtype=x.dtype)
                if   w.ndim == 1:                                   # [B]
                    w_bomn = w[:, None, None, None].expand(B, Oproc, Nx, Nx)
                elif w.ndim == 2:
                    if   w.size(1) == Otot:                         # [B,O] -> [B,O,Nx,Nx]
                        w_bomn = w[:, o_slc].unsqueeze(-1).unsqueeze(-1).expand(B, Oproc, Nx, Nx)
                    elif w.size(1) == Nx:                           # [B,Nx] -> [B,O,Nx,Nx]
                        w_bomn = w[:, None, :, None].expand(B, Oproc, Nx, Nx)
                    else:
                        w_bomn = torch.ones((B,Oproc,Nx,Nx), device=x.device, dtype=x.dtype)
                elif w.ndim == 3:
                    if   w.size(1) == Otot and w.size(2) == Nx:     # [B,O,Nx] -> [B,O,Nx,Nx]
                        w_bomn = w[:, o_slc, :].unsqueeze(-1).expand(B, Oproc, Nx, Nx)
                    elif w.size(1) == Nx  and w.size(2) == Nx:      # [B,Nx,Nx] -> [B,O,Nx,Nx]
                        w_bomn = w[:, None, :, :].expand(B, Oproc, Nx, Nx)
                    else:
                        w_bomn = torch.ones((B,Oproc,Nx,Nx), device=x.device, dtype=x.dtype)
                elif w.ndim == 4:
                    if   w.size(1) == Otot and w.size(2) == Nx and w.size(3) == Nx:   # [B,O,Nx,Nx]
                        w_bomn = w[:, o_slc, :, :]
                    elif w.size(1) == Oproc and w.size(2) == Nx and w.size(3) == Nx:  # [B,O_proc,Nx,Nx]
                        w_bomn = w
                    else:
                        w_bomn = torch.ones((B,Oproc,Nx,Nx), device=x.device, dtype=x.dtype)
                else:
                    w_bomn = torch.ones((B,Oproc,Nx,Nx), device=x.device, dtype=x.dtype)

            K2    = K.pow(2)                     # [O,Nx,W,S]
            a2    = a.pow(2)                     # [O,W,S]
            logp2 = logp.pow(2)                  # [B,O,W,S]
            s22   = sig2.pow(2)                  # [B,O,W,S]
            s2    = logp * sig2                  # [B,O,W,S]

            # r[b,o,w,s] = Σ_{m,n} w[b,o,m,n] K_m^2 K_n^2
            r = torch.einsum('bomn,omws,onws->bows', w_bomn, K2, K2)                  # [B,O,W,S]

            # row[b,o,p,w,s] = Σ_n w[b,o,p,n] K_n^2 ; col[b,o,p,w,s] = Σ_m w[b,o,m,p] K_m^2
            row   = torch.einsum('bopn,onws->bopws', w_bomn, K2)                      # [B,O,Nx,W,S]
            col   = torch.einsum('bomp,omws->bopws', w_bomn, K2)                      # [B,O,Nx,W,S]
            wdiag = w_bomn.diagonal(dim1=2, dim2=3)                                   # [B,O,Nx]
            diagwK2 = wdiag.unsqueeze(-1).unsqueeze(-1) * K2.unsqueeze(0)             # [B,O,Nx,W,S]

            # a-params: Σ_{b,m,n} w (σ′)^2 (K_m^2 K_n^2)
            diag_a = torch.einsum('bows,bows->ows', logp2, r)                         # [O,W,S]

            # b-params: Σ_{b,m,n} w a^2 (σ″)^2 (K_m^2 K_n^2)
            diag_b = (a2 * torch.einsum('bows,bows->ows', s22, r))                   # [O,W,S]

            # K-params (per p): A(σ′)^2 [row+col+2·diag] + 2A(σ′σ″) x_p K_p [row+col] + A(σ″)^2 x_p^2 r
            A   = a2.unsqueeze(0).unsqueeze(2)                                        # [1,O,1,W,S]
            s1u = logp2.unsqueeze(2)                                                  # [B,O,1,W,S]
            s2u = s2.unsqueeze(2)                                                     # [B,O,1,W,S]
            s22u= s22.unsqueeze(2)                                                    # [B,O,1,W,S]
            Kp  = K.unsqueeze(0)                                                      # [1,O,Nx,W,S]
            xp  = x.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)                          # [B,1,Nx,1,1]

            direct = row + col + 2.0 * diagwK2
            termA  = A * s1u * direct
            termB  = 2.0 * A * s2u * xp * Kp * (row + col)
            termC  = A * s22u * (xp**2) * r.unsqueeze(2)
            diag_K = (termA + termB + termC).sum(dim=0)                                # [O,Nx,W,S]

            # pack OSTP -> (O_proc, S*Pseg)
            diag_a = diag_a.permute(0, 2, 1).contiguous()                              # [O,S,W]
            diag_b = diag_b.permute(0, 2, 1).contiguous()                              # [O,S,W]
            diag_K = diag_K.permute(0, 3, 1, 2).contiguous().view(Oproc, S, Nx*W)      # [O,S,NxW]
            diag   = torch.cat((diag_a, diag_b, diag_K), dim=-1).view(Oproc, S*Pseg)
            return diag.to(self.dtype)

    # ------------------------------------------------------------------
    # Laplacian / trace(∂²f/∂x²) family (Note: grad_grad_trace == Laplacian):
    # ------------------------------------------------------------------

    # Laplacian (trace of input Hessian) of f from cache: tr_x(∂²f/∂x²)  [B,O]/[B]
    def grad_grad_trace_from_cache(self, cache, out_dim=None):
        """
        Compute the trace of the Hessian matrix using pre-computed tensors from cache.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain 'a', 'K', 'sigma'.
        out_dim : int | None
            * None - return all output dimensions  ->  (B, O)
            * k    - return only output k         ->  (B,)

        Returns
        -------
        torch.Tensor
            Trace of the Hessian with shapes described above.
        """
        a, K, sigma = cache['a'], cache['K'], cache['sigma']
        if out_dim is not None: o = int(out_dim); a, K, sigma = a[o:o+1], K[o:o+1], sigma[:, o:o+1]
        logp = sigma*(1.-sigma)
        K2s = K.pow(2).sum(dim=1)
        L = torch.einsum('bows,ows->bo', logp, a*K2s)
        return L if out_dim is None else L[:,0]

    # Param JVP for Laplacian: (J_{tr H,θ} · v)  [B,O]/[B]
    def grad_grad_trace_analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product for the Hessian trace using forward-cache.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain 'W', 'S', 'Pseg', 'O',
            'a', 'K', 'sigma', 'x'.
        v : torch.Tensor
            Search direction. Shape:
                (S*Pseg,)           if out_dim is an int, OR
                (O, S*Pseg)         if out_dim is None.
        out_dim : int | None
            None: All output dimensions. Result shape: [B, O].
            int:  Single output dimension. Result shape: [B].

        Returns
        -------
        torch.Tensor
            J_trace @ v with shapes described above.
        """
        Nx, W, S, Pseg, Otot = self.Nx_size, cache['W'], cache['S'], cache['Pseg'], cache['O']
        a_all, K_all, sigma_all, x = cache['a'], cache['K'], cache['sigma'], cache['x']
        if out_dim is not None: o=int(out_dim); a, K, sigma, O, single = a_all[o:o+1], K_all[o:o+1], sigma_all[:,o:o+1], 1, True
        else: a, K, sigma, O, single = a_all, K_all, sigma_all, Otot, False
        logp = sigma*(1.-sigma); sig2 = logp*(1.-2.*sigma)
        da, db, dK = self._split_p(v, W=W, S=S, Pseg=Pseg, Nx=Nx, single_output=single, O_dim_size=O)
        K2s = K.pow(2).sum(1)
        sumKdK = (K*dK).sum(1)
        t_xdK = torch.einsum('bm,omws->bows', x, dK)
        tA = logp * da.unsqueeze(0) * K2s.unsqueeze(0)
        tB = sig2 * a.unsqueeze(0) * (db.unsqueeze(0)+t_xdK) * K2s.unsqueeze(0)
        tK = 2*(a.unsqueeze(0)*logp) * sumKdK.unsqueeze(0)
        out = (tA+tB+tK).sum((-1,-2))
        return out if not single else out[:,0]

    # Param VJP for Laplacian: (J_{tr H,θ}ᵀ · w) packed OSTP  [O,P]/[1,P]
    def grad_grad_trace_analytic_vjp_from_cache(self, cache, w, out_dim=None):
        """
        Vector-Jacobian product for the Hessian trace using forward-cache.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain 'W', 'S', 'O',
            'a', 'K', 'sigma', 'x'.
        w : torch.Tensor
            Vector to multiply. Shape:
                (B, O)              if out_dim is None, OR
                (B,)                if out_dim is an int.
        out_dim : int | None
            None: All outputs. Result shape: [O, S*Pseg].
            int:  Single output. Result shape: [1, S*Pseg].

        Returns
        -------
        torch.Tensor
            J_trace^T @ w with shapes described above.
        """
        Nx, W, S, Otot = self.Nx_size, cache['W'], cache['S'], cache['O']
        a_all, K_all, sigma_all, x = cache['a'], cache['K'], cache['sigma'], cache['x']
        if out_dim is not None: o=int(out_dim); a, K, sigma = a_all[o:o+1], K_all[o:o+1], sigma_all[:,o:o+1]; O=1; w=w.view(-1,1)
        else: a, K, sigma, O = a_all, K_all, sigma_all, Otot
        logp = sigma*(1.-sigma); sig2 = logp*(1.-2.*sigma)
        K2s = K.pow(2).sum(1)
        t1  = torch.einsum('bo,bows->ows', w, logp)
        Ja  = t1 * K2s
        tb  = torch.einsum('bo,bows->ows', w, sig2)
        Jb  = a * tb * K2s
        t2b = torch.einsum('bm,bows->omws', x, (w[:,:,None,None]*sig2))
        JK1 = 2*(a.unsqueeze(1)*K)*(t1.unsqueeze(1))
        JK2 =  (a.unsqueeze(1)*K2s.unsqueeze(1))*t2b
        JK  = JK1 + JK2
        Ja  = Ja.permute(0,2,1).contiguous()
        Jb  = Jb.permute(0,2,1).contiguous()
        JK  = JK.permute(0,3,1,2).contiguous().view(O, S, Nx*W)
        return torch.cat((Ja, Jb, JK), dim=-1).view(O, S*cache['Pseg']).to(self.dtype)

    # Param-Jacobian for Laplacian / trace map: J_{tr H,θ}  [B,O,P]/[B,P]
    def grad_grad_trace_analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Return the analytic Jacobian of the Hessian-trace map in **OSTP** order.

        Parameters
        ----------
        cache : dict
            Produced by ``build_cache``.
        out_dim : int | None
            * None  -> shape ``(B, O, P)``
            * int   -> shape ``(B, P)`` for the selected output.
        """
        with torch.no_grad():
            a_all, K_all, sigma_all, x = cache['a'], cache['K'], cache['sigma'], cache['x']
            O_tot = cache['O']
            if out_dim is None:
                o_slice, O = slice(None), O_tot
            else:
                o = int(out_dim)
                o_slice, O = slice(o, o + 1), 1

            a   = a_all[o_slice]               # [O, W, S]
            K   = K_all[o_slice]               # [O, Nx, W, S]
            sig = sigma_all[:, o_slice]        # [B, O, W, S]
            B   = sig.size(0)

            Nx_dim, W_dim, S_dim = K.shape[1], K.shape[2], K.shape[3]
            logp = sig * (1. - sig)            # σ′
            sig2 = logp * (1. - 2. * sig)      # σ″
            K2s  = K.pow(2).sum(dim=1)         # [O, W, S]

            # J_a: [B,O,W,S]
            J_a = logp * K2s.unsqueeze(0)

            # J_b: [B,O,W,S]
            J_b = (a.unsqueeze(0) * sig2) * K2s.unsqueeze(0)

            # J_K: [B,O,Nx,W,S]  = 2 a σ′ K  +  a σ″ x_p Σ_m K_m^2
            term1 = (2.0 * (a.unsqueeze(0) * logp)).unsqueeze(2) * K                 # [B,O,Nx,W,S]
            A2    = (a.unsqueeze(0) * sig2) * K2s.unsqueeze(0)                        # [B,O,W,S]
            term2 = torch.einsum('bows,bm->bomws', A2, x)                             # [B,O,Nx,W,S]
            J_K   = term1 + term2

            # Pack in OSTP order: [segment][a | b | K_flat]
            J_a = J_a.permute(0, 1, 3, 2).contiguous()                                # [B,O,S,W]
            J_b = J_b.permute(0, 1, 3, 2).contiguous()                                # [B,O,S,W]
            J_K = J_K.permute(0, 1, 4, 2, 3).contiguous().view(B, O, S_dim, Nx_dim * W_dim)
                                                                                      # [B,O,S,NxW]

            Pseg = W_dim * (2 + Nx_dim)
            J_seg = torch.cat([J_a, J_b, J_K], dim=-1)                                # [B,O,S,Pseg]
            J_flat = J_seg.view(B, O, S_dim * Pseg).to(self.dtype)                    # [B,O,P]
            return J_flat if out_dim is None else J_flat[:, 0]

    # Gauss–Newton/LM Hessian in θ for Laplacian: J_{tr H,θ}ᵀ J_{tr H,θ}  [O,P,P]/[1,P,P]
    def grad_grad_trace_analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Build the Gauss-Newton Hessian for the Hessian trace, re-using tensors
        prefetched in `build_cache`.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain 'a', 'K', 'sigma', 'x' and
            (optionally) 'sample_weights'.
        out_dim : int | None
            * None - return all output dimensions  ->  (O,   S*Pseg, S*Pseg)
            * k    - return only output k         ->  (1,   S*Pseg, S*Pseg)

        Returns
        -------
        torch.Tensor
            Gauss-Newton Hessian H_trace with the shapes described above, dtype identical to the
            network parameters.
        """
        with torch.no_grad():
            # ----- unpack -----
            a_all, K_all, sigma_all, x = cache['a'], cache['K'], cache['sigma'], cache['x']
            O_tot = cache['O']
            if out_dim is None:
                o_slice, O = slice(None), O_tot
            else:
                o = int(out_dim); o_slice, O = slice(o, o+1), 1

            a   = a_all[o_slice]               # [O, W, S]
            K   = K_all[o_slice]               # [O, Nx, W, S]
            sig = sigma_all[:, o_slice]        # [B, O, W, S]
            B   = sig.size(0)

            # derive dims from K to be bulletproof
            Nx_dim, W_dim, S_dim = K.shape[1], K.shape[2], K.shape[3]

            logp = sig * (1. - sig)            # σ′
            sig2 = logp * (1. - 2.*sig)        # σ″
            K2s  = K.pow(2).sum(dim=1)         # [O, W, S]

            # ----- J pieces for L = trace(H) = Σ_m a σ′ K_m^2 --------------------
            # J_a: [B,O,W,S]
            J_a = logp * K2s.unsqueeze(0)

            # J_b: [B,O,W,S]
            J_b = (a.unsqueeze(0) * sig2) * K2s.unsqueeze(0)

            # J_K: [B,O,Nx,W,S]  = 2 a σ′ K  +  a σ″ x_p Σ_m K_m^2
            term1 = (2.0 * (a.unsqueeze(0) * logp)).unsqueeze(2) * K            # [B,O,Nx,W,S]

            A2    = (a.unsqueeze(0) * sig2) * K2s.unsqueeze(0)                  # [B,O,W,S]
            term2 = torch.einsum('bows,bm->bomws', A2, x)                       # [B,O,Nx,W,S]

            J_K   = term1 + term2                                               # [B,O,Nx,W,S]

            # ----- pack OSTP: [B,O,S, Pseg] -------------------------------------
            J_a = J_a.permute(0,1,3,2).contiguous()                              # [B,O,S,W]
            J_b = J_b.permute(0,1,3,2).contiguous()                              # [B,O,S,W]
            J_K = J_K.permute(0,1,4,2,3).contiguous().view(B, O, S_dim, Nx_dim*W_dim)  # [B,O,S,NxW]

            Pseg = W_dim*(2+Nx_dim)
            J_seg = torch.cat([J_a, J_b, J_K], dim=-1)                           # [B,O,S,Pseg]
            J_flat = J_seg.view(B, O, S_dim * Pseg)                              # [B,O,SP]

            # ----- accumulate H = Σ_b w · JᵀJ -----------------------------------
            w = cache.get('sample_weights')
            if w is None:
                H = torch.einsum('boi,boj->oij', J_flat, J_flat)
            else:
                w = torch.as_tensor(w, device=J_flat.device, dtype=J_flat.dtype)
                if w.ndim == 1:                                # [B]
                    w_eff = w[:, None]                         # [B,1]
                elif w.ndim == 2 and w.size(1) == O_tot:       # [B,O_tot]
                    w_eff = w[:, o_slice]                      # [B,O]
                else:
                    w_eff = w                                  # assume already [B,O] or [B,1]
                H = torch.einsum('by,byi,byj->yij', w_eff, J_flat, J_flat)

            return H.to(self.dtype)

    # Diagonal of Gauss–Newton/LM Hessian in θ for Laplacian  [O,P]/[1,P]
    def grad_grad_trace_analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton Hessian for the Hessian trace, re-using tensors
        prefetched in `build_cache`.

        Parameters
        ----------
        cache : dict
            From `build_cache`. Must contain 'a', 'K', 'sigma', 'x' and
            (optionally) 'sample_weights'.
        out_dim : int | None
            * None - return all output dimensions  ->  (O,   S*Pseg)
            * k    - return only output k         ->  (1,   S*Pseg)

        Returns
        -------
        torch.Tensor
            Diagonal of H_trace with the shapes described above, dtype identical to the
            network parameters.
        """
        with torch.no_grad():
            Nx, W, S, Pseg, O_tot = self.Nx_size, cache['W'], cache['S'], cache['Pseg'], cache['O']
            a_all, K_all, sigma_all, x = cache['a'], cache['K'], cache['sigma'], cache['x']
            if out_dim is None:
                o_slice, O = slice(None), O_tot
            else:
                o_slice, O = slice(int(out_dim), int(out_dim)+1), 1
            a, K = a_all[o_slice], K_all[o_slice]
            sig = sigma_all[:, o_slice]
            logp = sig*(1.-sig); sig2 = logp*(1.-2.*sig)
            K2s = K.pow(2).sum(1)                                            # [O,W,S]
            w = cache.get('sample_weights')
            B = sig.size(0)
            if w is None:
                w_bO = torch.ones(B, O, device=x.device, dtype=x.dtype)
            else:
                w = torch.as_tensor(w, device=x.device, dtype=x.dtype)
                w_bO = w[:, o_slice] if (w.ndim==2 and w.size(1)==O_tot) else (w[:,None] if w.ndim==1 else w)
            s_l2        = torch.einsum('bo,bows->ows', w_bO, logp.pow(2))              # [O,W,S]
            s_sig22     = torch.einsum('bo,bows->ows', w_bO, sig2.pow(2))              # [O,W,S]
            s_ls_x      = torch.einsum('bo,bm,bows->omws', w_bO, x,       logp*sig2)   # [O,Nx,W,S]
            s_sig22_x2  = torch.einsum('bo,bm,bows->omws', w_bO, x.pow(2), sig2.pow(2))# [O,Nx,W,S]
            A2 = a.pow(2)                                                              # [O,W,S]
            diag_a = (K2s.pow(2)) * s_l2                                               # [O,W,S]
            diag_b = (A2 * K2s.pow(2)) * s_sig22                                       # [O,W,S]
            diag_K_t1 = (A2.unsqueeze(1)) * (4.0 * K.pow(2) * s_l2.unsqueeze(1))       # [O,Nx,W,S]
            diag_K_x  = (A2.unsqueeze(1)) * (4.0 * K * K2s.unsqueeze(1) * s_ls_x)      # [O,Nx,W,S]
            diag_K_t3 = (A2.unsqueeze(1)) * ((K2s.pow(2)).unsqueeze(1) * s_sig22_x2)   # [O,Nx,W,S]
            diag_K = diag_K_t1 + diag_K_x + diag_K_t3
            diag_a = diag_a.permute(0,2,1).contiguous()                                 # [O,S,W]
            diag_b = diag_b.permute(0,2,1).contiguous()
            diag_K = diag_K.permute(0,3,1,2).contiguous().view(O, S, Nx*W)              # [O,S,NxW]
            return torch.cat((diag_a, diag_b, diag_K), dim=-1).view(O, S*Pseg).to(self.dtype)

    # ------------------------------------------------------------------
    # Contracted (weighted) Hessian and directional derivatives:
    # ------------------------------------------------------------------

    # ∇_x ⟨Q, ∂²f/∂x²⟩  (gradient of Hessian contracted with Q)  [B,O,Nx]/[B,Nx]
    def hessian_directional_derivative_from_cache(self, cache, Q, out_dim=None):
        a,K,sigma=cache['a'],cache['K'],cache['sigma']
        B,O=sigma.size(0),sigma.size(1); Nx=K.size(1); single=out_dim is not None
        if single:
            sl=slice(int(out_dim),int(out_dim)+1); a,K,sigma=a[sl],K[sl],sigma[:,sl]; Oproc=1
            K0=K[0]
            a0=a[0]
            sigma0=sigma[:,0]
            if Q.ndim==3:
                Qb=Q[:,None]
            elif Q.ndim==4:
                if Q.size(1)==1:
                    Qb=Q
                elif Q.size(1)==O:
                    Qb=Q[:,sl]
                else:
                    Qb=Q
            else:
                raise ValueError(f"hessian_directional_derivative_from_cache expected rank-3/4 Q, got {Q.ndim}")
            logp=sigma0*(1.-sigma0); s3=logp*(1.-2.*sigma0)
            Qw=torch.einsum('bknm,mws->bknws',Qb,K0)
            wQw=torch.einsum('nws,bknws->bkws',K0,Qw)
            u=torch.einsum('bws,bkws,nws->bkn',(a0.unsqueeze(0)*s3),wQw,K0).to(self.dtype)
            return u.squeeze(1) if u.size(1)==1 else u
        else:
            sl=slice(None); Oproc=O
        if Q.ndim==3: Q=Q[:,None].expand(B,Oproc,Nx,Nx)
        elif Q.ndim==4: Q=Q[:,sl] if (single and Q.size(1)==O) else Q
        logp=sigma*(1.-sigma); s3=logp*(1.-2.*sigma)
        Qw=torch.einsum('bonm,omws->bonws',Q,K)
        wQw=torch.einsum('onws,bonws->bows',K,Qw)
        u=torch.einsum('bows,onws->bon',(a.unsqueeze(0)*s3)*wQw,K).to(self.dtype)
        return u.squeeze(1) if single else u

    # Contracted Hessian ⟨W_b, ∂²f/∂x²⟩; W_b=I yields Laplacian  [B,O]/[B]
    def weighted_trace_hessians_from_cache(self, cache, Wb, out_dim=None):
        a,K,sigma=cache['a'],cache['K'],cache['sigma']
        B,O=sigma.size(0),sigma.size(1); Nx=K.size(1); single=out_dim is not None
        if single:
            sl=slice(int(out_dim),int(out_dim)+1); a,K,sigma=a[sl],K[sl],sigma[:,sl]; Oproc=1
            K0=K[0]
            a0=a[0]
            sigma0=sigma[:,0]
            if Wb is None:
                Wb=torch.eye(Nx,device=K.device,dtype=K.dtype).expand(B,Nx,Nx)
            if Wb.ndim==3:
                W=Wb[:,None]
            elif Wb.ndim==4:
                if Wb.size(1)==1:
                    W=Wb
                elif Wb.size(1)==O:
                    W=Wb[:,sl]
                else:
                    W=Wb
            else:
                raise ValueError(f"weighted_trace_hessians_from_cache expected rank-3/4 Wb, got {Wb.ndim}")
            logp=sigma0*(1.-sigma0)
            Ww=torch.einsum('bknm,mws->bknws',W,K0)
            wWw=torch.einsum('nws,bknws->bkws',K0,Ww)
            out=((a0.unsqueeze(0)[:,None]*logp[:,None])*wWw).sum((-1,-2)).to(self.dtype)
            return out.squeeze(1) if out.size(1)==1 else out
        else:
            sl=slice(None); Oproc=O
        if Wb is None: Wb=torch.eye(Nx,device=K.device,dtype=K.dtype).expand(B,Nx,Nx)
        if Wb.ndim==3: Wb=Wb[:,None].expand(B,Oproc,Nx,Nx)
        elif Wb.ndim==4: Wb=Wb[:,sl] if (single and Wb.size(1)==O) else Wb
        logp=sigma*(1.-sigma)
        Ww=torch.einsum('bonm,omws->bonws',Wb,K)
        wWw=torch.einsum('onws,bonws->bows',K,Ww)
        out=((a.unsqueeze(0)*logp)*wWw).sum((-1,-2)).to(self.dtype)
        return out.squeeze(1) if single else out

    # ∇²_x ⟨W_b, ∂²f/∂x²⟩  (contracted 4th derivative)  [B,O,Nx,Nx]/[B,Nx,Nx]
    def weighted_trace_hessians_hessian_from_cache(self, cache, Wb, out_dim=None):
        a,K,sigma=cache['a'],cache['K'],cache['sigma']
        B,O=sigma.size(0),sigma.size(1); Nx=K.size(1); single=out_dim is not None
        if single:
            sl=slice(int(out_dim),int(out_dim)+1); a,K,sigma=a[sl],K[sl],sigma[:,sl]; Oproc=1
            K0=K[0]
            a0=a[0]
            sigma0=sigma[:,0]
            if Wb is None:
                Wb=torch.eye(Nx,device=K.device,dtype=K.dtype).expand(B,Nx,Nx)
            if Wb.ndim==3:
                W=Wb[:,None]
            elif Wb.ndim==4:
                if Wb.size(1)==1:
                    W=Wb
                elif Wb.size(1)==O:
                    W=Wb[:,sl]
                else:
                    W=Wb
            else:
                raise ValueError(f"weighted_trace_hessians_hessian_from_cache expected rank-3/4 Wb, got {Wb.ndim}")
            logp=sigma0*(1.-sigma0)
            s4=logp*(1.-6.*sigma0+6.*sigma0*sigma0)
            Ww=torch.einsum('bknm,mws->bknws',W,K0)
            wWw=torch.einsum('nws,bknws->bkws',K0,Ww)
            coeff=(a0.unsqueeze(0)[:,None]*s4[:,None])*wWw
            out=torch.einsum('bkws,mws,nws->bkmn',coeff,K0,K0).to(self.dtype)
            return out.squeeze(1) if out.size(1)==1 else out
        else:
            sl=slice(None); Oproc=O
        if Wb is None: Wb=torch.eye(Nx,device=K.device,dtype=K.dtype).expand(B,Nx,Nx)
        if Wb.ndim==3: Wb=Wb[:,None].expand(B,Oproc,Nx,Nx)
        elif Wb.ndim==4: Wb=Wb[:,sl] if (single and Wb.size(1)==O) else Wb
        logp=sigma*(1.-sigma)
        s4=logp*(1.-6.*sigma+6.*sigma*sigma)
        Ww=torch.einsum('bonm,omws->bonws',Wb,K)
        wWw=torch.einsum('onws,bonws->bows',K,Ww)
        coeff=(a.unsqueeze(0)*s4)*wWw
        out=torch.einsum('bows,omws,onws->bonm',coeff,K,K).to(self.dtype)
        return out.squeeze(1) if single else out

    # Param JVP for contracted Hessian: (J_{⟨W_b,H⟩,θ} · v)  [B,O]/[B]
    def grad_param_jvp_from_cache(self, cache, v, out_dim=None):
        return self.grad_analytic_jvp_from_cache(cache, v, out_dim)

    # Alias: param JVP for gradient model (see grad_analytic_jvp_from_cache)
    def weighted_trace_hessians_param_jvp_from_cache(self, cache, v, Wb, out_dim=None):
        import torch
        with torch.no_grad():
            Nx=self.Nx_size; S=cache['S']; Pseg=cache['Pseg']; Otot=cache['O']
            x,a,K,sigma=cache['x'],cache['a'],cache['K'],cache['sigma']
            B,O=sigma.size(0),sigma.size(1); single=out_dim is not None
            if single:
                sl=slice(int(out_dim),int(out_dim)+1); a,K,sigma=a[sl],K[sl],sigma[:,sl]; Oproc=1
                da,db,dK=self._split_p(v,W=cache['W'],S=S,Pseg=Pseg,Nx=Nx,single_output=True,O_dim_size=1)
            else:
                sl=slice(None); Oproc=O
                da,db,dK=self._split_p(v,W=cache['W'],S=S,Pseg=Pseg,Nx=Nx,single_output=False,O_dim_size=O)
            if Wb is None: Wb=torch.eye(Nx,device=K.device,dtype=K.dtype).expand(B,Nx,Nx)
            if Wb.ndim==3: Wb=Wb[:,None].expand(B,Oproc,Nx,Nx)
            elif Wb.ndim==4: Wb=Wb[:,sl] if (single and Wb.size(1)==Otot) else Wb
            Wsym=Wb+Wb.transpose(-1,-2)
            logp=sigma*(1.-sigma); s3=logp*(1.-2.*sigma)
            Ww =torch.einsum('bonm,omws->bonws',Wb,  K)
            Wsw=torch.einsum('bonm,omws->bonws',Wsym,K)
            wWw=torch.einsum('onws,bonws->bows',K,Ww)
            x_dK=torch.einsum('bm,omws->bows',x,dK)
            tA =logp*(da.unsqueeze(0))*wWw
            tB =(a.unsqueeze(0)*s3)*(db+x_dK)*wWw
            tK =(a.unsqueeze(0)*logp)*torch.einsum('bonws,onws->bows',Wsw,dK)
            out=(tA+tB+tK).sum((-1,-2)).to(self.dtype)
            return out.squeeze(1) if single else out

    def _projected_trace_projection_from_cache(self, cache, out_dim=None):
        Q = cache.get("trace_projection", None)
        if Q is None:
            raise KeyError("trace_projection")

        x = cache["x"]
        B, Nx = int(x.shape[0]), int(x.shape[1])
        Otot = int(cache["O"])
        Q = torch.as_tensor(Q, device=x.device, dtype=x.dtype)

        if Q.ndim == 3:
            Q = Q.unsqueeze(1)
        elif Q.ndim != 4:
            raise RuntimeError(
                f"trace_projection must have shape (B,Nx,Nx) or (B,O,Nx,Nx); got {tuple(Q.shape)}"
            )

        if Q.size(0) != B or Q.size(-2) != Nx or Q.size(-1) != Nx:
            raise RuntimeError(
                f"trace_projection bad shape {tuple(Q.shape)} for cache x with shape {tuple(x.shape)}"
            )

        if out_dim is None:
            Oproc = Otot
            if Q.size(1) == 1 and Oproc > 1:
                Q = Q.expand(B, Oproc, Nx, Nx)
            elif Q.size(1) != Oproc:
                raise RuntimeError(
                    f"trace_projection bad output axis {tuple(Q.shape)} for O={Otot}"
                )
        else:
            Oproc = 1
            if Q.size(1) == Otot:
                o = int(out_dim)
                Q = Q[:, o:o + 1]
            elif Q.size(1) != 1:
                raise RuntimeError(
                    f"trace_projection bad output axis {tuple(Q.shape)} for out_dim={out_dim} and O={Otot}"
                )

        return 0.5 * (Q + Q.transpose(-1, -2))

    def _projected_trace_row_jacobian_from_cache(self, cache, out_dim=None):
        with torch.no_grad():
            Nx = self.Nx_size
            W = cache["W"]
            S = cache["S"]
            Pseg = cache["Pseg"]
            Otot = cache["O"]
            a_all, K_all, sigma_all, x = cache["a"], cache["K"], cache["sigma"], cache["x"]

            if out_dim is None:
                o_slice, Oproc = slice(None), Otot
            else:
                o = int(out_dim)
                o_slice, Oproc = slice(o, o + 1), 1

            a = a_all[o_slice]
            K = K_all[o_slice]
            sigma = sigma_all[:, o_slice]
            Q = self._projected_trace_projection_from_cache(cache, out_dim=out_dim)

            logp = sigma * (1.0 - sigma)
            sig2 = logp * (1.0 - 2.0 * sigma)

            q = torch.einsum("bonm,omws,onws->bows", Q, K, K)
            qK = torch.einsum("bonm,onws->bomws", Q, K)

            J_a = (logp * q).permute(0, 1, 3, 2).contiguous()
            J_b = ((a.unsqueeze(0) * sig2) * q).permute(0, 1, 3, 2).contiguous()

            direct = 2.0 * (a.unsqueeze(0) * logp).unsqueeze(2) * qK
            chain = torch.einsum("bows,bm->bomws", (a.unsqueeze(0) * sig2) * q, x)
            J_K = (direct + chain).permute(0, 1, 4, 2, 3).contiguous().view(
                sigma.size(0), Oproc, S, Nx * W
            )

            J_seg = torch.cat([J_a, J_b, J_K], dim=-1)
            return J_seg.view(sigma.size(0), Oproc, S * Pseg).to(self.dtype)

    def _projected_trace_from_cache(self, cache, out_dim=None):
        return self.weighted_trace_hessians_from_cache(cache, cache["trace_projection"], out_dim=out_dim)

    def _projected_trace_jvp_from_cache(self, cache, v, out_dim=None):
        return self.weighted_trace_hessians_param_jvp_from_cache(
            cache, v, cache["trace_projection"], out_dim=out_dim
        )

    def _projected_trace_vjp_from_cache(self, cache, w, out_dim=None):
        with torch.no_grad():
            J_flat = self._projected_trace_row_jacobian_from_cache(cache, out_dim=out_dim)
            w = torch.as_tensor(w, device=J_flat.device, dtype=J_flat.dtype)
            if out_dim is None:
                if w.ndim == 1 and J_flat.size(1) == 1 and w.numel() == J_flat.size(0):
                    w = w.view(J_flat.size(0), 1)
                elif w.ndim == 1 and w.numel() == J_flat.size(0) * J_flat.size(1):
                    w = w.view(J_flat.size(0), J_flat.size(1))
                elif w.ndim != 2:
                    raise RuntimeError(
                        f"Projected-trace VJP expected weights with shape (B,O); got {tuple(w.shape)}"
                    )
            else:
                if w.ndim == 1:
                    w = w.view(J_flat.size(0), 1)
                elif w.ndim == 2 and w.size(1) != 1:
                    raise RuntimeError(
                        f"Projected-trace VJP expected weights with shape (B,) or (B,1); got {tuple(w.shape)}"
                    )
            return torch.einsum("bo,boi->oi", w, J_flat).contiguous()

    def _projected_trace_H_from_cache(self, cache, out_dim=None):
        with torch.no_grad():
            J_flat = self._projected_trace_row_jacobian_from_cache(cache, out_dim=out_dim)
            sw = cache.get("sample_weights", None)
            if sw is None:
                return torch.einsum("boi,boj->oij", J_flat, J_flat).to(self.dtype).contiguous()

            w = torch.as_tensor(sw, device=J_flat.device, dtype=J_flat.dtype)
            Otot = int(cache["O"])
            if w.ndim == 1:
                w_eff = w[:, None]
            elif w.ndim == 2 and w.size(1) == Otot:
                if out_dim is None:
                    w_eff = w
                else:
                    o = int(out_dim)
                    w_eff = w[:, o:o + 1]
            else:
                w_eff = w
            return torch.einsum("bo,boi,boj->oij", w_eff, J_flat, J_flat).to(self.dtype).contiguous()

    def _projected_trace_Hdiag_from_cache(self, cache, out_dim=None):
        with torch.no_grad():
            J_flat = self._projected_trace_row_jacobian_from_cache(cache, out_dim=out_dim)
            sw = cache.get("sample_weights", None)
            if sw is None:
                return (J_flat * J_flat).sum(dim=0).to(self.dtype).contiguous()

            w = torch.as_tensor(sw, device=J_flat.device, dtype=J_flat.dtype)
            Otot = int(cache["O"])
            if w.ndim == 1:
                w_eff = w[:, None]
            elif w.ndim == 2 and w.size(1) == Otot:
                if out_dim is None:
                    w_eff = w
                else:
                    o = int(out_dim)
                    w_eff = w[:, o:o + 1]
            else:
                w_eff = w
            return torch.einsum("bo,boi->oi", w_eff, J_flat * J_flat).to(self.dtype).contiguous()

    # ------------------------------------------------------------------
    # method to accumulate normal equations for a
    # ------------------------------------------------------------------
    @torch.no_grad()
    def add_to_NormEqAccum_a(self,
                        x:   torch.Tensor,      # (B , Nx)
                        y:   torch.Tensor,      # (B , Nout)
                        STS: torch.Tensor,      # (Nout, P, P)   in-place
                        STy: torch.Tensor,      # (Nout, P, 1)   in-place
                        sample_weights: torch.Tensor | None = None): # (B,Nout) or None
        """
        Increment the block normal equations  SᵀS  and  Sᵀy
        corresponding to the linear coefficients *a*.

        S(b,o,p) = softplus( (x·K + b)[b,o,p] )

        Shapes
        ------
        P = seg_width · num_segments  (parameters per output)
        """
        # --- unpack current parameters --------------------------------
        a_p, b_p, _, K_p = self.get_parameters()    # we only need b, K
        b = torch.stack(b_p, dim=-1) \
              .reshape(self.Nout_size, -1)          # (O,P)
        K = torch.stack(K_p, dim=-1)                \
              .reshape(self.Nout_size, self.Nx_size, -1)   # (O,Nx,P)

        # --- design matrix  S  (no gradient required) -----------------
        z = torch.einsum('...m,omw->...ow', x, K) + b      # (B,O,P)
        S = self.act(z)                                    # (B,O,P)

        # --- accumulate normal-equations ------------------------------
        if sample_weights is not None:
            # Weight each sample's contribution
            STS += torch.einsum('bop,boq,bo->opq', S, S, sample_weights)  # Σ w·SᵀS
            STy += torch.einsum('bop,bor,bo->opr', S, y.unsqueeze(-1), sample_weights)  # Σ w·Sᵀy
        else:
            STS += torch.einsum('bop,boq->opq', S, S)          # Σ SᵀS
            STy += torch.einsum('bop,bor->opr', S, y.unsqueeze(-1))

    # -----------------------------------------------------------------------------------
    # Methods for integration:

    def _gather_abs_params_for_segments(self, segments, *, device, dtype):
        seg = segments
        if seg is None:
            seg = getattr(self, "_active_segment_indices", None)
        seg_t = self._normalize_segments(seg, device=device)
        W, Nx = self.seg_width, self.Nx_size
        a_all, b_all, _, K_all = self.get_parameters()
        a = torch.stack(a_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t).to(device=device, dtype=dtype)
        b = torch.stack(b_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t).to(device=device, dtype=dtype)
        K = torch.stack(K_all, -1).reshape(self.Nout_size, Nx, W, -1).index_select(-1, seg_t).to(device=device, dtype=dtype)
        return a, b, K

    def integrate_dim(self, x: torch.Tensor, dim: int, lower, upper, *, segments=None, out_dim=None, n_terms: int | None = None):
        x_flat = x.reshape(-1, self.Nx_size)
        B, Nx = x_flat.shape
        if not (0 <= int(dim) < Nx):
            raise ValueError(f"dim must be in [0,{Nx-1}]")
        a, b, K = self._gather_abs_params_for_segments(segments, device=x_flat.device, dtype=x_flat.dtype)
        z0 = torch.einsum('bm,omws->bows', x_flat, K) + b
        alpha = K[:, int(dim), :, :].unsqueeze(0)
        t0 = x_flat[:, int(dim)]
        lo = torch.as_tensor(lower, device=x_flat.device, dtype=x_flat.dtype)
        hi = torch.as_tensor(upper, device=x_flat.device, dtype=x_flat.dtype)
        dL = (lo - t0).view(B, 1, 1, 1)
        dU = (hi - t0).view(B, 1, 1, 1)
        zL = z0 + alpha * dL
        zU = z0 + alpha * dU
        AzL = softplus_antiderivative(zL, n_terms=n_terms)
        AzU = softplus_antiderivative(zU, n_terms=n_terms)
        eps = 1e-12 if x_flat.dtype == torch.float64 else 1e-6
        mask = alpha.abs() > eps
        den = torch.where(mask, alpha, torch.ones_like(alpha))
        I_div = (AzU - AzL) / den
        width = (hi - lo)
        I0 = F.softplus(z0) * width
        I_unit = torch.where(mask, I_div, I0)
        I = torch.einsum('ows,bows->bo', a, I_unit)
        if out_dim is not None:
            return I[:, int(out_dim)]
        return I

    def integrate_line(self, x0: torch.Tensor, v: torch.Tensor, t0, lower, upper, *, segments=None, out_dim=None, n_terms: int | None = None, arclength: bool = False):
        x0 = x0.reshape(-1, self.Nx_size)
        B, Nx = x0.shape
        a, b, K = self._gather_abs_params_for_segments(segments, device=x0.device, dtype=x0.dtype)
        z0 = torch.einsum('bm,omws->bows', x0, K) + b

        v = torch.as_tensor(v, device=x0.device, dtype=x0.dtype)
        if v.ndim == 1:
            if v.numel() != Nx:
                raise ValueError("v must have shape (Nx,) or (B,Nx)")
            alpha = torch.einsum('m,omws->ows', v, K).unsqueeze(0)
            vnorm = torch.linalg.norm(v)
        elif v.ndim == 2:
            if v.shape != (B, Nx):
                raise ValueError("v must have shape (Nx,) or (B,Nx)")
            alpha = torch.einsum('bm,omws->bows', v, K)
            vnorm = torch.linalg.norm(v, dim=1)
        else:
            raise ValueError("v must have shape (Nx,) or (B,Nx)")

        t0 = torch.as_tensor(t0, device=x0.device, dtype=x0.dtype)
        if t0.ndim == 0:
            t0 = t0.expand(B)
        elif t0.shape != (B,):
            t0 = t0.reshape(-1)
            if t0.shape != (B,):
                raise ValueError("t0 must be scalar or shape (B,)")

        lo = torch.as_tensor(lower, device=x0.device, dtype=x0.dtype)
        hi = torch.as_tensor(upper, device=x0.device, dtype=x0.dtype)
        dL = (lo - t0).view(B, 1, 1, 1)
        dU = (hi - t0).view(B, 1, 1, 1)

        zL = z0 + alpha * dL
        zU = z0 + alpha * dU
        AzL = softplus_antiderivative(zL, n_terms=n_terms)
        AzU = softplus_antiderivative(zU, n_terms=n_terms)

        eps = 1e-12 if x0.dtype == torch.float64 else 1e-6
        mask = alpha.abs() > eps
        den = torch.where(mask, alpha, torch.ones_like(alpha))
        I_div = (AzU - AzL) / den
        width = (hi - lo)
        I0 = F.softplus(z0) * width
        I_unit = torch.where(mask, I_div, I0)

        I = torch.einsum('ows,bows->bo', a, I_unit)
        if arclength:
            I = I * vnorm.view(-1, 1)
        if out_dim is not None:
            return I[:, int(out_dim)]
        return I

    def integrate_box(self, lower, upper, *, segments=None, out_dim=None, n_terms: int | None = None, degenerate_tol: float | None = None):
        """
        Exact integral of the model over the hyperrectangle prod_j [lower_j, upper_j].

        Iterating the softplus antiderivative up the polylogarithm ladder, the
        box integral is an inclusion-exclusion sum of -Li_{m+1}(-e^{z(corner)})
        over the 2^m corners spanned by the m non-degenerate axes of each
        segment, divided by the product of the corresponding kernel components.
        Axes with |K_j| <= degenerate_tol contribute their widths directly
        (with z evaluated at the box center along those axes).

        lower, upper: sequences/tensors of shape (Nx,) or (B, Nx).
        Returns a (B, Nout) tensor (B=1 for unbatched bounds), or its out_dim
        column if out_dim is not None.
        """
        p = next(iter(self.parameters()))
        device, dtype = p.device, p.dtype
        lo = torch.as_tensor(lower, device=device, dtype=dtype)
        hi = torch.as_tensor(upper, device=device, dtype=dtype)
        if lo.ndim == 1:
            lo = lo.unsqueeze(0)
        if hi.ndim == 1:
            hi = hi.unsqueeze(0)
        if lo.shape != hi.shape or lo.shape[-1] != self.Nx_size:
            raise ValueError("lower/upper must have shape (Nx,) or (B, Nx)")
        B, Nx = lo.shape
        if Nx > 16:
            raise ValueError("integrate_box enumerates 2^Nx corners; Nx > 16 is not supported")

        a, b, K = self._gather_abs_params_for_segments(segments, device=device, dtype=dtype)
        O, W, S = a.shape
        eps = 1e-12 if dtype == torch.float64 else 1e-6
        if degenerate_tol is not None:
            eps = float(degenerate_tol)

        widths = hi - lo
        center = 0.5 * (hi + lo)

        K_f = K.permute(0, 2, 3, 1).reshape(O * W * S, Nx)
        b_f = b.reshape(O * W * S)
        a_f = a.reshape(O * W * S)
        out_idx = torch.arange(O, device=device).repeat_interleave(W * S)

        active = K_f.abs() > eps
        bits = (active.to(torch.long) * (2 ** torch.arange(Nx, device=device))).sum(1)

        I = torch.zeros(B, O, device=device, dtype=dtype)
        for pattern in bits.unique().tolist():
            sel = (bits == pattern).nonzero(as_tuple=True)[0]
            act = [j for j in range(Nx) if (pattern >> j) & 1]
            inact = [j for j in range(Nx) if not ((pattern >> j) & 1)]
            m = len(act)
            Kg = K_f[sel]
            bg = b_f[sel]
            if inact:
                z_base = bg.unsqueeze(0) + center[:, inact] @ Kg[:, inact].T
                w_in = widths[:, inact].prod(dim=1, keepdim=True)
            else:
                z_base = bg.unsqueeze(0).expand(B, -1)
                w_in = torch.ones(B, 1, device=device, dtype=dtype)
            if m == 0:
                contrib = F.softplus(z_base) * w_in
            else:
                Ka = Kg[:, act]
                acc = torch.zeros(B, sel.numel(), device=device, dtype=dtype)
                for corner in range(1 << m):
                    xs = torch.stack(
                        [hi[:, act[j]] if (corner >> j) & 1 else lo[:, act[j]] for j in range(m)],
                        dim=1,
                    )
                    sign = (-1.0) ** (m - bin(corner).count("1"))
                    z_c = z_base + xs @ Ka.T
                    acc = acc + sign * (-polylog_neg_exp(m + 1, z_c, n_terms=n_terms))
                contrib = acc / Ka.prod(dim=1).unsqueeze(0) * w_in
            I.index_add_(1, out_idx[sel], contrib * a_f[sel].unsqueeze(0))
        if out_dim is not None:
            return I[:, int(out_dim)]
        return I

    def integrate_mapped_axis(self, x: torch.Tensor, coord_map, axis: int, lower, upper, *, segments=None, out_dim=None, n_terms: int | None = None):
        from nestynet.coords.maps import AffineMap, ChainMap, IdentityMap, RotateMap

        def _lin(cm, xlike):
            if isinstance(cm, IdentityMap):
                Nx = xlike.shape[-1]
                A = torch.eye(Nx, device=xlike.device, dtype=xlike.dtype)
                b = torch.zeros(Nx, device=xlike.device, dtype=xlike.dtype)
                return A, b
            if isinstance(cm, RotateMap):
                A = cm.R.to(device=xlike.device, dtype=xlike.dtype)
                b = torch.zeros(A.shape[0], device=xlike.device, dtype=xlike.dtype)
                return A, b
            if isinstance(cm, AffineMap):
                Nx = xlike.shape[-1]
                c = 0.0 if cm.center is None else torch.as_tensor(cm.center, device=xlike.device, dtype=xlike.dtype)
                s = 1.0 if cm.scale is None else torch.as_tensor(cm.scale, device=xlike.device, dtype=xlike.dtype)
                if c.ndim == 0:
                    c = c.expand(Nx)
                if s.ndim == 0:
                    s = s.expand(Nx)
                A = torch.diag(1.0 / s)
                b = -(c / s)
                return A, b
            if isinstance(cm, ChainMap):
                A1, b1 = _lin(cm.m1, xlike)
                y = cm.m1.forward(xlike)
                A2, b2 = _lin(cm.m2, y)
                A = A2 @ A1
                b = b1 @ A2.T + b2
                return A, b
            raise TypeError(f"Unsupported coord_map type for integrate_mapped_axis: {type(cm).__name__}")

        x0 = x.reshape(-1, self.Nx_size)
        z0 = coord_map.forward(x0)
        if z0.shape[-1] != x0.shape[-1]:
            raise ValueError("integrate_mapped_axis requires Nz == Nx (square, invertible linear maps)")
        A, b = _lin(coord_map, x0[:1])
        if A.shape[0] != A.shape[1]:
            raise ValueError("integrate_mapped_axis requires a square linear map")
        invAT = torch.linalg.inv(A.T)
        v = invAT[int(axis), :]
        t0 = z0[:, int(axis)]
        return self.integrate_line(x0, v, t0, lower, upper, segments=segments, out_dim=out_dim, n_terms=n_terms, arclength=False)


@register
class G_Model_ZeroAtOrigin(G_Model):
    """
    G_Model variant with an exact origin anchor:

        f(x) = g(x) - g(0)

    where g is the standard G_Model forward map with the same parameters.
    This guarantees f(0) = 0 by construction while leaving all input-space
    derivatives unchanged (constant shift only).
    """

    _flag_overrides = dict(uses_SoftPlus_activation=True)

    def _build_zero_cache(self, cache, *, need_derivatives=True):
        key = "_zero_cache" if need_derivatives else "_zero_cache_loss_only"
        zc = cache.get(key)
        if zc is not None:
            return zc

        x = cache["x"]
        O = int(cache["O"])
        seg = cache.get("segments", torch.arange(int(cache["S"]), device=x.device, dtype=torch.long))
        x0 = torch.zeros(1, self.Nx_size, dtype=x.dtype, device=x.device)
        y0 = torch.zeros(1, O, dtype=x.dtype, device=x.device)
        zc = super().build_cache((x0, y0), seg, need_derivatives=need_derivatives)
        cache[key] = zc
        return zc

    def _anchored_fused_views(self, cache, out_dim):
        """Return flattened anchored row features for ``a``, ``b`` and ``K``.

        The first two blocks use J(x)-J(0).  The K block is not subtracted
        because the origin row has x=0 and therefore d/dK g(0)=0.
        """
        key = "_zero_fused_views_all" if out_dim is None else f"_zero_fused_views_{int(out_dim)}"
        views = cache.get(key)
        if views is not None:
            return views

        W, S = cache["W"], cache["S"]
        a = cache["a"]
        soft = cache["soft"]
        sigma = cache["sigma"]
        zc = self._build_zero_cache(cache, need_derivatives=True)
        soft0 = zc["soft"]
        sigma0 = zc["sigma"]
        B = soft.shape[0]

        if out_dim is None:
            O = soft.shape[1]
            a0 = a.unsqueeze(0)
            softR = (soft - soft0).reshape(B, O, W * S)
            bsigR = (a0 * (sigma - sigma0)).reshape(B, O, W * S)
            ksigR = (a0 * sigma).reshape(B, O, W * S)
        else:
            o = int(out_dim)
            softR = (soft[:, o] - soft0[:, o]).reshape(B, W * S)
            bsigR = (a[o].unsqueeze(0) * (sigma[:, o] - sigma0[:, o])).reshape(B, W * S)
            ksigR = (a[o].unsqueeze(0) * sigma[:, o]).reshape(B, W * S)

        views = (softR, bsigR, ksigR)
        cache[key] = views
        return views

    @staticmethod
    def _pack_single_vjp(ga, gb, gK, *, W, S, Pseg, Nx):
        ga_ = ga.reshape(W, S).t()
        gb_ = gb.reshape(W, S).t()
        gK_ = gK.reshape(Nx, W, S).permute(2, 0, 1).reshape(S, Nx * W)
        return torch.cat((ga_, gb_, gK_), dim=-1).reshape(1, S * Pseg)

    @staticmethod
    def _pack_multi_vjp(ga, gb, gK, *, W, S, Pseg, Nx):
        R = int(ga.shape[0])
        ga_ = ga.reshape(R, W, S).permute(0, 2, 1)
        gb_ = gb.reshape(R, W, S).permute(0, 2, 1)
        gK_ = gK.reshape(R, Nx, W, S).permute(0, 3, 1, 2).reshape(R, S, Nx * W)
        return torch.cat((ga_, gb_, gK_), dim=-1).reshape(R, S * Pseg)

    @staticmethod
    def _expand_to_batch(t, B):
        if t.dim() == 3:
            return t.expand(B, -1, -1)
        if t.dim() == 2:
            return t.expand(B, -1)
        if t.dim() == 1:
            return t.expand(B)
        return t

    def _weights_all_outputs(self, cache):
        B = cache["x"].size(0)
        O = int(cache["O"])
        sw = cache.get("sample_weights", None)
        if sw is None:
            return torch.ones(B, O, device=cache["x"].device, dtype=cache["x"].dtype)
        w = torch.as_tensor(sw, device=cache["x"].device, dtype=cache["x"].dtype)
        if w.ndim == 1:
            return w[:, None].expand(B, O)
        if w.ndim == 2:
            if w.size(1) == O:
                return w
            if w.size(1) == 1:
                return w.expand(B, O)
        return w.reshape(B, O)

    def _weights_one_output(self, cache, out_dim):
        B = cache["x"].size(0)
        sw = cache.get("sample_weights", None)
        if sw is None:
            return torch.ones(B, device=cache["x"].device, dtype=cache["x"].dtype)
        w = torch.as_tensor(sw, device=cache["x"].device, dtype=cache["x"].dtype)
        if w.ndim == 1:
            return w
        if w.ndim == 2:
            if w.size(1) == int(cache["O"]):
                return w[:, int(out_dim)]
            if w.size(1) == 1:
                return w[:, 0]
        return w.reshape(B, -1)[:, 0]

    def build_cache(self, data, segments, need_derivatives=True):
        cache = super().build_cache(data, segments, need_derivatives=need_derivatives)
        cache["segments"] = torch.as_tensor(segments, device=cache["x"].device, dtype=torch.long)
        zc = self._build_zero_cache(cache, need_derivatives=need_derivatives)
        f0 = zc["f"]  # [1, O]
        cache["f"] = cache["f"] - f0
        cache["f0"] = f0
        return cache

    def forward(self, x):
        fx = super().forward(x)
        x0 = torch.zeros(1, self.Nx_size, dtype=x.dtype, device=x.device)
        f0 = super().forward(x0)
        return fx - f0

    def analytic_jacobian(self, x, segments):
        Jx = super().analytic_jacobian(x, segments)
        x0 = torch.zeros(1, self.Nx_size, dtype=x.dtype, device=x.device)
        J0 = super().analytic_jacobian(x0, segments)
        return Jx - self._expand_to_batch(J0, Jx.shape[0])

    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        Jx = super().analytic_jacobian_from_cache(cache, out_dim=out_dim)
        zc = self._build_zero_cache(cache, need_derivatives=True)
        J0 = super().analytic_jacobian_from_cache(zc, out_dim=out_dim)
        return Jx - self._expand_to_batch(J0, Jx.shape[0])

    def segment_block_normal_from_cache(self, cache, *, normalize: bool = True):
        x_flat = cache["x"]
        a = cache["a"]
        sigma = cache["sigma"]
        soft = cache["soft"]
        zc = self._build_zero_cache(cache, need_derivatives=True)
        sigma0 = zc["sigma"]
        soft0 = zc["soft"]
        B, Nx = int(x_flat.shape[0]), int(x_flat.shape[1])
        O, W, S_model = map(int, a.shape)
        S = int(cache.get("S", 0) or 0)
        Pseg = int(cache.get("Pseg", 0) or 0)
        if B <= 0 or O <= 0 or S <= 0 or S_model != S or Pseg <= 0 or Pseg != W * (2 + Nx):
            return None

        w = cache.get("sample_weights", None)
        if torch.is_tensor(w):
            w_bO = torch.as_tensor(w, device=x_flat.device, dtype=x_flat.dtype)
            if w_bO.ndim == 1:
                w_bO = w_bO[:, None]
            else:
                w_bO = w_bO.reshape(B, -1)
            if int(w_bO.shape[0]) != B:
                return None
            if int(w_bO.shape[1]) == 1 and O != 1:
                w_bO = w_bO.expand(B, O)
            elif int(w_bO.shape[1]) != O:
                return None
        else:
            w_bO = torch.ones(B, O, device=x_flat.device, dtype=x_flat.dtype)

        row_scalar = cache.get("row_weight_scalar", None)
        if row_scalar is not None:
            try:
                w_bO = w_bO * float(row_scalar)
            except Exception:
                return None

        blocks = torch.zeros(O, S, Pseg, Pseg, device=x_flat.device, dtype=x_flat.dtype)
        chunk = int(cache.get("segment_block_chunk_rows", 0) or 512)
        chunk = max(1, min(B, chunk))
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            xb = x_flat[b0:b1]
            sigma_b = sigma[b0:b1]
            da = (soft[b0:b1] - soft0).permute(1, 3, 0, 2).contiguous()
            db = (a.unsqueeze(0) * (sigma_b - sigma0)).permute(1, 3, 0, 2).contiguous()
            asig_b = a.unsqueeze(0) * sigma_b
            dK = torch.einsum("bm,bows->osbmw", xb, asig_b).reshape(O, S, b1 - b0, Nx * W)
            phi = torch.cat((da, db, dK), dim=-1)
            blocks = blocks + torch.einsum("bo,osbp,osbq->ospq", w_bO[b0:b1], phi, phi)
        if normalize:
            blocks = blocks / float(max(1, B * O))

        segments = cache.get("segments", None)
        if torch.is_tensor(segments):
            seg_ids = segments.to(device=x_flat.device, dtype=torch.long).reshape(-1)
        else:
            seg_ids = torch.arange(S, device=x_flat.device, dtype=torch.long)
        if int(seg_ids.numel()) != S:
            return None

        return {
            "blocks": blocks.to(dtype=self.dtype).contiguous(),
            "segments": seg_ids.contiguous(),
            "Pseg": Pseg,
            "num_outputs": O,
            "normalized": bool(normalize),
        }

    @torch.no_grad()
    def selected_normal_from_cache(
        self,
        cache,
        selected,
        out_dim=None,
        row_weight=None,
        row_weight_scalar=None,
        normalize: bool = False,
    ):
        x_flat = cache["x"]
        a = cache["a"]
        sigma = cache["sigma"]
        soft = cache["soft"]
        zc = self._build_zero_cache(cache, need_derivatives=True)
        sigma0 = zc["sigma"]
        soft0 = zc["soft"]
        B, Nx = int(x_flat.shape[0]), int(x_flat.shape[1])
        O, W, S_model = map(int, a.shape)
        S = int(cache.get("S", 0) or 0)
        Pseg = int(cache.get("Pseg", 0) or 0)
        if B <= 0 or O <= 0 or S <= 0 or S_model != S or Pseg <= 0 or Pseg != W * (2 + Nx):
            return None
        if out_dim is None:
            if O != 1:
                raise NotImplementedError("selected_normal_from_cache requires out_dim for multi-output caches")
            out_dim = 0
        o = int(out_dim)
        if o < 0 or o >= O:
            raise IndexError(f"out_dim={o} out of range for O={O}")

        idx = torch.as_tensor(selected, device=x_flat.device, dtype=torch.long).reshape(-1)
        h = int(idx.numel())
        if h <= 0:
            return x_flat.new_zeros((0, 0), dtype=self.dtype)
        P_o = S * Pseg
        if bool(((idx < 0) | (idx >= P_o)).any().item()):
            raise IndexError("selected_normal indices out of bounds")

        seg = torch.div(idx, Pseg, rounding_mode="floor")
        rem = idx - seg * Pseg
        is_a = rem < W
        is_b = (rem >= W) & (rem < 2 * W)
        is_k = rem >= 2 * W
        H = torch.zeros(h, h, device=x_flat.device, dtype=x_flat.dtype)
        w = self._selected_normal_weight(cache, o, row_weight=row_weight, row_weight_scalar=row_weight_scalar)
        chunk = int(cache.get("selected_normal_chunk_rows", cache.get("segment_block_chunk_rows", 0)) or 512)
        chunk = max(1, min(B, chunk))
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            phi = torch.empty(b1 - b0, h, device=x_flat.device, dtype=x_flat.dtype)
            if bool(is_a.any().item()):
                cols = torch.nonzero(is_a, as_tuple=False).flatten()
                s = seg.index_select(0, cols)
                ww = rem.index_select(0, cols)
                phi[:, cols] = soft[b0:b1, o, ww, s] - soft0[:, o, ww, s]
            if bool(is_b.any().item()):
                cols = torch.nonzero(is_b, as_tuple=False).flatten()
                s = seg.index_select(0, cols)
                ww = (rem.index_select(0, cols) - W)
                phi[:, cols] = a[o, ww, s].unsqueeze(0) * (
                    sigma[b0:b1, o, ww, s] - sigma0[:, o, ww, s]
                )
            if bool(is_k.any().item()):
                cols = torch.nonzero(is_k, as_tuple=False).flatten()
                s = seg.index_select(0, cols)
                krem = rem.index_select(0, cols) - 2 * W
                m = torch.div(krem, W, rounding_mode="floor")
                ww = krem - m * W
                phi[:, cols] = (
                    a[o, ww, s].unsqueeze(0)
                    * sigma[b0:b1, o, ww, s]
                    * x_flat[b0:b1].index_select(1, m)
                )
            if torch.is_tensor(w):
                wb = w[b0:b1].to(device=x_flat.device, dtype=x_flat.dtype).reshape(-1, 1)
                H = H + phi.mT @ (wb * phi)
            elif w is not None:
                H = H + float(w) * (phi.mT @ phi)
            else:
                H = H + phi.mT @ phi
        if normalize:
            H = H / float(max(1, B * O))
        return H.to(dtype=self.dtype).contiguous()

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        Nx = self.Nx_size
        S, Pseg, W = cache["S"], cache["Pseg"], cache["W"]
        x = cache["x"]
        softR, bsigR, ksigR = self._anchored_fused_views(cache, out_dim)

        if out_dim is not None:
            da, db, dK = self._split_p(
                v, W=W, S=S, Pseg=Pseg, Nx=Nx,
                single_output=True, O_dim_size=1,
            )
            daR = da.reshape(W * S)
            dbR = db.reshape(W * S)
            dKR = dK.reshape(Nx, W * S)
            k_delta = x @ dKR
            return (
                softR @ daR
                + bsigR @ dbR
                + torch.einsum("bp,bp->b", ksigR, k_delta)
            ).to(self.dtype)

        O = softR.shape[1]
        da, db, dK = self._split_p(
            v, W=W, S=S, Pseg=Pseg, Nx=Nx,
            single_output=False, O_dim_size=O,
        )
        daR = da.reshape(O, W * S)
        dbR = db.reshape(O, W * S)
        dKR = dK.reshape(O, Nx, W * S)
        k_delta = torch.matmul(x, dKR)
        Jv = torch.einsum("bop,op->bo", softR, daR)
        Jv = Jv + torch.einsum("bop,op->bo", bsigR, dbR)
        Jv = Jv + torch.einsum("bop,obp->bo", ksigR, k_delta)
        return Jv.to(self.dtype)

    def analytic_jvp_multi_from_cache(self, cache, V, out_dim=None):
        if out_dim is None:
            if int(cache["O"]) != 1:
                raise NotImplementedError(
                    "analytic_jvp_multi_from_cache requires out_dim or a single-output model"
                )
            out_dim = 0
        Nx = self.Nx_size
        S, Pseg, W = cache["S"], cache["Pseg"], cache["W"]
        x = cache["x"]
        softR, bsigR, ksigR = self._anchored_fused_views(cache, out_dim)
        R = V.shape[0]
        da, db, dK = self._split_p(
            V, W=W, S=S, Pseg=Pseg, Nx=Nx,
            single_output=False, O_dim_size=R,
        )
        daR = da.reshape(R, W * S)
        dbR = db.reshape(R, W * S)
        dKR = dK.reshape(R, Nx, W * S)
        JV = softR @ daR.t() + bsigR @ dbR.t()
        G = torch.einsum("bp,rmp->brm", ksigR, dKR)
        JV = JV + torch.einsum("bm,brm->br", x, G)
        return JV.to(self.dtype)

    def analytic_vjp_from_cache(self, cache, v, out_dim=None):
        Nx = self.Nx_size
        S, Pseg, W = cache["S"], cache["Pseg"], cache["W"]
        x = cache["x"]
        B = x.shape[0]
        softR, bsigR, ksigR = self._anchored_fused_views(cache, out_dim)

        if out_dim is not None:
            w = v.reshape(B)
            ga = w @ softR
            gb = w @ bsigR
            gw = ksigR * w.unsqueeze(1)
            gK = x.t() @ gw
            return self._pack_single_vjp(ga, gb, gK, W=W, S=S, Pseg=Pseg, Nx=Nx).to(self.dtype)

        O = softR.shape[1]
        w = v.reshape(B, O)
        ga = torch.einsum("bo,bop->op", w, softR)
        gb = torch.einsum("bo,bop->op", w, bsigR)
        gw = ksigR * w.unsqueeze(-1)
        gK = torch.einsum("bm,bop->omp", x, gw)
        return self._pack_multi_vjp(ga, gb, gK, W=W, S=S, Pseg=Pseg, Nx=Nx).to(self.dtype)

    def analytic_vjp_multi_from_cache(self, cache, V, out_dim=None):
        if out_dim is None:
            if int(cache["O"]) != 1:
                raise NotImplementedError(
                    "analytic_vjp_multi_from_cache requires out_dim or a single-output model"
                )
            out_dim = 0
        Nx = self.Nx_size
        S, Pseg, W = cache["S"], cache["Pseg"], cache["W"]
        x = cache["x"]
        B = x.shape[0]
        softR, bsigR, ksigR = self._anchored_fused_views(cache, out_dim)
        Wm = V.reshape(B, -1)
        ga = Wm.t() @ softR
        gb = Wm.t() @ bsigR
        XW = torch.einsum("bm,br->bmr", x, Wm)
        gK = torch.einsum("bmr,bp->rmp", XW, ksigR)
        return self._pack_multi_vjp(ga, gb, gK, W=W, S=S, Pseg=Pseg, Nx=Nx).to(self.dtype)

    def analytic_jvp_multi_all_from_cache(self, cache, V):
        # The anchored (zero-at-origin) Jacobian uses different fused views
        # (soft/bsig/ksig); no all-outputs batched kernel is implemented yet,
        # and inheriting the plain-G_Model kernel would be silently wrong.
        # Composite callers fall back to their per-output loop.
        raise NotImplementedError(
            "G_Model_ZeroAtOrigin has no all-outputs batched JVP kernel")

    def analytic_vjp_multi_all_from_cache(self, cache, U):
        raise NotImplementedError(
            "G_Model_ZeroAtOrigin has no all-outputs batched VJP kernel")

    def normal_matvec_from_cache(self, cache, v, out_dim=None, row_weight=None, row_weight_scalar=None):
        if out_dim is None:
            if int(cache["O"]) != 1:
                raise NotImplementedError("normal_matvec_from_cache requires out_dim or a single-output cache")
            out_dim = 0
        u = self.analytic_jvp_from_cache(cache, v.reshape(-1), out_dim=out_dim)
        w = self._normal_row_weight(cache, out_dim, row_weight=row_weight, row_weight_scalar=row_weight_scalar)
        if torch.is_tensor(w):
            u = w * u
        elif w is not None:
            u = float(w) * u
        return self.analytic_vjp_from_cache(cache, u, out_dim=out_dim).reshape(-1).to(self.dtype)

    def normal_matmat_from_cache(self, cache, V, out_dim=None, row_weight=None, row_weight_scalar=None):
        if V.dim() == 1:
            return self.normal_matvec_from_cache(
                cache, V, out_dim=out_dim, row_weight=row_weight, row_weight_scalar=row_weight_scalar
            ).reshape(-1, 1)
        if out_dim is None:
            if int(cache["O"]) != 1:
                raise NotImplementedError("normal_matmat_from_cache requires out_dim or a single-output cache")
            out_dim = 0
        JV = self.analytic_jvp_multi_from_cache(cache, V.t().contiguous(), out_dim=out_dim)
        w = self._normal_row_weight(cache, out_dim, row_weight=row_weight, row_weight_scalar=row_weight_scalar)
        if torch.is_tensor(w):
            JV = w.reshape(-1, 1) * JV
        elif w is not None:
            JV = float(w) * JV
        return self.analytic_vjp_multi_from_cache(cache, JV, out_dim=out_dim).t().contiguous().to(self.dtype)

    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        if out_dim is None:
            J = self.analytic_jacobian_from_cache(cache, out_dim=None)  # [B, O, P]
            w = self._weights_all_outputs(cache)                        # [B, O]
            H = torch.einsum("bo,bop,boq->opq", w, J, J)
            return H.to(self.dtype)

        J = self.analytic_jacobian_from_cache(cache, out_dim=out_dim)   # [B, P]
        w = self._weights_one_output(cache, out_dim)                     # [B]
        H = torch.einsum("b,bp,bq->pq", w, J, J)
        return H.unsqueeze(0).to(self.dtype)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        if out_dim is None:
            J = self.analytic_jacobian_from_cache(cache, out_dim=None)  # [B, O, P]
            w = self._weights_all_outputs(cache)                        # [B, O]
            d = torch.einsum("bo,bop,bop->op", w, J, J)
            return d.to(self.dtype)

        J = self.analytic_jacobian_from_cache(cache, out_dim=out_dim)   # [B, P]
        w = self._weights_one_output(cache, out_dim)                     # [B]
        d = torch.einsum("b,bp,bp->p", w, J, J)
        return d.unsqueeze(0).to(self.dtype)

    def analytic_normal_equations_from_cache(self, cache, rhs, out_dim=None):
        if out_dim is None:
            J = self.analytic_jacobian_from_cache(cache, out_dim=None)  # [B, O, P]
            B, O, _P = J.shape
            rhs_flat = torch.as_tensor(rhs, device=J.device, dtype=J.dtype).reshape(B, O)
            JTrhs = torch.einsum("bo,bop->op", rhs_flat, J)
        else:
            J = self.analytic_jacobian_from_cache(cache, out_dim=out_dim)  # [B, P]
            B = J.shape[0]
            rhs_flat = torch.as_tensor(rhs, device=J.device, dtype=J.dtype).reshape(B)
            JTrhs = torch.einsum("b,bp->p", rhs_flat, J).unsqueeze(0)

        H = self.analytic_Hessian_from_cache(cache, out_dim=out_dim)
        D = torch.diagonal(H, dim1=-2, dim2=-1).contiguous()
        return JTrhs.to(self.dtype), H.to(self.dtype), D.to(self.dtype)
