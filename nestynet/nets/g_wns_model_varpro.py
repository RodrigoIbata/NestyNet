from .builder import register
from .base import Segmented_Base_Model
import torch

@register
class G_WNs_Model_varpro(Segmented_Base_Model):
    """
    Weight‑normalised single‑layer soft‑plus network that feeds its
    non‑linear basis into a (regularised) linear VarPro solve.

    Segment layout (per output):
        ┌───────────── seg_width × ─────────────┐
        [  b   |   c   |   K (Nx‑vector) ]_segment
    """
    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=None, a_piece_decay_factor=0.01):
        self.seg_width = Nx_size if seg_width is None else seg_width
        super().__init__(Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=self.seg_width, a_piece_decay_factor=a_piece_decay_factor)  # parent class initialization

    _flag_overrides = dict(use_WNs=True)

    # --------------------------------------------------------------------- #
    #                 ---------- low‑level utilities ----------              #
    # --------------------------------------------------------------------- #
    @staticmethod
    def _basis_forward(x, b, c, K, eps=1e-12):
        """
        Forward pass of the weight‑normalised basis network.

        x : (B , Nx)           b,c : (O , W , S)           K : (O , Nx , W , S)
        returns
            G      : (B , O , W*S)
            cache  : dict needed by the analytic JVP / VJP
        """
        r   = (K.square().sum(1, keepdim=True) + eps).sqrt()          # (O,1,W,S)
        Kv  = K / r                                                   # unit vectors
        g   = c.exp()                                                 # (O,W,S)

        # dot‑product  x  ·  K      -->  (B,O,W,S)
        u   = torch.einsum('bm,omws->bows', x, K)

        z   = b + (g * u / r.squeeze(1))                              # broadcast OK
        G   = torch.nn.functional.softplus(z)                         # (B,O,W,S)

        cache = dict(sig=torch.sigmoid(z),  r=r.squeeze(1), u=u,
                    g=g, Kv=Kv, K=K, x=x)
        return G.reshape(x.size(0), b.size(0), -1), cache             # (B,O,Q)

    @staticmethod
    def _basis_jvp(vx, vb, vc, vK, cache, eps=1e-12):
        """
        Analytic JVP   J·v   for the basis network.  Returns (B,O,W,S).
        """
        sig,r,u,g,Kv,K,x = (cache[k] for k in ('sig','r','u','g','Kv','K','x'))
        jvp = 0
        if vx is not None:
            jvp += sig * torch.einsum('bm,omws->bows', vx, g.unsqueeze(1)*Kv)
        if vb is not None:
            jvp += sig * vb
        if vc is not None:
            jvp += sig * g * (u/r) * vc
        if vK is not None:
            lam  = sig * g / (r.pow(3) + eps)                 # (B,O,W,S)
            r2   = r.pow(2)                                   # (O,W,S)
            dot1 = torch.einsum('bm,omws->bows', x, vK)       # x·vK      (B,O,W,S)
            dot2 = (K * vK).sum(1)                            # K·vK      (O,W,S)  ← FIX
            jvp += lam * (r2 * dot1 - u * dot2)
        return jvp                                                     # (B,O,W,S)

    @staticmethod
    def _basis_vjp(barG, cache, eps=1e-12):
        """
        Analytic VJP   Jᵀ·w   for the basis network.
        barG shape (B,O,Q) or (B,O,W,S) - both are accepted.
        Returns adjoints in a dict {dx, db, dc, dK}.
        """
        sig,r,u,g,Kv,K,x = (cache[k] for k in ('sig','r','u','g','Kv','K','x'))
        barG = barG.view_as(sig)                                       # (B,O,W,S)
        tmp  = barG * sig                                              # (B,O,W,S)

        # dx ----------------------------------------------------------
        dx = torch.einsum('bows,omws->bm', tmp * g, Kv)                # (B,Nx)

        # db, dc ------------------------------------------------------
        db = tmp
        dc = tmp * g * (u/r)

        # dK ----------------------------------------------------------
        lam   = tmp * g / (r.pow(3) + eps)                             # (B,O,W,S)
        r2    = r.pow(2)                                               # (O,W,S)
        x_exp = x[:, None, :, None, None]                              # (B,1,Nx,1,1)
        inner = r2[None, None] * x_exp - u[:, :, None] * K[None]       # (B,O,Nx,W,S)
        dK    = (lam[:, :, None] * inner).sum(0)                       # (O,Nx,W,S)

        return dict(dx=dx, db=db, dc=dc, dK=dK)

    def _take_output(self, T, o: int):
        """
        Return a tensor that contains only output index *o*.

        If T has shape (B , O , …) → slice dim 1;
        If T has shape (O, …)      → slice dim 0;
        Otherwise leave T unchanged.
        """
        if T.ndim >= 2 and T.shape[1] == self.Nout_size:   # (B,O,…)
            return T[:, o:o+1]
        if T.shape[0] == self.Nout_size:                   # (O,…)
            return T[o:o+1]
        return T

    def _split_segments(self):
        """Return (b,c,K) tensors shaped exactly as utilities expect."""
        _, b_p, c_p, K_p = self.get_parameters()
        b = torch.stack(b_p, -1).reshape(self.Nout_size, self.seg_width, -1)
        c = torch.stack(c_p, -1).reshape(self.Nout_size, self.seg_width, -1)
        K = (torch.stack(K_p, -1)
                .reshape(self.Nout_size, self.Nx_size, self.seg_width, -1))
        return b, c, K                                              # (O,W,S*)

    # --------------------------------------------------------------------- #
    #                           public API                                   #
    # --------------------------------------------------------------------- #
    # -- 1. Pure basis ------------------------------------------------------
    def G_forward(self, x):
        b,c,K  = self._split_segments()
        G,_    = self._basis_forward(x, b, c, K)
        return G                                                    # (B,O,Q)

    def analytic_G_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product for the **basis** network.

        v is packed per-segment  [δb, δc, δK_flat].
        Returns (B , W*S) for one output or (B , O*W*S) for all.
        """
        Nx, W, S = self.Nx_size, self.seg_width, cache['S']
        Pseg     = W * (2 + Nx)

        # -------- helper -------------------------------------------------
        def _unpack(v_flat, many_out):
            """
            Turn the flat vector(s) into   vb, vc, vK   with the axis order
            expected by _basis_jvp:  (O , W , S)  and  (O , Nx , W , S)
            """
            if many_out:                                   # v_flat (O , S*Pseg)
                v_flat = v_flat.view(self.Nout_size, S, Pseg)
                vb, vc, vK = v_flat.split((W, W, W*Nx), -1)   # (O,S,W) / (O,S,Nx*W)
                vb = vb.permute(0, 2, 1)                      # -> (O,W,S)
                vc = vc.permute(0, 2, 1)
                vK = vK.view(self.Nout_size, S, Nx, W)        # (O,S,Nx,W)
                vK = vK.permute(0, 2, 3, 1)                   # -> (O,Nx,W,S)
            else:                                             # v_flat (S*Pseg,)
                v_flat = v_flat.view(S, Pseg)
                vb, vc, vK = v_flat.split((W, W, W*Nx), -1)   # (S,W) / (S,Nx*W)
                vb = vb.t().unsqueeze(0)                      # (1,W,S)
                vc = vc.t().unsqueeze(0)                      # (1,W,S)
                vK = vK.view(S, Nx, W)                        # (S,Nx,W)
                vK = vK.permute(1, 2, 0).unsqueeze(0)         # (1,Nx,W,S)
            return vb, vc, vK

        many = out_dim is None
        vb, vc, vK = _unpack(v, many)

        # ---------------- select appropriate slice of the cache --------------
        cache_b = cache['basis'] if many else {
            k: self._take_output(t, out_dim) for k, t in cache['basis'].items()
        }

        # ---------------- analytic JVP (works for 1 or many outputs) ---------
        jvp = self._basis_jvp(None, vb, vc, vK, cache_b)      # (B,O,W,S)
        if not many:
            jvp = jvp[:, 0]                                   # (B,W,S)

        return jvp.reshape(jvp.size(0), -1)

    def analytic_G_vjp_from_cache(self, cache, v, *,
                                out_dim=None,
                                v_is_per_basis=False):
        """
        Vector‑Jacobian product of the **basis** network.
        By default packs the result into (O , S*Pseg).
        """
        B = cache['x'].size(0)
        Q = self.seg_width * cache['S']
        if out_dim is None:
            v = v.view(B, self.Nout_size, Q)
            cache_b = cache['basis']
        else:                           # ----- single output -----
            o = out_dim
            v = v.view(B, 1, Q)
            cache_b = {k: self._take_output(t, o) for k, t in cache['basis'].items()}

        vjp = self._basis_vjp(v, cache_b)            # dict

        if v_is_per_basis:                           # raw tensors requested
            return vjp

        # pack [b,c,K] for each segment
        Nx,W,S = self.Nx_size, self.seg_width, cache['S']
        Pseg   = W*(2+Nx)
        db = vjp['db'].sum(0).permute(0,2,1)         # (O,S,W)
        dc = vjp['dc'].sum(0).permute(0,2,1)
        dK = vjp['dK'].permute(0,3,1,2).reshape(-1,S,Nx*W)  # (O,S,Nx*W)
        packed = torch.cat((db,dc,dK), -1).reshape(-1,S*Pseg)
        return packed if out_dim is None else packed[0]

    # -- 2. Complete model
    def forward(self, x, y=None, *,
                lambda_reg: float = 1e-4,
                mu_reg: float = 1e-6):
        """
        VarPro forward pass.

        * If `y` is supplied     → fit the linear part (compute β) and return ŷ.
        * If `y` is **not** given
            - and a valid β is cached → reuse it and return ŷ
            - otherwise               → raise.
        """

        # ---------- always build Φ(x; θ_non-lin) -------------------------------
        b, c, K  = self._split_segments()
        G, basis = self._basis_forward(x, b, c, K)           # (B,O,Q)
        B, O, Q  = G.shape
        Φ        = torch.cat((G, torch.ones(B, O, 1, dtype=G.dtype,
                                            device=G.device)), dim=-1)  # (B,O,p)

        # ----------------------------------------------------------------------
        if y is None:
            # ---- prediction-only mode ---------------------------------------
            if (getattr(self, "_cache", None) is None
                or self._cache.get("beta") is None):
                raise RuntimeError("VarPro β has not been fitted - "
                                "call forward(x, y) once first.")
            β = self._cache["beta"]                              # (O,p)
            return (Φ * β.unsqueeze(0)).sum(-1)                  # ŷ (B,O)

        # ----------------------------------------------------------------------
        #                fitting mode  (y is provided)                           #
        # ----------------------------------------------------------------------
        H_raw  = torch.einsum('bop,boq->opq', Φ, Φ)
        H_diag = torch.diag_embed(torch.diagonal(H_raw, 0, dim1=-2, dim2=-1))
        H0     = H_raw + lambda_reg * H_diag                     # Λ-damping

        rhs    = torch.einsum('bop,bo->op', Φ, y)                # (O,p,1)

        # ---------- robust solve with adaptive μ ------------------------------
        eye = torch.eye(H0.size(-1), dtype=H0.dtype,
                        device=H0.device)[None]

        μ      = mu_reg
        while True:
            try:
                β = torch.linalg.solve(H0 + μ * eye, rhs.unsqueeze(-1)).squeeze(-1)
                break
            except torch._C._LinAlgError:        # singular - increase μ
                μ *= 10.0

        # ---------- cache everything for JVP / VJP ----------------------------
        self._cache = dict(x=x, y=y,
                        lambda_reg=lambda_reg, mu_reg=μ,
                        phi=Φ,
                        H=(H0 + μ * eye),
                        beta=β,
                        S=b.size(-1),
                        basis=basis)

        # ---------- prediction ------------------------------------------------
        return (Φ * β.unsqueeze(0)).sum(-1)                       # ŷ (B,O)

    # -- 3. Build cache for *arbitrary* subset of segments -------------------
    def build_forward_cache(self, data, segments, lambda_reg=1e-4, mu_reg: float = 1e-6):
        """
        Same semantics as your original helper: *segments* is a list/1‑D tensor
        of segment indices to keep.  Returned cache is compatible with the
        analytic JVP/VJP wrappers above.
        """
        x,y   = data
        W, Nx   = self.seg_width, self.Nx_size
        S       = len(segments)
        seg_t = torch.as_tensor(segments, device=x.device)
        b,c,K = self._split_segments()                       # full tensors
        b,c   = b.index_select(-1, seg_t), c.index_select(-1, seg_t)
        K     = K.index_select(-1, seg_t)
        W     = self.seg_width

        Pseg = W * (2 + Nx)

        G, basis = self._basis_forward(x, b, c, K)
        B,O,Q = G.shape
        ones  = torch.ones(B, O, 1, dtype=G.dtype, device=G.device)
        phi   = torch.cat((G, ones), -1)

        H_raw = torch.einsum('bop,boq->opq', phi, phi)
        H = (H_raw
            + lambda_reg * torch.diag_embed(torch.diagonal(H_raw, 0, dim1=-2, dim2=-1))
            + mu_reg     * torch.eye(H_raw.size(-1),
                                    dtype=H_raw.dtype,
                                    device=H_raw.device)[None])

        rhs = torch.einsum('bop,bo->op', phi, y)

        try:
            beta = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)
        except torch._C._LinAlgError:
            scale = 10.0
            while True:
                mu_reg *= scale
                H = H + (scale - 1.0) * mu_reg * torch.eye(
                        H.size(-1), dtype=H.dtype, device=H.device)[None]
                try:
                    beta = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)
                    break
                except torch._C._LinAlgError:
                    continue

        return {
            'SegmentedModel': True,
            'S':     S,
            'Pseg':  Pseg,
            'W':     W,
            'O':     O,
            'x':     x.contiguous(),
            'y':     y.contiguous(),
            'lambda_reg': lambda_reg,
            'phi':   phi,
            'mu_reg':   mu_reg,
            'H':     H,
            'beta':  beta,
            'basis': basis,
        }

    # -- 4. Analytic JVP for full VarPro map ---------------------------------
    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian‑vector product for the *full* VarPro function.

        v : packed parameter perturbation (same convention as *_G_* methods)
        """
        phi,H,beta,y,λ = cache['phi'],cache['H'],cache['beta'],cache['y'],cache['lambda_reg']
        B,O,p = phi.shape
        Q = p-1                                                # basis size

        # slice requested output
        if out_dim is not None:
            o  = out_dim
            phi,H,beta,y = phi[:,o:o+1], H[o:o+1], beta[o:o+1], y[:,o:o+1]
            O=1

        # dG
        dG = self.analytic_G_jvp_from_cache(cache, v, out_dim)
        dG = dG.view(B,O,Q)
        dphi = torch.cat((dG, torch.zeros_like(phi[...,:1])), -1)

        dH = torch.einsum('bop,boq->opq', dphi, phi) + \
            torch.einsum('bop,boq->opq', phi, dphi)
        if λ>0:
            dH += λ*torch.diag_embed(torch.diagonal(dH, 0, dim1=-2, dim2=-1))
        drhs = torch.einsum('bop,bo->op', dphi, y)
        dbeta_rhs = drhs - torch.einsum('opq,oq->op', dH, beta)
        dbeta = torch.linalg.solve(H, dbeta_rhs.unsqueeze(-1)).squeeze(-1)

        term1 = torch.einsum('bop,op->bo', dphi, beta)
        term2 = torch.einsum('bop,op->bo', phi, dbeta)
        out   = term1 + term2
        return out if out_dim is None else out[:,0]

    # -- 5. Analytic VJP for full VarPro map ---------------------------------
    def analytic_vjp_from_cache(self, cache, w, *, out_dim=None):
        """
        Vector‑Jacobian product for the *full* VarPro function.
        w : (B,O)  or (B,) if a single output is chosen.
        """
        phi,H,beta,λ = cache['phi'],cache['H'],cache['beta'],cache['lambda_reg']
        y            = cache['y']
        B,O,p        = phi.shape
        Q            = p - 1                                    # basis columns

        # ---------- slice a single output if requested ----------------------
        if out_dim is not None:
            o    = out_dim
            phi  = phi[:, o:o+1]        # (B,1,p)
            H    = H[o:o+1]             # (1,p,p)
            beta = beta[o:o+1]          # (1,p)
            y    = y[:, o:o+1]          # (B,1)
            w    = w.view(B,1)          # (B,1)
            O    = 1

        # ---------- common intermediates -----------------------------------
        z   = torch.einsum('bop,bo->op', phi, w)         # (O,p)   Φᵀw
        u   = torch.linalg.solve(H, z)                   # (O,p)   H⁻¹Φᵀw
        s   = w - torch.einsum('bop,op->bo', phi, u)     # (B,O)   (I-ΦH⁻¹Φᵀ)w
        r   = y - torch.einsum('bop,op->bo', phi, beta)  # (B,O)   residuals

        betaG = beta[..., :Q]            # drop the constant column
        uG    = u   [..., :Q]

        G     = phi[..., :Q]             # (B,O,Q)   current basis values

        barG  =  s.unsqueeze(-1) * betaG.unsqueeze(0) \
               + r.unsqueeze(-1) * uG   .unsqueeze(0) \
               - 2 * λ * uG.unsqueeze(0) * betaG.unsqueeze(0) * G

        # ---------- push through the basis VJP ------------------------------
        v = self.analytic_G_vjp_from_cache(cache, barG,
                                           out_dim=out_dim,
                                           v_is_per_basis=False)
        return v

    # -- 6. Dense and diagonal Gauss‑Newton / LM Hessian JᵀJ
    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Explicit Gauss‑Newton / LM Hessian H = JᵀJ.

        Parameters
        ----------
        cache : dict                 # from build_forward_cache
        out_dim : int | None
            None  -> all outputs,  shape (O , P , P)
            k     -> only output k, shape (1 , P , P)

        Returns
        -------
        Tensor with dtype = self.dtype
        """
        P  = cache['S'] * cache['Pseg']              # parameters per output
        eye = torch.eye(P, dtype=self.dtype, device=cache['x'].device)

        if out_dim is None:               # ---- all outputs
            O = cache['O']
            H = torch.empty(O, P, P, dtype=self.dtype, device=eye.device)
            for o in range(O):                       # O is usually tiny (≤ 5-10)
                cols = []
                for j in range(P):
                    y   = self.analytic_jvp_from_cache(cache,
                                                        eye[j],
                                                        out_dim=o)
                    col = self.analytic_vjp_from_cache(cache,
                                                        y,
                                                        out_dim=o)
                    cols.append(col)
                H[o] = torch.stack(cols, dim=-1)     # (P , P)
            return H

        # ---- single output -------------------------------------------------
        o = out_dim
        cols = []
        for j in range(P):
            y   = self.analytic_jvp_from_cache(cache, eye[j], out_dim=o)
            col = self.analytic_vjp_from_cache(cache,  y,   out_dim=o)
            cols.append(col)
        H_o = torch.stack(cols, dim=-1).unsqueeze(0)        # (1 , P , P)
        return H_o

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of JᵀJ in **O(P)** memory and time.

        Uses ‖J e_j‖², calling the existing analytic JVP once per parameter.
        """
        P   = cache['S'] * cache['Pseg']
        eye = torch.eye(P, dtype=self.dtype, device=cache['x'].device)

        if out_dim is None:               # ---- all outputs
            O  = cache['O']
            diag = torch.empty(O, P, dtype=self.dtype, device=eye.device)
            for o in range(O):
                d = []
                for j in range(P):
                    y = self.analytic_jvp_from_cache(cache,
                                                     eye[j],
                                                     out_dim=o)
                    d.append((y*y).sum())            # scalar
                diag[o] = torch.stack(d)
            return diag

        # ---- single output -------------------------------------------------
        o  = out_dim
        d  = []
        for j in range(P):
            y = self.analytic_jvp_from_cache(cache, eye[j], out_dim=o)
            d.append((y*y).sum())
        return torch.stack(d).unsqueeze(0)            # (1 , P)
    