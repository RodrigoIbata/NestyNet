from .builder import register
from .base import Segmented_Base_Model
import torch

@register
class P_Model(Segmented_Base_Model): # Model for probability density functions
    _flag_overrides = dict(K_Hermitian=True)   # 1-liner!

    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width, a_piece_decay_factor=0.01):
        super().__init__(Nout_size, Nx_size, num_segments, model_scale, dtype, device, a_piece_decay_factor=a_piece_decay_factor, K_Hermitian=True)  # parent class initialization

        self.invsqrt2pi = 1.0 / torch.sqrt(2 * torch.tensor(torch.pi))

    def forward(self, x):
        a_pieces, b_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)                                   # [Nx_size, num_segments]
        b = torch.stack(b_pieces, dim=-1)                                   # [Nx_size, num_segments]
        # Reconstruct Omega_list - the list of precision matrices (i.e. inverse covariance matrices)
        Omega_list = []
        for K_piece in K_pieces:
            A = torch.zeros((self.Nx_size, self.Nx_size), dtype=self.dtype, device=self.device)
            tri_indices = torch.tril_indices(row=self.Nx_size, col=self.Nx_size, offset=0, device=self.device)
            A[tri_indices[0], tri_indices[1]] = K_piece.to(device=self.device)
            Omega_piece = torch.matmul(A, A.transpose(0, 1))
            Omega_list.append(Omega_piece)
        Omega = torch.stack(Omega_list, dim=-1)                             # [Nx_size, Nx_size, num_segments]
        # for i in range(1,self.num_segments):
        #     Omega[..., i] = Omega[..., 0]

        normalization = self.invsqrt2pi**self.Nx_size * torch.sqrt(torch.linalg.det(Omega.permute(2,0,1)))

        a = torch.nn.functional.softmax(a, dim=-1)

        xb = x[..., :, None] - b[None, :, :]                                # [batch, Nx_size, num_segments]
        Sxb = torch.einsum('nmw,bmw->bnw', Omega, xb)                       # [batch, Nx_size, num_segments]
        xbSxb = torch.einsum('bnw,bnw->bw', xb, Sxb)                        # [batch, num_segments]
        act = torch.exp(-0.5 * xbSxb)                                       # [batch, num_segments]

        f = torch.einsum('w,w,bw->b', normalization, a.reshape(-1), act)    # [batch]

        return f.unsqueeze(-1) # add an extra dimension

    def grad(self, x):
        with torch.no_grad():
            a_pieces, b_pieces, K_pieces = self.get_parameters()

            a = torch.stack(a_pieces, dim=-1)                               # [Nx_size, num_segments]
            b = torch.stack(b_pieces, dim=-1)                               # [Nx_size, num_segments]
            # Reconstruct Omega_list - the list of precision matrices (i.e. inverse covariance matrices)
            Omega_list = []
            for K_piece in K_pieces:
                A = torch.zeros((self.Nx_size, self.Nx_size), dtype=self.dtype, device=self.device)
                tri_indices = torch.tril_indices(row=self.Nx_size, col=self.Nx_size, offset=0, device=self.device)
                A[tri_indices[0], tri_indices[1]] = K_piece.to(device=self.device)
                Omega_piece = torch.matmul(A, A.transpose(0, 1))
                Omega_list.append(Omega_piece)
            Omega = torch.stack(Omega_list, dim=-1)                         # [Nx_size, Nx_size, num_segments]

            normalization = self.invsqrt2pi**self.Nx_size * torch.sqrt(torch.linalg.det(Omega.permute(2,0,1)))
    
            a = torch.nn.functional.softmax(a, dim=-1)

            xb = x[..., :, None] - b[None, :, :]                            # [batch, Nx_size, num_segments]
            Sxb = torch.einsum('nmw,bmw->bnw', Omega, xb)                   # [batch, Nx_size, num_segments]
            xbSxb = torch.einsum('bnw,bnw->bw', xb, Sxb)                    # [batch, num_segments]
            act = torch.exp(-0.5 * xbSxb)                                   # [batch, num_segments]

            # Compute the scalar mixture coefficients alpha_k = a_k * normalization_k * exp(...)
            # flatten "a" to line up with 'normalization' exactly as in forward().
            alpha = torch.einsum('w,w->w', normalization, a.reshape(-1))    # shape [Nx_size*num_segments]
            # broadcast alpha across batch:
            alpha = alpha.unsqueeze(0) * act                                # [batch, Nx_size*num_segments], but act has shape [batch,num_segments]

            # Now multiply by -Omega_k (x - b_k). For each component k, derivative is  -alpha_k * Omega_k(x - b_k).
            alpha_reshaped = alpha.reshape(alpha.shape[0], a.shape[0], -1)  # => [batch, Nx_size, num_segments]

            grad_f = -torch.einsum('bnw,bnw->bn', alpha_reshaped, Sxb)      # sum over w => shape [batch, Nx_size]
            return grad_f.unsqueeze(1)                                      # [batch, 1, Nx_size]

    def analytic_jacobian(self, x, segments=None):
        assert self.Nout_size == 1, "This analytic_jacobian method only supports Nout_size=1 (which is probably fine since this is intended for a probability density function)"
        with torch.no_grad():
            nlen = x.shape[0]

            a_pieces, b_pieces, K_pieces = self.get_parameters()
            a_tensor_full = torch.cat([pieces for pieces in a_pieces], dim=-1)            # [1, num_segments]
            alpha_full = torch.nn.functional.softmax(a_tensor_full, dim=1).squeeze(0)     # [num_segments]
            alpha = alpha_full[segments]                                                  # [Nseg]
            
            # Build Omega from K pieces.
            K_stack = torch.stack([pieces.flatten() for pieces in K_pieces], dim=0)       # [num_segments, Nx_size*(Nx_size+1)//2]
            tri_idx = torch.tril_indices(self.Nx_size, self.Nx_size, device=self.device)
            A = torch.zeros((self.num_segments, self.Nx_size, self.Nx_size), dtype=self.dtype, device=self.device)
            A[:, tri_idx[0], tri_idx[1]] = K_stack
            Omega = A @ A.transpose(-1, -2)                                               # [num_segments, Nx_size, Nx_size]
            det_Omega = torch.linalg.det(Omega)
            normalizers_full = (self.invsqrt2pi ** self.Nx_size) * torch.sqrt(det_Omega)  # [num_segments]
            normalizers = normalizers_full[segments]                                      # [Nseg]
            
            b_stack = torch.stack([pieces for pieces in b_pieces], dim=0)                 # [num_segments, Nx_size]
            b_sel = b_stack[segments]                                                     # [Nseg, Nx_size]
            A_sel = A[segments]                                                           # [Nseg, Nx_size, Nx_size]
            Omega_sel = Omega[segments]                                                   # [Nseg, Nx_size, Nx_size]
            xb = x.unsqueeze(1) - b_sel.unsqueeze(0)                                      # [batch, Nseg, Nx_size]
            quad = torch.einsum('bmd,mdn,bmn->bm', xb, Omega_sel, xb)                     # [batch, Nseg]
            exponent = torch.exp(-0.5 * quad)                                             # [batch, Nseg]
            G_part = normalizers.unsqueeze(0) * exponent                                  # [batch, Nseg]
            sum_f = torch.einsum('m,bm->b', alpha, G_part)                                # [batch]
            
            # Derivative with respect to a (mixing logits).
            da = alpha * (G_part - sum_f.unsqueeze(1))                                    # [batch, Nseg]
            # Derivative with respect to b (means).
            factor_b = alpha.unsqueeze(0) * G_part                                        # [batch, Nseg]
            db = factor_b.unsqueeze(-1) * torch.einsum('mij,bmj->bmi', Omega_sel, xb)     # [batch, Nseg, Nx_size]
            # Derivative with respect to K (via A, where Omega = A A^T).
            factor_k = alpha.unsqueeze(0) * G_part                                        # [batch, Nseg]
            A_inv_T = torch.inverse(A_sel).transpose(-1, -2)                              # [Nseg, Nx_size, Nx_size]
            outer_xb = xb.unsqueeze(-1) * xb.unsqueeze(-2)                                # [batch, Nseg, Nx_size, Nx_size]
            prod = torch.einsum('bmij,mjk->bmik', outer_xb, A_sel)                        # [batch, Nseg, Nx_size, Nx_size]
            T = A_inv_T.unsqueeze(0) - prod                                               # [batch, Nseg, Nx_size, Nx_size]
            dA = factor_k.view(nlen, len(segments), 1, 1) * T                             # [batch, Nseg, Nx_size, Nx_size]
            dK = dA[:, :, tri_idx[0], tri_idx[1]]                                         # [batch, Nseg, 1 + Nx_size + Nx_size*(Nx_size+1)//2]
            
            # We now mirror the design of the G_Model.analytic_jacobian() method.
            df_da_segs = da.reshape(nlen, 1, 1, len(segments))                            # [nlen, Nout_size, a, len(segments)]
            df_db_segs = db.permute(0, 2, 1).unsqueeze(1)                                 # [nlen, Nout_size, b, len(segments)]
            df_dK_segs = dK.permute(0, 2, 1).unsqueeze(1)                                 # [nlen, Nout_size, K, len(segments)]

            # Now concatenate [df_da, df_db, df_dK] segment by segment. Gives shape:        [nlen, Nout_size, 1 + Nx_size + Nx_size*(Nx_size+1)//2, len(segments)]
            df_block = torch.cat([df_da_segs, df_db_segs, df_dK_segs], dim=2)

            # Finally flatten out the segments dimension so that the last dimension contains the parameters in the order:
            #   [ a_seg1, b_seg1, K_seg1, a_seg2, b_seg2, K_seg2, ... ] i.e. in the same order as 'segments'
            dims = list(range(df_block.dim()))
            dims[-1], dims[-2] = dims[-2], dims[-1]
            df_block = df_block.permute(*dims)                                            # replaces df_block = df_block.permute(0, 1, 3, 2)
            df_block = df_block.reshape(nlen, self.Nout_size, -1)
            # TODO - IMPORTANT reshape this like the G_Model.analytic_jacobian() method

            return df_block

    def build_forward_cache(self, data, segments, scale=None):
        """
        Forward pass that stores exactly the quantities the hand-derived
        analytic_vjp() needs.  Works for P_Model (one output).

        Returns
        -------
        dict
        """
        x, y  = data                           # x : (B ,Nx)
        B, Nx = x.shape
        S     = len(segments)
        Pseg  = 1 + Nx + Nx * (Nx + 1) // 2
        tri   = torch.tril_indices(Nx, Nx, device=self.device)
        Lt    = tri.shape[1]                   # #independent K entries per segment

        # ------------------------------------------------------------------ #
        #                    parameters restricted to  `segments`
        # ------------------------------------------------------------------ #
        a_p, b_p, K_p = self.get_parameters()                  # lists
        seg_t = torch.as_tensor(segments, device=self.device)

        # a-logits  :  mixing weights αₖ
        a_full   = torch.cat([p for p in a_p], dim=-1)          # (1,S_tot)
        alpha_all = torch.softmax(a_full, dim=1).squeeze(0)     # (S_tot,)
        alpha     = alpha_all.index_select(0, seg_t)            # (S,)

        # bₖ
        b_sel = torch.stack([b_p[i] for i in seg_t], dim=0)     # (S,Nx)

        # Kₖ  ->  Aₖ  ->  Ωₖ
        K_flat = torch.stack([K_p[i].flatten() for i in seg_t], dim=0)  # (S,Lt)
        A  = torch.zeros(S, Nx, Nx, dtype=self.dtype, device=self.device)
        A[:, tri[0], tri[1]] = K_flat
        Omega = A @ A.transpose(-1, -2)                         # (S,Nx,Nx)

        detO  = torch.linalg.det(Omega)                         # (S,)
        normal = (self.invsqrt2pi ** Nx) * detO.sqrt()         # (S,)

        # ------------------------------------------------------------------ #
        #                            forward bits
        # ------------------------------------------------------------------ #
        xb  = x.unsqueeze(1) - b_sel.unsqueeze(0)               # (B,S,Nx)
        Sxb = torch.einsum('mij,bmj->bmi', Omega, xb)           # (B,S,Nx)
        quad = (xb * Sxb).sum(-1)                               # (B,S)
        G    = normal.unsqueeze(0) * (-0.5 * quad).exp()        # (B,S)
        f    = torch.einsum('m,bm->b', alpha, G)                # (B,)

        # pre-compute A⁻ᵀ - this is the expensive part in gK
        A_inv_T = torch.inverse(A).transpose(-1, -2)            # (S,Nx,Nx)

        O = 1 # special case for P_Model, which is a probability density function, and so can have only one output

        return {
            'SegmentedModel': True,
            "scale"   : scale,
            "Nx"      : Nx,
            "S"       : S,
            'Pseg'    : Pseg,
            'O'       : O,
            "Lt"      : Lt,
            "tri"     : tri,
            "x"       : x.contiguous(),         # (B,Nx)
            "y"       : y.contiguous(),         # (B,Nout_size)
            "alpha"   : alpha.contiguous(),     # (S,)
            "b"       : b_sel.contiguous(),     # (S,Nx)
            "A"       : A.contiguous(),         # (S,Nx,Nx)
            "A_inv_T" : A_inv_T.contiguous(),   # (S,Nx,Nx)
            "Omega"   : Omega.contiguous(),     # (S,Nx,Nx)
            "G"       : G.contiguous(),         # (B,S)
            "f"       : f.contiguous(),         # (B,)
            "xb"      : xb.contiguous(),        # (B,S,Nx)
            "Sxb"     : Sxb.contiguous(),       # (B,S,Nx)
        }

    def analytic_jvp_from_cache(self, cache, v, out_dim_to_process=None):
        """
        Jacobian-vector product       J · v        (forward-mode)

        Parameters
        ----------
        cache : dict        - produced by build_forward_cache()
        v     : 1-D or 2-D  - (S*Pseg,)  or  (1, S*Pseg)
                            S = active segments
                            Pseg = 1 + Nx + Lt  (Lt = #independent K entries)

        Returns
        -------
        Tensor of shape (B, 1)   - one scalar per data point
        """
        # ------------------- unpack everything we need --------------------------
        Nx, S, Lt = cache["Nx"], cache["S"], cache["Lt"]
        tri       = cache["tri"]

        alpha = cache["alpha"]            # (S,)         mixing weights
        G     = cache["G"]                # (B,S)
        f     = cache["f"]                # (B,)
        xb    = cache["xb"]               # (B,S,Nx)
        Sxb   = cache["Sxb"]              # (B,S,Nx)
        A      = cache["A"]               # (S,Nx,Nx)
        A_invT = cache["A_inv_T"]         # (S,Nx,Nx)

        B = G.size(0)

        # ------------------- parse the parameter-space vector -------------------
        v_flat = v.to(cache["G"]).reshape(-1)              # (S*Pseg,)
        Pseg   = 1 + Nx + Lt
        assert v_flat.numel() == S * Pseg, "incompatible v length"

        v_seg  = v_flat.view(S, Pseg)                      # (S,Pseg)
        v_a    = v_seg[:, 0]                               # (S,)
        v_b    = v_seg[:, 1 : 1+Nx]                        # (S,Nx)
        v_K    = v_seg[:, 1+Nx : ]                         # (S,Lt)

        # ------------------- derivative blocks (same algebra as VJP) ------------
        delta = G - f.unsqueeze(1)                         # (B,S)

        da = alpha * delta                                 # (B,S)

        factor = alpha.unsqueeze(0) * G                    # (B,S)
        db = factor.unsqueeze(-1) * Sxb                    # (B,S,Nx)

        outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)        # (B,S,Nx,Nx)
        T = A_invT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)
        dK = factor.view(B, S, 1, 1) * T                   # (B,S,Nx,Nx)
        dK = dK[:, :, tri[0], tri[1]]                      # (B,S,Lt)

        scale = cache['scale']                             # (B,1)
        if scale is not None:
            da = da * scale                                # (B,S)
            db = db * scale.unsqueeze(-1)                  # (B,S,Nx)
            dK = dK * scale.unsqueeze(-1)                  # (B,S,Lt)

        # ------------------- contract with v  (∑ over parameter blocks) ---------
        term_a = torch.matmul(da, v_a)                     # (B,)
        term_b = torch.einsum('bsd,sd->b', db, v_b)        # (B,)
        term_K = torch.einsum('bsd,sd->b', dK, v_K)        # (B,)

        jvp = term_a + term_b + term_K                    # (B,)

        return jvp.unsqueeze(1)                           # (B,1)  - matches Nout_size

    def analytic_vjp_from_cache(self, cache, v, out_dim_to_process=None):
        """
        Vector-Jacobian product  Jᵀ · v   using the cached quantities.
        Returns a tensor with shape  (1 ,  S * (1+Nx+Lt) ).
        """
        # unpack ------------------------------------------------------------------
        alpha   = cache["alpha"]           # (S,)
        G       = cache["G"]               # (B,S)
        f       = cache["f"]               # (B,)
        xb      = cache["xb"]              # (B,S,Nx)
        Sxb     = cache["Sxb"]             # (B,S,Nx)
        A       = cache["A"]               # (S,Nx,Nx)
        A_inv_T = cache["A_inv_T"]         # (S,Nx,Nx)
        tri     = cache["tri"]
        S       = cache["S"]

        B = G.size(0)
        v = v.reshape(B, 1).to(G)          # (B,1)

        # 1) partials -------------------------------------------------------------
        da = alpha * (G - f.unsqueeze(1))                    # (B,S)

        factor = alpha.unsqueeze(0) * G                      # (B,S)
        db = factor.unsqueeze(-1) * Sxb                      # (B,S,Nx)

        outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)          # (B,S,Nx,Nx)
        T = A_inv_T.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)
        dK = factor.view(B, S, 1, 1) * T                     # (B,S,Nx,Nx)
        dK = dK[:, :, tri[0], tri[1]]                        # (B,S,Lt)

        scale = cache['scale']                               # (B,1)
        if scale is not None:
            da = da * scale                                  # (B,S)
            db = db * scale.unsqueeze(-1)                    # (B,S,Nx)
            dK = dK * scale.unsqueeze(-1)                    # (B,S,Lt)

        # 2) contract with v ------------------------------------------------------
        v_da = (v * da).sum(0)                               # (S,)
        v_db = (v.unsqueeze(-1) * db).sum(0)                 # (S,Nx)
        v_dK = (v.unsqueeze(-1) * dK).sum(0)                 # (S,Lt)

        # 3) flatten segment by segment ------------------------------------------
        JTv_parts = [torch.cat([v_da[k:k+1], v_db[k], v_dK[k]]) for k in range(S)]
        JTv = torch.cat(JTv_parts).unsqueeze(0)

        return JTv

    def analytic_Hessian_from_cache(self, cache, out_dim_to_process=None):
        """
        Exact Hessian   H = ∑_{b=1}^{B}  g_b  g_bᵀ    with

            g_b = ∂f_b / ∂θ              (θ = concatenated parameter vector)

        where f_b is the single output of P_Model for data point b.

        Returns
        -------
        Tensor of shape (n_params , n_params)  —  symmetric and positive-semi-definite.
        """
        # ------------------------------------------------------------------ #
        #                    unpack cached quantities                         #
        # ------------------------------------------------------------------ #
        Nx, S, Lt = cache["Nx"], cache["S"], cache["Lt"]
        tri       = cache["tri"]

        alpha = cache["alpha"]             # (S,)
        G     = cache["G"]                 # (B,S)
        f     = cache["f"]                 # (B,)
        xb    = cache["xb"]                # (B,S,Nx)
        Sxb   = cache["Sxb"]               # (B,S,Nx)

        A      = cache["A"]                # (S,Nx,Nx)
        A_invT = cache["A_inv_T"]          # (S,Nx,Nx)

        B = G.size(0)

        # ------------------------------------------------------------------ #
        #                   first-order blocks  g_b                           #
        # ------------------------------------------------------------------ #
        delta  = G - f.unsqueeze(1)                        # (B,S)

        # a-block
        g_a = alpha * delta                                # (B,S)

        # b-block
        factor = alpha.unsqueeze(0) * G                    # (B,S)
        g_b = factor.unsqueeze(-1) * Sxb                   # (B,S,Nx)

        # K-block
        outer = xb.unsqueeze(-1) * xb.unsqueeze(-2)        # (B,S,Nx,Nx)
        T     = A_invT.unsqueeze(0) - torch.einsum('bsij,sjk->bsik', outer, A)
        g_K   = factor.view(B, S, 1, 1) * T                # (B,S,Nx,Nx)
        g_K   = g_K[:, :, tri[0], tri[1]]                  # (B,S,Lt)

        scale = cache['scale']                             # (B,1)
        if scale is not None:
            g_a = g_a * scale                              # (B,S)
            g_b = g_b * scale.unsqueeze(-1)                # (B,S,Nx)
            g_K = g_K * scale.unsqueeze(-1)                # (B,S,Lt)

        # ------------------------------------------------------------------ #
        #             flatten g_b -> (B , n_params)  in the usual order        #
        # ------------------------------------------------------------------ #

        # Concatenate all tensors along the last dimension for each segment
        Gmat = torch.cat([g_a.unsqueeze(-1), g_b, g_K], dim=2)  # (B,S,1+Nx+Lt)
        Gmat = Gmat.reshape(B, S * (1+Nx+Lt))  # (B, n_params)

        # ------------------------------------------------------------------ #
        #              Hessian  H = Gmatᵀ · Gmat   (B sum)                    #
        # ------------------------------------------------------------------ #
        # H = Gmat.T @ Gmat                     # (n_params , n_params)

        sample_weights = cache.get('sample_weights')
        if sample_weights is None:                                # w -> [B, O] or [B]
            H = torch.einsum('bi,bj->ij', Gmat, Gmat)             # [Np, Np]
        else:                                                     # w -> [B, O]
            # sample_weights can only be [B, 1] or [B], so this next line should work
            sample_weights = sample_weights.flatten()
            H = torch.einsum('b,bi,bj->ij', sample_weights, Gmat, Gmat)

        H = H.unsqueeze(0)                                        # (1, n_params , n_params)
        return H.contiguous()
