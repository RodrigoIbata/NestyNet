import torch
from .base import Segmented_Base_Model

class T_Model(Segmented_Base_Model):
    """
    Mixture model using multivariate t-distributions.
    Eventually, each component j will also have its own learnable parameter ν_j (the distribution shape), but this is not implemented yet.
    """
    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width, a_piece_decay_factor=0.01):
        super().__init__(Nout_size, Nx_size, num_segments, model_scale, dtype, device, a_piece_decay_factor=a_piece_decay_factor, K_Hermitian=True)

        # https://en.wikipedia.org/wiki/Multivariate_t-distribution
        self.nu = 1000.0*torch.ones(num_segments, dtype=dtype, device=device)
        
    def forward(self, x):
        a_pieces, b_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)  # [Nx_size, num_segments]
        b = torch.stack(b_pieces, dim=-1)  # [Nx_size, num_segments]
        # Reconstruct Omega_list - the list of precision matrices (i.e. inverse covariance matrices)
        Omega_list = []
        for K_piece in K_pieces:
            A = torch.zeros((self.Nx_size, self.Nx_size), dtype=self.dtype, device=self.device)
            tri_indices = torch.tril_indices(row=self.Nx_size, col=self.Nx_size, offset=0, device=self.device)
            A[tri_indices[0], tri_indices[1]] = K_piece.to(device=self.device)
            Omega_piece = torch.matmul(A, A.transpose(0, 1))
            Omega_list.append(Omega_piece)
        Omega = torch.stack(Omega_list, dim=-1)        # [Nx_size, Nx_size, num_segments]

        a = torch.nn.functional.softmax(a, dim=-1)

        xb = x[..., :, None] - b[None, :, :]           # [batch, Nx_size, num_segments]
        Sxb = torch.einsum('nmw,bmw->bnw', Omega, xb)  # [batch, Nx_size, num_segments]
        xbSxb = torch.einsum('bnw,bnw->bw', xb, Sxb)   # [batch, num_segments]
        
        Q = 1.0 + xbSxb / self.nu
        act = Q.pow(-0.5 * (self.nu + self.Nx_size))                 # [batch, num_segments]

        normalization = torch.exp(torch.lgamma(0.5 * (self.nu + self.Nx_size)) - torch.lgamma(0.5 * self.nu)) / ((self.nu * torch.pi) ** (0.5 * self.Nx_size))

        f = torch.einsum('w,w,bw->b', normalization, a.reshape(-1), act)  # [batch]

        return f.unsqueeze(-1) # add an extra dimension

    def analytic_jacobian_draft(self, x, segments=None):
        assert self.Nout_size == 1, "This analytic_jacobian method only supports Nout_size=1 (which is probably fine since this is intended for a probability density function)"

        with torch.no_grad():
            nlen = x.shape[0]

            a_pieces, b_pieces, K_pieces = self.get_parameters()

            # 1) Build alpha_j from a
            a_tensor_full = torch.cat(a_pieces, dim=-1)  # [Nx_size, num_segments] or [1, num_segments]
            alpha_full = torch.softmax(a_tensor_full, dim=1).squeeze(0)  # [num_segments]
            alpha = alpha_full[segments]  # [Nseg]

            # 2) Extract the subset of nu
            nu_sel = self.nu[segments]   # [Nseg]

            # 3) Rebuild A_j, Omega_j for each segment
            K_stack = torch.stack([p.flatten() for p in K_pieces], dim=0)  # [num_segments, triK]
            tri_idx = torch.tril_indices(self.Nx_size, self.Nx_size, device=self.device)
            A = torch.zeros((self.num_segments, self.Nx_size, self.Nx_size), dtype=self.dtype, device=self.device)
            A[:, tri_idx[0], tri_idx[1]] = K_stack
            Omega = A @ A.transpose(-1, -2)  # [num_segments, d, d]

            # 4) b_j
            b_stack = torch.stack(b_pieces, dim=0)  # [num_segments, Nx_size]
            b_sel = b_stack[segments]              # [Nseg, Nx_size]
            A_sel = A[segments]                    # [Nseg, d, d]
            Omega_sel = Omega[segments]            # [Nseg, d, d]

            # 5) Build x-b_j
            xb = x.unsqueeze(1) - b_sel.unsqueeze(0)  # [batch, Nseg, d]
            quad = torch.einsum('bmd,mdn,bmn->bm', xb, Omega_sel, xb)  # [batch, Nseg]
            Q = 1.0 + quad / nu_sel  # shape [batch, Nseg]
            exponent = Q.pow(-0.5*(nu_sel + self.Nx_size))      # [batch, Nseg]

            # 6) Normalizing constants
            lC = (torch.lgamma(0.5*(nu_sel + self.Nx_size))
                  - torch.lgamma(0.5*nu_sel)
                  - 0.5*self.Nx_size*torch.log(nu_sel*torch.pi))
            C_sel = torch.exp(lC)  # [Nseg]

            # G_part_j(x) = C_sel_j * Q_j(x)^{-0.5*(nu_j + d)}
            G_part = C_sel.unsqueeze(0)*exponent  # [batch, Nseg]
            sum_f = torch.einsum('m,bm->b', alpha, G_part)  # [batch]

            # 7) Derivative wrt a (the mixture logits)
            # For each component j:
            # d/da_j = alpha_j * G_j(x) - f(x)
            da = alpha * (G_part - sum_f.unsqueeze(1))  # [batch, Nseg]

            # 8) Derivative wrt b
            # derivative of exponent factor => factor ~ -(nu_j + d)/2 * Q^{-(...)-1} * (1/nu_j) * 2 Omega_j (x - b_j)
            # We'll define a combined factor for convenience:
            factor_b = alpha.unsqueeze(0)*G_part  # [batch, Nseg]
            tmp_b = torch.einsum('mij,bmj->bmi', Omega_sel, xb)  # [batch, Nseg, d]

            # we also have an extra factor from derivative wrt Q => multiply by [ -(nu_j + d)/(2*nu_j) * 1/Q ]
            factor_nu_b = -(nu_sel + self.Nx_size)/(2.*nu_sel)  # [Nseg]
            # Reshape so that shape = [1, Nseg, 1]
            factor_nu_b = factor_nu_b.view(1, -1, 1)

            one_over_Q = (1./Q).unsqueeze(-1)  # [batch, Nseg, 1]

            db = factor_b.unsqueeze(-1)*tmp_b*one_over_Q*factor_nu_b  # => [batch, Nseg, d]

            # 9) Derivative wrt K => as in Gaussian, but with same Q-based factor
            # chain rule: partial wrt A_j => partial wrt Omega_j => partial wrt Q
            factor_k = alpha.unsqueeze(0)*G_part  # [batch, Nseg]
            A_inv = torch.inverse(A_sel)          # [Nseg, d, d]
            A_inv_T = A_inv.transpose(-1, -2)     # [Nseg, d, d]

            # outer_xb => (x - b_j) (x - b_j)^T
            outer_xb = xb.unsqueeze(-1)*xb.unsqueeze(-2)  # [batch, Nseg, d, d]

            # partial derivative piece:  - (nu_j + d)/(2*nu_j) * (1/Q)
            factor_nu_K = (nu_sel + self.Nx_size)/(2.*nu_sel)  # [Nseg]
            factor_nu_K = factor_nu_K.view(1, -1, 1, 1)  # => broadcast shape

            prod = torch.einsum('bmij,mjk->bmik', outer_xb, A_sel)  # [batch, Nseg, d, d]
            # T = A_inv_T - factor*(1/Q)*prod
            # but we also need a sign: from derivative we get a minus sign => T = A_inv_T - ...
            T = A_inv_T.unsqueeze(0) - prod*(1./Q).unsqueeze(-1).unsqueeze(-1)*factor_nu_K

            # Then multiply by factor_k => shape [batch, Nseg, d, d]
            # Another minus sign typically arises from the chain rule for A_j => Omega_j = A_j A_j^T
            # We'll incorporate that here:
            dA = -factor_k.view(nlen, -1, 1, 1)*T
            # Now pick out the triangular elements to match your K's
            dK = dA[:, :, tri_idx[0], tri_idx[1]]  # shape [batch, Nseg, #tri_elems]

            # 10) Derivative wrt nu
            #
            # partial of G_j(x) wrt nu_j = partial of C(nu_j,d)*Q^{-(...)} wrt nu_j
            # = G_j(x) [ (d/d nu_j) lnC + (d/d nu_j)( -0.5*(nu_j + d)* lnQ ) + ... ]
            # We'll do it piece by piece in code:
            #
            # dC/dnu_j = C(nu_j,d) * [0.5 psi((nu_j + d)/2) - 0.5 psi(nu_j/2) - (d/(2 nu_j))]
            dCdn = C_sel*(0.5*torch.digamma(0.5*(nu_sel + self.Nx_size))
                          - 0.5*torch.digamma(0.5*nu_sel)
                          - 0.5*self.Nx_size/nu_sel)

            # derivative of exponent wrt nu_j:
            #   exponent = Q^{-0.5*(nu_j + d)}
            #   => d/d nu_j [exponent] = exponent * [ -0.5 ln Q + (-0.5*(nu_j + d)/Q)* dQ/dnu_j ]
            lnQ = torch.log(Q)                 # [batch, Nseg]
            dQdnu = -quad/(nu_sel**2)          # [batch, Nseg]
            # term1: differentiate exponent wrt the exponent's exponent
            term1 = -0.5*lnQ * exponent
            # term2: differentiate exponent wrt Q's dependence on nu
            term2 = exponent * ( -0.5*(nu_sel + self.Nx_size)/Q ) * dQdnu
            dexp_dnu = term1 + term2  # [batch, Nseg]

            # so total derivative wrt nu_j: alpha_j * [ dCdn_j * exponent + C_sel_j * dexp_dnu ]
            # shape => [batch, Nseg]
            dnu_val = alpha*(dCdn.unsqueeze(0)*exponent + C_sel.unsqueeze(0)*dexp_dnu)

            # 11) reshape everything for final [nlen, Nout, param, ...]
            df_da_segs = da.reshape(nlen, 1, 1, len(segments))            # [batch, 1, 1, Nseg]
            df_db_segs = db.permute(0, 2, 1).unsqueeze(1)                 # => [batch, 1, d, Nseg]
            df_dK_segs = dK.permute(0, 2, 1).unsqueeze(1)                 # => [batch, 1, tri_count, Nseg]
            df_dnu_segs = dnu_val.unsqueeze(2).unsqueeze(1)               # => [batch, 1, 1, Nseg]

            # put them in the order [ a, b..., K..., nu ]
            df_block = torch.cat([df_da_segs, df_db_segs, df_dK_segs], dim=2)
            # => shape [batch, 1, #params_per_segment, Nseg]

            # flatten across segments in the last dimension => shape [batch, 1, total_params]
            df_block = df_block.permute(0, 1, 3, 2).reshape(nlen, self.Nout_size, -1)
            return df_block
