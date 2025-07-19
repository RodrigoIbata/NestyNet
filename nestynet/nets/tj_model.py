import torch
from .base import Segmented_Base_Model

class tJ_Model(Segmented_Base_Model):
    '''
    Model for a transformation from (theta,J) to other coordinates. Similar to G_Model above, but with a different forward pass.
    '''
    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=None, a_piece_decay_factor=0.01):
        self.seg_width = Nx_size if seg_width is None else seg_width
        super().__init__(Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=self.seg_width, a_piece_decay_factor=a_piece_decay_factor, K_Hermitian=False)  # parent class initialization

    def forward(self, tJ_in):
        NPhase = tJ_in.shape[-1]
        t = tJ_in[..., :NPhase//2]
        c = torch.cos(t)
        s = torch.sin(t)
        J = tJ_in[..., NPhase//2:]
        
        x = torch.cat([c, s, J], dim=-1)

        a_pieces, b_pieces, K_pieces = self.get_parameters()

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

    def grad(self, tJ_in):
        NPhase = tJ_in.shape[-1]
        t = tJ_in[..., :NPhase//2]
        c = torch.cos(t)
        s = torch.sin(t)
        J = tJ_in[..., NPhase//2:]
        
        x = torch.cat([c, s, J], dim=-1)

        a_pieces, b_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)                                  # [Nout_size*self.seg_width, num_segments]
        b = torch.stack(b_pieces, dim=-1)                                  # [Nout_size*self.seg_width, num_segments]
        K = torch.stack(K_pieces, dim=-1)                                  # [Nout_size*Nx_size*self.seg_width, num_segments]

        a = a.reshape(self.Nout_size, -1)                                  # [Nout_size, seg_width*num_segments]
        b = b.reshape(self.Nout_size, -1)                                  # [Nout_size, seg_width*num_segments]
        K = K.reshape(self.Nout_size, self.Nx_size, -1)                    # [Nout_size, Nx_size, seg_width*num_segments]

        sigmoid = self.dact( torch.einsum('...m,omw->...ow', x, K) + b )   # [batch, Nout_size, Nx_size*num_segments]
        a_sigmoid = torch.einsum('ow,...ow->...ow', a, sigmoid)            # [batch, Nout_size, Nx_size*num_segments]
        grad_G = torch.einsum('omw,...ow->...om', K, a_sigmoid)            # [batch, Nout_size, Nx_size]

        dG_dc = grad_G[..., :NPhase//2]
        dG_ds = grad_G[..., NPhase//2:NPhase]
        dG_dJ = grad_G[..., NPhase:]
        dG_dt = -s[:,None,:] * dG_dc + c[:,None,:] * dG_ds
 
        dG = torch.cat([dG_dt, dG_dJ], dim=-1)                             # [batch, Nout_size, NPhase]

        return dG
    
    def grad_grad(self, tJ_in):
        NPhase = tJ_in.shape[-1]
        half_NPhase = NPhase // 2
        t = tJ_in[..., :half_NPhase]
        c = torch.cos(t)
        s = torch.sin(t)
        J = tJ_in[..., half_NPhase:]
        x = torch.cat([c, s, J], dim=-1)
        a_pieces, b_pieces, K_pieces = self.get_parameters()
        a = torch.stack(a_pieces, dim=-1).reshape(self.Nout_size, -1)
        b = torch.stack(b_pieces, dim=-1).reshape(self.Nout_size, -1)
        K = torch.stack(K_pieces, dim=-1).reshape(self.Nout_size, self.Nx_size, -1)
        sig = self.dact(torch.einsum('...m,omw->...ow', x, K) + b)
        # d/dz of sig = sig*(1-sig)
        a_dsig = torch.einsum('ow,...ow->...ow', a, sig*(1 - sig))
        a_dsig_Kt = torch.einsum('...ow,omw->...owm', a_dsig, K)
        H_x = torch.einsum('okl,...olm->...okm', K, a_dsig_Kt)                          # [..., Nout_size, Nx_size, Nx_size]
        grad_x = torch.einsum('omw,...ow->...om', K, torch.einsum('ow,...ow->...ow', a, sig))
        
        # We'll build the Jacobian of x wrt (t,J):
        bs = x.shape[:-1]
        Nx = self.Nx_size
        M = x.new_zeros(bs + (1, Nx, NPhase))  # extra dim 1 for broadcast over Nout_size
        M2 = x.new_zeros(bs + (1, Nx, NPhase, NPhase))
        
        # Create indices for vectorized operations
        i_indices = torch.arange(half_NPhase, device=x.device)
        
        # Fill M for partial x_k / partial (t_i or J_i) - vectorized
        M[..., 0, i_indices, i_indices] = -s[..., i_indices]                            # dc_i/dt_i = -s_i
        M[..., 0, i_indices + half_NPhase, i_indices] = c[..., i_indices]               # ds_i/dt_i = c_i
        M[..., 0, i_indices + 2*half_NPhase, i_indices + half_NPhase] = 1.              # dJ_i/dJ_i = 1
        
        # Fill second derivatives - vectorized
        M2[..., 0, i_indices, i_indices, i_indices] = -c[..., i_indices]                # d²c_i/dt_i² = -c_i
        M2[..., 0, i_indices + half_NPhase, i_indices, i_indices] = -s[..., i_indices]  # d²s_i/dt_i² = -s_i
        
        # Term 1: M^T @ H_x @ M (o=Nout, p=NPhase, i=Nx, q=NPhase)
        H_term1 = torch.einsum('...oip,...oij,...ojq->...opq', M, H_x, M)
        
        # Term 2: sum_k grad_x[k] * M2[k, i, j]
        H_term2 = torch.einsum('...ak,...bkij->...aij', grad_x, M2)                     # [..., Nout, NPhase, NPhase]
        
        H_tJ = H_term1 + H_term2                                                        # [..., Nout_size, NPhase, NPhase]
        return H_tJ

    def analytic_jacobian(self, tJ_in, segments):
        with torch.no_grad():
        # with torch.enable_grad():
            NPhase = tJ_in.shape[-1]
            t = tJ_in[..., :NPhase//2]
            c = torch.cos(t)
            s = torch.sin(t)
            J = tJ_in[..., NPhase//2:]
            
            x = torch.cat([c, s, J], dim=-1)

            a_pieces, b_pieces, K_pieces = self.get_parameters()

            a_stack = torch.stack(a_pieces, dim=-1)                                  # [Nout_size*seg_width, num_segments]
            b_stack = torch.stack(b_pieces, dim=-1)                                  # [Nout_size*seg_width, num_segments]
            K_stack = torch.stack(K_pieces, dim=-1)                                  # [Nout_size*Nx_size*seg_width, num_segments]
            a_stack = a_stack.reshape(self.Nout_size, self.seg_width, -1)

            b = b_stack.reshape(self.Nout_size, -1)
            K = K_stack.reshape(self.Nout_size, self.Nx_size, -1)

            nlen = x.shape[0]

            # Forward pass pieces
            z = torch.einsum('bm,omw->bow', x, K) + b                                # [nlen, Nout_size, seg_width*num_segments]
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
            dG_dK_segs = torch.einsum('bm,bojn->bomjn', x, dG_db_segs)               # [nlen, Nout_size, self.Nx_size, seg_width, len(segments)]
            dG_dK_segs = dG_dK_segs.reshape(nlen, self.Nout_size, self.Nx_size*self.seg_width, len(segments))

            # Now concatenate [dG_da, dG_db, dG_dK] segment by segment. Gives shape:   [nlen, Nout_size, seg_width + seg_width + Nx_size*seg_width, len(segments)]
            dG_block = torch.cat([dG_da_segs, dG_db_segs, dG_dK_segs], dim=2)

            # Finally flatten out the segments dimension so that the last dimension contains the parameters in the order:
            #   [ a_seg1, b_seg1, K_seg1, a_seg2, b_seg2, K_seg2, ... ] i.e. in the same order as 'segments'
            dims = list(range(dG_block.dim()))
            dims[-1], dims[-2] = dims[-2], dims[-1]
            dG_block = dG_block.permute(*dims)                                       # replaces dG_block = dG_block.permute(0, 1, 3, 2)
            dG_block = dG_block.reshape(nlen, self.Nout_size, -1)

            return dG_block                                                          # [nlen, Nout_size, params_per_Nout]

    def grad_analytic_jacobian(self, tJ_in, segments):
        """
        Computes d/dp (dG/dx_in) = d^2G / (dp dx_in) analytically for tJ_Model.
        By Schwarz' theorem, this is the same as d/dx_in (dG/dp).
        Output: [batch, Nout_size, NPhase, nparams_per_Nout]
        """
        with torch.no_grad():
            NPhase = tJ_in.shape[-1]
            half = NPhase // 2
            nlen = tJ_in.shape[0]

            t = tJ_in[..., :half]
            c = torch.cos(t)
            s = torch.sin(t)
            J = tJ_in[..., half:]

            # Internal feature vector x = [c, s, J]
            x = torch.cat([c, s, J], dim=-1)

            # Get parameters
            a_pieces, b_pieces, K_pieces = self.get_parameters()

            # Stack and reshape parameters
            a_stack = torch.stack(a_pieces, dim=-1).reshape(self.Nout_size, self.seg_width, self.num_segments)
            b_stack = torch.stack(b_pieces, dim=-1).reshape(self.Nout_size, self.seg_width, self.num_segments)
            K_stack = torch.stack(K_pieces, dim=-1).reshape(self.Nout_size, self.Nx_size, self.seg_width, self.num_segments)

            # --- Intermediates (same as G_Model version) ---
            z = torch.einsum('bm,omws->bows', x, K_stack) + b_stack.unsqueeze(0)
            logistic_z = self.dact(z)
            logistic_prime_z = logistic_z * (1 - logistic_z)

            # --- Calculate d(∂G/∂x) / d(a, b, K) (same as G_Model version) ---

            # d(∂G/∂x) / d(a)
            dGrad_dx_da = (
                K_stack.unsqueeze(0)
                * logistic_z.unsqueeze(2)
            ) # Shape: [nlen, Nout, Nx_size, seg_width, num_segments]

            # d(∂G/∂x) / d(b)
            dGrad_dx_db = (
                K_stack.unsqueeze(0)
                * a_stack.unsqueeze(1).unsqueeze(0)
                * logistic_prime_z.unsqueeze(2)
            ) # Shape: [nlen, Nout, Nx_size, seg_width, num_segments]

            # d(∂G/∂x) / d(K) - Term 1 (delta_mm' * a * sigma)
            term1 = a_stack.unsqueeze(0) * logistic_z
            term1 = term1.unsqueeze(2).unsqueeze(3)
            term1 = term1.expand(-1, -1, self.Nx_size, self.Nx_size, -1, -1)
            I = torch.eye(self.Nx_size, device=x.device, dtype=x.dtype).view(1,1,self.Nx_size,self.Nx_size,1,1)
            term1 = term1 * I

            # d(∂G/∂x) / d(K) - Term 2 (K * a * sigma' * x)
            term2_base = (
                (K_stack * a_stack.unsqueeze(1)).unsqueeze(0)
                * logistic_prime_z.unsqueeze(2)
            ) # Shape: [batch, Nout, Nx_size_param, seg_width, num_segments]
            term2 = term2_base.unsqueeze(3)
            term2 = term2.expand(-1, -1, -1, self.Nx_size, -1, -1) # Add Nx_grad dim
            term2 = term2 * x[:, None, None, :, None, None] # Multiply by x_grad

            dGrad_dx_dK_6D = term1 + term2 # Shape: [b, o, Nx_grad, Nx_param, w, s]

            # Flatten K param dimensions (Nx_param * w)
            dGrad_dx_dK = dGrad_dx_dK_6D.reshape(nlen, self.Nout_size, self.Nx_size, self.Nx_size*self.seg_width, self.num_segments)
            # Shape: [nlen, Nout, Nx_size_grad, Nx_size*seg_width, num_segments]

            # --- Select Segments (same as G_Model) ---
            seg_t = torch.as_tensor(segments, device=x.device, dtype=torch.long)

            dGrad_dx_da_segs = dGrad_dx_da.index_select(dim=4, index=seg_t)  # [nlen, Nout, Nx_size, seg_width, len(segments)]
            dGrad_dx_db_segs = dGrad_dx_db.index_select(dim=4, index=seg_t)  # [nlen, Nout, Nx_size, seg_width, len(segments)]
            dGrad_dx_dK_segs = dGrad_dx_dK.index_select(dim=4, index=seg_t)  # [nlen, Nout, Nx_size, Nx_size*seg_width, len(segments)]

            # Apply Chain Rule for t -> (c, s)
            # We have derivatives w.r.t x = [c, s, J]. Need derivatives w.r.t x_in = [t, J].
            # d/dp(dG/dt_k) = -s_k * [d/dp(dG/dc_k)] + c_k * [d/dp(dG/ds_k)]
            # d/dp(dG/dJ_k) = d/dp(dG/dJ_k) (no change)

            # Slice the derivatives based on the Nx_size dimension (dim=2), note Nx_size = 3 * half
            dGrad_dc_da = dGrad_dx_da_segs[:, :, 0:half, :, :]
            dGrad_ds_da = dGrad_dx_da_segs[:, :, half:2*half, :, :]
            dGrad_dJ_da = dGrad_dx_da_segs[:, :, 2*half:3*half, :, :]

            dGrad_dc_db = dGrad_dx_db_segs[:, :, 0:half, :, :]
            dGrad_ds_db = dGrad_dx_db_segs[:, :, half:2*half, :, :]
            dGrad_dJ_db = dGrad_dx_db_segs[:, :, 2*half:3*half, :, :]

            dGrad_dc_dK = dGrad_dx_dK_segs[:, :, 0:half, :, :]
            dGrad_ds_dK = dGrad_dx_dK_segs[:, :, half:2*half, :, :]
            dGrad_dJ_dK = dGrad_dx_dK_segs[:, :, 2*half:3*half, :, :]

            # Prepare s and c for broadcasting (need shape [nlen, 1, half, 1, 1])
            s_bc = s[:, None, :, None, None] # s shape is [nlen, half]
            c_bc = c[:, None, :, None, None] # c shape is [nlen, half]

            # Apply chain rule
            dGrad_dt_da = -s_bc * dGrad_dc_da + c_bc * dGrad_ds_da # [nlen, Nout, half, param_width, len(seg)]
            dGrad_dt_db = -s_bc * dGrad_dc_db + c_bc * dGrad_ds_db
            dGrad_dt_dK = -s_bc * dGrad_dc_dK + c_bc * dGrad_ds_dK
            
            # Combine dt and dJ parts along dim=2 (which becomes the NPhase dimension)
            dGrad_dxin_da = torch.cat([dGrad_dt_da, dGrad_dJ_da], dim=2) # [nlen, Nout, NPhase, param_width, len(seg)]
            dGrad_dxin_db = torch.cat([dGrad_dt_db, dGrad_dJ_db], dim=2)
            dGrad_dxin_dK = torch.cat([dGrad_dt_dK, dGrad_dJ_dK], dim=2)
            
            # --- Final Assembly (similar to G_Model, but using dGrad_dxin_d{a,b,K}) Concatenate along dim=3 (parameter structure width within a segment)
            dGrad_block = torch.cat([dGrad_dxin_da, dGrad_dxin_db, dGrad_dxin_dK], dim=3) # [nlen, Nout, NPhase, params_per_segment_total, len(segments)]
            # Where params_per_segment_total = seg_width + seg_width + Nx_size*seg_width

            # Swap the last two dimensions to bring segments before parameter structure
            dGrad_block = dGrad_block.permute(0, 1, 2, 4, 3) # [nlen, Nout, NPhase, len(segments), params_per_segment_total]

            # Reshape to flatten segment and parameter structure dimensions as [..., seg1_params, seg2_params, ...]
            dGrad_block = dGrad_block.reshape(nlen, self.Nout_size, NPhase, -1)           # Final Shape: [nlen, Nout, NPhase, len(segments) * params_per_segment_total]

            return dGrad_block                                                            # [nlen, Nout, NPhase, nparams_per_Nout]

    def build_forward_cache(self, data, segments, scale=None):
        """
        Assemble all tensors that later analytic_*_from_cache() helpers need,
        without materialising any Jacobians.

        Parameters
        ----------
        data : tuple(tensor, tensor)
            (tJ_in,  y_target)     tJ_in  shape  [B, NPhase]
        segments : Sequence[int]
            Indices of the segment‑blocks whose parameters will be considered.
        scale : None | tensor[B, Nout]
            Optional per‑sample weighting as in G_Model.

        Returns
        -------
        dict   (same keys as G_Model)
        """
        tJ_in, y = data
        B, NPhase = tJ_in.shape
        half = NPhase // 2

        # --- internal feature vector x = [cosθ, sinθ,  J] ----------------
        θ   = tJ_in[:, :half]
        c   = torch.cos(θ)
        s   = torch.sin(θ)
        J   = tJ_in[:, half:]
        x   = torch.cat([c, s, J], dim=-1)                     # [B, Nx_size]

        # --- set‑up bookkeeping -----------------------------------------
        W   = self.seg_width
        Nx  = self.Nx_size
        seg_t = torch.as_tensor(segments, device=x.device)
        S   = len(segments)
        Pseg = W * (2 + Nx)                                    # a | b | K_flat
        O   = self.Nout_size

        # --- gather parameters only once --------------------------------
        a_all, b_all, K_all = self.get_parameters()
        a = torch.stack(a_all, -1).reshape(O, W, -1).index_select(-1, seg_t)
        b = torch.stack(b_all, -1).reshape(O, W, -1).index_select(-1, seg_t)
        K = torch.stack(K_all, -1).reshape(O, Nx, W, -1).index_select(-1, seg_t)

        # --- forward pieces ---------------------------------------------
        x_flat = x.reshape(-1, Nx)                              # [B, Nx]
        z      = torch.einsum('bm,omws->bows', x_flat, K) + b    # [B,O,W,S]
        σ      = torch.sigmoid(z)
        soft   = self.act(z)

        # --- Store cos(t), sin(t) explicitly for grad_jvp --------
        c_cache = c.contiguous() # [B, half]
        s_cache = s.contiguous() # [B, half]

        return {
            'SegmentedModel': True,
            'S':     S,
            'Pseg':  Pseg,
            'W':     W,
            'O':     O,
            'NPhase': NPhase,
            'Nx':    Nx,
            'tJ_in': tJ_in.contiguous(),    # [B,NPhase]
            'c':     c_cache,               # [B, half]  - Store cos(t)
            's':     s_cache,               # [B, half]  - Store sin(t)
            'x':     x_flat.contiguous(),   # [B,Nx]
            'y':     y.contiguous(),
            'a':     a.contiguous(),        # [O,W,S]
            'b':     b.contiguous(),
            'K':     K.contiguous(),        # [O,Nx,W,S]
            'sigma': σ.contiguous(),        # [B,O,W,S]
            'soft':  soft.contiguous(),     # [B,O,W,S]
            'segments': seg_t,
        }

    def analytic_jvp_from_cache(self, cache, v, out_dim_to_process=None):
        """
        Jacobian-vector product J·v using the forward-cache.

        cache:    as returned by build_forward_cache()
        v:        shape (S*Pseg,) if out_dim_to_process is int,
                  or       (O, S*Pseg) if out_dim_to_process is None
        returns:  Jv: shape (B,) if int, or (B,O) if None
        """
        with torch.no_grad():
            # unpack
            Nx = self.Nx_size
            S  = cache['S']
            Pseg = cache['Pseg']
            W  = cache['W']
            O  = cache['O']

            x      = cache['x']      # [B,Nx]
            a_all  = cache['a']      # [O, W, S]
            sigma  = cache['sigma']  # [B,O,W,S]
            soft   = cache['soft']   # [B,O,W,S]

            B = x.shape[0]

            # helper: split a single- or all-output v into (δa,δb,δK)
            def _split_p(p_flat, single_output: bool):
                if single_output:
                    p_view = p_flat.view(S, Pseg)                            # [S, Pseg]
                    δa, δb, δKf = p_view.split([W, W, W*Nx], dim=1)          # [S,W],[S,W],[S,Nx,W]
                    return (δa.unsqueeze(0), δb.unsqueeze(0), δKf.view(S, Nx, W).unsqueeze(0))
                else:
                    p_view = p_flat.view(O, S, Pseg)                         # [O,S,Pseg]
                    δa, δb, δKf = p_view.split([W, W, W*Nx], dim=2)          # [O,S,W],[O,S,W],[O,S,Nx,W]
                    return (δa, δb, δKf.view(O, S, Nx, W))
                
            # slice out_dim if needed
            if out_dim_to_process is None:
                δa, δb, δK = _split_p(v, single_output=False)
                a = a_all
                s = sigma
                f = soft
            else:
                o = int(out_dim_to_process)
                δa, δb, δK = _split_p(v, single_output=True)
                a = a_all[o].unsqueeze(0)           # [1,W,S]
                s = sigma[:, o].unsqueeze(1)        # [B,1,W,S]
                f = soft[:,  o].unsqueeze(1)        # [B,1,W,S]

            # reorder for broadcasting
            δa = δa.permute(0,2,1)   # [O_proc, W, S]
            δb = δb.permute(0,2,1)   # [O_proc, W, S]

            # 1) soft * δa
            Jv = (f * δa).sum(dim=(-2,-1))    # [B,O_proc]

            # 2) a * σ * δb
            Jv = Jv + (a * s * δb).sum(dim=(-2,-1))

            # 3) K-block: x·δK then multiply by a*σ
            #    tmp[b,o,w,s] = Σ_m x[b,m] * δK[o,s,m,w]
            tmp = torch.einsum('bm,osmw->bows', x, δK)         # [B,O_proc,W,S]
            Jv = Jv + (a * s * tmp).sum(dim=(-2,-1))          # [B,O_proc]

            return Jv.squeeze(-1) if out_dim_to_process is not None else Jv

    def analytic_vjp_from_cache(self, cache, v, out_dim_to_process=None):
        """
        Compute  Jᵀ v  where J = ∂G/∂p  **without** building J.
        Shapes & packing order of the result are identical to G_Model.

        Parameters
        ----------
        cache : dict           - from build_forward_cache()
        v     : tensor
            If out_dim_to_process is None: shape (B, Nout)
            else                         : shape (B,)
        out_dim_to_process : int | None
            Restrict to a single output dimension if not None.

        Returns
        -------
        tensor  shape (O_proc, S*Pseg)
        """
        Nx   = self.Nx_size
        S    = cache['S']
        Pseg = cache['Pseg']
        W    = cache['W']
        x    = cache['x']          # [B,Nx]
        a    = cache['a']          # [O,W,S]
        σ    = cache['sigma']      # [B,O,W,S]
        soft = cache['soft']       # [B,O,W,S]

        B, O = σ.shape[0], σ.shape[1]

        # -------- slice one output if requested --------------------------
        if out_dim_to_process is not None:
            o_slice = slice(out_dim_to_process, out_dim_to_process + 1)
            O_proc  = 1
            v_flat  = v.reshape(B, 1)                    # [B,1]
            a, σ, soft = a[o_slice], σ[:, o_slice], soft[:, o_slice]
        else:
            o_slice = slice(None)
            O_proc  = O
            print(f"B {B} O_proc {O_proc} Nx {Nx} W {W} S {S}")
            v_flat  = v.reshape(B, O_proc)               # [B,O]

        # --------   Jᵀ v  pieces  ---------------------------------------
        Ja = torch.einsum('bo,bows->ows', v_flat, soft)          # [O_proc,W,S]
        Jb = torch.einsum('bo,bows->ows', v_flat, σ) * a         # [O_proc,W,S]
        JK = torch.einsum('bo,bm,bows->omws', v_flat, x, σ) * a.unsqueeze(1)  # [O_proc,Nx,W,S]

        # --------   pack  (O_proc, S*Pseg)  ------------------------------
        Ja = Ja.permute(0, 2, 1).contiguous()                    # [O_proc,S,W]
        Jb = Jb.permute(0, 2, 1).contiguous()
        JK = JK.permute(0, 3, 1, 2).contiguous().view(O_proc, S, Nx*W)  # [O_proc,S,NxW]
        return torch.cat((Ja, Jb, JK), dim=-1).view(O_proc, S*Pseg)

    def analytic_Hessian_from_cache(self, cache, out_dim_to_process=None):
        """
        Build the *block* Hessian  H = Σ_b Jᵀ(b) J(b)  from the cache.

        Returns
        -------
        H : torch.Tensor
          shape = (O_proc, Pseg*S, Pseg*S),   where
            Pseg = cache['Pseg'],  S = cache['S'],
            O_proc = 1 if out_dim_to_process is int else cache['O'].
        """
        with torch.no_grad():
            # --- unpack cache & constants --------------------------
            W     = cache['W']
            Nx    = self.Nx_size
            S     = cache['S']
            Pseg  = cache['Pseg']        # = W*(2+Nx)
            a     = cache['a']           # [O, W, S]
            sigma = cache['sigma']       # [B, O, W, S]
            soft  = cache['soft']        # [B, O, W, S]
            x_flat= cache['x']           # [B, Nx]

            O_tot = a.size(0)
            B     = soft.size(0)

            # --- select outputs -------------------------------------
            if out_dim_to_process is None:
                o_slice = slice(None)
                O_proc  = O_tot
            else:
                o_slice = slice(out_dim_to_process, out_dim_to_process+1)
                O_proc  = 1

            a     = a[o_slice]                  # [O_proc, W, S]
            sigma = sigma[:, o_slice]           # [B, O_proc, W, S]
            soft  = soft[:,  o_slice]           # [B, O_proc, W, S]

            # --- build per-sample Jacobian blocks ------------------
            # J_a    = soft                   [B,O_proc,W,S]
            # J_b    = sigma * a              [B,O_proc,W,S]
            # J_K    = (x_m * sigma * a)      [B,O_proc,Nx,W,S]
            J_a =  soft
            J_b =  sigma * a.unsqueeze(0)

            # einsum: [B,Nx] x [B,O,W,S] -> [B,O,Nx,W,S]
            J_K = torch.einsum('bm,bows->bomws', x_flat, sigma)
            J_K.mul_(a.unsqueeze(1))  

            # --- reshape & concatenate -----------------------------
            # bring segments-W before parameters -> [B,O,S, Pseg]
            # permute & view J_a, J_b -> [B,O,S,W]
            J_a = J_a.permute(0,1,3,2).contiguous()
            J_b = J_b.permute(0,1,3,2).contiguous()

            # J_K -> [B,O,S, Nx*W]
            J_K = (J_K
                   .permute(0,1,4,2,3)
                   .contiguous()
                   .view(B, O_proc, S, Nx*W))

            # concat on last dim -> [B,O,S, Pseg]
            J_seg = torch.cat([J_a, J_b, J_K], dim=-1)

            # flatten segments -> [B,O, S*Pseg]
            J_flat = J_seg.view(B, O_proc, S*Pseg)

            # --- accumulate H = Σ_b Jᵀ J ----------------------------
            # -> (O_proc, i, j) via einsum over batch:
            sample_weights = cache.get('sample_weights')
            if sample_weights is None:                                # w -> [B, O] or [B]
                H = torch.einsum('boi,boj->oij', J_flat, J_flat)      # [O_proc, P, P]
            else:                                                     # w -> [B, O]
                if out_dim_to_process is not None:                    #   keep only the column we need
                    sample_weights = sample_weights[..., out_dim_to_process].unsqueeze(-1)  # [B, 1]
                assert sample_weights.ndim == 2, f"Expected 2D sample_weights, got {sample_weights.ndim}D"
                H = torch.einsum('by,byi,byj->yij', sample_weights, J_flat, J_flat)

            return H

    def grad_analytic_jvp_from_cache(self, cache, v, out_dim_to_process=None):
        """
        Jacobian-vector product for the final gradient dG/dtJ:
        J_grad @ v = (d(dG/dtJ) / dp) @ v
        using a forward-cache.

        Parameters
        ----------
        cache : dict
            Returned by build_forward_cache; must contain necessary tensors.
            Requires: 'W', 'S', 'Pseg', 'O', 'Nx', 'NPhase', 'x', 'c', 's',
                      'a', 'K', 'sigma'.
        v : torch.Tensor
            Search direction (tangent vector). Shape:
                (S*Pseg,)           if out_dim_to_process is an int, OR
                (O, S*Pseg)         if out_dim_to_process is None.
        out_dim_to_process : int or None
            None: Compute Jv for all output dimensions. Result shape: [B, O, NPhase].
            int:  Compute for a single output dimension. Result shape: [B, NPhase].

        Returns
        -------
        torch.Tensor
            J_grad @ v. Shape depends on out_dim_to_process.
        """
        with torch.no_grad():
            # ----- cached tensors & constants ---------------------------------
            Nx      = cache['Nx']           # Internal dimension Nx = NPhase + half
            NPhase  = cache['NPhase']       # Original input dimension
            half    = NPhase // 2
            W       = cache['W']            # seg-width
            S       = cache['S']            # #segments in this block
            Pseg    = cache['Pseg']         # W*(2+Nx)
            O_total = cache['O']            # Total number of outputs from cache

            a_all   = cache['a']            # [O,      W, S]
            K_all   = cache['K']            # [O,  Nx, W, S]
            sigma_all = cache['sigma']      # [B,  O,  W, S]
            logp_all = sigma_all * (1. - sigma_all) # σ′(z)
            x       = cache['x']            # [B, Nx] - This is [c,s,J]
            c_cache = cache['c']            # [B, half]
            s_cache = cache['s']            # [B, half]

            # ----- Helper to unpack v ----------------------------------------
            # Note: Matches the one in G_Model's analytic_jvp_from_cache
            def _split_p(p_flat, single_output: bool, O_dim_size: int):
                # Uses Nx (internal dimension) for splitting K
                if single_output:                               # shape (S*Pseg,)
                    p_view = p_flat.view(S, Pseg)               # [S, Pseg]
                    δa, δb, δK_flat = p_view.split([W, W, W*Nx], dim=1)
                    # Add output dim for broadcasting consistency later
                    δa = δa.unsqueeze(0)                        # [1, S, W]
                    δb = δb.unsqueeze(0)                        # [1, S, W]
                    δK = δK_flat.view(S, Nx, W).unsqueeze(0)    # [1, S, Nx, W]
                else:                                           # shape (O, S*Pseg)
                    p_view = p_flat.view(O_dim_size, S, Pseg)   # [O, S, Pseg]
                    δa, δb, δK_flat = p_view.split([W, W, W*Nx], dim=2)
                    # δa: [O, S, W], δb: [O, S, W]
                    δK = δK_flat.view(O_dim_size, S, Nx, W)     # [O, S, Nx, W]
                # Permute to match internal conventions [O,W,S] and [O,Nx,W,S]
                δa = δa.permute(0, 2, 1).contiguous()           # [O, W, S]
                δb = δb.permute(0, 2, 1).contiguous()           # [O, W, S]
                δK = δK.permute(0, 2, 3, 1).contiguous()        # [O, Nx, W, S]
                return δa, δb, δK

            # ----- Slice output dim & unpack v ------------------------------
            if out_dim_to_process is not None:
                o       = int(out_dim_to_process)
                o_slice = slice(o, o + 1)
                O_proc  = 1
                single_output = True
                # Unpack v (S*Pseg,) -> δa[1,W,S], δb[1,W,S], δK[1,Nx,W,S]
                δa_slice, δb_slice, δK_slice = _split_p(v, single_output, O_proc)
            else:
                o_slice = slice(None)
                O_proc  = O_total
                single_output = False
                # Unpack v (O, S*Pseg) -> δa[O,W,S], δb[O,W,S], δK[O,Nx,W,S]
                δa_slice, δb_slice, δK_slice = _split_p(v, single_output, O_proc)

            # ----- Restrict cached tensors (views) --------------------------
            a_slice     = a_all[o_slice]            # [O_proc, W, S]
            K_slice     = K_all[o_slice]            # [O_proc, Nx, W, S]
            sigma_slice = sigma_all[:, o_slice]     # [B, O_proc, W, S]
            logp_slice  = logp_all[:, o_slice]      # [B, O_proc, W, S]

            # ----- == Intermediate JVP Calculation (Identical to G_Model) == ---
            # This calculates Jv_intermediate = d(grad_G)/dp @ v = d(dG/dx)/dp @ v
            # where grad_G = dG/dx = dG/d[c,s,J]
            # Result shape: [B, O_proc, Nx]

            # ----- Term from δa ---------------------------------------------
            # term_a(b,o,m) = Σ_{w,s} K(o,m,w,s) * σ(b,o,w,s) * δa(o,w,s)
            # Jv contribution to d(grad_G)/da * δa
            term_a = torch.einsum('omws, bows, ows -> bom', K_slice, sigma_slice, δa_slice)

            # ----- Term from δb (Chain Rule) --------------------------------
            # term_b(b,o,m) = Σ_{w,s} K(o,m,w,s) * a(o,w,s) * σ'(b,o,w,s) * δb(o,w,s)
            # Jv contribution to d(grad_G)/db * δb
            term_b = torch.einsum('omws, ows, bows, ows -> bom', K_slice, a_slice, logp_slice, δb_slice)

            # ----- Terms from δK ---------------------------------------------
            # Jv contribution to d(grad_G)/dK * δK
            # Term 1 (Direct effect of δK on grad_G expression)
            # term_k1(b,o,m) = Σ_{w,s} a(o,w,s) * σ(b,o,w,s) * δK(o,m,w,s)
            term_k1 = torch.einsum('ows, bows, omws -> bom', a_slice, sigma_slice, δK_slice)

            # Term 2 (Chain Rule effect of δK via sigma')
            # δz(b,o,w,s) = Σ_{m'} x(b,m') * δK(o,m',w,s)
            delta_z = torch.einsum('bm, omws -> bows', x, δK_slice) # [B, O_proc, W, S]
            # δσ(b,o,w,s) = σ'(b,o,w,s) * δz(b,o,w,s)
            delta_sigma = logp_slice * delta_z                     # [B, O_proc, W, S]
            # term_k2(b,o,m) = Σ_{w,s} K(o,m,w,s) * a(o,w,s) * δσ(b,o,w,s)
            term_k2 = torch.einsum('omws, ows, bows -> bom', K_slice, a_slice, delta_sigma)

            # ----- Combine terms for Intermediate JVP -------------------------
            Jv_intermediate = term_a + term_b + term_k1 + term_k2 # [B, O_proc, Nx]

            # ----- == Final Transformation to tJ basis == --------------------
            # Apply the linear transformation: dG = T(grad_G, c, s)
            # to the JVP: Jv_final = T(Jv_intermediate, c, s)

            # Slice the intermediate JVP according to x = [c, s, J]
            Jv_dG_dc = Jv_intermediate[..., :half]             # [B, O_proc, half]
            Jv_dG_ds = Jv_intermediate[..., half:NPhase]       # [B, O_proc, half]
            Jv_dG_dJ = Jv_intermediate[..., NPhase:]           # [B, O_proc, half]

            # Get c, s and broadcast them for the transformation
            # c_cache, s_cache are [B, half]. Need [B, 1, half] for broadcasting.
            s_bc = s_cache.unsqueeze(1) # [B, 1, half]
            c_bc = c_cache.unsqueeze(1) # [B, 1, half]

            # Apply the chain rule transformation for the angle part
            Jv_dG_dt = -s_bc * Jv_dG_dc + c_bc * Jv_dG_ds      # [B, O_proc, half]

            # Concatenate to get the final JVP w.r.t. tJ_in parameters
            Jv = torch.cat([Jv_dG_dt, Jv_dG_dJ], dim=-1)        # [B, O_proc, NPhase]

            # ----- Final formatting ------------------------------------------
            if single_output:
                Jv = Jv.squeeze(1) # Remove O_proc dimension -> [B, NPhase]

            return Jv

    def grad_analytic_vjp_from_cache(self, cache, v, out_dim_to_process=None):
        """
        Matrix-free VJP of the *input-gradient* map ∂(dG/d(tJ))/∂θ, using only
        the data in `cache`.

        Args:
            cache: dict from build_forward_cache, with keys
                   'tJ_in':[B,NPhase],'x':[B,Nx],'a':[O,W,S],'b','K',
                   'sigma':[B,O,W,S],'soft':[B,O,W,S],'W','Nx','S','Pseg','O'
            v:     Tensor of shape (B,O,NPhase) or (B,NPhase) if out_dim given
            out_dim_to_process: int or None

        Returns:
            Tensor of shape (O_proc, S*Pseg)
        """
        # unpack
        tJ_in = cache['tJ_in']           # [B, NPhase]
        B, NPhase  = tJ_in.shape
        half       = NPhase // 2
        x          = cache['x']          # [B, Nx]
        Nx         = cache['Nx']
        W          = cache['W']
        S          = cache['S']
        Pseg       = cache['Pseg']
        O_total    = cache['O']

        # reshape v into [B,O_proc,NPhase]
        if out_dim_to_process is None:
            O_proc = O_total
            v_t    = v.view(B, O_total, NPhase)   # [B,O,NPhase]
        else:
            o       = int(out_dim_to_process)
            O_proc  = 1
            v_t     = v.view(B, 1, NPhase)       # [B,1,NPhase]

        # split v_t into the two pieces for chain-rule
        v_dt      = v_t[..., :half]            # [B,O,half]    ← dG/dt
        v_dJprime = v_t[..., half:]            # [B,O,half]    ← dG/dJ′

        # build cos/sin of t to pull back onto x
        t_batch = tJ_in[:, :half]              # [B,half]
        c = torch.cos(t_batch)                 # [B,half]
        s = torch.sin(t_batch)                 # [B,half]
        c = c.unsqueeze(1)                     # [B,1,half]
        s = s.unsqueeze(1)                     # [B,1,half]

        # chain-rule: x = [cos(t), sin(t), J′]
        v_x_c = - s * v_dt                     # [B,O,half]
        v_x_s =   c * v_dt                     # [B,O,half]
        v_x_J =   v_dJprime                    # [B,O,half]
        v_x   = torch.cat([v_x_c, v_x_s, v_x_J], dim=-1)  # [B,O,Nx]

        # now do the parameter-VJP *exactly* as in G_Model’s analytic_vjp_from_cache
        soft  = cache['soft']   # [B,O,W,S]
        sigma = cache['sigma']  # [B,O,W,S]
        a     = cache['a']      # [O,W,S]

        # slice for out_dim if needed
        if out_dim_to_process is None:
            v_flat = v_x       # [B,O,Nx]
            a_proc = a         # [O,W,S]
            sigma_p= sigma     # [B,O,W,S]
        else:
            v_flat = v_x       # [B,1,Nx]
            a_proc = a[o:o+1]  # [1,W,S]
            sigma_p= sigma[:,o:o+1]

        # (1) a-block:
        #    ∂(∂G/∂x)/∂a =    K·σ
        #    g_a[o,w,s] = Σ_{b,m} v[b,o,m] * K[o,m,w]*σ[b,o,w,s]
        Kseg = cache['K']            # [O,Nx,W,S]
        sig  = sigma_p.unsqueeze(2)  # [B,O,1,W,S]
        # now contract b,m:
        g_a = torch.einsum('bom,omws,bows->ows',
                          v_flat,          # [B,O,Nx]
                          Kseg,            # [O,Nx,W,S]
                          sigma_p)         # [B,O,W,S]
        # but simpler:
        # g_a = torch.einsum('bom,omw,bows->ows', v_flat, Kseg, sigma_p)

        # (2) b-block:
        #    ∂(∂G/∂x)/∂b =  K·a·σ′
        sigp= (sig*(1-sig)).squeeze(2)      # [B,O,W,S]
        g_b = torch.einsum('bom,omws,bows->ows', v_flat, Kseg, sigp * a_proc)

        # (3) K-block:
        #    ∂F/∂K_{o',m',w',s'} = δ_{o,o'} * [ δ_{m,m'}*a*σ + K_{o,m,w',s'}*a*σ'*x_{m'} ]
        #    where F = dG/dx
        #
        #    VJP g_K[o',m',w',s'] = Σ_{b,m} v_x[b,o',m] * ∂F/∂K_{o',m',w',s'}
        #                       = TermA + TermB

        # Calculate σ' needed for TermB
        sig = sigma_p # [B, O_proc, W, S]
        sigp = sig * (1.0 - sig) # [B, O_proc, W, S]

        # Calculate Term A: Σ_b v_x[b,o',m'] * a[o',w',s'] * σ[b,o',w',s']
        # Einsum: sum over 'b'. Result indexed by o', m', w', s'
        # Inputs: v_flat[B,O,Nx(m')], a_proc[O,W,S], sigma_p[B,O,W,S]
        g_K_termA = torch.einsum('bom,ows,bows->omws',
                                 v_flat,     # v_x[b,o,m']
                                 a_proc,     # a[o,w,s]
                                 sigma_p)    # sigma[b,o,w,s]

        # Calculate Term B: Σ_b [ ( Σ_m v_x[b,o',m] * K[o',m,w',s'] ) * a[o',w',s'] * σ'[b,o',w',s'] * x[b,m'] ]
        # Step 1: Calculate inner sum tmp[b,o',w',s'] = Σ_m v_x[b,o',m] * K[o',m,w',s']
        # Inputs: v_flat[B,O,Nx(m)], Kseg[O,Nx(m),W,S]
        V_dot_K = torch.einsum('bom,omws->bows',
                               v_flat,     # v_x[b,o,m]
                               Kseg)       # K[o,m,w,s]

        # Step 2: Calculate term_b_factor[b,o',w',s'] = tmp * a * σ'
        # Inputs: V_dot_K[B,O,W,S], a_proc[O,W,S], sigp[B,O,W,S]
        term_b_factor = V_dot_K * a_proc * sigp # Broadcasting a_proc

        # Step 3: Multiply by x[b,m'] and sum over 'b'. Result indexed o', m', w', s'
        # Inputs: term_b_factor[B,O,W,S], cache['x'][B, Nx(m')]
        g_K_termB = torch.einsum('bows,bm->omws',
                                 term_b_factor, # (V_dot_K * a * sigp)[b,o,w,s]
                                 cache['x'])    # x[b,m']

        # Combine terms
        g_K_total = g_K_termA + g_K_termB   # [O_proc, Nx, W, S]

        # Reshape g_K to match the packing format [O_proc, S, Nx*W]
        g_K = g_K_total.permute(0, 3, 1, 2).contiguous().view(O_proc, S, Nx * W)

        # --- pack [a|b|K] into final gradient of size S*Pseg ------------
        out = torch.zeros(O_proc, S, Pseg, device=x.device, dtype=x.dtype)
        out[:, :, :W]    = g_a.permute(0, 2, 1) # [O_proc, S, W]
        out[:, :, W:2*W] = g_b.permute(0, 2, 1) # [O_proc, S, W]
        out[:, :, 2*W:]  = g_K

        out = out.reshape(O_proc, S*Pseg)
        return out

    def grad_analytic_Hessian_from_cache(self, cache, out_dim_to_process=None):
        """
        Build the Gauss-Newton Hessian approximation for the final gradient model:
        H = J^T J, where J = d(dG)/d(params) and dG is the gradient w.r.t tJ_in.

        Parameters
        ----------
        cache : dict               # produced by build_forward_cache
                                   # Requires: 'Nx', 'NPhase', 'W', 'S', 'Pseg', 'O', 'x', 'c', 's',
                                   #           'a', 'K', 'sigma'
        out_dim_to_process : int | None
            * None - all outputs   (O_proc = Nout_size from cache)
            * k    - only output k (O_proc = 1)

        Returns
        -------
        H : torch.Tensor           # shape (O_proc, S*Pseg, S*Pseg)
        """
        with torch.no_grad():
            # ----- cached tensors & constants ---------------------------------
            Nx      = cache['Nx']           # Internal dimension Nx = NPhase + half
            NPhase  = cache['NPhase']       # Original input dimension
            half    = NPhase // 2
            W       = cache['W']            # seg-width
            S       = cache['S']            # #segments in this block
            Pseg    = cache['Pseg']         # W*(2+Nx)
            O_total = cache['O']            # Total number of outputs from cache

            a_all   = cache['a']            # [O,      W, S]
            K_all   = cache['K']            # [O,  Nx, W, S]
            sigma_all = cache['sigma']      # [B,  O,  W, S]
            logp_all = sigma_all * (1. - sigma_all) # σ′(z)
            x       = cache['x']            # [B, Nx] - This is [c,s,J]
            c_cache = cache['c']            # [B, half]
            s_cache = cache['s']            # [B, half]

            B       = sigma_all.shape[0]

            # ----- Slice output dim ------------------------------------------
            if out_dim_to_process is not None:
                o       = int(out_dim_to_process)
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

            # ----- == Calculate Intermediate Jacobian Components (J_G = d(grad_G)/dp) == -----
            # grad_G = dG/dx = dG/d[c,s,J]. Jacobian calculated w.r.t params p=(a,b,K)
            # Target shapes generally: [B, O_proc, Nx, ParamDims...]

            # J_grad_a: d(grad_G_bom) / da_ows = K_omws * σ_bows
            # Result shape: [B, O_proc, Nx, W, S]
            J_grad_a = K_slice.unsqueeze(0) * sigma_slice.unsqueeze(2)

            # J_grad_b: d(grad_G_bom) / db_ows = K_omws * a_ows * σ'_bows
            # Result shape: [B, O_proc, Nx, W, S]
            J_grad_b = K_slice.unsqueeze(0) * a_slice.unsqueeze(0).unsqueeze(2) * logp_slice.unsqueeze(2)

            # J_grad_K: d(grad_G_bom) / dK_om'ws = Term1 + Term2
            # Result shape: [B, O_proc, Nx, Nx, W, S] (last 4 dims are params K_om'ws)

            # Term1 (Direct effect of dK on grad_G): a_ows * σ_bows * δ_mm'
            eye_nx = torch.eye(Nx, device=x.device, dtype=x.dtype).view(1, 1, Nx, Nx, 1, 1)
            # Shapes: a[1,O,1,1,W,S] * sigma[B,O,1,1,W,S] -> a_sig[B,O,1,1,W,S]
            a_sig = a_slice.unsqueeze(0).unsqueeze(2).unsqueeze(3) * sigma_slice.unsqueeze(2).unsqueeze(3)
            J_grad_K_t1 = a_sig * eye_nx # [B,O,1,1,W,S] * [1,1,Nx,Nx,1,1] -> [B,O,Nx,Nx,W,S]

            # Term2 (Chain rule effect of dK via σ'): K_omws * a_ows * σ'_bows * x_bm'
            # Need factor K_{o,m,w,s} * a_{o,w,s} * σ'_{b,o,w,s} -> shape [B,O,Nx,W,S]
            tmp_K_a_logp = K_slice.unsqueeze(0) * a_slice.unsqueeze(0).unsqueeze(2) * logp_slice.unsqueeze(2) # [B,O,Nx,W,S]
            # Multiply by x_bm' -> expand x to [B,1,1,Nx,1,1] and tmp_K_a_logp to [B,O,Nx,1,W,S]
            J_grad_K_t2 = tmp_K_a_logp.unsqueeze(3) * x.view(B, 1, 1, Nx, 1, 1) # [B,O,Nx,1,W,S]*[B,1,1,Nx,1,1] -> [B,O,Nx,Nx,W,S]

            J_grad_K = J_grad_K_t1 + J_grad_K_t2 # [B, O_proc, Nx, Nx, W, S]

            # ----- == Reshape & Concatenate Intermediate Jacobian (J_G) == -----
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

            # ----- == NEW STEP: Transform Jacobian == -----
            # Transform J_flat (representing J_G = d(grad_G)/dp)
            # to J_final (representing J = d(dG)/dp)
            # using the cached c and s.
            # J_flat shape: [B, O_proc, Nx, S*Pseg]
            # J_final shape: [B, O_proc, NPhase, S*Pseg]

            # Slice J_flat along the Nx dimension (dim 2)
            J_flat_dc = J_flat[:, :, :half, :]        # [B, O_proc, half, S*Pseg]
            J_flat_ds = J_flat[:, :, half:NPhase, :]  # [B, O_proc, half, S*Pseg]
            J_flat_dJ = J_flat[:, :, NPhase:, :]      # [B, O_proc, half, S*Pseg]

            # Prepare c and s for broadcasting against Jacobian slices
            # Need shape [B, 1, half, 1]
            s_bc = s_cache.view(B, 1, half, 1)
            c_bc = c_cache.view(B, 1, half, 1)

            # Apply the transformation dG_dt = -s * dG_dc + c * dG_ds
            J_flat_dt = -s_bc * J_flat_dc + c_bc * J_flat_ds # [B, O_proc, half, S*Pseg]

            # Concatenate along the transformed dimension (dim 2)
            J_final = torch.cat([J_flat_dt, J_flat_dJ], dim=2) # [B, O_proc, NPhase, S*Pseg]

            # ----- == Accumulate Final Hessian H = J^T J == -------------------
            # Sum over batch 'b' and final gradient component 'n=NPhase'
            # Input J_final: [B, O_proc, NPhase, S*Pseg]
            # Output H: [O_proc, S*Pseg, S*Pseg]
            H = torch.einsum('boni, bonj -> oij', J_final, J_final) # Sum over B and NPhase dims

            assert False, "Hessian scaling is not yet implemented"
            return H.to(self.dtype)
    
    def get_tJ_coordinates(self, tJ_in):
        # Method to grab the (c,s,J) coordinates from the model, and output (theta,J)
        NPhase = tJ_in.shape[-1]
        half = NPhase // 2

        G = self.forward(tJ_in)
        Gc = G[:, 0:half]
        Gs = G[:, half:2*half]
        GJ = G[:, 2*half:3*half]

        tJ_out = torch.cat([torch.atan2(Gs, Gc), GJ], dim=-1)
        return tJ_out

    def get_jacobian_tJout_tJin(self, tJ_in):
        # Compute the Jacobian M = d(theta_out, J_out) / d(theta_in, J_in). Input and output shape: [batch, NPhase, NPhase]
        with torch.no_grad():
            NPhase = tJ_in.shape[-1]
            half = NPhase // 2

            # Intermediate G output and its Jacobian dG/dx_in
            G = self.forward(tJ_in)                                   # [batch, 3*half]
            dG_dxin = self.grad(tJ_in)                                # [batch, 3*half, NPhase]

            Gc = G[:, 0:half]                                         # [batch, half]
            Gs = G[:, half:2*half]                                    # [batch, half]

            # Blocks of dG/dx_in required for J_out derivatives, dJ/dtheta_in and dJ/dJ_in
            dJ_dtheta = dG_dxin[:, 2*half:3*half, 0:half]             # [batch, half, half]
            dJ_dJ     = dG_dxin[:, 2*half:3*half, half:NPhase]        # [batch, half, half]

            # Calculate derivatives for theta_out
            dGc_dxin = dG_dxin[:, 0 : half, :]                        # [batch, half, NPhase]
            dGs_dxin = dG_dxin[:, half : 2*half, :]                   # [batch, half, NPhase]

            # Denominator term R^2 = Gc^2 + Gs^2
            R2 = Gc**2 + Gs**2 + 1.0e-20                              # Shape: [batch, half], with epsilon for numerical stability

            # d(theta_k)/d(x_i) = (Gc_k * dGs_ki - Gs_k * dGc_ki) / R2_k
            # Broadcast Gc, Gs, R2 to [batch, half, 1] to match shape of dGc_dxin/dGs_dxin
            dtheta_dxin = ( Gc.unsqueeze(2) * dGs_dxin - Gs.unsqueeze(2) * dGc_dxin ) / R2.unsqueeze(2) # [batch, half, NPhase]

            # Extract blocks for d(theta_out)
            # d(theta_out)/d(theta_in), d(theta_out)/d(J_in)
            dtheta_dtheta = dtheta_dxin[:, :, 0:half]                 # [batch, half, half]
            dtheta_dJ     = dtheta_dxin[:, :, half:NPhase]            # [batch, half, half]

            # Final NPhase x NPhase Jacobian M, top row: [dtheta/dtheta, dtheta/dJ], bottom row: [dJ/dtheta, dJ/dJ]
            top_row    = torch.cat([dtheta_dtheta, dtheta_dJ], dim=2) # [batch, half, NPhase]
            bottom_row = torch.cat([    dJ_dtheta,     dJ_dJ], dim=2) # [batch, half, NPhase]

            M = torch.cat([top_row, bottom_row], dim=1)               # [batch, NPhase, NPhase]
            return M
