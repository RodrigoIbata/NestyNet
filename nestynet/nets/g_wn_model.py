from .builder import register
from .base import Segmented_Base_Model
import torch

@register
class G_WN_Model(Segmented_Base_Model):
    """
    Weight–normalised single-layer soft-plus network.
    K = exp(s) * v ,  ‖v‖₂ = 1    (one *scalar* s + Nx-vector v per segment per output)
    """
    _flag_overrides = dict(use_WN=True)

    def forward(self, x):
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)                   # [Nout_size*self.seg_width, num_segments]
        b = torch.stack(b_pieces, dim=-1)                   # [Nout_size*self.seg_width, num_segments]
        c = torch.stack(c_pieces, dim=-1)                   # [Nout_size*self.seg_width, num_segments]
        K = torch.stack(K_pieces, dim=-1)                   # [Nout_size*Nx_size*self.seg_width, num_segments]

        a = a.reshape(self.Nout_size, -1)                   # [Nout_size, seg_width*num_segments]
        b = b.reshape(self.Nout_size, -1)                   # [Nout_size, seg_width*num_segments]
        c = c.reshape(self.Nout_size, -1)                   # [Nout_size, seg_width*num_segments]
        K = K.reshape(self.Nout_size, self.Nx_size, -1)     # [Nout_size, Nx_size, seg_width*num_segments]

        Kv   = K / (K.norm(dim=1, keepdim=True) + 1e-12)    # unit-norm
        g_c  = torch.exp(c)                                 # scalar gain
        K_WN = g_c[:,None,:] * Kv

        z = torch.einsum('...m,omw->...ow', x, K_WN) + b    # [batch, Nout_size, seg_width*num_segments]
        softplus_z = self.act( z )                          # [batch, Nout_size, seg_width*num_segments]
        G = torch.einsum('ow,...ow->...o', a, softplus_z)   # [batch, Nout_size]

        return G

    def grad(self, x):
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        b = torch.stack(b_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        c = torch.stack(c_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        K = torch.stack(K_pieces, dim=-1)                                        # [Nout_size*Nx_size*self.seg_width, num_segments]

        a = a.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        b = b.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        c = c.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        K = K.reshape(self.Nout_size, self.Nx_size, -1)                          # [Nout_size, Nx_size, seg_width*num_segments]

        Kv   = K / (K.norm(dim=1, keepdim=True) + 1e-12)    # unit-norm
        g_c  = torch.exp(c)                                 # scalar gain
        K_WN = g_c[:,None,:] * Kv

        sigmoid = self.dact( torch.einsum('...m,omw->...ow', x, K_WN) + b )      # [batch, Nout_size, Nx_size*num_segments]
        a_sigmoid = torch.einsum('ow,...ow->...ow', a, sigmoid)                  # [batch, Nout_size, Nx_size*num_segments]
        grad_G = torch.einsum('omw,...ow->...om', K_WN, a_sigmoid)               # [batch, Nout_size, Nx_size]

        return grad_G

    def grad_grad(self, x):
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        b = torch.stack(b_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        c = torch.stack(c_pieces, dim=-1)                                        # [Nout_size*self.seg_width, num_segments]
        K = torch.stack(K_pieces, dim=-1)                                        # [Nout_size*Nx_size*self.seg_width, num_segments]

        a = a.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        b = b.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        c = c.reshape(self.Nout_size, -1)                                        # [Nout_size, seg_width*num_segments]
        K = K.reshape(self.Nout_size, self.Nx_size, -1)                          # [Nout_size, Nx_size, seg_width*num_segments]

        Kv   = K / (K.norm(dim=1, keepdim=True) + 1e-12)    # unit-norm
        g_c  = torch.exp(c)                                 # scalar gain
        K_WN = g_c[:,None,:] * Kv

        sigmoid = self.dact( torch.einsum('...m,omw->...ow', x, K_WN) + b )           # [batch, Nout_size, Nx_size*num_segments]
        a_dsigmoid = torch.einsum('ow,...ow,...ow->...ow', a, sigmoid, 1 - sigmoid)   # [batch, Nout_size, Nx_size*num_segments]
        a_dsigmoid_Kt = torch.einsum('...ow,omw->...owm', a_dsigmoid, K_WN)
        grad_grad_G = torch.einsum('okl,...olm->...okm', K_WN, a_dsigmoid_Kt)         # i.e K.a*dsigmoid.K^T

        return grad_grad_G
        
    def analytic_jacobian_unedited(self, x, segments):
        with torch.no_grad():
            a_pieces, b_pieces, K_pieces = self.get_parameters()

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
    
    def grad_analytic_jacobian_unedited(self, x, segments):
        # Contrary to previous methods, this will not accept any number of batch dimensions.
        # It will only accept a single batch dimension, and the input x must be of shape [batch_size, Nx_size].
        # Because of broadcasting, it would be a pain to natively support multiple batch dimensions. However, it is possible to
        # use the method with multiple batch dimensions by reshaping the input x to have a single batch dimension, and then reshape out at the end.
        with torch.no_grad():
            a_pieces, b_pieces, K_pieces = self.get_parameters()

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

    def build_forward_cache(self, data, segments, scale=None):
        x, y = data

        W, Nx   = self.seg_width, self.Nx_size
        seg_t   = torch.as_tensor(segments, device=x.device)
        S       = len(segments)

        Pseg = W * (2 + Nx + 1) # The +1 is due to the c-term in the G_WN_Model

        # --- gather parameters only once ----------------------------------
        a_all, b_all, c_all, K_all = self.get_parameters()          # lists of len S_tot
        a = torch.stack(a_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t)
        b = torch.stack(b_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t)
        c = torch.stack(c_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t)
        K = torch.stack(K_all, -1).reshape(self.Nout_size, Nx, W, -1).index_select(-1, seg_t)

        O = a.shape[0]

        Kv   = K / (K.norm(dim=1, keepdim=True) + 1e-12)    # unit-norm
        g_c  = torch.exp(c)                                 # scalar gain
        K_WN = g_c[:,None,:] * Kv

        # --- forward pieces -----------------------------------------------
        x_flat = x.reshape(-1, Nx)                           # [B, Nx]
        z      = torch.einsum('bm,omws->bows', x_flat, K_WN) + b
        sigma  = torch.sigmoid(z)
        soft   = self.act(z)

        G = torch.einsum('ows,bows->bo', a, soft)   # [B,O]

        if scale is not None:                         # shape [B,O]
            scale_ws = scale[..., None, None]         # [B,O,1,1]
            sigma.mul_(scale_ws)
            soft.mul_(scale_ws)

        return {
            'SegmentedModel': True,
            'S':     S,
            'Pseg':  Pseg,
            'W':     W,
            'O':     O,
            'x':     x_flat.contiguous(),
            'y':     y.contiguous(),
            'a':     a.contiguous(),
            'b':     b.contiguous(),
            'c':     c.contiguous(),
            'K':     K.contiguous(),
            'K_WN':  K_WN.contiguous(),
            'sigma': sigma.contiguous(),
            'soft':  soft.contiguous(),
            'f':     G.contiguous(),   # NOTE THIS IS CALLED f, NOT G, because it's the forward pass function
        }

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product  J·v   for the weight-normalised model.
        Parameter block order inside every segment:
            [a , b , c , K_flat]   → Pseg = W*(3 + Nx)
        """
        # ------------------------------------------------------------------ constants & cached tensors
        Nx   = self.Nx_size
        S    = cache['S']          # #segments requested
        W    = cache['W']          # seg-width
        Pseg = cache['Pseg']       # W*(3+Nx)
        O    = cache['O']          # #outputs in this cache

        x        = cache['x']          # [B, Nx]
        a_all    = cache['a']          # [O, W, S]
        b_all    = cache['b']          # [O, W, S]
        c_all    = cache['c']          # [O, W, S]
        K_all    = cache['K']          # [O, Nx, W, S]

        Kv_all   = K_all / (K_all.norm(dim=1, keepdim=True) + 1e-12)   # [O,Nx,W,S]
        g_all    = torch.exp(c_all)                                    # [O,W,S]
        g_by_r   = g_all / (K_all.norm(dim=1) + 1e-12)                 # same shape as g_all

        K_WN_all = g_all.unsqueeze(1) * Kv_all                         # [O,Nx,W,S]

        z_all     = torch.einsum('bm,omws->bows', x, K_WN_all) + b_all # [B,O,W,S]
        sigma_all = torch.sigmoid(z_all)                               # [B,O,W,S]
        soft_all  = self.act(z_all)                                    # [B,O,W,S]
        # ------------------------------------------------------------------ helper to unpack v
        def _split_p(p_flat, single_output: bool):
            if single_output:                              # shape  (S*Pseg,)
                p = p_flat.view(S, Pseg)                   # [S,Pseg]
                δa, δb, δc, δK = p.split([W, W, W, W*Nx], 1)
                return (δa, δb, δc, δK.view(S, Nx, W))     # [S,W] [S,W] [S,W] [S,Nx,W]
            else:                                          # shape  (O,S*Pseg)
                p = p_flat.view(O, S, Pseg)                # [O,S,Pseg]
                δa, δb, δc, δK = p.split([W, W, W, W*Nx], 2)
                return (δa, δb, δc, δK.view(O, S, Nx, W))  # [O,S,W] … [O,S,Nx,W]
        # ------------------------------------------------------------------ slice required output(s)
        if out_dim is not None:                 # ----- single output -----
            o = out_dim
            a      = a_all[  o].unsqueeze(0)               # [1,W,S]
            b      = b_all[  o].unsqueeze(0)
            c      = c_all[  o].unsqueeze(0)
            Kv     = Kv_all[ o].unsqueeze(0)               # [1,Nx,W,S]
            g      = g_all[  o].unsqueeze(0)
            g_r    = g_by_r[ o].unsqueeze(0)
            K_WN   = K_WN_all[o].unsqueeze(0)
            soft   = soft_all[:,  o].unsqueeze(1)          # [B,1,W,S]
            sigma  = sigma_all[:, o].unsqueeze(1)
            z      = z_all[:,   o].unsqueeze(1)
            δa, δb, δc, δK = _split_p(v, True)             # δ-tensors get a dummy O-dim below
            δa, δb, δc = (t.unsqueeze(0) for t in (δa, δb, δc))
            δK         = δK.unsqueeze(0)                   # [1,S,Nx,W]
        else:                                             # ----- all outputs --------
            a, b, c      = a_all, b_all, c_all             # [O,W,S]
            Kv, K_WN     = Kv_all, K_WN_all                # [O,Nx,W,S]
            g, g_r       = g_all,  g_by_r                  # [O,W,S]
            soft, sigma  = soft_all, sigma_all
            z            = z_all
            δa, δb, δc, δK = _split_p(v, False)            # [O,S,W] … [O,S,Nx,W]
        # ------------------------------------------------------------------ reshape δ-blocks
        δa = δa.permute(0,2,1)               # [O,W,S]
        δb = δb.permute(0,2,1)               # [O,W,S]
        δc = δc.permute(0,2,1)               # [O,W,S]
        # δK already [O,S,Nx,W]  (needed below)

        # ------------------------------------------------------------------ J·v contributions
        Jv  = (soft  * δa).sum((-2,-1))                              # --- δa term
        Jv += (a * sigma * δb).sum((-2,-1))                          # --- δb term

        # --- δc term :  ∂G/∂c = a·σ·(z−b)
        delta_c = (a * sigma * (z - b.unsqueeze(0)) * δc).sum((-2,-1))
        Jv += delta_c

        # --- δK term : uses weight-norm geometry -------------------------------
        # prelims
        xu   = torch.einsum('bm,omws->bows', x, Kv)          # (x·u)       [B,O,W,S]
        dot1 = torch.einsum('bm,osmw->bows', x, δK)          # (x·δk)      [B,O,W,S]
        dot2 = torch.einsum('omws,osmw->ows',  Kv, δK)       # (u·δk)      [O,W,S]
        dot2 = dot2.unsqueeze(0)                             # broadcast B
        δz   = g_r.unsqueeze(0) * (dot1 - xu * dot2)         # [B,O,W,S]

        Jv += (a * sigma * δz).sum((-2,-1))                  # add δK term
        # ------------------------------------------------------------------

        return Jv.squeeze(-1) if out_dim is not None else Jv

    def analytic_vjp_from_cache(self, cache, v, out_dim=None):
        """
        Vector-Jacobian product  (Jᵀ @ v)  for the weight-normalised G_WN_Model.
        Returns a tensor shaped  (O_proc , S*Pseg)  with   Pseg = W*(3 + Nx).

        Parameter order inside every segment:
            a_seg (W) , b_seg (W) , c_seg (W) , K_seg_flat (Nx*W)
        """
        # -------- aliases & cached tensors ----------------------------------
        eps   = 1e-12
        Nx    = self.Nx_size
        S     = cache['S']
        Pseg  = cache['Pseg']               # W*(3+Nx)
        W     = cache['W']
        x     = cache['x']                  # [B, Nx]
        a     = cache['a']                  # [O, W, S]
        b     = cache['b']                  # [O, W, S]
        c     = cache['c']                  # [O, W, S]
        K     = cache['K']                  # [O, Nx, W, S]
        sigma = cache['sigma']              # [B, O, W, S]
        soft  = cache['soft']               # [B, O, W, S]

        B, Otot = sigma.shape[0], sigma.shape[1]

        # -------- weight-norm helpers ---------------------------------------
        r     = K.norm(dim=1) + eps         # [O, W, S]
        Kv    = K / r.unsqueeze(1)          # unit vectors          [O,Nx,W,S]
        g_c   = torch.exp(c)                # scalar gains          [O,W,S]
        g_r   = g_c / r                     # g / r                 [O,W,S]

        # pre-compute (Kv·x) per sample
        dot_x = torch.einsum('bm,omws->bows', x, Kv)        # [B,O,W,S]
        zmb   = g_c.unsqueeze(0) * dot_x                    # (z − b)   [B,O,W,S]

        # -------- slice one output if requested -----------------------------
        if out_dim is not None:
            sl     = slice(out_dim, out_dim + 1)
            O_proc = 1
            v_bO   = v.reshape(B, 1)                        # [B,1]

            a, b, c      = a[sl], b[sl], c[sl]             # add O-dim = 1
            g_r, Kv      = g_r[sl], Kv[sl]
            sigma, soft  = sigma[:, sl], soft[:, sl]
            zmb          = zmb[:,  sl]
        else:
            O_proc = Otot
            v_bO   = v.reshape(B, O_proc)                  # [B,O]

        # -------- helper: v * sigma (broadcast on W,S) -----------------------
        vsigma = v_bO[..., None, None] * sigma             # [B,O,W,S]

        # -------- a-block ----------------------------------------------------
        Ja = (v_bO[..., None, None] * soft).sum(dim=0)     # [O,W,S]

        # -------- b-block ----------------------------------------------------
        Jb = (vsigma * a.unsqueeze(0)).sum(dim=0)          # [O,W,S]

        # -------- c-block  (∂G/∂c = a·σ·(z−b)) -------------------------------
        Jc = (vsigma * zmb * a.unsqueeze(0)).sum(dim=0)    # [O,W,S]

        # -------- K-block ----------------------------------------------------
        #   J_K(o,m,w,s) = a*g_r * Σ_b v σ [ x_m − Kv_m * (Kv·x) ]
        term1 = torch.einsum('bo,bm,bows->omws', v_bO, x, sigma)   # Σ_b v σ x_m
        # Σ_b v σ (Kv·x)
        sum_dot = (vsigma * dot_x).sum(dim=0)                       # [O,W,S]
        term2   = Kv * sum_dot.unsqueeze(1)                         # [O,Nx,W,S]
        JK      = (a * g_r).unsqueeze(1) * (term1 - term2)          # [O,Nx,W,S]

        # -------- pack   (O_proc,S, …) -----------------------------
        Ja = Ja.permute(0, 2, 1).contiguous()                       # [O,S,W]
        Jb = Jb.permute(0, 2, 1).contiguous()
        Jc = Jc.permute(0, 2, 1).contiguous()
        JK = JK.permute(0, 3, 1, 2).contiguous().view(O_proc, S, Nx*W)

        JTv = torch.cat((Ja, Jb, Jc, JK), dim=-1)                   # [O,S,Pseg]
        return JTv.view(O_proc, S*Pseg).to(self.dtype)

    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Build the Gauss-Newton / LM Hessian block  JᵀJ  for the
        weight-normalised soft-plus model.

        Returns
        -------
        H : torch.Tensor
            shape (O_proc , S*Pseg , S*Pseg) with  Pseg = W*(3+Nx)
        """
        with torch.no_grad():
            # ---------- cached constants & tensors ---------------------------
            eps  = 1e-12
            Nx   = self.Nx_size
            W    = cache['W']                      # seg-width
            S    = cache['S']                      # #segments in this block
            Pseg = cache['Pseg']                   # W*(3+Nx)

            x_flat = cache['x']                    # [B, Nx]
            a_all  = cache['a']                    # [O, W, S]
            b_all  = cache['b']                    # [O, W, S]
            c_all  = cache['c']                    # [O, W, S]
            K_all  = cache['K']                    # [O, Nx, W, S]
            sigma_all = cache['sigma']             # [B, O, W, S]
            soft_all  = cache['soft']              # [B, O, W, S]

            B, O_tot = sigma_all.shape[0], sigma_all.shape[1]

            # ---------- choose outputs ---------------------------------------
            if out_dim is None:
                o_slc  = slice(None)
                O_proc = O_tot
            else:
                o_slc  = slice(out_dim, out_dim + 1)
                O_proc = 1

            a      = a_all[o_slc]                 # [O_proc,W,S]
            b      = b_all[o_slc]
            c      = c_all[o_slc]
            K      = K_all[o_slc]                 # [O_proc,Nx,W,S]
            sigma  = sigma_all[:, o_slc]          # [B,O_proc,W,S]
            soft   = soft_all[:,  o_slc]          # [B,O_proc,W,S]

            # ---------- weight-norm helpers ----------------------------------
            r   = K.norm(dim=1) + eps             # [O_proc,W,S]
            Kv  = K / r.unsqueeze(1)              # unit vectors
            g   = torch.exp(c)                    # [O_proc,W,S]
            g_r = g / r                           # g / r            [O_proc,W,S]

            dot_x = torch.einsum('bm,omws->bows', x_flat, Kv)        # (Kv·x) [B,O,W,S]
            zmb   = g.unsqueeze(0) * dot_x                           # (z−b)  [B,O,W,S]

            # ---------- per-sample Jacobian blocks ---------------------------
            # 1) wrt a :  J_a = soft
            J_a = soft                                           # [B,O,W,S]

            # 2) wrt b :  J_b = a * sigma
            J_b = sigma * a.unsqueeze(0)                         # [B,O,W,S]

            # 3) wrt c :  J_c = a * sigma * (z – b)
            J_c = J_b * zmb                                      # [B,O,W,S]

            # J_K(b,o,m,w,s) = a_ows * g_r_ows * sigma_bows *
            #                  ( x_bm – Kv_omws * (Kv·x)_bows )

            # factor a*g_r*sigma   → shape [B,O,W,S]  (add batch dim)
            factor = (a * g_r).unsqueeze(0) * sigma                    # [B,O,W,S]

            # term in parenthesis  → shape [B,O,Nx,W,S]
            x_expanded      = x_flat.view(B, 1, Nx, 1, 1)              # [B,1,Nx,1,1]
            Kv_expanded     = Kv.unsqueeze(0)                          # [1,O,Nx,W,S]
            dot_x_expanded  = dot_x.unsqueeze(2)                       # [B,O,1,W,S]
            inner           = x_expanded - Kv_expanded * dot_x_expanded

            # final J_K
            J_K = factor.unsqueeze(2) * inner                          # [B,O,Nx,W,S]

            # ---------- reshape & concatenate -------------------------------
            # Move segment dim forward → (B,O,S,…)
            J_a = J_a.permute(0,1,3,2).contiguous()                    # [B,O,S,W]
            J_b = J_b.permute(0,1,3,2).contiguous()
            J_c = J_c.permute(0,1,3,2).contiguous()

            J_K = J_K.permute(0,1,4,2,3).contiguous()                  # [B,O,S,Nx,W]
            J_K = J_K.view(B, O_proc, S, Nx*W)                         # flatten (Nx,W)

            # concat on last dim → (B,O,S,Pseg)  with Pseg=W*(3+Nx)
            J_seg  = torch.cat([J_a, J_b, J_c, J_K], dim=-1)

            # flatten segments → (B,O,S*Pseg)
            J_flat = J_seg.view(B, O_proc, S*Pseg)

            # ---------- accumulate H = Σ_b JᵀJ (optionally weighted) ----------
            w = cache.get('sample_weights')        # None | [B] | [B,O]
            if w is None:
                H = torch.einsum('boi,boj->oij', J_flat, J_flat)           # [O_proc,P,P]
            else:
                if w.ndim == 1:                   # [B]
                    w = w[:, None]                # → [B,1]
                if out_dim is not None:
                    w = w[..., o_slc]             # keep requested output
                H = torch.einsum('by,byi,byj->yij', w, J_flat, J_flat)

            return H.to(self.dtype)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton / LM Hessian JᵀJ for the
        weight-normalised G_WN_Model.

        Returns
        -------
        diag : torch.Tensor
            (O_proc , S*Pseg)   with  Pseg = W*(3 + Nx)
        """
        # ---------------------------------------------------------------- constants
        eps   = 1e-12
        Nx    = self.Nx_size
        S     = cache['S']
        W     = cache['W']
        Pseg  = cache['Pseg']                         # W*(3+Nx)

        a     = cache['a']                            # [O,W,S]
        b     = cache['b']                            # [O,W,S] (needed only for slice logic)
        c     = cache['c']                            # [O,W,S]
        K     = cache['K']                            # [O,Nx,W,S]

        sigma = cache['sigma']                        # [B,O,W,S]
        soft  = cache['soft']                         # [B,O,W,S]
        x     = cache['x']                            # [B,Nx]
        w     = cache.get('sample_weights')           # None | [B] | [B,O]

        B, Otot = sigma.shape[0], sigma.shape[1]

        # ---------------------------------------------------- select outputs ------
        if out_dim is not None:            # single output
            o_slc = slice(out_dim, out_dim + 1)
            a, b, c, K = (t[o_slc] for t in (a, b, c, K))
            sigma = sigma[:, o_slc]                   # [B,1,W,S]
            soft  = soft[:,  o_slc]
            if isinstance(w, torch.Tensor) and w.ndim == 2:
                w = w[..., o_slc]                     # [B,1]
            Oproc = 1
        else:
            Oproc = Otot
            o_slc = slice(None)

        # ---------------------------------------------------- weighting helpers ---
        if w is None:
            w_bO = torch.ones((B, Oproc),
                            device=sigma.device, dtype=sigma.dtype)
        elif w.ndim == 1:                             # [B]
            w_bO = w[:, None]
        else:                                         # [B,O]
            w_bO = w

        def _wsq(t):
            sq = t**2
            sq = sq * w_bO[..., None, None]           # broadcast to [B,O,W,S]
            return sq.sum(dim=0)                      # -> [O,W,S]

        # ---------------------------------------------------- WN helpers ----------
        r   = K.norm(dim=1) + eps                    # [O,W,S]
        Kv  = K / r.unsqueeze(1)                     # unit vectors
        g   = torch.exp(c)                           # [O,W,S]
        g_r = g / r                                  # [O,W,S]

        dot_x = torch.einsum('bm,omws->bows', x, Kv)  # [B,O,W,S]

        # ---------------------------------------------------- (1) a-block ---------
        # J_a = soft
        diag_a = _wsq(soft)                          # [O,W,S]

        # ---------------------------------------------------- (2) b-block ---------
        # J_b = a * sigma
        diag_b = _wsq(a.unsqueeze(0) * sigma)        # [O,W,S]

        # ---------------------------------------------------- (3) c-block ---------
        # J_c = a * sigma * (z − b) ,  and  z − b = g * (Kv·x)
        zmb   = g.unsqueeze(0) * dot_x               # [B,O,W,S]
        diag_c = _wsq(a.unsqueeze(0) * sigma * zmb)  # [O,W,S]

        # ---------------------------------------------------- (4) K-block ---------
        # J_K(b,o,m,w,s) = a*g_r*sigma * ( x_bm − Kv_omws * (Kv·x)_bows )
        factor_sq = ((a * g_r).unsqueeze(0) * sigma)**2      # [B,O,W,S]
        delta     = (x.view(B, 1, Nx, 1, 1)                  # x_bm
                    - Kv.unsqueeze(0) * dot_x.unsqueeze(2)) # [B,O,Nx,W,S]
        delta_sq  = delta**2                                 # [B,O,Nx,W,S]

        if w_bO is not None:
            factor_sq = factor_sq * w_bO[..., None, None]    # weight

        diag_K = torch.einsum('bows,bomws->omws', factor_sq, delta_sq)  # [O,Nx,W,S]

        # ---------------------------------------------------- pack & return -------
        diag_a = diag_a.permute(0, 2, 1).contiguous()         # [O,S,W]
        diag_b = diag_b.permute(0, 2, 1).contiguous()
        diag_c = diag_c.permute(0, 2, 1).contiguous()
        diag_K = diag_K.permute(0, 3, 1, 2).contiguous()      # [O,S,Nx,W]
        diag_K = diag_K.view(Oproc, S, Nx*W)

        diag = torch.cat((diag_a, diag_b, diag_c, diag_K), dim=-1)  # [O,S,Pseg]
        return diag.view(Oproc, S*Pseg).to(self.dtype)

    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        x_flat = cache['x']          # (B, Nx)
        a      = cache['a']          # (O, W, S)
        b      = cache['b']          # (O, W, S)
        c      = cache['c']          # (O, W, S)
        K      = cache['K']          # (O, Nx, W, S)
        K_WN   = cache['K_WN']       # (O, Nx, W, S)
        sigma  = cache['sigma']      # (B, O, W, S)
        soft   = cache['soft']       # (B, O, W, S)

        B, Nx        = x_flat.shape
        O, W, S      = a.shape
        Pseg         = W * (3 + self.Nx_size)   # a,b,c + Nx‐vector K
        Ptot         = S * Pseg

        # ---- dG/da -----------------------------------------------------------
        dG_da = soft                                         # (B,O,W,S)

        # ---- dG/db -----------------------------------------------------------
        dG_db = sigma * a.unsqueeze(0)                       # (B,O,W,S)

        # ---- dG/dc -----------------------------------------------------------
        z       = torch.einsum('bm,omws->bows', x_flat, K_WN) + b  # (B,O,W,S)
        dG_dc   = dG_db * (z - b)                             # (B,O,W,S)

        # ---- dG/dK -----------------------------------------------------------
        Knorm  = K.norm(dim=1) + 1e-12                       # (O,W,S)
        Kv     = K / Knorm.unsqueeze(1)                      # (O,Nx,W,S)
        alpha  = torch.exp(c) / Knorm                        # (O,W,S)

        dot_x_v = torch.einsum('bm,omws->bows', x_flat, Kv)   # (B,O,W,S)
        delta   = x_flat[:, None, :, None, None] - dot_x_v[:, :, None, :, :] * Kv[None]
        # delta: (B,O,Nx,W,S)

        dG_dK = (dG_db * alpha.unsqueeze(0)).unsqueeze(2) * delta  # (B,O,Nx,W,S)
        dG_dK = dG_dK.reshape(B, O, Nx * W, S)                     # (B,O,Nx*W,S)

        # ---- stack blocks, permute, flatten ----------------------------------
        dG_block = torch.cat([dG_da, dG_db, dG_dc, dG_dK], dim=2)  # (B,O,Pseg,S)
        J_full   = dG_block.permute(0, 1, 3, 2)                    # (B,O,S,Pseg)
        J_full   = J_full.reshape(B, O, Ptot).contiguous()         # (B,O,P)

        # ---- optional output selection ---------------------------------------
        if out_dim is not None:
            return J_full[:, out_dim]                   # (B,P)
        return J_full                                              # (B,O,P)

# ========================== EDITED TO HERE ==================================================

    def grad_analytic_jvp_from_cache_unedited(self, cache, v, out_dim=None):
        """
        Jacobian-vector product for the gradient: J_grad @ v using a forward-cache.

        Parameters
        ----------
        cache : dict
            Returned by build_forward_cache; must contain necessary tensors.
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

            B       = sigma_all.shape[0]

            # ----- Helper to unpack v ----------------------------------------
            # Note: Matches the one in analytic_jvp_from_cache
            def _split_p(p_flat, single_output: bool, O_dim_size: int):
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
            if out_dim is not None:
                o       = int(out_dim)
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

    def grad_analytic_vjp_from_cache_unedited(self, cache, v, out_dim=None):
        """
        Vector-Jacobian product for the gradient model:

            grad_G(b,o,m) = Σ_{w,s}  K_{o,m,w,s} · a_{o,w,s} · σ(z_{b,o,w,s}),
            z   = x·K + b,          σ(z) = sigmoid(z).

        Parameters
        ----------
        cache : dict  -  returned by build_forward_cache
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

            # term 1 (Direct dependence): g_K(o,m,w,s) = Σ_b v(b,o,m) * a(o,w,s) * σ(b,o,w,s)
            term1 = a_slice.unsqueeze(1) * torch.einsum('bom,bows->omws', v_t, sigma_slice) # [O_proc,Nx,W,S]

            # term 2 (Chain Rule): g_K(o,m,w,s) = a(o,w,s) * Σ_b [ x(b,m) * σ'(b,o,w,s) * (Σ_{o_in,m_in} v(b,o_in,m_in) * K(o_in,m_in,w,s)) ]
            # Note: K (full, not sliced) is used for the inner sum over o_in.
            temp_vK = torch.einsum('bom,omws->bws', v_t, K_slice)          # [B,W,S] <- Uses K_slice, consistent with derivative index o'
            inner_sum = torch.einsum('bm,bows,bws->omws', x, logp_slice, temp_vK) # [O_proc,Nx,W,S]
            term2 = a_slice.unsqueeze(1) * inner_sum                      # [O_proc,Nx,W,S]

            g_K = term1 + term2                                           # [O_proc,Nx,W,S]

            # ----- pack [a | b | K_flat] segment-by-segment ------------------
            g_a = g_a.permute(0, 2, 1).contiguous()                       # [O_proc,S,W]
            g_b = g_b.permute(0, 2, 1).contiguous()                       # [O_proc,S,W]
            g_K = g_K.permute(0, 3, 1, 2).contiguous().view(O_proc, S, Nx*W) # [O_proc,S,NxW]

            g_seg = torch.cat((g_a, g_b, g_K), dim=-1)                    # [O_proc,S,Pseg]
            g_out = g_seg.view(O_proc, S*Pseg).to(self.dtype)             # [O_proc, S*Pseg]

            return g_out

    def grad_analytic_Hessian_from_cache_unedited(self, cache, out_dim=None):
        """
        Build the Gauss-Newton Hessian approximation for the gradient model:
        H_grad = J_grad^T J_grad, where J_grad = d(grad_G)/d(params).

        Parameters
        ----------
        cache : dict               # produced by build_forward_cache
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

            # ----- Accumulate H = Σ_b Σ_n JᵀJ -------------------------------
            # Sum over batch 'b' and gradient component 'n=Nx'
            # Input J_flat: [B, O_proc, Nx, S*Pseg]
            # Output H: [O_proc, S*Pseg, S*Pseg]
            H = torch.einsum('boni, bonj -> oij', J_flat, J_flat)

            assert False, "Hessian scaling is not yet implemented"
            return H.to(self.dtype)

    def analytic_jacobian_from_cache_unedited(self, cache, out_dim=None):
        """
        Return the analytic Jacobian in **OSTP** column order.

        Parameters
        ----------
        cache : dict        # produced by build_forward_cache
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

# ========================== NEW ==================================================

    @torch.no_grad()
    def add_to_NormEqAccum_a(self, x: torch.Tensor, y: torch.Tensor,
                    STS: torch.Tensor, STy: torch.Tensor) -> None:
        """
        Accumulate SᵀS and Sᵀy for the linear 'a' layer on the current batch.

        Parameters
        ----------
        x, y : tensors from the dataloader  (B,Nx)  (B,Nout)
        STS  : in-place buffer (Nout,P,P)
        STy  : in-place buffer (Nout,P,1)
        """
        # design matrix S  (same code as in forward, but no grad)
        a_p, b_p, c_p, K_p = self.get_parameters()
        a = torch.stack(a_p, dim=-1).reshape(self.Nout_size, -1)   # (O,P)
        b = torch.stack(b_p, dim=-1).reshape(self.Nout_size, -1)
        c = torch.stack(c_p, dim=-1).reshape(self.Nout_size, -1)
        K = torch.stack(K_p, dim=-1).reshape(self.Nout_size, self.Nx_size, -1)

        Kv   = K / (K.norm(dim=1, keepdim=True)+1e-12)
        g_c  = torch.exp(c)
        K_WN = g_c[:, None, :] * Kv

        z = torch.einsum('...m,omw->...ow', x, K_WN) + b
        S = torch.nn.functional.softplus(z)              # (B,O,P)

        # accumulate
        STS += torch.einsum('bop,boq->opq', S, S)
        STy += torch.einsum('bop,bor->opr', S, y.unsqueeze(-1))   # any letter works
