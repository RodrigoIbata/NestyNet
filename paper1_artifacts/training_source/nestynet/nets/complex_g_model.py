# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Complex_G_Model: A complex-valued extension of G_Model.

This module provides a native complex-valued neural network model that extends
the real G_Model architecture to the complex plane. The model is holomorphic
(complex-analytic) everywhere except on branch cuts of the log function.

Key features:
- Complex-valued parameters (a, b, K) and inputs
- Holomorphic activation: softplus(z) = log(1 + exp(z)) for z in C
- Numerically stable implementation for large Re(z)
- Identical derivative formulas to real case (via analytic continuation)

For Hamiltonian mechanics and generating functions, the holomorphic structure
provides:
- Automatic analytic continuation from real training data
- Strong regularization (holomorphic functions are infinitely differentiable)
- Natural representation of Fourier-like action-angle expansions
"""

import torch

from .base import Segmented_Base_Model
from .builder import register


def safe_finfo(dtype):
    """
    Get floating-point info for a dtype, handling complex types.

    For complex dtypes, returns finfo for the underlying real dtype.
    This is needed because torch.finfo() doesn't support complex types.

    Parameters
    ----------
    dtype : torch.dtype
        Any PyTorch dtype (real or complex)

    Returns
    -------
    torch.finfo
        Floating point info for the (underlying) real dtype
    """
    if dtype == torch.complex64:
        return torch.finfo(torch.float32)
    elif dtype == torch.complex128:
        return torch.finfo(torch.float64)
    else:
        return torch.finfo(dtype)


def complex_softplus(z, threshold=20.0):
    """
    Numerically stable complex softplus: log(1 + exp(z)).

    For z in C with Re(z) >> 0, exp(z) overflows. We use the approximation:
        softplus(z) ≈ z  when Re(z) > threshold

    For smaller Re(z), we compute exactly:
        softplus(z) = log(1 + exp(z))

    Note: The branch cut of log is at the negative real axis. This occurs when
    1 + exp(z) is real and negative, i.e., when z = x + i*pi*(2k+1) with x > 0.
    For most physics applications, we stay away from Im(z) = ±pi.

    Parameters
    ----------
    z : torch.Tensor
        Complex input tensor

    threshold : float
        For Re(z) > threshold, use the linear approximation

    Returns
    -------
    torch.Tensor
        Complex softplus values
    """
    # For large Re(z), softplus(z) ≈ z (to avoid exp overflow)
    # For small Re(z), compute exactly
    real_large = z.real > threshold
    exp_z = torch.where(real_large, torch.zeros_like(z), torch.exp(z))
    return torch.where(real_large, z, torch.log1p(exp_z))


def complex_sigmoid(z, threshold=20.0):
    """
    Numerically stable complex sigmoid: exp(z) / (1 + exp(z)).

    This is the derivative of complex softplus.

    For z in C with large |Re(z)|, we use stable approximations:
        sigmoid(z) ≈ 1         when Re(z) >> 0
        sigmoid(z) ≈ exp(z)    when Re(z) << 0

    Parameters
    ----------
    z : torch.Tensor
        Complex input tensor

    threshold : float
        For |Re(z)| > threshold, use asymptotic approximations

    Returns
    -------
    torch.Tensor
        Complex sigmoid values
    """
    # Asymptotic behavior:
    # Re(z) >> 0:  sigmoid(z) -> 1
    # Re(z) << 0:  sigmoid(z) -> exp(z)
    real_large_pos = z.real > threshold
    real_large_neg = z.real < -threshold

    # Standard computation for moderate values
    exp_z = torch.exp(z)
    standard = exp_z / (1 + exp_z)

    # Apply asymptotic approximations
    one = torch.ones_like(z)
    result = torch.where(real_large_pos, one, standard)
    result = torch.where(real_large_neg, torch.exp(z), result)

    return result


def complex_isfinite(z):
    """
    Check if a complex tensor has finite values.

    Parameters
    ----------
    z : torch.Tensor
        Complex tensor

    Returns
    -------
    torch.Tensor
        Boolean tensor, True where both real and imag parts are finite
    """
    return torch.isfinite(z.real) & torch.isfinite(z.imag)


def complex_softplus_branch_distance(z):
    """Euclidean distance to the principal-log SoftPlus branch cut.

    The cut in preactivation space is

        {x + i(2k+1)π : x >= 0, k in Z}.

    For Re(z) >= 0 the nearest distance is vertical.  For Re(z) < 0 the
    nearest point is the endpoint at Re(z)=0.
    """
    if not torch.is_tensor(z) or not z.is_complex():
        raise TypeError("complex_softplus_branch_distance expects a complex tensor")
    pi = torch.as_tensor(torch.pi, device=z.device, dtype=z.real.dtype)
    wrapped = torch.remainder(z.imag + pi, 2.0 * pi) - pi
    dy = pi - wrapped.abs()
    return torch.where(z.real >= 0, dy, torch.sqrt(z.real.square() + dy.square()))


@register
class Complex_G_Model(Segmented_Base_Model):
    """
    Complex-valued G_Model with holomorphic structure.

    The model computes:
        G(z) = sum_i a_i * Softplus(sum_j K_ij * z_j + b_i)

    where a, b, K, z are all complex-valued (torch.complex128 or complex64).

    The softplus function extends to complex numbers via:
        Softplus(z) = log(1 + exp(z))

    This function is holomorphic (complex-analytic) everywhere except on the
    branch cut of log, which occurs when 1 + exp(z) is a negative real number.

    Key properties:
    - Holomorphic by construction (composition of holomorphic functions)
    - Identical derivative formulas to real case
    - Automatic analytic continuation: train on real x, get G(x + i*epsilon) free

    Attributes
    ----------
    _flag_overrides : dict
        Sets uses_SoftPlus_activation=True and is_complex=True

    Methods
    -------
    forward(z)
        Evaluate G(z) for complex input z
    grad(z)
        First derivative dG/dz (holomorphic derivative)
    grad_grad(z)
        Second derivative d²G/dz² (holomorphic derivative)
    """

    _flag_overrides = dict(uses_SoftPlus_activation=True, is_complex=True)

    def __init__(self, Nout_size, Nx_size, num_segments, model_scale,
                 dtype=torch.complex128, device='cpu',
                 seg_width=None, a_piece_decay_factor=0.01):
        """
        Initialize a Complex_G_Model.

        Parameters
        ----------
        Nout_size : int
            Number of output dimensions
        Nx_size : int
            Number of input dimensions
        num_segments : int
            Number of segments (neural network components)
        model_scale : float
            Scale factor for parameter initialization
        dtype : torch.dtype
            Must be torch.complex64 or torch.complex128 (default: complex128)
        device : str or torch.device
            Device to place the model on
        seg_width : int, optional
            Width of each segment (default: Nx_size)
        a_piece_decay_factor : float
            Decay factor for amplitude coefficients across segments
        """
        if dtype not in (torch.complex64, torch.complex128):
            raise ValueError(f"Complex_G_Model requires complex dtype, got {dtype}")

        self.seg_width = Nx_size if seg_width is None else seg_width
        super().__init__(
            Nout_size, Nx_size, num_segments, model_scale,
            dtype, device,
            seg_width=self.seg_width,
            a_piece_decay_factor=a_piece_decay_factor
        )

        # Override the real-valued activations from base class with complex versions
        # We don't use nn.Softplus/Sigmoid for complex - use our custom functions
        self._complex_threshold = 20.0

    def complex_softplus(self, z):
        """Compute complex softplus with numerical stability."""
        return complex_softplus(z, threshold=self._complex_threshold)

    def complex_sigmoid(self, z):
        """Compute complex sigmoid with numerical stability."""
        return complex_sigmoid(z, threshold=self._complex_threshold)

    def build_cache(self, data, segments):
        """
        Build a cache of intermediate values for efficient Jacobian computations.

        Parameters
        ----------
        data : tuple
            (x, y) or (x, y, y_sigma) where x, y are complex tensors
        segments : list[int]
            Indices of segments to include

        Returns
        -------
        dict
            Cache containing precomputed activations and parameters
        """
        if isinstance(data, (tuple, list)):
            if len(data) == 2:
                x, y = data
                y_sigma = None
            elif len(data) >= 3:
                x, y, y_sigma = data[0], data[1], data[2]
            else:
                raise ValueError("data must be (x,y) or (x,y,y_sigma)")
        else:
            raise TypeError("data must be a tuple/list")

        W, Nx = self.seg_width, self.Nx_size
        seg_t = torch.as_tensor(segments, device=x.device)
        S = len(segments)

        Pseg = W * (2 + Nx)

        # Gather parameters only once
        a_all, b_all, c_all, K_all = self.get_parameters()
        a = torch.stack(a_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t)
        b = torch.stack(b_all, -1).reshape(self.Nout_size, W, -1).index_select(-1, seg_t)
        K = torch.stack(K_all, -1).reshape(self.Nout_size, Nx, W, -1).index_select(-1, seg_t)

        O = a.shape[0]

        # Forward pass pieces
        x_flat = x.reshape(-1, Nx)  # [B, Nx]
        z = torch.einsum('bm,omws->bows', x_flat, K) + b  # pre-activation

        # Complex activations
        sigma = self.complex_sigmoid(z)  # d/dz of softplus
        soft = self.complex_softplus(z)

        G = torch.einsum('ows,bows->bo', a, soft)  # [B, O]

        cache = {
            'SegmentedModel': True,
            'is_complex': True,
            'S': S,
            'Pseg': Pseg,
            'W': W,
            'O': O,
            'x': x_flat.contiguous(),
            'y': y.contiguous(),
            'a': a.contiguous(),
            'b': b.contiguous(),
            'K': K.contiguous(),
            'z': z.contiguous(),
            'sigma': sigma.contiguous(),  # complex sigmoid
            'soft': soft.contiguous(),    # complex softplus
            'f': G.contiguous(),
        }

        branch_distance = complex_softplus_branch_distance(z)
        cache['complex_softplus_branch_distance'] = branch_distance.contiguous()
        cache['complex_softplus_branch_min'] = branch_distance.amin().detach()

        # Optional observational uncertainties
        # For complex data, y_sigma represents magnitude of uncertainty
        if y_sigma is not None:
            sig = torch.as_tensor(y_sigma, device=x_flat.device)
            # Convert to real dtype for weights if complex
            if sig.is_complex():
                sig = sig.abs()
            sig = sig.to(x_flat.real.dtype if x_flat.is_complex() else x_flat.dtype)

            B = x_flat.size(0)
            Oproc = a.size(0)

            # Normalize shapes to [B, O]
            if sig.ndim == 0:
                sig = sig.expand(B, Oproc)
            elif sig.ndim == 1:
                sig = sig.unsqueeze(-1).expand(B, Oproc)
            elif sig.ndim >= 3:
                sig = torch.sqrt((sig * sig).mean(dim=tuple(range(2, sig.ndim))))

            # Clamp for numerical safety
            eps = safe_finfo(sig.dtype).eps
            sig = sig.clamp_min(eps)
            cache['target_sigma'] = sig.contiguous()
            cache['sample_weights'] = (1.0 / (sig * sig)).contiguous()

        return cache

    def forward(self, x):
        """
        Forward pass: compute G(x) for complex input x.

        Parameters
        ----------
        x : torch.Tensor
            Complex input tensor of shape [..., Nx_size]

        Returns
        -------
        torch.Tensor
            Complex output of shape [..., Nout_size]
        """
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)  # [Nout_size*seg_width, num_segments]
        b = torch.stack(b_pieces, dim=-1)
        K = torch.stack(K_pieces, dim=-1)

        a = a.reshape(self.Nout_size, -1)  # [Nout_size, seg_width*num_segments]
        b = b.reshape(self.Nout_size, -1)
        K = K.reshape(self.Nout_size, self.Nx_size, -1)

        z = torch.einsum('...m,omw->...ow', x, K) + b  # pre-activation
        softplus_z = self.complex_softplus(z)
        G = torch.einsum('ow,...ow->...o', a, softplus_z)

        return G

    def grad(self, x):
        """
        First holomorphic derivative: dG/dz.

        For a holomorphic function, this is the standard complex derivative.
        The formula is identical to the real case.

        Parameters
        ----------
        x : torch.Tensor
            Complex input tensor of shape [..., Nx_size]

        Returns
        -------
        torch.Tensor
            Complex gradient of shape [..., Nout_size, Nx_size]
        """
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)
        b = torch.stack(b_pieces, dim=-1)
        K = torch.stack(K_pieces, dim=-1)

        a = a.reshape(self.Nout_size, -1)
        b = b.reshape(self.Nout_size, -1)
        K = K.reshape(self.Nout_size, self.Nx_size, -1)

        # dG/dx_m = sum_w a_w * sigmoid(z_w) * K_{m,w}
        sigmoid = self.complex_sigmoid(torch.einsum('...m,omw->...ow', x, K) + b)
        a_sigmoid = torch.einsum('ow,...ow->...ow', a, sigmoid)
        grad_G = torch.einsum('omw,...ow->...om', K, a_sigmoid)

        return grad_G

    def grad_grad(self, x):
        """
        Second holomorphic derivative: d²G/dz².

        The formula is identical to the real case.

        Parameters
        ----------
        x : torch.Tensor
            Complex input tensor of shape [..., Nx_size]

        Returns
        -------
        torch.Tensor
            Complex Hessian of shape [..., Nout_size, Nx_size, Nx_size]
        """
        a_pieces, b_pieces, c_pieces, K_pieces = self.get_parameters()

        a = torch.stack(a_pieces, dim=-1)
        b = torch.stack(b_pieces, dim=-1)
        K = torch.stack(K_pieces, dim=-1)

        a = a.reshape(self.Nout_size, -1)
        b = b.reshape(self.Nout_size, -1)
        K = K.reshape(self.Nout_size, self.Nx_size, -1)

        # d²G/dx_m dx_n = sum_w a_w * sigmoid'(z_w) * K_{m,w} * K_{n,w}
        # where sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z))
        sigmoid = self.complex_sigmoid(torch.einsum('...m,omw->...ow', x, K) + b)
        a_dsigmoid = torch.einsum('ow,...ow,...ow->...ow', a, sigmoid, 1 - sigmoid)
        a_dsigmoid_Kt = torch.einsum('...ow,omw->...owm', a_dsigmoid, K)
        grad_grad_G = torch.einsum('okl,...olm->...okm', K, a_dsigmoid_Kt)

        return grad_grad_G

    # ------------------------------------------------------------------
    # Parameter Jacobian from cache (f-semantics), packed OSTP [B,O,P] or [B,P]
    # ------------------------------------------------------------------

    def analytic_jacobian_from_cache(self, cache, out_dim=None):
        """
        Return the analytic Jacobian in OSTP column order.

        Parameters
        ----------
        cache : dict
            Produced by build_cache
        out_dim : int | None
            * None  -> shape (B, O, P) with all outputs
            * int   -> shape (B, P) for the selected output
        """
        x_flat = cache['x']      # (B, Nx)
        a = cache['a']           # (O, W, S)
        sigma = cache['sigma']   # (B, O, W, S)
        soft = cache['soft']     # (B, O, W, S)

        B, Nx = x_flat.shape
        O, W, S = a.shape
        Pseg = W * (2 + self.Nx_size)
        Ptot = S * Pseg

        # dG/da: Softplus(z)
        dG_da = soft  # (B, O, W, S)

        # dG/db: a * sigmoid(z)
        dG_db = sigma * a.unsqueeze(0)  # (B, O, W, S)

        # dG/dK: x[m] * a * sigmoid(z)
        dG_dK = torch.einsum('bm,bows->bomws', x_flat, dG_db).reshape(B, O, Nx * W, S)

        # Concatenate, permute to (B,O,S,Pseg), flatten
        dG_block = torch.cat([dG_da, dG_db, dG_dK], dim=2)  # (B,O,Pseg,S)
        dG_block = dG_block.permute(0, 1, 3, 2)              # (B,O,S,Pseg)
        J_full = dG_block.reshape(B, O, Ptot)               # (B,O,P)

        if out_dim is not None:
            return J_full[:, out_dim]  # (B,P)
        return J_full

    # ------------------------------------------------------------------
    # First-order JVP/VJP in parameter space (f-semantics)
    # ------------------------------------------------------------------

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        """
        Jacobian-vector product J @ v using a forward-cache.

        Parameters
        ----------
        cache : dict
            Returned by build_cache
        v : torch.Tensor
            Search direction. Shape (S*Pseg,) if out_dim is int, or (O, S*Pseg) if None
        out_dim : int or None

        Returns
        -------
        torch.Tensor
            J @ v with shape (B, O) or (B,)
        """
        Nx = self.Nx_size
        S, Pseg = cache['S'], cache['Pseg']
        W, O_tot = cache['W'], cache['O']
        x = cache['x']
        a_all = cache['a']
        soft = cache['soft']
        sigma = cache['sigma']

        if out_dim is not None:
            o = int(out_dim)
            o_slice, O_proc, single = slice(o, o + 1), 1, True
        else:
            o_slice, O_proc, single = slice(None), O_tot, False

        a = a_all[o_slice]
        soft_s = soft[:, o_slice]
        sig_s = sigma[:, o_slice]

        da, db, dK = self._split_p(
            v, W=W, S=S, Pseg=Pseg, Nx=Nx,
            single_output=single, O_dim_size=O_proc
        )

        Jv = (soft_s * da).sum((-2, -1))
        Jv += (a * sig_s * db).sum((-2, -1))
        Jv += (a * sig_s * torch.einsum('bm,omws->bows', x, dK)).sum((-2, -1))

        return Jv.squeeze(1) if out_dim is not None else Jv

    def analytic_vjp_from_cache(self, cache, v, out_dim=None):
        """
        Vector-Jacobian product J^H @ v using a forward-cache.

        For complex networks, we use the conjugate transpose (Hermitian adjoint)
        for optimization with real loss functions.

        Parameters
        ----------
        cache : dict
            Returned by build_cache
        v : torch.Tensor
            Vector to multiply, shape (..., Nout_size) or (...,) for single output
        out_dim : int or None

        Returns
        -------
        torch.Tensor
            Shape (O_proc, S*Pseg)
        """
        Nx = self.Nx_size
        S, Pseg = cache['S'], cache['Pseg']
        W = cache['W']
        x = cache['x']
        a = cache['a']
        sigma = cache['sigma']
        soft = cache['soft']

        B, O = sigma.shape[0], sigma.shape[1]

        if out_dim is not None:
            o_slice = slice(out_dim, out_dim + 1)
            O_proc = 1
            v_flat = v.reshape(B, 1)
            a = a[o_slice]
            sigma = sigma[:, o_slice]
            soft = soft[:, o_slice]
        else:
            O_proc = O
            v_flat = v.reshape(B, O_proc)

        # Hermitian VJP for complex optimisation with real-valued losses:
        #   J^H @ v = conj(J)^T @ v
        # Our packing convention returns (J^H v)^T as v^T @ conj(J).
        Ja = torch.einsum('bo,bows->ows', v_flat, soft.conj())
        Jb = torch.einsum('bo,bows->ows', v_flat, sigma.conj()) * a.conj()
        JK = torch.einsum('bo,bm,bows->omws', v_flat, x.conj(), sigma.conj()) * a.conj().unsqueeze(1)

        # Pack to (O_proc, S*Pseg)
        Ja = Ja.permute(0, 2, 1).contiguous()
        Jb = Jb.permute(0, 2, 1).contiguous()
        JK = JK.permute(0, 3, 1, 2).contiguous().view(O_proc, S, Nx * W)

        JTv = torch.cat((Ja, Jb, JK), dim=-1)
        return JTv.view(O_proc, S * Pseg).to(self.dtype)

    # ------------------------------------------------------------------
    # Gauss-Newton Hessian (J^H @ J) for complex
    # ------------------------------------------------------------------

    def analytic_Hessian_from_cache(self, cache, out_dim=None):
        """
        Build the Gauss-Newton Hessian J^H @ J from cached tensors.

        For complex networks with real loss, we use the Hermitian product.

        Returns
        -------
        H : torch.Tensor
            Shape (O_proc, S*Pseg, S*Pseg)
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

            # Build Jacobian components
            J_a = soft  # [B,O,W,S]
            J_b = sigma * a.unsqueeze(0)  # [B,O,W,S]
            J_K = torch.einsum('bm,bows->bomws', x_flat, sigma)  # [B,O,Nx,W,S]
            J_K.mul_(a.unsqueeze(1))

            # Reshape & concatenate
            J_a = J_a.permute(0, 1, 3, 2).contiguous()
            J_b = J_b.permute(0, 1, 3, 2).contiguous()
            J_K = J_K.permute(0, 1, 4, 2, 3).contiguous().view(B, O_proc, S, Nx * W)

            J_seg = torch.cat([J_a, J_b, J_K], dim=-1)
            J_flat = J_seg.view(B, O_proc, S * Pseg)

            # Hermitian Hessian: J^H @ J
            sw = cache.get('sample_weights')
            if sw is None:
                # einsum with conj for Hermitian product
                H = torch.einsum('boi,boj->oij', J_flat.conj(), J_flat)
            else:
                sw = torch.as_tensor(sw, device=J_flat.device)
                # Ensure weights are real
                if sw.is_complex():
                    sw = sw.real
                sw = sw.to(J_flat.real.dtype)

                if out_dim is None and sw.ndim == 2 and sw.size(1) == O_tot:
                    w = sw
                elif out_dim is not None and sw.ndim == 2 and sw.size(1) == O_tot:
                    w = sw[:, out_dim:out_dim + 1]
                else:
                    w = sw if sw.ndim == 2 else sw[:, None]

                H = torch.einsum('by,byi,byj->yij', w, J_flat.conj(), J_flat)

            return H.to(self.dtype)

    def analytic_Hessian_diag_from_cache(self, cache, out_dim=None):
        """
        Exact diagonal of the Gauss-Newton Hessian |J|².

        Returns
        -------
        torch.Tensor
            Diagonal of H with shape (O_proc, S*Pseg)
        """
        Nx = self.Nx_size
        S = cache['S']
        W = cache['W']
        Pseg = cache['Pseg']

        a = cache['a']
        sigma = cache['sigma']
        soft = cache['soft']
        x_flat = cache['x']
        w = cache.get('sample_weights')

        B, Otot = sigma.size(0), sigma.size(1)

        if out_dim is not None:
            o_slc = slice(out_dim, out_dim + 1)
            a = a[o_slc]
            sigma = sigma[:, o_slc]
            soft = soft[:, o_slc]
            if isinstance(w, torch.Tensor) and w.ndim == 2:
                w = w[..., o_slc]
            Oproc = 1
        else:
            Oproc = Otot

        if w is None:
            w_bO = torch.ones((B, Oproc), device=x_flat.device, dtype=x_flat.real.dtype)
        elif w.ndim == 1:
            w_bO = w[:, None]
        else:
            w_bO = w

        # Ensure weights are real
        if w_bO.is_complex():
            w_bO = w_bO.real

        def _wsq(t):
            """Weighted magnitude squared and sum."""
            sq = (t * t.conj()).real  # |t|²
            if w_bO.ndim == 2:
                sq = sq * w_bO[..., None, None]
            return sq.sum(dim=0)

        # Diagonals
        diag_a = _wsq(soft)
        diag_b = _wsq(a.unsqueeze(0) * sigma)

        term2 = (a.unsqueeze(0) * sigma).abs().pow(2)
        if w_bO.ndim == 2:
            term2 = term2 * w_bO[..., None, None]
        xsq = (x_flat.abs().pow(2))
        diag_K = torch.einsum('bm,bows->omws', xsq, term2)

        # Pack & return
        diag_a = diag_a.permute(0, 2, 1).contiguous()
        diag_b = diag_b.permute(0, 2, 1).contiguous()
        diag_K = diag_K.permute(0, 3, 1, 2).contiguous().view(Oproc, S, Nx * W)

        diag = torch.cat((diag_a, diag_b, diag_K), dim=-1)
        return diag.view(Oproc, S * Pseg).to(self.dtype)

    # ------------------------------------------------------------------
    # Helper for parameter unpacking (inherited from G_Model pattern)
    # ------------------------------------------------------------------

    def _split_p(self, p_flat, *, W, S, Pseg, Nx, single_output: bool, O_dim_size: int):
        """Unpack a flat parameter direction into (da, db, dK) with OSTP-consistent shapes."""
        if single_output:
            pv = p_flat.view(S, Pseg)
            da, db, dKf = pv.split([W, W, W * Nx], dim=1)
            da = da.unsqueeze(0)
            db = db.unsqueeze(0)
            dK = dKf.view(S, Nx, W).unsqueeze(0)
        else:
            pv = p_flat.view(O_dim_size, S, Pseg)
            da, db, dKf = pv.split([W, W, W * Nx], dim=2)
            dK = dKf.view(O_dim_size, S, Nx, W)
        da = da.permute(0, 2, 1).contiguous()
        db = db.permute(0, 2, 1).contiguous()
        dK = dK.permute(0, 2, 3, 1).contiguous()
        return da, db, dK

    @torch.no_grad()
    def add_to_NormEqAccum_a(self, x, y, STS, STy, sample_weights=None):
        a_p, b_p, _, K_p = self.get_parameters()  # a unused; we need b,K
        b = torch.stack(b_p, dim=-1).reshape(self.Nout_size, -1)                 # (O,P)
        K = torch.stack(K_p, dim=-1).reshape(self.Nout_size, self.Nx_size, -1)   # (O,Nx,P)

        z = torch.einsum('...m,omw->...ow', x, K) + b                            # (B,O,P)
        S = self.complex_softplus(z)                                             # (B,O,P)

        if sample_weights is not None:
            w = sample_weights
            if torch.is_tensor(w) and w.is_complex():
                w = w.real
            STS += torch.einsum('bop,boq,bo->opq', S.conj(), S, w)               # Sᴴ W S
            STy += torch.einsum('bop,bor,bo->opr', S.conj(), y.unsqueeze(-1), w) # Sᴴ W y
        else:
            STS += torch.einsum('bop,boq->opq', S.conj(), S)                     # Sᴴ S
            STy += torch.einsum('bop,bor->opr', S.conj(), y.unsqueeze(-1))       # Sᴴ y
