# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Utilities for handling PyTorch dtypes, with special support for complex numbers.

This module provides functions that bridge the gap between real and complex
operations in PyTorch, particularly for numerical algorithms that were originally
designed for real-valued tensors.
"""

import torch


def safe_finfo(dtype):
    """
    Get floating-point info for a dtype, handling complex types.

    torch.finfo() doesn't support complex dtypes directly. This function
    extracts the underlying real dtype for complex types, allowing safe
    access to eps, tiny, max, etc.

    Parameters
    ----------
    dtype : torch.dtype
        Any PyTorch dtype (real or complex)

    Returns
    -------
    torch.finfo
        Floating point info for the (underlying) real dtype

    Examples
    --------
    >>> safe_finfo(torch.float64).eps
    2.220446049250313e-16
    >>> safe_finfo(torch.complex128).eps  # Same as float64
    2.220446049250313e-16
    >>> safe_finfo(torch.complex64).eps   # Same as float32
    1.1920928955078125e-07
    """
    if dtype == torch.complex64:
        return torch.finfo(torch.float32)
    elif dtype == torch.complex128:
        return torch.finfo(torch.float64)
    else:
        return torch.finfo(dtype)


def get_real_dtype(dtype):
    """
    Get the underlying real dtype for any dtype.

    Parameters
    ----------
    dtype : torch.dtype
        Any PyTorch dtype

    Returns
    -------
    torch.dtype
        The underlying real dtype (float32 for complex64, float64 for complex128,
        or the original dtype if already real)
    """
    if dtype == torch.complex64:
        return torch.float32
    elif dtype == torch.complex128:
        return torch.float64
    else:
        return dtype


def is_complex_dtype(dtype):
    """
    Check if a dtype is complex.

    Parameters
    ----------
    dtype : torch.dtype
        Any PyTorch dtype

    Returns
    -------
    bool
        True if the dtype is complex64 or complex128
    """
    return dtype in (torch.complex64, torch.complex128)


def complex_isfinite(z):
    """
    Check if a complex tensor has finite values.

    torch.isfinite() doesn't properly handle complex tensors in all PyTorch
    versions. This function explicitly checks both real and imaginary parts.

    Parameters
    ----------
    z : torch.Tensor
        Input tensor (real or complex)

    Returns
    -------
    torch.Tensor
        Boolean tensor, True where both real and imag parts are finite
    """
    if z.is_complex():
        return torch.isfinite(z.real) & torch.isfinite(z.imag)
    else:
        return torch.isfinite(z)


def complex_sign(z, eps=None):
    """
    Compute sign or unit phasor for real or complex tensors.

    For real tensors, this is equivalent to torch.sign().
    For complex tensors, torch.sign() is undefined, so we return the unit phasor:
        z / |z|  (or 0 where |z| is too small)

    This is useful for line search and trust region methods where sign information
    is needed.

    Parameters
    ----------
    z : torch.Tensor
        Input tensor (real or complex)
    eps : float, optional
        Minimum magnitude threshold. If None, uses machine epsilon.

    Returns
    -------
    torch.Tensor
        Sign (real) or unit phasor (complex) tensor
    """
    if z.is_complex():
        if eps is None:
            eps = safe_finfo(z.dtype).eps
        abs_z = torch.abs(z).clamp(min=eps)
        return z / abs_z
    else:
        return torch.sign(z)


def hermitian_transpose(A):
    """
    Compute the Hermitian transpose (conjugate transpose) of a matrix.

    For real matrices, this is the same as .T
    For complex matrices, this is .conj().T

    Parameters
    ----------
    A : torch.Tensor
        Input matrix (real or complex)

    Returns
    -------
    torch.Tensor
        Hermitian transpose of A
    """
    if A.is_complex():
        return A.conj().T
    else:
        return A.T


def hermitian_matmul(A, B=None):
    """
    Compute A^H @ B where A^H is the Hermitian transpose.

    If B is None, computes A^H @ A (Gram matrix / normal equations).

    Parameters
    ----------
    A : torch.Tensor
        Input matrix (real or complex)
    B : torch.Tensor, optional
        Second matrix. If None, uses A.

    Returns
    -------
    torch.Tensor
        A^H @ B
    """
    if B is None:
        B = A
    if A.is_complex():
        return A.conj().T @ B
    else:
        return A.T @ B


def real_scalar(x):
    """
    Extract a real Python float from a tensor scalar, handling complex tensors.

    For optimization algorithms that minimize a real-valued objective (like ||r||²),
    quantities such as directional derivatives and quadratic forms are inherently
    real. When working with complex parameters, dot products may return complex
    tensors, but the real part is what matters for the optimization.

    Parameters
    ----------
    x : torch.Tensor
        A scalar tensor (0-d or 1-element), real or complex

    Returns
    -------
    float
        The real part of the scalar as a Python float

    Examples
    --------
    >>> real_scalar(torch.tensor(3.5))
    3.5
    >>> real_scalar(torch.tensor(3.5 + 0.1j))  # imaginary part discarded
    3.5
    """
    if x.is_complex():
        return float(x.real)
    return float(x)
