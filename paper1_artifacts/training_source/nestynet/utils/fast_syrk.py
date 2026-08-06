# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Symmetric rank-k Gram products (JᵀJ) via the platform BLAS ``syrk``.

``torch`` has no public ``syrk`` binding, so forming JᵀJ costs a full GEMM
(2·B·P² FLOPs).  ``syrk`` computes only one triangle (B·P² FLOPs) and, on
Apple Accelerate, runs on the AMX units — in practice 2-4x faster for the
small/medium dense problems targeted by the ``direct_solve`` LM path.

The helper is strictly opt-in per call: it returns ``None`` whenever the
fast path does not apply (non-CPU tensor, unsupported dtype, missing BLAS
library), and callers fall back to the plain matmul.
"""

from __future__ import annotations

import ctypes
import sys

import torch

__all__ = ["syrk_gram"]

_CBLAS_ROW_MAJOR = 101
_CBLAS_UPPER = 121
_CBLAS_TRANS = 112

_lib = None
_lib_checked = False


def _load_blas():
    global _lib, _lib_checked
    if _lib_checked:
        return _lib
    _lib_checked = True
    candidates = []
    if sys.platform == "darwin":
        candidates.append("/System/Library/Frameworks/Accelerate.framework/Accelerate")
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for fname, ctype in (("cblas_dsyrk", ctypes.c_double), ("cblas_ssyrk", ctypes.c_float)):
            fn = getattr(lib, fname, None)
            if fn is None:
                lib = None
                break
            fn.restype = None
            fn.argtypes = [
                ctypes.c_int, ctypes.c_int, ctypes.c_int,   # order, uplo, trans
                ctypes.c_int, ctypes.c_int,                  # N, K
                ctype, ctypes.POINTER(ctype), ctypes.c_int,  # alpha, A, lda
                ctype, ctypes.POINTER(ctype), ctypes.c_int,  # beta, C, ldc
            ]
        if lib is not None:
            _lib = lib
            break
    return _lib


def syrk_gram(J: torch.Tensor) -> torch.Tensor | None:
    """Return ``J.T @ J`` for a 2-D CPU float32/float64 tensor, or ``None``.

    The result is exactly symmetric (the strict upper triangle is computed by
    BLAS ``syrk`` and mirrored), which is also the mathematically correct
    property of a Gram matrix.
    """
    if J.dim() != 2 or J.device.type != "cpu":
        return None
    if J.dtype == torch.float64:
        fname, ptr_t = "cblas_dsyrk", ctypes.POINTER(ctypes.c_double)
    elif J.dtype == torch.float32:
        fname, ptr_t = "cblas_ssyrk", ctypes.POINTER(ctypes.c_float)
    else:
        return None
    lib = _load_blas()
    if lib is None:
        return None

    B, P = J.shape
    if B == 0 or P == 0:
        return torch.zeros(P, P, dtype=J.dtype)
    Jc = J.contiguous()
    C = torch.zeros(P, P, dtype=J.dtype)
    fn = getattr(lib, fname)
    fn(
        _CBLAS_ROW_MAJOR, _CBLAS_UPPER, _CBLAS_TRANS,
        int(P), int(B), 1.0,
        ctypes.cast(Jc.data_ptr(), ptr_t), int(P),
        0.0,
        ctypes.cast(C.data_ptr(), ptr_t), int(P),
    )
    # mirror the strict upper triangle into the lower one
    # (C.triu(1) materializes a new tensor, so the in-place add does not alias C)
    C += C.triu(1).transpose(0, 1)
    return C
