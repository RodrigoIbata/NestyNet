# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import math

import torch


def _li2_series_half(x: torch.Tensor, n_terms: int) -> torch.Tensor:
    s = torch.zeros_like(x)
    term = x
    for k in range(1, int(n_terms) + 1):
        s = s + term / (k * k)
        term = term * x
    return s

def li2_01(x: torch.Tensor, *, n_terms: int | None = None) -> torch.Tensor:
    if x.dtype not in (torch.float32, torch.float64):
        x = x.float()
    n_terms = int(48 if x.dtype == torch.float64 else 16) if n_terms is None else int(n_terms)
    x = x.clamp(0.0, 1.0)
    half = x <= 0.5
    out = torch.empty_like(x)
    if half.any():
        out[half] = _li2_series_half(x[half], n_terms)
    if (~half).any():
        xh = x[~half]
        y = 1.0 - xh
        # At xh == 1 the cross term is log(1)*log(0) = 0*(-inf); its limit is 0.
        xs = torch.where(y > 0, xh, torch.full_like(xh, 0.5))
        cross = torch.where(y > 0, torch.log(xs) * torch.log1p(-xs), torch.zeros_like(xh))
        out[~half] = (math.pi * math.pi) / 6.0 - cross - _li2_series_half(y, n_terms)
    return out

_CVZ_WEIGHTS_CACHE: dict = {}
_LI_MINUS_ONE_CACHE: dict = {}


def _cvz_weights(K: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """
    Cohen--Rodriguez-Villegas--Zagier acceleration weights w_0..w_{K-1}:
    sum_k w_k a_k approximates sum_{k>=0} (-1)^k a_k with error
    O((3+sqrt(8))^-K) whenever a_k is the moment sequence of a positive
    measure on [0,1] (Cohen, Rodriguez Villegas & Zagier, Exp. Math. 9, 2000).
    """
    key = (int(K), dtype, str(device))
    w = _CVZ_WEIGHTS_CACHE.get(key)
    if w is not None:
        return w
    d = (3.0 + math.sqrt(8.0)) ** int(K)
    d = (d + 1.0 / d) / 2.0
    b = -1.0
    c = -d
    ws = []
    for k in range(int(K)):
        c = b - c
        ws.append(c / d)
        b = (k + K) * (k - K) * b / ((k + 0.5) * (k + 1.0))
    w = torch.tensor(ws, dtype=dtype, device=device)
    _CVZ_WEIGHTS_CACHE[key] = w
    return w


def _li_minus_one(n: int) -> float:
    """Li_n(-1) = -eta(n), by the accelerated alternating series."""
    v = _LI_MINUS_ONE_CACHE.get(int(n))
    if v is not None:
        return v
    K = 30
    w = _cvz_weights(K, torch.float64, torch.device("cpu"))
    ks = torch.arange(1, K + 1, dtype=torch.float64)
    v = float(-(w / ks.pow(int(n))).sum())
    _LI_MINUS_ONE_CACHE[int(n)] = v
    return v


def polylog_neg_exp(n: int, z: torch.Tensor, *, n_terms: int | None = None) -> torch.Tensor:
    """
    Li_n(-e^z) for integer order n >= 1, elementwise, stable for all real z.

    The m-fold antiderivative of softplus is -Li_{1+m}(-e^z), so this is the
    kernel of the closed-form integration methods (integrate_dim et al. use
    the dedicated n=2 route `softplus_antiderivative`; hyperrectangle
    integrals need general order).  For z <= 0 the defining alternating
    series in t = e^z is summed with CVZ acceleration; for z > 0 the
    polylogarithm inversion formula
      Li_n(-e^z) = -(-1)^n Li_n(-e^{-z}) - z^n/n!
                   + 2 sum_{j=1}^{floor(n/2)} Li_{2j}(-1) z^{n-2j}/(n-2j)!
    reflects onto the convergent branch.
    """
    if int(n) < 1:
        raise ValueError("polylog_neg_exp requires integer order n >= 1")
    n = int(n)
    if z.dtype not in (torch.float32, torch.float64):
        z = z.float()
    K = (24 if z.dtype == torch.float64 else 12) if n_terms is None else int(n_terms)
    w = _cvz_weights(K, z.dtype, z.device)
    ks = torch.arange(1, K + 1, dtype=z.dtype, device=z.device)

    zn = -z.abs()
    # a_k = t^{k+1}/(k+1)^n with t = e^{zn}; Li_n(-t) = -sum_k (-1)^k a_k.
    tp = torch.exp(zn.unsqueeze(-1) * ks)
    li_neg = -(tp / ks.pow(n) * w).sum(-1)

    refl = -((-1.0) ** n) * li_neg - z ** n / math.factorial(n)
    for j in range(1, n // 2 + 1):
        refl = refl + (2.0 * _li_minus_one(2 * j) / math.factorial(n - 2 * j)) * z ** (n - 2 * j)
    return torch.where(z > 0, refl, li_neg)


def softplus_antiderivative(u: torch.Tensor, *, n_terms: int | None = None) -> torch.Tensor:
    if u.dtype not in (torch.float32, torch.float64):
        u = u.float()
    n_terms = int(48 if u.dtype == torch.float64 else 16) if n_terms is None else int(n_terms)
    pi2_over6 = (math.pi * math.pi) / 6.0
    a = u.abs()
    un = -a
    t = torch.exp(un)
    li2_t = li2_01(t, n_terms=n_terms)
    li2_t2 = li2_01(t * t, n_terms=n_terms)
    li2_neg_t = 0.5 * li2_t2 - li2_t
    A_neg = -li2_neg_t
    A_pos = pi2_over6 + 0.5 * (a * a) - A_neg
    return torch.where(u >= 0, A_pos, A_neg)
