# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Cheap overlap diagnostics used by SPLA route selection."""

from __future__ import annotations

from typing import Optional

import torch

Tensor = torch.Tensor


def _is_mixture_spla_cache(cache) -> bool:
    if not isinstance(cache, dict):
        return False
    if not all(k in cache for k in ("alpha", "G", "f", "S", "Pseg")):
        return False
    return all(torch.is_tensor(cache[k]) for k in ("alpha", "G", "f"))


@torch.no_grad()
def _mixture_responsibilities_from_cache(cache, *, eps: float = 1e-30) -> Optional[Tensor]:
    """Return gamma[b,s] = alpha_s G[b,s] / f[b] for PDF-mixture caches."""
    try:
        alpha = torch.as_tensor(
            cache["alpha"], device=cache["G"].device, dtype=cache["G"].dtype
        ).reshape(1, -1)
        G = torch.as_tensor(cache["G"])
        f = torch.as_tensor(cache["f"], device=G.device, dtype=G.dtype).reshape(
            G.shape[0], -1
        )
        if G.dim() != 2 or f.numel() == 0 or int(f.shape[1]) != 1:
            return None
        denom = f.clamp_min(float(eps))
        gamma = alpha * G / denom
        return torch.nan_to_num(gamma, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    except Exception:
        return None


@torch.no_grad()
def _rho_gate_mixture_from_cache(
    cache,
    *,
    trim: float = 1e-4,
    q: float = 0.95,
    eps: float = 1e-30,
) -> float:
    """
    Responsibility participation ratio minus one for PDF mixtures.

    This is a cheap gate-participation heuristic. It is not a spectral
    certificate for the LM operator or any block-Jacobi comparison matrix.

    For normalized responsibilities this is ``1 / sum_s gamma_s^2 - 1``.
    The implementation keeps the more general weighted form after trimming tiny
    responsibilities:
        ((sum_s w_s)^2 / sum_s w_s^2) - 1.
    """
    try:
        gamma = _mixture_responsibilities_from_cache(cache, eps=eps)
        if gamma is None or gamma.numel() == 0:
            return 0.0
        trim_f = max(0.0, float(trim))
        W = (
            gamma
            if trim_f <= 0.0
            else torch.where(gamma >= trim_f, gamma, torch.zeros_like(gamma))
        )
        empty = W.sum(dim=1) <= eps
        num = W.sum(dim=1)
        den = (W * W).sum(dim=1).clamp_min(float(eps))
        rho = (num * num / den) - 1.0
        rho = torch.where(empty, torch.zeros_like(rho), rho)
        rho = torch.nan_to_num(rho, nan=0.0, posinf=0.0, neginf=0.0).clamp_min_(0.0)
        return float(torch.quantile(rho.reshape(-1), float(q)))
    except Exception:
        return 0.0


@torch.no_grad()
def _rho_gate_from_cache(
    pr,
    cache,
    *,
    use_h: bool = True,
    row_tol: float = 0.03,  # 3% of row max is a good default
    q: float = 0.95,  # robust aggregator over (B,O)
    eps: float = 1e-30,
) -> float:
    """
    Robust per-row gate-participation heuristic:
      ρ(b,o) = ((∑_s w_s)^2 / ∑_s w_s^2) - 1  with
      w_s(b,o) = || a[o,:,s] ⊙ G[b,o,:,s] ||_2  (L2 over width),
    after trimming segments with w_s < row_tol * max_s w_s.
    Returns the q-quantile over all (B,O). If anything fails, returns 0.0.
    The value is a heuristic regime signal only.
    """
    try:
        # 1) Extract a,g,h and basic counts
        a, g, h = pr._spla_extract_agh(cache)
        O = int(a.shape[0])
        AS = int(a.shape[1])
        Graw = h if (use_h and h is not None) else g

        # Infer S (segments) and W (width-per-segment)
        S_model = getattr(pr.base_model, "num_segments", None)
        if torch.is_tensor(S_model):
            S_model = int(S_model.item())
        if not isinstance(S_model, int) or S_model <= 0:
            S_model = 1
        S = min(S_model, AS)
        W = AS // max(S, 1)
        if W * S != AS:
            # Fallback: treat everything as one “width” bin per flattened column
            S = AS
            W = 1

        # 2) Unify G → (B,O,W,S)
        if Graw.ndim == 4:
            B, O2, Wg, Sg = Graw.shape
            assert O2 == O, "G[O] mismatch"
            # Prefer model S when consistent; else trust the gate's shape.
            if Wg * Sg == AS:
                W, S = Wg, Sg
            G = Graw
        elif Graw.ndim == 3:
            B, O2, C = Graw.shape
            assert O2 == O, "G[O] mismatch"
            if C == S:
                # (B,O,S) → broadcast across width
                G = Graw.unsqueeze(2).expand(B, O, W, S)
            elif C == AS:
                # (B,O,WS) → reshape to (B,O,W,S)
                G = Graw.view(B, O, W, S)
            elif C % S == 0 and (C // S) * S == C:
                W = C // S
                G = Graw.view(B, O, W, S)
            elif AS % C == 0:
                # Last-ditch: treat C as segments and broadcast across inferred width
                S = C
                W = AS // C
                G = Graw.unsqueeze(2).expand(B, O, W, S)
            else:
                # Give up gracefully: make it a single-width bin
                S = C
                W = 1
                G = Graw.unsqueeze(2)
        else:
            # Unexpected rank; safest fallback is to declare no overlap.
            return 0.0

        # 3) Build non-negative A over (O,W,S) and compute L2 over width
        A3 = a.view(O, W, S).abs()
        # Wbos[b,o,s] = || A3[o,:,s] ⊙ G[b,o,:,s] ||_2
        Wbos = torch.linalg.vector_norm(A3.unsqueeze(0) * G, dim=2)

        # 4) Per-(b,o) trimming against row max
        row_max = Wbos.max(dim=2, keepdim=True).values
        # Mask “empty” rows where absolutely nothing is active (all zeros):
        empty_row = row_max.squeeze(2) <= eps
        row_max = row_max.clamp_min(eps)
        keep = Wbos >= (row_tol * row_max)
        Wtrim = Wbos * keep

        # Secondary empty condition: nothing survived trimming
        empty_after_trim = Wtrim.sum(dim=2, keepdim=False) <= eps
        empty = empty_row | empty_after_trim

        # 5) ρ(b,o): participation ratio minus 1; set empty rows to 0
        num = Wtrim.sum(dim=2)
        den = (Wtrim * Wtrim).sum(dim=2).clamp_min(eps)
        rho = (num * num / den) - 1.0
        rho = torch.where(empty, torch.zeros_like(rho), rho)
        rho = torch.nan_to_num(rho, nan=0.0).clamp_min_(0.0)

        # 6) Robust aggregation
        return float(torch.quantile(rho.reshape(-1), q))
    except Exception:
        return 0.0


def _rho_hat_mixture_from_cache(*args, **kwargs) -> float:
    """Deprecated compatibility alias for :func:`_rho_gate_mixture_from_cache`."""
    return _rho_gate_mixture_from_cache(*args, **kwargs)


def _rho_hat_from_cache(*args, **kwargs) -> float:
    """Deprecated compatibility alias for :func:`_rho_gate_from_cache`."""
    return _rho_gate_from_cache(*args, **kwargs)
