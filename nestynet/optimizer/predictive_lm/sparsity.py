# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from collections import defaultdict
from itertools import islice
from typing import Sequence

import torch

from nestynet.optimizer.gauss_newton_ops import ResidualsModule
from nestynet.optimizer.logging_utils import get_optimizer_logger

# Utility functions for probing Jacobian sparsity and grouping parameters.

_logger = get_optimizer_logger("nestynet.optimizer.sparsity")

def probe_jacobian_sparsity(
    residual_modules: Sequence[ResidualsModule],
    batches_per_rm: int,
    device: torch.device,
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-12,
) -> torch.Tensor:
    """
    Returns a boolean sparsity pattern S (O_total, P_total).
    """
    # first count totals -------------------------------------------------
    P_total = sum(pr.num_parameters()
                  for rm in residual_modules for pr in rm.providers)

    def _safe_cache(pr, device, sample_xy=None):
        """Return a cache even when the provider insists on real (x,y)."""
        try:
            return pr.build_cache((None, None))
        except Exception:
            if sample_xy is not None:
                return pr.build_cache(sample_xy)
            bm     = getattr(pr, "base_model", None)
            n_in   = getattr(bm, "Nx_size", 1)
            n_out  = getattr(bm, "Nout_size", 1)
            dx     = torch.zeros(1, n_in,  device=device)
            dy     = torch.zeros(1, n_out, device=device)
            return pr.build_cache((dx, dy))

    O_total = 0
    for rm in residual_modules:
        # grab one real batch (if any) for providers that need data
        sample_xy = None
        if rm.dataloader is not None:
            try:
                first_batch = next(iter(rm.dataloader))
                sample_xy   = rm.get_data_batch(first_batch, device)
            except Exception:
                pass

        for pr in rm.providers:
            c = _safe_cache(pr, device, sample_xy)
            O_total += c['O']

    S = torch.zeros(O_total, P_total, dtype=torch.bool, device=device)
    p0, o0 = 0, 0

    for rm in residual_modules:
        batches = ([None] if rm.dataloader is None else islice(rm.dataloader, int(batches_per_rm)))
        # grab one sample batch for providers that insist on (x,y)
        sample_xy = None
        if rm.dataloader is not None:
            try:
                sample_xy = rm.get_data_batch(next(iter(rm.dataloader)), device)
            except Exception:
                pass

        for pr in rm.providers:
            n_p = pr.num_parameters()

            # --- build a dummy cache to know n_o --------------------------------
            try:
                cache0 = pr.build_cache((None, None))
            except Exception:
                cache0 = pr.build_cache(sample_xy or (torch.zeros(1,1,device=device),
                                                    torch.zeros(1,1,device=device)))
            n_o = cache0['O']

            # --------------------------------------------------------------------
            g_max_row = torch.full((n_o,), 0.0, device=device)
            rows      = [[] for _ in range(n_o)]      # keep every g_row

            # ---------- pass 1 : collect gradients & maxima ----------------------
            for batch in batches:
                if batch is None:
                    x, y = None, None
                else:
                    x, y   = rm.get_data_batch(batch, device)
                cache  = pr.build_cache((x, y))

                B      = x.size(0) if x is not None else 1
                w_row  = torch.ones(B, device=device,
                                    dtype=x.dtype if x is not None else torch.get_default_dtype())

                for o_loc in range(n_o):
                    g_row  = pr.vjp(cache, w_row, out_dim=o_loc).abs().flatten()
                    g_max_row[o_loc] = torch.maximum(g_max_row[o_loc], g_row.max())
                    rows[o_loc].append(g_row)

            # ---------- pass 2 : threshold & mark sparsity -----------------------
            for o_loc in range(n_o):

                # start a fresh mask for this *output row*
                nz_union = torch.zeros(n_p, dtype=torch.bool, device=device)

                gmax = g_max_row[o_loc]
                if gmax == 0:
                    continue
                cutoff = max(abs_tol, rel_tol * float(gmax))

                for g_row in rows[o_loc]:
                    m = g_row > cutoff                         # mask for this batch

                    if m.numel() == n_p:                       # full-length row
                        nz_union |= m
                    else:                                      # SegmentedAdaptor slice
                        slice_len = m.numel()                  # = n_p // n_o
                        offset    = o_loc * slice_len          # contiguous window
                        nz_union[offset : offset + slice_len] |= m

                # write whole-row result into S
                S[o0 + o_loc, p0 : p0 + n_p] = nz_union

            p0 += n_p
            o0 += n_o
    # --------------------------------------------------------------------------
    _logger.debug(f"[probe] S.shape = {S.shape}")
    for i in range(S.shape[0]):
        _logger.debug(f"[probe] Output {i} has {S[i].sum().item()} parameters associated with it.")
    return S

def incidence_to_groups(S: torch.Tensor):
    """
    S : Bool (O, P)
    Returns
        groups : dict[frozenset[int], list[int]]
        dim_map: LongTensor(P,)   (k if unique output k, else -1)
    """
    O, P = S.shape
    groups = defaultdict(list)

    outs_per_p = [
        frozenset(S[:, p].nonzero(as_tuple=True)[0].tolist())
        for p in range(P)
    ]
    for p, outs in enumerate(outs_per_p):
        groups[outs].append(p)

    dim_map = torch.full((P,), -1, dtype=torch.long, device=S.device)
    for outs, idxs in groups.items():
        if len(outs) == 1:                # truly separable
            dim_map[idxs] = next(iter(outs))
    return groups, dim_map
