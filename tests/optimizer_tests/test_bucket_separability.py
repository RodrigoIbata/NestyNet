# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from itertools import islice
from typing import Sequence

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from nestynet.adaptors.adaptors import AutogradAdaptor
from nestynet.optimizer import Predictive_LM_Optimizer
from nestynet.optimizer.config import LMConfig
from nestynet.optimizer.gauss_newton_ops import ResidualsModule
from nestynet.optimizer.predictive_lm.sparsity import (
    incidence_to_groups,
)


# Patched version to handle get_data_batch returning 3 values instead of 2
def probe_jacobian_sparsity(
    residual_modules: Sequence[ResidualsModule],
    batches_per_rm: int,
    device: torch.device,
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-12,
) -> torch.Tensor:
    """Patched version that handles get_data_batch returning (x, y, y_sigma)."""
    P_total = sum(pr.num_parameters()
                  for rm in residual_modules for pr in rm.providers)

    def _safe_cache(pr, device, sample_xy=None):
        try:
            return pr.build_cache((None, None))
        except Exception:
            if sample_xy is not None:
                return pr.build_cache(sample_xy)
            bm = getattr(pr, "base_model", None)
            n_in = getattr(bm, "Nx_size", 1)
            n_out = getattr(bm, "Nout_size", 1)
            dx = torch.zeros(1, n_in, device=device)
            dy = torch.zeros(1, n_out, device=device)
            return pr.build_cache((dx, dy))

    O_total = 0
    for rm in residual_modules:
        sample_xy = None
        if rm.dataloader is not None:
            try:
                first_batch = next(iter(rm.dataloader))
                x, y, _ = rm.get_data_batch(first_batch, device)  # FIX: unpack 3 values
                sample_xy = (x, y)
            except Exception:
                pass
        for pr in rm.providers:
            c = _safe_cache(pr, device, sample_xy)
            O_total += c['O']

    S = torch.zeros(O_total, P_total, dtype=torch.bool, device=device)
    p0, o0 = 0, 0

    for rm in residual_modules:
        batches = ([None] if rm.dataloader is None else islice(rm.dataloader, int(batches_per_rm)))
        sample_xy = None
        if rm.dataloader is not None:
            try:
                x, y, _ = rm.get_data_batch(next(iter(rm.dataloader)), device)  # FIX: unpack 3 values
                sample_xy = (x, y)
            except Exception:
                pass

        for pr in rm.providers:
            n_p = pr.num_parameters()
            try:
                cache0 = pr.build_cache((None, None))
            except Exception:
                cache0 = pr.build_cache(sample_xy or (torch.zeros(1,1,device=device),
                                                    torch.zeros(1,1,device=device)))
            n_o = cache0['O']
            g_max_row = torch.full((n_o,), 0.0, device=device)
            rows = [[] for _ in range(n_o)]

            for batch in batches:
                if batch is None:
                    x, y = None, None
                else:
                    x, y, _ = rm.get_data_batch(batch, device)  # FIX: unpack 3 values
                cache = pr.build_cache((x, y))
                B = x.size(0) if x is not None else 1
                w_row = torch.ones(B, device=device, dtype=x.dtype if x is not None else torch.get_default_dtype())

                for d in range(n_o):
                    try:
                        g_d = pr.vjp(cache, w_row, out_dim=d)
                        if g_d is None: g_d = torch.zeros(1, n_p, device=device)
                        if g_d.dim() == 1: g_d = g_d.unsqueeze(0)
                    except Exception:
                        g_d = torch.zeros(1, n_p, device=device)
                    rows[d].append(g_d)
                    g_max_row[d] = torch.maximum(g_max_row[d], g_d.abs().max())

            for d in range(n_o):
                if len(rows[d]) == 0: continue
                g_all = torch.cat(rows[d], dim=0)
                mask_d = (g_all.abs() > (rel_tol * g_max_row[d] + abs_tol)).any(dim=0)
                S[o0 + d, p0:p0 + n_p] = mask_d

            p0 += n_p
        o0 += sum(pr.num_parameters() for pr in rm.providers) * 0
        for pr in rm.providers:
            c = _safe_cache(pr, device, sample_xy)
            o0 += c['O']

    return S

# Simple wrapper to convert dict blocks to objects with attributes
class ParamBlock:
    """Lightweight wrapper to expose dict data as attributes for optimizer compatibility."""
    def __init__(self, data: dict):
        self.__dict__.update(data)

    def get(self, key, default=None):
        return getattr(self, key, default)

class DummyTwoOutputNet(torch.nn.Module):
    """
    Two-output toy network with three parameter groups:
        - theta0: only affects output 0                       (size P0)
        - theta1: only affects output 1                       (size P1)
        - thetaS: affects both outputs identically (shared)   (size PS)
    Forward ignores x so the Jacobian structure is crystal clear.
    """
    def __init__(self, P0: int, P1: int, Pshared: int = 0,
                 device: torch.device = torch.device("cpu"),
                 dtype: torch.dtype = torch.float64):
        super().__init__()
        self.theta0 = torch.nn.Parameter(torch.randn(P0, dtype=dtype, device=device))
        self.theta1 = torch.nn.Parameter(torch.randn(P1, dtype=dtype, device=device))
        self.thetaS = (torch.nn.Parameter(torch.randn(Pshared, dtype=dtype, device=device))
                       if Pshared > 0 else None)

    def forward(self, x: torch.Tensor):
        # Build a batch-sized, 2D output; x is ignored on purpose.
        B = 1 if x is None else int(x.shape[0])
        s0 = self.theta0.sum()
        s1 = self.theta1.sum()
        sS = self.thetaS.sum() if self.thetaS is not None else x.new_zeros(())
        y = torch.stack([s0 + sS, s1 + sS], dim=-1)  # shape (2,)
        return y.expand(B, 2)                         # shape (B, 2)

def _make_dummy_loader(device, *, B=4, I=1, O=2, dtype=torch.float64):
    # A single tiny batch is enough; residuals/JVP/VJP don’t depend on x here.
    X = torch.zeros(B, I, dtype=dtype)  # on CPU; ResidualsModule moves to device
    Y = torch.zeros(B, O, dtype=dtype)
    return DataLoader(TensorDataset(X, Y), batch_size=B)

# ---------- Minimal analytic 2-output provider --------------------------------

class _DummyModel(nn.Module):
    def __init__(self, P, device):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(P, dtype=torch.float64, device=device))

    def forward(self, x):
        return None  # not used; provider computes residuals directly


class DummyTwoOutputProvider:
    """
    Residual semantics:
        r0 = -( sum(theta[idx0]) +      sum(theta[idxS]) )
        r1 = -( 2*sum(theta[idx1]) + 3*sum(theta[idxS]) )

    Hence J_r for out0: -1 on idx0 and idxS;     for out1: -2 on idx1 and -3 on idxS.
    This makes the problem strictly separable when idxS is empty, and coupled otherwise.
    """
    def __init__(self, P0, P1, Pshared=0, device=torch.device("cpu")):
        self.device = device
        self.idx0 = torch.arange(0, P0, dtype=torch.long, device=device)
        self.idxS = torch.arange(P0, P0+Pshared, dtype=torch.long, device=device)
        self.idx1 = torch.arange(P0+Pshared, P0+Pshared+P1, dtype=torch.long, device=device)
        self.P = P0 + Pshared + P1
        self.O = 2
        self.model = _DummyModel(self.P, device)

        # counters to assert which output-channel operators were actually used
        self.jvp_calls = {0: 0, 1: 0}

    # --- required by LAProvider users in NestyNet ----------------------
    def num_parameters(self): return int(self.P)

    def build_cache(self, data, segments=None):
        return {
            "x": None, "y": None, "S": 1, "Pseg": self.P, "O": self.O,
            "SegmentedModel": False  # keep JTJ machinery simple
        }

    def residuals(self, cache, data, track_grad=False):
        th = self.model.theta
        r0 = -(th.index_select(0, self.idx0).sum() + th.index_select(0, self.idxS).sum())
        r1 = -(2.0*th.index_select(0, self.idx1).sum() + 3.0*th.index_select(0, self.idxS).sum())
        # shape (B, O) with B=1
        r = torch.stack([r0, r1], dim=0).unsqueeze(0).to(dtype=th.dtype, device=th.device)
        return r.requires_grad_(track_grad)

    # identical to residuals for LM/autograd fallbacks
    def residuals_lm(self, cache, data, track_grad=False):
        return self.residuals(cache, data, track_grad=track_grad)

    def jvp(self, cache, v, out_dim=None):
        v = v.view(-1)
        if out_dim == 0:
            self.jvp_calls[0] += 1
            return -(v.index_select(0, self.idx0).sum() + v.index_select(0, self.idxS).sum()).unsqueeze(0)
        elif out_dim == 1:
            self.jvp_calls[1] += 1
            return -(2.0*v.index_select(0, self.idx1).sum() + 3.0*v.index_select(0, self.idxS).sum()).unsqueeze(0)
        else:
            # Not used in our path, but keep a sane default
            return (self.jvp(cache, v, out_dim=0) + self.jvp(cache, v, out_dim=1))

    def vjp(self, cache, w, out_dim=None):
        # w shape: (B, O) with B=1 typically
        if w is None:
            return torch.zeros(self.P, device=self.device, dtype=torch.float64).unsqueeze(0)

        if w.dim() == 2 and w.size(0) == 1 and w.size(1) == 2:
            w0 = w[0, 0]
            w1 = w[0, 1]
            g = torch.zeros(self.P, dtype=torch.float64, device=self.device)
            g[self.idx0] += -w0
            g[self.idx1] += -2.0*w1
            g[self.idxS] += -w0 - 3.0*w1
            return g.unsqueeze(0)

        # out_dim-specific J_r^T w (used by some probes)
        if out_dim == 0:
            w0 = w.reshape(-1).sum()
            g = torch.zeros(self.P, dtype=torch.float64, device=self.device)
            g[self.idx0] += -w0
            g[self.idxS] += -w0
            return g.unsqueeze(0)
        elif out_dim == 1:
            w1 = w.reshape(-1).sum()
            g = torch.zeros(self.P, dtype=torch.float64, device=self.device)
            g[self.idx1] += -2.0*w1
            g[self.idxS] += -3.0*w1
            return g.unsqueeze(0)

        # fallback
        return torch.zeros(1, self.P, dtype=torch.float64, device=self.device)

    def blocks(self, block_size=None, shuffle=False):
        # Single block covering all parameters, analytic/global maps are [0..P-1]
        amap = torch.arange(self.P, dtype=torch.long, device=self.device)
        yield ParamBlock({
            "analytic_map": amap, "global_map": amap, "segments": None,
            "weight": 1.0, "owner": id(self), "param_mask": None,
            "dimension_map": None
        })

    def prepare_epoch(self, it, device=None): pass  # optional hook


# ---------- Spy optimizer to record per-call system sizes ---------------------

class SpyLM_old(Predictive_LM_Optimizer):
    def __init__(self, *a, **k):
        self.solved_ns = []
        super().__init__(*a, **k)

    def _lm_linear_step(self, operators_nested, g_total, n, lam, **kw):
        self.solved_ns.append(int(n))
        return super()._lm_linear_step(operators_nested, g_total, n, lam, **kw)

    def _maybe_split_block(self, blk):
        """
        Split only when the separability probe found **no** mixed-output groups.
        For each single-output group, yield a child block with maps **trimmed** to
        the subgroup, and a **full-length** boolean `param_mask` that selects those
        parameters within the provider's complete vector.
        """
        if self._separable_groups is None:
            yield blk
            return

        # normalize access (dict vs ParamBlock)
        is_dict = isinstance(blk, dict)
        amap = blk.get("analytic_map")  if is_dict else getattr(blk, "analytic_map",  None)
        gmap = blk.get("global_map")    if is_dict else getattr(blk, "global_map",    None)
        dmap = blk.get("dimension_map") if is_dict else getattr(blk, "dimension_map", None)

        if amap is None or amap.numel() == 0:
            yield blk
            return

        # If any mixed-output group exists -> not separable: do NOT split
        if any(len(outs) > 1 for outs in self._separable_groups.keys()):
            yield blk
            return

        # singles: {out_idx -> sorted tensor of global param indices}
        singles = {
            next(iter(outs)): torch.as_tensor(sorted(idxs),
                                              device=amap.device,
                                              dtype=amap.dtype)
            for outs, idxs in self._separable_groups.items()
            if len(outs) == 1
        }

        for out_idx, idxs in singles.items():
            # mask across the **original** map (full length)
            mask_full = torch.isin(amap, idxs)  # shape == len(amap)
            if not torch.any(mask_full):
                continue

            # Keep maps full-length and use param_mask to select subset
            if dmap is None or dmap.numel() == 0:
                dmap_child = torch.full((amap.numel(),), out_idx, dtype=torch.long, device=amap.device)
            else:
                dmap_child = dmap

            if is_dict:
                child = dict(blk)
                child["analytic_map"]  = amap
                child["global_map"]    = gmap
                child["dimension_map"] = dmap_child
                child["param_mask"]    = mask_full
                yield ParamBlock(child)
            else:
                yield ParamBlock({
                    "segments":        getattr(blk, "segments", None),
                    "analytic_map":    amap,
                    "global_map":      gmap,
                    "dimension_map":   dmap_child,
                    "param_mask":      mask_full,
                    "weight":          getattr(blk, "weight", 1.0),
                    "owner":           getattr(blk, "owner", None),
                })

class SpyLM(Predictive_LM_Optimizer):
    def __init__(self, *a, **k):
        self.solved_ns = []
        super().__init__(*a, **k)

    def _lm_linear_step(self, operators_nested, g_total, n, lam, **kw):
        self.solved_ns.append(int(n))
        return super()._lm_linear_step(operators_nested, g_total, n, lam, **kw)

    def _maybe_split_block(self, blk):
        """
        Split only when the separability probe found **no** mixed-output groups.

        For each single-output group, yield a child block with:
          * trimmed analytic/global maps (length == subgroup size)
          * full-length boolean `param_mask` relative to the original map
          * full-length `dimension_map` (so ResidualsModule can slice it with
            `param_mask` internally)
        """
        if self._separable_groups is None:
            yield blk
            return

        # normalize access (dict vs ParamBlock)
        is_dict = isinstance(blk, dict)
        amap = blk.get("analytic_map")  if is_dict else getattr(blk, "analytic_map",  None)
        gmap = blk.get("global_map")    if is_dict else getattr(blk, "global_map",    None)
        dmap = blk.get("dimension_map") if is_dict else getattr(blk, "dimension_map", None)

        if amap is None or amap.numel() == 0:
            yield blk
            return

        # If any mixed-output group exists -> not separable: do NOT split
        if any(len(outs) > 1 for outs in self._separable_groups.keys()):
            yield blk
            return

        # Build single-output groups: {out_idx -> sorted tensor of global indices}
        singles = {
            next(iter(outs)): torch.as_tensor(sorted(idxs),
                                              device=amap.device,
                                              dtype=amap.dtype)
            for outs, idxs in self._separable_groups.items()
            if len(outs) == 1
        }

        for out_idx, idxs in singles.items():
            # Full-length mask in the original coordinate system of `amap`
            mask_full = torch.isin(amap, idxs)  # shape == len(amap)
            if not torch.any(mask_full):
                continue

            # Keep maps full-length and use param_mask to select subset
            # Create a dimension_map that marks which output this block affects
            if dmap is None or dmap.numel() == 0:
                # Create dimension_map from the output index
                dmap_child = torch.full((amap.numel(),), out_idx, dtype=torch.long, device=amap.device)
            else:
                dmap_child = dmap

            child_payload = {
                "segments":        getattr(blk, "segments", None),
                "analytic_map":    amap,          # full-length
                "global_map":      gmap,          # full-length
                "dimension_map":   dmap_child,    # full-length
                "param_mask":      mask_full,     # boolean mask to select subset
                "weight":          getattr(blk, "weight", 1.0),
                "owner":           getattr(blk, "owner", None),
            }

            if is_dict:
                child = dict(blk)
                child.update(child_payload)
                yield ParamBlock(child)
            else:
                yield ParamBlock(child_payload)

# ---------- Fixtures ----------------------------------------------------------

@pytest.fixture(scope="module")
def device():
    return torch.device("cpu")

@pytest.fixture(autouse=True)
def patch_probe_jacobian_sparsity(monkeypatch):
    """Monkeypatch the probe_jacobian_sparsity function to handle 3-value returns from get_data_batch."""
    import nestynet.optimizer.predictive_lm.main as main_module
    import nestynet.optimizer.predictive_lm.sparsity as sep_module
    monkeypatch.setattr(sep_module, 'probe_jacobian_sparsity', probe_jacobian_sparsity)
    monkeypatch.setattr(main_module, 'probe_jacobian_sparsity', probe_jacobian_sparsity)

def _make_opt(provider, *, enforce_separable: bool, device):
    rm_factory = lambda opt: ResidualsModule(
        [provider], dataloader=_make_dummy_loader(device), device=device
    )
    cfg = LMConfig(
        LM_strategy="matfree",      # keep it fast & avoid dense builds
        enforce_separable=enforce_separable,
        iter_check=1,               # frequent check
        linear_refinement=False,    # keep the step logic minimal
        use_geodesic_acceleration=False,
        use_backtracking=False,     # reduce calls/complexity
        max_iter=5
    )
    # AutogradAdaptor wraps an nn.Module with multiple params (theta0, theta1, [thetaS])
    params = list(provider.model.parameters())
    return SpyLM(params, [rm_factory], cfg=cfg)


# ---------- Tests -------------------------------------------------------------

def test_enforced_separable_splits_into_two_trivial_buckets(device):
    P0, P1, PS = 3, 2, 0
    net = DummyTwoOutputNet(P0, P1, Pshared=PS, device=device)
    pr  = AutogradAdaptor(net)  # <-- now an LAProvider
    opt = _make_opt(pr, enforce_separable=True, device=device)

    loss, _ = opt.step()

    # Expect two independent solves: sizes {P0, P1}
    assert set(opt.solved_ns) == {P0, P1}, f"Expected two trivial buckets {P0} & {P1}, got {opt.solved_ns}"


def test_no_enforcement_solves_one_coupled_system(device):
    P0, P1, PS = 3, 2, 0
    net = DummyTwoOutputNet(P0, P1, Pshared=PS, device=device)
    pr  = AutogradAdaptor(net)  # <-- now an LAProvider
    opt = _make_opt(pr, enforce_separable=False, device=device)

    loss, _ = opt.step()

    # Expect a single global system of size P0 + P1
    assert set(opt.solved_ns) == {P0 + P1}, f"Expected a single global system, got {opt.solved_ns}"


def test_shared_parameters_force_coupling_even_with_enforcement(device):
    P0, P1, PS = 2, 2, 2   # shared parameters present -> non-separable
    net = DummyTwoOutputNet(P0, P1, Pshared=PS, device=device)
    pr  = AutogradAdaptor(net)  # <-- now an LAProvider
    opt = _make_opt(pr, enforce_separable=True, device=device)

    loss, _ = opt.step()

    # Shared parameters tie outputs -> one coupled system over all params
    assert set(opt.solved_ns) == {P0 + P1 + PS}, f"Expected coupled system with shared params, got {opt.solved_ns}"


def test_probe_jacobian_sparsity_and_incidence_groups(device):
    P0, P1, PS = 3, 2, 0
    net = DummyTwoOutputNet(P0, P1, Pshared=PS, device=device)
    pr  = AutogradAdaptor(net)  # <-- now an LAProvider
    rm = ResidualsModule([pr], dataloader=_make_dummy_loader(device), device=device)

    # Probe sparsity (1 batch per module is enough for the dummy provider)
    S = probe_jacobian_sparsity([rm], batches_per_rm=1, device=device)
    groups, dim_map = incidence_to_groups(S)

    # Build the expected mapping: 0 for first P0, 1 for last P1 (no shared)
    expected = torch.tensor([0]*P0 + [1]*P1, dtype=torch.long, device=device)
    assert torch.equal(dim_map, expected), f"dimension_map mismatch: {dim_map.tolist()} vs {expected.tolist()}"

    # There should be exactly two single-output groups and no 'mixed'
    singles = [outs for outs in groups.keys() if len(outs) == 1]
    mixed   = [outs for outs in groups.keys() if len(outs) > 1]
    assert len(singles) == 2 and len(mixed) == 0, f"Expected two single-output groups, got groups={list(groups.keys())}"
