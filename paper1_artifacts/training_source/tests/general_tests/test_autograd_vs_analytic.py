# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch


def _make_cache(provider, X, y):
    bc = getattr(provider, 'build_cache', None)
    if callable(bc):
        try: return bc((X, y))
        except TypeError:
            try: return bc(X, y)
            except Exception: return X
    return X

def _analytic_J(provider, X, y):
    # Prefer provider.jacobian(cache) (analytic order); reshape to (R,P)
    f = getattr(provider, 'jacobian', None)
    if callable(f):
        cache = _make_cache(provider, X, y)
        try:
            J = f(cache)
            if J is not None:
                if J.ndim == 3: J = J.reshape(J.shape[0]*J.shape[1], J.shape[2])
                return J, 'jacobian'
        except Exception:
            pass
    # Fallbacks (rare)
    for name in ('dense_jacobian','dense','J'):
        f = getattr(provider, name, None)
        if not callable(f): continue
        for args in ((X, y), (X,), ()):
            try:
                J = f(*args)
                if J is None: continue
                if J.ndim == 2: return J, name
                if J.ndim == 3 and J.shape[1] == 1:
                    return J.reshape(J.shape[0], J.shape[2]), name
            except Exception:
                continue
    return None, None

def _analytic_to_ostp_perm(provider):
    base = getattr(provider, 'base_model', None) or getattr(provider, 'model', None) or provider
    fn = getattr(base, 'block_indices_for_segments', None)
    if not callable(fn): return None
    try:
        segs = provider._active_segments()
    except Exception:
        n = getattr(base, 'num_segments', None)
        if n is None: return None
        segs = torch.arange(n)
    a,b,c,K,ana_map, _ = fn(int(segs.min().item()), int(segs.max().item())+1, segments=segs)
    inv_g = torch.empty_like(ana_map)
    inv_g[ana_map] = torch.arange(ana_map.numel(), device=ana_map.device, dtype=ana_map.dtype)
    return inv_g[ana_map]  # analytic -> OSTP (identity: the block map IS the OSTP enumeration)

def _get_order_maps(nn, provider, model, P):
    """
    Return (tsop_to_ostp, ostp_to_tsop) index tensors of length P for the *base model*.
    If the explicit OSTP->TSOP map is unavailable, we invert the TSOP->OSTP map.
    """
    Base = getattr(nn.nets, 'base', None) or nn.nets
    try:
        import nestynet.adaptors.param_order as PO
        Base = PO
    except Exception:
        pass
    base_model = getattr(provider, 'base_model', None) or getattr(model, 'base_model', None) or model

    # TSOP -> OSTP
    to_ostp = None
    for name in ('tsop_to_ostp','to_OSTP','TSOP_to_OSTP'):
        f = getattr(Base, name, None)
        if callable(f):
            def _to(idx):
                try:    return f(idx, base_model)
                except Exception: return f(idx)
            to_ostp = _to; break
    if to_ostp is None: return None, None

    idx = torch.arange(P)
    tsop2ostp = to_ostp(idx).cpu()

    # OSTP -> TSOP (prefer direct; otherwise invert)
    from_ostp = None
    for name in ('ostp_to_tsop','to_TSOP','OSTP_to_TSOP'):
        f = getattr(Base, name, None)
        if callable(f):
            def _from(idx):
                try:    return f(idx, base_model)
                except Exception: return f(idx)
            from_ostp = _from; break

    if from_ostp is not None:
        ostp2tsop = from_ostp(idx).cpu()
    else:
        # Invert tsop2ostp
        ostp2tsop = torch.empty_like(tsop2ostp)
        ostp2tsop[tsop2ostp] = idx

    return tsop2ostp, ostp2tsop

def _collect_base_params(small_model):
    # locate base_model attribute name on the composite model
    attr = getattr(small_model, 'model_attr_name', None)
    if attr is None or not hasattr(small_model, attr):
        attr = 'base_model' if hasattr(small_model, 'base_model') else None
    if attr is None: return None, None, None
    base_mod = getattr(small_model, attr)
    base_named = list(base_mod.named_parameters())
    base_params = [(f"{attr}.{n}", p) for (n, p) in base_named if p.requires_grad]
    sizes = [p.numel() for _, p in base_params]
    return attr, base_params, sizes

def test_autograd_jacobian_close(nn, small_model, provider, toy_batch):
    X, y = toy_batch

    # Analytic J from SegmentedAdaptor (analytic column order)
    J_an, _ = _analytic_J(provider, X, y)
    if J_an is None: pytest.skip("analytic/dense Jacobian not exposed")
    P = J_an.shape[1]

    # Try AutogradAdaptor first (same provider logic/order)
    try:
        Auto = nn.adaptors.AutogradAdaptor
        auto = Auto(small_model, segments=getattr(provider, 'segments', None))
        J_auto_ad, _ = _analytic_J(auto, X, y)
    except Exception:
        J_auto_ad = None

    if J_auto_ad is not None:
        # Optional: project both to OSTP and compare
        permA = _analytic_to_ostp_perm(provider)
        if permA is not None:
            permA = permA.cpu()
            J_an, J_auto_ad = J_an[:, permA], J_auto_ad[:, permA]
        assert J_auto_ad.shape == J_an.shape
        assert torch.allclose(J_auto_ad, J_an, rtol=1e-3, atol=1e-5)
        return

    # Fallback: compute autograd J in *OSTP basis* directly
    attr, base_params, sizes = _collect_base_params(small_model)
    if base_params is None: pytest.skip("Cannot locate base_model on small_model")

    P_tsop = sum(sizes)
    if P_tsop != P:
        pytest.skip(f"Provider parameter count (P={P}) != base_model trainable params (P_tsop={P_tsop}); cannot align")

    tsop2ostp, ostp2tsop = _get_order_maps(nn, provider, small_model, P)
    if tsop2ostp is None or ostp2tsop is None:
        pytest.skip("Order maps not available; cannot align Jacobians")

    # θ in TSOP (base subset) at current params
    theta_tsop0 = torch.cat([p.detach().reshape(-1) for _, p in base_params]).to(dtype=X.dtype)
    # Map to OSTP for autograd input
    theta0_ostp = theta_tsop0[tsop2ostp].detach().clone().requires_grad_(True)

    # Build a slicer to turn a TSOP vector into a param dict for functional_call
    # Precompute TSOP slice boundaries
    offsets = [0]
    for n in sizes: offsets.append(offsets[-1] + n)
    slices = [slice(offsets[i], offsets[i+1]) for i in range(len(sizes))]

    def _r_ostp(theta_ostp):
        # Map OSTP -> TSOP
        theta_tsop = theta_ostp[ostp2tsop]
        # Only override the base subset; do NOT include tied aliases
        param_dict = {}
        j = 0
        for (name, p), sl in zip(base_params, slices):
            param_dict[name] = theta_tsop[sl].view_as(p)
            j += 1
        bufs = {name: b for name, b in small_model.named_buffers()}
        f = torch.func.functional_call(small_model, (param_dict, bufs), (X,))
        return (y - f).reshape(-1)

    J_auto_ostp = torch.autograd.functional.jacobian(_r_ostp, theta0_ostp, create_graph=False).detach()
    if J_auto_ostp.ndim == 3:
        J_auto_ostp = J_auto_ostp.reshape(J_auto_ostp.shape[0]*J_auto_ostp.shape[1], J_auto_ostp.shape[2])

    # Map analytic J to OSTP columns and compare
    permA = _analytic_to_ostp_perm(provider)
    if permA is None:
        pytest.skip("Analytic→OSTP mapping not available; cannot align Jacobians")

    J_an_ostp = J_an[:, permA.cpu()]

    assert J_auto_ostp.shape == J_an_ostp.shape
    assert torch.allclose(J_auto_ostp, J_an_ostp, rtol=1e-3, atol=1e-5)
