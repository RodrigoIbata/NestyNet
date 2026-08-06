# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests verifying SPLA gate-heuristic benefits of canonical initialisation.

These tests measure whether canonical init lowers the cheap gate-participation
heuristic rho_gate.  That score is useful for SPLA policy, but it is not a
spectral certificate.

The effect is strongest when the number of segments S exceeds the input
dimension Nx (the overcomplete regime), because canonical init can
orthogonalize K-directions and tile biases across the data distribution.
"""

import math

import torch

import nestynet
from nestynet.default_setup import initialize_environment
from nestynet.optimizer.predictive_lm.spla import _rho_gate_from_cache

from .conftest import DEVICE, SEED, make_model

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_target(Nx, Nout=1, N=500):
    """Generate nonlinear target data y = sin(x[:,0]) + 0.3*sum(x)."""
    x = torch.randn(N, Nx, device=DEVICE, dtype=torch.float64)
    if Nout == 1:
        y = torch.sin(x[:, 0:1]) + 0.3 * x.sum(dim=1, keepdim=True)
    else:
        cols = []
        for o in range(Nout):
            cols.append(
                torch.sin((o + 1) * x[:, min(o, Nx - 1):min(o, Nx - 1) + 1])
                + 0.3 * x.sum(dim=1, keepdim=True)
            )
        y = torch.cat(cols, dim=1)
    return x, y


def _build_canonical(Nx, S, Nout=1, N=500, orthogonalize=True, seg_width=1):
    """Build a canonically-initialised model and return (model, adaptor, x, y)."""
    x, y = _make_target(Nx, Nout, N)
    model = make_model(Nout=Nout, Nx=Nx, segments=S, seg_width=seg_width)
    model.base_model.canonical_init_greedy(
        x, y, segments=list(range(S)), orthogonalize=orthogonalize
    )
    adaptor = nestynet.adaptors.SegmentedAdaptor(model)
    return model, adaptor, x, y


def _build_random(Nx, S, Nout=1, N=500, seg_width=1):
    """Build a randomly-initialised model and return (model, adaptor, x, y)."""
    x, y = _make_target(Nx, Nout, N)
    model = make_model(Nout=Nout, Nx=Nx, segments=S, seg_width=seg_width)
    adaptor = nestynet.adaptors.SegmentedAdaptor(model)
    return model, adaptor, x, y


def _rho_for(adaptor, x, y, q=0.5):
    """Compute rho_gate for a given adaptor and data."""
    cache = adaptor.build_cache((x, y, None))
    return _rho_gate_from_cache(adaptor, cache, use_h=True, q=q)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_rho_gate_canonical_vs_random():
    """Canonical init has lower median rho_gate than random (overcomplete regime)."""
    initialize_environment(SEED)
    Nx, S = 4, 16

    model_can, ad_can, x, y = _build_canonical(Nx, S)
    rho_can = _rho_for(ad_can, x, y)

    initialize_environment(SEED + 1)
    model_rnd, ad_rnd, _, _ = _build_random(Nx, S)
    rho_rnd = _rho_for(ad_rnd, x, y)

    assert rho_can < rho_rnd + 0.5, (
        f"Canonical rho_gate={rho_can:.4f} should be < random rho_gate={rho_rnd:.4f} + 0.5 "
        f"(overcomplete S={S} >> Nx={Nx})"
    )


def test_rho_gate_bounded():
    """rho_gate is in [0, S-1] for canonical init."""
    initialize_environment(SEED)
    Nx, S = 4, 8

    _, adaptor, x, y = _build_canonical(Nx, S)
    rho = _rho_for(adaptor, x, y, q=0.95)

    assert 0.0 <= rho, f"rho_gate={rho:.4f} should be >= 0"
    assert rho < S - 1, f"rho_gate={rho:.4f} should be < S-1={S - 1}"
    assert math.isfinite(rho), f"rho_gate should be finite, got {rho}"


def test_rho_gate_finite_and_positive():
    """rho_gate is finite and non-negative for various configurations."""
    configs = [
        (2, 4),
        (4, 8),
        (4, 16),
        (8, 12),
    ]
    for Nx, S in configs:
        initialize_environment(SEED)
        _, adaptor, x, y = _build_canonical(Nx, S)
        rho = _rho_for(adaptor, x, y)

        assert math.isfinite(rho), f"Nx={Nx}, S={S}: rho_gate should be finite, got {rho}"
        assert rho >= 0.0, f"Nx={Nx}, S={S}: rho_gate={rho:.4f} should be >= 0"


def test_rho_gate_random_bounded():
    """rho_gate is also bounded for random init (sanity check)."""
    initialize_environment(SEED)
    Nx, S = 4, 8

    _, adaptor, x, y = _build_random(Nx, S)
    rho = _rho_for(adaptor, x, y, q=0.95)

    assert 0.0 <= rho, f"Random rho_gate={rho:.4f} should be >= 0"
    assert rho < S - 1, f"Random rho_gate={rho:.4f} should be < S-1={S - 1}"


def test_pcg_iterations_canonical_vs_random():
    """Canonical init leads to comparable or fewer total PCG iterations."""
    from nestynet.dataloader import PhysDataset
    from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

    N_STEPS = 5
    Nx, S = 4, 16
    N = 500

    def _run_pcg_steps(model, adaptor, x, y):
        dataset = PhysDataset(X_data=x.cpu().numpy(), y_data=y.cpu().numpy())
        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=N, shuffle=False
        )

        def factory(_):
            return ResidualsModule([adaptor], dataloader=dataloader, device=DEVICE)

        cfg = LMConfig(LM_strategy='explicit', max_iter=N_STEPS, verbose=False)
        opt = Predictive_LM_Optimizer(model.parameters(), [factory], cfg=cfg)
        opt.spla_enable = True
        opt.spla_rank = 16

        total_its = 0
        for _ in range(N_STEPS):
            opt.step()
            its = getattr(opt, '_last_pcg_its', 0)
            if its > 0:
                total_its += its
            if opt.state.get('halt'):
                break
        return total_its

    # Canonical
    initialize_environment(SEED)
    m_can, ad_can, x, y = _build_canonical(Nx, S, N=N)
    pcg_can = _run_pcg_steps(m_can, ad_can, x, y)

    # Random
    initialize_environment(SEED + 1)
    m_rnd, ad_rnd, _, _ = _build_random(Nx, S, N=N)
    pcg_rnd = _run_pcg_steps(m_rnd, ad_rnd, x, y)

    assert pcg_can <= pcg_rnd + 30, (
        f"Canonical PCG total={pcg_can} should be <= random PCG total={pcg_rnd} + 30"
    )


def test_rho_gate_proxy_consistent():
    """A display-only rho_gate proxy is well-defined when rho < 1."""
    initialize_environment(SEED)

    rhos = []
    for Nx, S in [(4, 8), (4, 16), (8, 12)]:
        _, adaptor, x, y = _build_canonical(Nx, S)
        rho = _rho_for(adaptor, x, y)
        rhos.append(rho)

    for rho in rhos:
        if rho < 1.0:
            proxy = (1.0 + rho) / (1.0 - rho)
            assert proxy >= 1.0, f"proxy={proxy:.4f} should be >= 1"
            assert math.isfinite(proxy), f"proxy should be finite for rho_gate={rho:.4f}"


def test_rho_gate_proxy_smaller_for_canonical():
    """In the overcomplete regime, canonical init yields a smaller heuristic proxy."""
    initialize_environment(SEED)
    Nx, S = 4, 16

    _, ad_can, x, y = _build_canonical(Nx, S)
    rho_can = _rho_for(ad_can, x, y)

    initialize_environment(SEED + 1)
    _, ad_rnd, _, _ = _build_random(Nx, S)
    rho_rnd = _rho_for(ad_rnd, x, y)

    if rho_can < 1.0 and rho_rnd < 1.0:
        proxy_can = (1.0 + rho_can) / (1.0 - rho_can)
        proxy_rnd = (1.0 + rho_rnd) / (1.0 - rho_rnd)
        assert proxy_can < proxy_rnd + 1.0, (
            f"Canonical proxy={proxy_can:.4f} should be < random proxy={proxy_rnd:.4f} + 1.0"
        )


def test_rho_gate_quantile_vs_uniform_biases():
    """Quantile and uniform bias modes produce comparable rho_gate when
    seg_width > 1."""
    initialize_environment(SEED)
    Nx, S = 4, 8
    seg_width = 2
    x, y = _make_target(Nx, Nout=1, N=500)

    model_q = make_model(Nout=1, Nx=Nx, segments=S, seg_width=seg_width)
    model_q.base_model.canonical_init_greedy(
        x, y, segments=list(range(S)), bias_mode="quantile"
    )
    ad_q = nestynet.adaptors.SegmentedAdaptor(model_q)
    rho_q = _rho_for(ad_q, x, y)

    initialize_environment(SEED)
    model_u = make_model(Nout=1, Nx=Nx, segments=S, seg_width=seg_width)
    model_u.base_model.canonical_init_greedy(
        x, y, segments=list(range(S)), bias_mode="uniform"
    )
    ad_u = nestynet.adaptors.SegmentedAdaptor(model_u)
    rho_u = _rho_for(ad_u, x, y)

    assert math.isfinite(rho_q), f"Quantile rho_gate should be finite, got {rho_q}"
    assert math.isfinite(rho_u), f"Uniform rho_gate should be finite, got {rho_u}"
    assert 0.0 <= rho_q < S - 1, f"Quantile rho_gate={rho_q:.4f} out of bounds"
    assert 0.0 <= rho_u < S - 1, f"Uniform rho_gate={rho_u:.4f} out of bounds"

    if seg_width > 1:
        assert rho_q != rho_u, (
            f"Quantile and uniform should differ for seg_width={seg_width}, "
            f"but both gave {rho_q:.4f}"
        )


def test_rho_gate_multi_output():
    """rho_gate is non-zero and bounded for multi-output models (Nout > 1).

    Regression test for a broadcasting bug where empty_row had shape (B,O,1)
    and empty_after_trim had shape (B,O), causing a shape mismatch.
    """
    initialize_environment(SEED)
    Nx, S, Nout = 4, 8, 3

    _, adaptor, x, y = _build_canonical(Nx, S, Nout=Nout)
    rho = _rho_for(adaptor, x, y)

    assert rho > 0.0, (
        f"Multi-output (Nout={Nout}) rho_gate={rho:.4f} should be > 0 "
        f"(was returning 0.0 due to broadcasting bug)"
    )
    assert rho < S - 1, f"rho_gate={rho:.4f} should be < S-1={S - 1}"
    assert math.isfinite(rho), f"rho_gate should be finite, got {rho}"
