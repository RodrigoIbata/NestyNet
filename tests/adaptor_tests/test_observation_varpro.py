# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for windowed variable projection (WindowedVarProProvider)."""

import math

import torch

import nestynet
from nestynet.adaptors import (
    ExpLink,
    GaussianFamily,
    IdentityResponse,
    OutputLinkAdaptor,
    PoissonFamily,
    SegmentedAdaptor,
    WindowedVarProProvider,
    assert_residual_linearization,
    binning_response,
)

torch.set_default_dtype(torch.float64)


def _mk_segmented(*, num_segments=5, scale=0.3, seed=0):
    torch.manual_seed(seed)
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=scale,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=1,
        Nx_size=1,
    )
    seg = SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))
    return model, seg


def _mk_gap_binning(q_nodes=120, n_cells=15, gap=(0.4, 0.6)):
    nodes = ((torch.arange(q_nodes) + 0.5) / q_nodes).unsqueeze(-1)
    cell = torch.div(nodes[:, 0] * n_cells, 1, rounding_mode="floor").long().clamp_max(n_cells - 1)
    weights = torch.full((q_nodes,), float(n_cells) / q_nodes)
    completeness = torch.ones(q_nodes)
    completeness[(nodes[:, 0] >= gap[0]) & (nodes[:, 0] < gap[1])] = 0.0
    op, _ = binning_response(cell, n_cells, node_weights=weights, completeness=completeness, drop_empty=True)
    return nodes, op, completeness


def _atoms(seg, nodes):
    """Unit-amplitude atom columns Phi (Q, m) via amplitude-unit jvps."""
    from nestynet.adaptors.observation_growth import _leaf_segmented, _segment_column_maps

    maps = _segment_column_maps(_leaf_segmented(seg))
    cols = torch.cat([maps[s]["ostp_amp"] for s in sorted(maps.keys())])
    cache = seg.build_cache((nodes, torch.zeros(nodes.shape[0], 1), None))
    P = seg.num_parameters()
    phis = []
    for c in cols:
        e = torch.zeros(P)
        e[int(c)] = 1.0
        phis.append(-seg.jvp(cache, e).reshape(-1))
    return torch.stack(phis, dim=1)


# ---------------------------------------------------------------------------
# inner solve
# ---------------------------------------------------------------------------

def test_inner_solve_matches_augmented_lstsq():
    _, seg = _mk_segmented(num_segments=5, seed=40)
    nodes, op, _ = _mk_gap_binning()
    g = torch.Generator().manual_seed(41)
    sigma = 0.02 + 0.01 * torch.rand(op.num_rows, 1, generator=g)
    y = op.matvec(torch.sin(math.pi * nodes)) + sigma * torch.randn(op.num_rows, 1, generator=g)

    m = 5  # one amplitude per segment (W=1)
    p_prec = 0.5 + torch.rand(m, generator=g)
    a0 = torch.randn(m, generator=g)

    prov = WindowedVarProProvider(
        seg,
        operator=op,
        family=GaussianFamily(sigma),
        y=y,
        x_latent=nodes,
        amp_prior_precision=p_prec,
        amp_prior_mean=a0,
    )
    cache = prov.build_cache(None)
    a_star = cache["varpro_a"]

    # independent reference: augmented least squares [D; sqrt(P)] a = [r_y; sqrt(P) a0]
    D = cache["varpro_D"]
    r_y = GaussianFamily(sigma).residuals(y, torch.zeros_like(y)).reshape(-1)
    aug_A = torch.cat([D, torch.diag(p_prec.sqrt())], dim=0)
    aug_b = torch.cat([r_y, p_prec.sqrt() * a0])
    a_ref = torch.linalg.lstsq(aug_A, aug_b.unsqueeze(-1)).solution.reshape(-1)
    assert torch.allclose(a_star, a_ref, rtol=1e-8)

    # the cached residual is the model residual at the written amplitudes
    with torch.no_grad():
        f = seg.model(nodes)
    r_direct = GaussianFamily(sigma).residuals(y, op.matvec(f))
    assert torch.allclose(cache["r"], r_direct, atol=1e-10)

    # a_star minimizes the amplitude objective: any perturbation increases it
    def obj(a):
        r = r_y - D @ a
        return float((r * r).sum() + (p_prec * (a - a0) ** 2).sum())

    base = obj(a_star)
    for k in range(3):
        d = torch.randn(m, generator=g)
        assert obj(a_star + 1e-3 * d) > base and obj(a_star - 1e-3 * d) > base


def test_identity_window_is_weighted_varpro():
    _, seg = _mk_segmented(num_segments=4, seed=42)
    q = 48
    nodes = ((torch.arange(q) + 0.5) / q).unsqueeze(-1)
    sigma = 0.05
    y = torch.sin(math.pi * nodes) + sigma * torch.randn(q, 1, generator=torch.Generator().manual_seed(43))

    prov = WindowedVarProProvider(
        seg,
        operator=IdentityResponse(q),
        family=GaussianFamily(sigma),
        y=y,
        x_latent=nodes,
        amp_prior_precision=1e-10,
    )
    cache = prov.build_cache(None)

    # the hinge basis is nearly collinear, so coefficient vectors are not
    # comparable across solvers; the *projection* is what VarPro eliminates,
    # and it must match the unwindowed weighted least-squares optimum
    Phi = _atoms(seg, nodes)
    a_ref = torch.linalg.lstsq(Phi / sigma, (y / sigma).reshape(-1, 1)).solution.reshape(-1)
    dev_ref = float(((y.reshape(-1) - Phi @ a_ref) / sigma).pow(2).sum())
    dev_var = float(prov.deviance(cache))
    # on this deliberately sloppy basis (near-collinear gentle hinges,
    # ||a|| ~ 1e3) even the 1e-10 prior plus solve jitter costs a small
    # regularization penalty relative to the unregularized lstsq optimum
    assert dev_var <= dev_ref * (1.0 + 1e-3), f"{dev_var} vs {dev_ref}"


def test_rejects_nonlinear_chains_and_families():
    _, seg = _mk_segmented(num_segments=4, seed=44)
    q = 16
    x = torch.linspace(0.0, 1.0, q).unsqueeze(-1)
    try:
        WindowedVarProProvider(
            seg, operator=IdentityResponse(q), family=PoissonFamily(), y=torch.ones(q, 1), x_latent=x
        )
    except NotImplementedError:
        pass
    else:
        raise AssertionError("expected NotImplementedError for a Poisson family")
    linked = OutputLinkAdaptor(seg, ExpLink())
    try:
        WindowedVarProProvider(
            linked, operator=IdentityResponse(q), family=GaussianFamily(), y=torch.ones(q, 1), x_latent=x
        )
    except NotImplementedError:
        pass
    else:
        raise AssertionError("expected NotImplementedError for a linked chain")


# ---------------------------------------------------------------------------
# the Golub--Pereyra linearization, refereed by the audit
# ---------------------------------------------------------------------------

def test_linearization_audit_windowed_varpro():
    _, seg = _mk_segmented(num_segments=5, seed=45)
    nodes, op, _ = _mk_gap_binning(q_nodes=96, n_cells=12)
    g = torch.Generator().manual_seed(46)
    sigma = 0.05 + 0.02 * torch.rand(op.num_rows, 1, generator=g)
    y = op.matvec(torch.sin(math.pi * nodes) + 0.3 * nodes) + sigma * torch.randn(
        op.num_rows, 1, generator=g
    )

    # amp prior 1e-4 keeps the normal matrix well enough conditioned for the
    # finite-difference reference to be trustworthy; at 1e-6 (kappa ~ 1e10)
    # the FD of the amplitude solve is dominated by roundoff amplified
    # through the near-null subspace, not by linearization error
    prov = WindowedVarProProvider(
        seg,
        operator=op,
        family=GaussianFamily(sigma),
        y=y,
        x_latent=nodes,
        amp_prior_precision=1e-4,
    )
    assert_residual_linearization(
        prov,
        cache_factory=lambda: prov.build_cache(None),
    )


def test_amplitude_columns_are_dead():
    _, seg = _mk_segmented(num_segments=4, seed=47)
    nodes, op, _ = _mk_gap_binning(q_nodes=80, n_cells=10)
    y = op.matvec(torch.sin(math.pi * nodes))
    prov = WindowedVarProProvider(
        seg, operator=op, family=GaussianFamily(0.1), y=y, x_latent=nodes, amp_prior_precision=1e-8
    )
    cache = prov.build_cache(None)
    for c in prov._amp_ostp:
        e = torch.zeros(prov.num_parameters())
        e[int(c)] = 1.0
        assert float(prov.jvp(cache, e).abs().max()) == 0.0
    w = torch.randn(op.num_rows, 1, generator=torch.Generator().manual_seed(48))
    vj = prov.vjp(cache, w)
    assert float(vj[prov._amp_ostp].abs().max()) == 0.0
    assert float(vj.abs().max()) > 0.0


# ---------------------------------------------------------------------------
# end-to-end: LM on the reduced problem through a completeness gap
# ---------------------------------------------------------------------------

def test_windowed_varpro_fit_reaches_noise_floor():
    torch.manual_seed(49)
    model, seg = _mk_segmented(num_segments=6, seed=49)
    nodes, op, completeness = _mk_gap_binning(q_nodes=120, n_cells=15)

    truth = torch.sin(math.pi * nodes) + 0.3 * nodes
    noise = 1e-2
    y = op.matvec(truth) + noise * torch.randn(op.num_rows, 1, generator=torch.Generator().manual_seed(50))

    prov = WindowedVarProProvider(
        seg,
        operator=op,
        family=GaussianFamily(noise),
        y=y,
        x_latent=nodes,
        amp_prior_precision=1e-8,
    )

    def factory(_):
        return nestynet.optimizer.ResidualsModule([prov], dataloader=None, device=torch.device("cpu"))

    cfg = nestynet.optimizer.LMConfig(LM_strategy="direct_solve", max_iter=50)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(model.parameters(), [factory], cfg=cfg)
    for _ in range(50):
        opt.step()
        if opt.state.get("halt"):
            break

    dev_dof = float(prov.deviance()) / int(op.num_rows)
    assert dev_dof < 3.0, f"windowed VarPro fit did not reach the noise floor: dev/dof={dev_dof:.3g}"

    with torch.no_grad():
        f_hat = model(nodes)
    covered = completeness > 0
    rel = float(
        torch.linalg.vector_norm(f_hat[covered] - truth[covered])
        / torch.linalg.vector_norm(truth[covered])
    )
    assert rel < 0.05, f"latent recovery on covered region too poor: rel L2 = {rel:.3g}"
