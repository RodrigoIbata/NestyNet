# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for the ambiguity diagnostics (d_obs, ambiguity modes, envelope)."""

import math

import torch

import nestynet
from nestynet.adaptors import (
    ExpLink,
    GaussianFamily,
    IdentityResponse,
    ObservationModelProvider,
    OutputLinkAdaptor,
    PoissonFamily,
    SegmentedAdaptor,
    ambiguity_modes,
    ambiguity_report,
    binning_response,
    effective_dimension,
    latent_envelope,
    mask_response,
    observed_information,
)
from nestynet.adaptors.observation_growth import _leaf_segmented, _segment_column_maps

torch.set_default_dtype(torch.float64)


def _mk_segmented(*, Nx=1, O=1, num_segments=3, scale=0.3, seed=0):
    torch.manual_seed(seed)
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=scale,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=O,
        Nx_size=Nx,
    )
    seg = SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))
    return model, seg


def _plant_hinge(base, s, *, k, b):
    O, W, Nx = int(base.Nout_size), int(base.seg_width), int(base.Nx_size)
    base.K_pieces_fixed[s].view(O, Nx, W).fill_(k)
    base.b_pieces_fixed[s].view(O, W).fill_(b)
    base.a_pieces_fixed[s].view(O, W).fill_(1.0)
    base._refresh_parameters_from_fixed()


def _planted_mask_provider(q=64, keep_below=0.5):
    """Two visible hinges and one dead-zone hinge behind a hard mask.

    The data are the planted model's own predictions, so the planted state is
    the exact optimum (residual identically zero) -- the regime in which the
    perturbation envelope is meaningful.
    """
    model, seg = _mk_segmented(num_segments=3, seed=30)
    base = model.base_model
    _plant_hinge(base, 0, k=6.0, b=-1.2)
    _plant_hinge(base, 1, k=6.0, b=-2.1)
    _plant_hinge(base, 2, k=40.0, b=-32.0)  # lives at x ~ 0.8, unobserved

    x = ((torch.arange(q) + 0.5) / q).unsqueeze(-1)
    keep = torch.nonzero(x[:, 0] < keep_below).flatten()
    op = mask_response(keep, num_cols=q)
    probe = ObservationModelProvider(
        seg, operator=op, family=GaussianFamily(0.1), y=torch.zeros(keep.numel(), 1), x_latent=x
    )
    y = probe.forward()
    prov = ObservationModelProvider(seg, operator=op, family=GaussianFamily(0.1), y=y, x_latent=x)
    return model, prov, x


def test_effective_dimension_identity_and_window_ordering():
    # full-window reference on the same latent model
    model, seg = _mk_segmented(num_segments=3, seed=31)
    q = 64
    x = ((torch.arange(q) + 0.5) / q).unsqueeze(-1)
    y = torch.zeros(q, 1)
    prov_full = ObservationModelProvider(
        seg, operator=IdentityResponse(q), family=GaussianFamily(0.1), y=y, x_latent=x
    )
    alpha = 1e-3
    H = observed_information(prov_full)
    p = int(H.shape[0])

    # exact complement identity: d_obs + tr[P (H+P)^{-1}] == n_params
    d_obs = effective_dimension(prov_full, alpha, H=H)
    comp = float(torch.linalg.solve(H + alpha * torch.eye(p), alpha * torch.eye(p)).trace())
    assert abs(d_obs + comp - p) < 1e-9

    # masking the window can only lose information
    keep = torch.nonzero(x[:, 0] < 0.5).flatten()
    prov_masked = ObservationModelProvider(
        seg,
        operator=mask_response(keep, num_cols=q),
        family=GaussianFamily(0.1),
        y=torch.zeros(keep.numel(), 1),
        x_latent=x,
    )
    d_masked = effective_dimension(prov_masked, alpha)
    assert d_masked < d_obs

    # prior forms agree: scalar, diagonal, dense
    d_diag = effective_dimension(prov_full, torch.full((p,), alpha), H=H)
    d_dense = effective_dimension(prov_full, alpha * torch.eye(p), H=H)
    # the three whitening paths differ in ulps before the eigh; with H
    # spanning ~12 decades a few nanodims of roundoff are expected
    assert abs(d_obs - d_diag) < 1e-6 and abs(d_obs - d_dense) < 1e-6


def test_ambiguity_modes_concentrate_on_dead_segment():
    _, prov, _ = _planted_mask_provider()
    report = ambiguity_modes(prov, 1e-4)
    evals, modes = report["eigenvalues"], report["modes"]
    assert torch.all(evals[:-1] <= evals[1:])  # ascending

    maps = _segment_column_maps(_leaf_segmented(prov.provider))
    dead_cols = maps[2]["ostp_all"]
    n_dead = int(dead_cols.numel())

    # the bottom modes (least data-informed) live on the dead segment's columns
    for i in range(n_dead):
        v = modes[:, i]
        frac = float(v[dead_cols].pow(2).sum() / v.pow(2).sum())
        assert frac > 0.95, f"mode {i} not concentrated on the dead segment: {frac:.3f}"
    # and the informed modes are not
    v_top = modes[:, -1]
    assert float(v_top[dead_cols].pow(2).sum() / v_top.pow(2).sum()) < 0.05

    # the dead modes carry essentially no observed information
    assert float(evals[n_dead - 1]) < 1e-6 * float(evals[-1])


def test_latent_envelope_wide_in_dead_zone_and_restores_state():
    model, prov, x = _planted_mask_provider()
    theta_before = torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()

    out = latent_envelope(prov, 1e-4, n_modes=3, deviance_budget=1.0, max_scale=5.0)
    env = out["envelope"].reshape(-1)

    observed = x[:, 0] < 0.5
    dead = x[:, 0] > 0.7
    width_obs = float(env[observed].mean())
    width_dead = float(env[dead].mean())
    assert width_dead > 10.0 * max(width_obs, 1e-12), (
        f"envelope not wider in the dead zone: observed {width_obs:.3e}, dead {width_dead:.3e}"
    )
    # the null modes hit the cap: unconstrained by data
    assert any(out["capped"])
    # every probe respects the observed deviance budget (with the 5% slack),
    # capped or not -- a linearly-null mode may be nonlinearly visible
    for dv in out["deviance_increases"]:
        assert float(dv) <= 1.06

    theta_after = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    assert torch.equal(theta_before, theta_after), "envelope did not restore parameters"


def test_ambiguity_report_poisson_chain():
    torch.manual_seed(32)
    model, seg = _mk_segmented(num_segments=4, seed=32)
    q_nodes, n_cells = 96, 12
    nodes = ((torch.arange(q_nodes) + 0.5) / q_nodes).unsqueeze(-1)
    cell = torch.div(nodes[:, 0] * n_cells, 1, rounding_mode="floor").long().clamp_max(n_cells - 1)
    weights = torch.full((q_nodes,), float(n_cells) / q_nodes)
    op, _ = binning_response(cell, n_cells, node_weights=weights, drop_empty=True)
    op = op.scaled(50.0)

    counts = torch.poisson(op.matvec(torch.exp(0.5 + torch.sin(math.pi * nodes))))
    prov = ObservationModelProvider(
        OutputLinkAdaptor(seg, ExpLink()),
        operator=op,
        family=PoissonFamily(),
        y=counts,
        x_latent=nodes,
    )
    theta_before = torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()

    report = ambiguity_report(prov, 1e-3, n_modes=3, deviance_budget=1.0, max_scale=2.0)
    p = report["n_params"]
    assert 0.0 < report["d_obs"] <= p
    assert torch.isfinite(report["envelope"]).all()
    assert torch.isfinite(report["eigenvalues"]).all()
    # nonlinear chain: the backtracked probes still respect the budget
    for dv, cap in zip(report["deviance_increases"], report["capped"]):
        if not cap:
            assert float(dv) <= 1.06

    theta_after = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
    assert torch.equal(theta_before, theta_after)
