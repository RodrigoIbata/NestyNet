# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Physics integration test for the observation-model layer.

The vertical-force self-calibration experiment: several stellar tracer
populations with different velocity dispersions share one potential and one
spatial completeness ``C(z)``.  The observed phase-space density of population
``p`` is ``f~_p = C(z) f_p(z, v)``, so its log ``g~_p = g_p + s(z)`` with
``s = ln C``, and the collisionless Boltzmann equation becomes

    v g~_z + K_z(z) g~_v - v s'(z) = 0 ,

linear in the two unknown coefficient fields ``(K_z, s')``.  For a single
exactly isothermal tracer ``g~_v = -v / sigma**2`` and the two design blocks
are collinear: force and selection gradient cannot be separated.  Stacking
populations with different dispersions breaks the collinearity.

The pipeline exercised here: per population, binned star counts are fitted as
a Poisson count process through the observation-model layer
(``G_Model(z,v) -> ExpLink -> binning operator -> PoissonFamily``); the fitted
latent surface IS the observed log-intensity, its analytic gradients feed the
joint GLS, and the recovered ``K_z`` and ``s'`` are compared with the known
truth of the mock.  This replaces the Gaussian-on-log-counts fit of the
original K_z demonstration: no minimum-count cut, no E[ln N] debias, and
zero-count bins carry their correct likelihood weight.
"""


import pytest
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
    binning_response,
)

torch.set_default_dtype(torch.float64)

# --- mock definition (units of the potential: sigma = a = 1) ---------------
SIGMAS = (0.7, 1.0, 1.4)
Z_LIM = 1.8
S0, S1 = -0.3, -0.2  # s'(z) = S0 + S1 z  (selection gradient of the mock)
DEG_K, DEG_S = 5, 2  # polynomial coefficient bases for K_z and s'


def _kz_true(z):
    return -2.0 * torch.tanh(z)


def _sprime_true(z):
    return S0 + S1 * z


def _s_true(z):
    return S0 * z + 0.5 * S1 * z * z


def _g_pop(z, v, sig):
    """Intrinsic log-DF of an isothermal tracer in the sech^2 slab."""
    return -(v * v) / (2.0 * sig * sig) - (2.0 / (sig * sig)) * torch.log(torch.cosh(z))


def _grad_gtilde_true(z, v, sig):
    """Analytic gradients of the observed log-density g~ = g + s."""
    gz = -(2.0 / (sig * sig)) * torch.tanh(z) + _sprime_true(z)
    gv = -v / (sig * sig)
    return gz, gv


# --- (K_z, s') design ------------------------------------------------------

def _poly(z, deg, scale=Z_LIM):
    t = z / scale
    return torch.stack([t**k for k in range(deg + 1)], dim=1)


def _design_rows(z, v, gz, gv):
    """CBE rows  [g~_v B_K(z) | -v B_s(z)] [beta; gamma] = -v g~_z."""
    A = torch.cat([gv.unsqueeze(1) * _poly(z, DEG_K), -v.unsqueeze(1) * _poly(z, DEG_S)], dim=1)
    b = -v * gz
    return A, b


def _sigma_min_ratio(A):
    An = A / A.norm(dim=0, keepdim=True)
    sv = torch.linalg.svdvals(An)
    return float(sv[-1] / sv[0])


def _eval_points(sig, n_z=21, n_v=13):
    z = torch.linspace(-1.4, 1.4, n_z)
    v = torch.linspace(-2.2 * sig, 2.2 * sig, n_v)
    zz, vv = torch.meshgrid(z, v, indexing="ij")
    return zz.reshape(-1), vv.reshape(-1)


def _solve_joint(rows):
    A = torch.cat([r[0] for r in rows], dim=0)
    b = torch.cat([r[1] for r in rows], dim=0)
    coef = torch.linalg.lstsq(A, b.unsqueeze(-1)).solution.squeeze(-1)
    return coef[: DEG_K + 1], coef[DEG_K + 1 :]


# --- degeneracy structure (analytic gradients; deterministic and fast) -----

def test_single_isothermal_population_design_is_degenerate():
    z, v = _eval_points(1.0)
    gz, gv = _grad_gtilde_true(z, v, 1.0)
    A, _ = _design_rows(z, v, gz, gv)
    # g~_v = -v exactly, so the s' block lies in the span of the K_z block
    assert _sigma_min_ratio(A) < 1e-12


def test_stacked_populations_break_degeneracy_and_recover_truth():
    rows = []
    for sig in SIGMAS:
        z, v = _eval_points(sig)
        gz, gv = _grad_gtilde_true(z, v, sig)
        rows.append(_design_rows(z, v, gz, gv))
    A = torch.cat([r[0] for r in rows], dim=0)
    ratio = _sigma_min_ratio(A)
    assert ratio > 1e-4, f"stacked design still near-degenerate: {ratio:.3e}"

    # with exact gradients the joint solve recovers both fields to basis error
    beta, gamma = _solve_joint(rows)
    zg = torch.linspace(-1.4, 1.4, 41)
    kz_err = torch.linalg.vector_norm(_poly(zg, DEG_K) @ beta - _kz_true(zg)) / torch.linalg.vector_norm(
        _kz_true(zg)
    )
    sp_err = torch.linalg.vector_norm(_poly(zg, DEG_S) @ gamma - _sprime_true(zg)) / torch.linalg.vector_norm(
        _sprime_true(zg)
    )
    assert float(kz_err) < 0.02, f"K_z basis recovery too poor: {float(kz_err):.3g}"
    assert float(sp_err) < 0.02, f"s' basis recovery too poor: {float(sp_err):.3g}"


# --- the full pipeline: Poisson count fits through the window --------------

def _make_pop_counts(sig, *, n_cells=18, sub=2, peak_counts=400.0, seed=0):
    """Binned Poisson counts of one tracer observed through C(z)."""
    vlim = 2.8 * sig
    z_edges = torch.linspace(-Z_LIM, Z_LIM, n_cells + 1)
    v_edges = torch.linspace(-vlim, vlim, n_cells + 1)

    def _node_centers(edges):
        left = edges[:-1]
        width = edges[1:] - edges[:-1]
        offs = (torch.arange(sub) + 0.5) / sub
        return (left.unsqueeze(1) + width.unsqueeze(1) * offs.unsqueeze(0)).reshape(-1)

    zn, vn = _node_centers(z_edges), _node_centers(v_edges)
    zz, vv = torch.meshgrid(zn, vn, indexing="ij")
    nodes = torch.stack([zz.reshape(-1), vv.reshape(-1)], dim=1)  # (Q, 2)

    n_side = n_cells * sub
    iz = torch.arange(n_side).repeat_interleave(n_side) // sub
    iv = torch.arange(n_side).repeat(n_side) // sub
    node_cell = iz * n_cells + iv

    cell_area = float((z_edges[1] - z_edges[0]) * (v_edges[1] - v_edges[0]))
    weights = torch.full((nodes.shape[0],), cell_area / (sub * sub))
    op, kept = binning_response(node_cell, n_cells * n_cells, node_weights=weights, drop_empty=True)
    assert kept.numel() == n_cells * n_cells  # regular grid: no empty cells

    # truth: observed intensity C(z) exp(g_p), exposure scaled to peak_counts
    lam = torch.exp(_g_pop(nodes[:, 0], nodes[:, 1], sig) + _s_true(nodes[:, 0])).unsqueeze(-1)
    mu_raw = op.matvec(lam)
    exposure = peak_counts / float(mu_raw.max())
    mu_true = exposure * mu_raw
    torch.manual_seed(seed)
    counts = torch.poisson(mu_true)

    # crude per-cell log-intensity, back-projected to the nodes: the warm-start
    # target (mu_cell ~ cell_area * exp(u) for a locally flat surface)
    u_target = torch.log((counts[node_cell] + 0.5) / cell_area)
    return nodes, op, counts, u_target


def _run_lm(params, provider, *, max_iter):
    def factory(_):
        return nestynet.optimizer.ResidualsModule(
            [provider], dataloader=None, device=torch.device("cpu")
        )

    cfg = nestynet.optimizer.LMConfig(LM_strategy="direct_solve", max_iter=max_iter)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(params, [factory], cfg=cfg)
    for _ in range(max_iter):
        opt.step()
        if opt.state.get("halt"):
            break


def _fit_pop(nodes, op, counts, u_target, *, num_segments=14, seed=0):
    torch.manual_seed(seed)
    model = nestynet.nets.NestyNet_Model(
        model_base_name="G_Model",
        model_scale=0.3,
        dtype=torch.float64,
        device="cpu",
        num_segments=num_segments,
        Nout_size=1,
        Nx_size=2,
    )
    seg = SegmentedAdaptor(model, segments=torch.arange(model.base_model.num_segments))

    # stage 0 (warm start): supervised Gaussian fit of the latent log-intensity
    # to the crude per-cell estimate, so the Poisson stage starts in a sane
    # regime instead of a random surface with mu orders of magnitude off
    warm = ObservationModelProvider(
        seg,
        operator=IdentityResponse(int(nodes.shape[0])),
        family=GaussianFamily(),
        y=u_target,
        x_latent=nodes,
    )
    _run_lm(model.parameters(), warm, max_iter=40)

    # stage 1: the true Poisson count likelihood through the window
    prov = ObservationModelProvider(
        OutputLinkAdaptor(seg, ExpLink()),
        operator=op,
        family=PoissonFamily(),
        y=counts,
        x_latent=nodes,
    )
    _run_lm(model.parameters(), prov, max_iter=150)
    return model, prov


@pytest.mark.slow
def test_joint_poisson_fits_recover_force_and_selection_gradient():
    rows_fitted = []
    single_pop_rows = None
    for i, sig in enumerate(SIGMAS):
        nodes, op, counts, u_target = _make_pop_counts(sig, seed=100 + i)
        model, prov = _fit_pop(nodes, op, counts, u_target, seed=200 + i)

        dev_dof = float(prov.deviance() / counts.numel())
        assert dev_dof < 3.0, f"population sigma={sig}: deviance/dof={dev_dof:.3g}"

        # analytic gradients of the fitted observed log-density
        z, v = _eval_points(sig)
        grads = model.base_model.grad(torch.stack([z, v], dim=1))  # (N, 1, 2)
        gz_hat, gv_hat = grads[:, 0, 0], grads[:, 0, 1]
        rows_fitted.append(_design_rows(z, v, gz_hat, gv_hat))
        if sig == 1.0:
            single_pop_rows = rows_fitted[-1]

    # fit error breaks the exact collinearity only at the fit-noise level, so
    # the single-tracer design stays markedly worse conditioned than the stack
    ratio_single = _sigma_min_ratio(single_pop_rows[0])
    ratio_stack = _sigma_min_ratio(torch.cat([r[0] for r in rows_fitted], dim=0))
    assert ratio_single < 0.5 * ratio_stack, (
        f"single-population design unexpectedly well-conditioned: "
        f"{ratio_single:.3e} vs stacked {ratio_stack:.3e}"
    )

    zg = torch.linspace(-1.4, 1.4, 41)

    def _recovery_errors(rows):
        beta, gamma = _solve_joint(rows)
        kz_err = torch.linalg.vector_norm(_poly(zg, DEG_K) @ beta - _kz_true(zg)) / torch.linalg.vector_norm(
            _kz_true(zg)
        )
        sp_err = torch.linalg.vector_norm(
            _poly(zg, DEG_S) @ gamma - _sprime_true(zg)
        ) / torch.linalg.vector_norm(_sprime_true(zg))
        return float(kz_err), float(sp_err)

    # the stacked solve separates force from selection ...
    kz_err, sp_err = _recovery_errors(rows_fitted)
    assert kz_err < 0.10, f"stacked K_z recovery too poor: rel L2 = {kz_err:.3g}"
    assert sp_err < 0.50, f"selection-gradient recovery too poor: rel L2 = {sp_err:.3g}"

    # ... while the single-tracer split fails, as the degeneracy demands
    kz_err_1, sp_err_1 = _recovery_errors([single_pop_rows])
    assert kz_err_1 > 5.0 * kz_err, (
        f"single-tracer K_z split unexpectedly good: {kz_err_1:.3g} vs stacked {kz_err:.3g}"
    )
    assert sp_err_1 > 5.0 * sp_err, (
        f"single-tracer s' split unexpectedly good: {sp_err_1:.3g} vs stacked {sp_err:.3g}"
    )
