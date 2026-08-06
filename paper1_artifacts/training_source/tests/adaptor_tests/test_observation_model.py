# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for the observation-model layer (response operators, likelihood
families, and ObservationModelProvider)."""

import math

import torch

import nestynet
from nestynet.adaptors import (
    ComposedResponse,
    DenseResponse,
    ExpLink,
    GaussianFamily,
    IdentityResponse,
    ObservationModelProvider,
    OutputLinkAdaptor,
    PoissonFamily,
    SegmentedAdaptor,
    SparseRowOperator,
    assert_residual_linearization,
    binning_response,
    mask_response,
)

torch.set_default_dtype(torch.float64)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _mk_segmented(*, Nx=1, O=1, num_segments=8, scale=0.3, seed=0):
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


def _mk_binning(q_nodes=160, n_cells=20, gap=(0.4, 0.6)):
    """Uniform nodes on [0,1], averaged into cells, completeness 0 in the gap."""
    nodes = (torch.arange(q_nodes) + 0.5) / q_nodes
    cell = torch.div(nodes * n_cells, 1, rounding_mode="floor").long().clamp_max(n_cells - 1)
    nodes_per_cell = q_nodes / n_cells
    weights = torch.full((q_nodes,), 1.0 / nodes_per_cell)
    completeness = torch.ones(q_nodes)
    completeness[(nodes >= gap[0]) & (nodes < gap[1])] = 0.0
    op, kept = binning_response(
        cell, n_cells, node_weights=weights, completeness=completeness, drop_empty=True
    )
    return nodes.unsqueeze(-1), op, kept, completeness


def _adjoint_gap(op, q, m, o=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(q, o, generator=g)
    w = torch.randn(m, o, generator=g)
    lhs = (op.matvec(v) * w).sum()
    rhs = (v * op.rmatvec(w)).sum()
    return float((lhs - rhs).abs())


# ---------------------------------------------------------------------------
# response operators
# ---------------------------------------------------------------------------

def test_response_operator_adjointness():
    q = 23
    g = torch.Generator().manual_seed(1)

    ident = IdentityResponse(q)
    assert _adjoint_gap(ident, q, q) < 1e-12

    dense = DenseResponse(torch.randn(7, q, generator=g))
    assert _adjoint_gap(dense, q, 7) < 1e-12

    rows = [([i, (i + 3) % q], [0.5, -1.25]) for i in range(11)]
    sparse = SparseRowOperator.from_rows(rows, num_cols=q)
    assert _adjoint_gap(sparse, q, 11) < 1e-12

    comp = ComposedResponse(DenseResponse(torch.randn(5, 11, generator=g)), sparse)
    assert comp.num_rows == 5 and comp.num_cols == q
    assert _adjoint_gap(comp, q, 5) < 1e-12

    mask = mask_response([2, 5, 19], num_cols=q)
    assert _adjoint_gap(mask, q, 3) < 1e-12
    x = torch.randn(q, generator=g)
    assert torch.allclose(mask.matvec(x), x[torch.tensor([2, 5, 19])])


def test_binning_response_builder():
    x, op, kept, completeness = _mk_binning(q_nodes=40, n_cells=8, gap=(0.25, 0.5))
    # cells 2 and 3 lie fully inside the gap and must be dropped
    assert kept.tolist() == [0, 1, 4, 5, 6, 7]
    assert op.num_rows == 6 and op.num_cols == 40
    # cell averages of a constant field are that constant
    f = torch.full((40, 1), 3.0)
    mu = op.matvec(f)
    assert torch.allclose(mu, torch.full((6, 1), 3.0))


# ---------------------------------------------------------------------------
# Gaussian family
# ---------------------------------------------------------------------------

def test_gaussian_family_residuals_and_derivatives():
    g = torch.Generator().manual_seed(2)
    m, o = 9, 2
    y = torch.randn(m, o, generator=g)
    mu = torch.randn(m, o, generator=g)
    sigma = 0.5 + torch.rand(m, o, generator=g)

    fam = GaussianFamily(sigma)
    r = fam.residuals(y, mu)
    assert torch.allclose(r, (y - mu) / sigma)
    assert torch.allclose(fam.deviance(y, mu), (r * r).sum())

    # dres vs finite differences
    dmu = torch.randn(m, o, generator=g)
    eps = 1e-6
    fd = (fam.residuals(y, mu + eps * dmu) - fam.residuals(y, mu - eps * dmu)) / (2 * eps)
    assert torch.allclose(fam.dres(y, mu, dmu), fd, atol=1e-8)

    # adjoint pairing
    w = torch.randn(m, o, generator=g)
    lhs = (fam.dres(y, mu, dmu) * w).sum()
    rhs = (dmu * fam.dres_adjoint(y, mu, w)).sum()
    assert float((lhs - rhs).abs()) < 1e-12

    # stacked trailing dimension
    dmu_k = torch.randn(m, o, 4, generator=g)
    cols = torch.stack([fam.dres(y, mu, dmu_k[..., k]) for k in range(4)], dim=-1)
    assert torch.allclose(fam.dres(y, mu, dmu_k), cols)


def test_gaussian_family_whitened():
    g = torch.Generator().manual_seed(3)
    m, o = 6, 1
    L = torch.tril(torch.randn(m, m, generator=g))
    L.diagonal().abs_().add_(0.5)
    fam = GaussianFamily(whitener=DenseResponse(L))
    assert fam.n_rows(m) == m

    y = torch.randn(m, o, generator=g)
    mu = torch.randn(m, o, generator=g)
    assert torch.allclose(fam.residuals(y, mu), L @ (y - mu))

    dmu = torch.randn(m, o, generator=g)
    w = torch.randn(m, o, generator=g)
    lhs = (fam.dres(y, mu, dmu) * w).sum()
    rhs = (dmu * fam.dres_adjoint(y, mu, w)).sum()
    assert float((lhs - rhs).abs()) < 1e-12

    dmu_k = torch.randn(m, o, 3, generator=g)
    cols = torch.stack([fam.dres(y, mu, dmu_k[..., k]) for k in range(3)], dim=-1)
    assert torch.allclose(fam.dres(y, mu, dmu_k), cols)


# ---------------------------------------------------------------------------
# Poisson family
# ---------------------------------------------------------------------------

def test_poisson_family_deviance_and_derivatives():
    fam = PoissonFamily()
    n = torch.tensor([[0.0], [3.0], [40.0], [100.0], [7.0]])
    mu = torch.tensor([[2.5], [3.0 + 1e-9], [55.0], [80.0], [0.5]])

    r = fam.residuals(n, mu)
    # signed-deviance identity, with the 0 log 0 convention on the n=0 row
    n_safe = n.clamp_min(1.0)
    direct = 2.0 * (mu - n + torch.where(n > 0, n * torch.log(n_safe / mu), torch.zeros_like(n)))
    assert torch.allclose(r * r, direct, rtol=1e-12)
    assert torch.all(torch.sign(r[1:]) == torch.sign((n - mu)[1:]).where((n - mu)[1:] != 0, torch.ones_like(r[1:])))
    assert torch.allclose(fam.deviance(n, mu), direct.sum())

    # analytic diagonal derivative vs central finite differences, all regimes
    dmu = torch.ones_like(mu)
    eps = 1e-6
    fd = (fam.residuals(n, mu + eps) - fam.residuals(n, mu - eps)) / (2 * eps)
    assert torch.allclose(fam.dres(n, mu, dmu), fd, rtol=1e-6, atol=1e-9)

    # Fisher limit at n == mu
    n_eq = torch.tensor([[25.0]])
    d_eq = fam.dres(n_eq, n_eq.clone(), torch.ones(1, 1))
    assert torch.allclose(d_eq, torch.tensor([[-1.0 / 5.0]]), rtol=1e-12)

    # adjoint pairing and stacked trailing dimension
    g = torch.Generator().manual_seed(11)
    dmu_r = torch.randn(5, 1, generator=g)
    w = torch.randn(5, 1, generator=g)
    lhs = (fam.dres(n, mu, dmu_r) * w).sum()
    rhs = (dmu_r * fam.dres_adjoint(n, mu, w)).sum()
    assert float((lhs - rhs).abs()) < 1e-12
    dmu_k = torch.randn(5, 1, 3, generator=g)
    cols = torch.stack([fam.dres(n, mu, dmu_k[..., k]) for k in range(3)], dim=-1)
    assert torch.allclose(fam.dres(n, mu, dmu_k), cols)


def test_poisson_series_branch_is_continuous():
    # the same deltas evaluated through the series branch (large cutoff) and the
    # direct branch (tiny cutoff) must agree: the switch is invisible
    fam_series = PoissonFamily(series_cutoff=1e-2)
    fam_direct = PoissonFamily(series_cutoff=1e-12)
    n = torch.full((5, 1), 50.0)
    deltas = torch.tensor([-8e-3, -1e-3, 1e-4, 1e-3, 8e-3]).unsqueeze(-1)
    mu = n * (1.0 + deltas)
    r_s, r_d = fam_series.residuals(n, mu), fam_direct.residuals(n, mu)
    assert torch.allclose(r_s, r_d, rtol=1e-9, atol=1e-12)
    d_s, d_d = fam_series._dres_dmu(n, mu), fam_direct._dres_dmu(n, mu)
    assert torch.allclose(d_s, d_d, rtol=1e-8)
    # and the analytic derivative matches FD in the switch neighbourhood
    eps = 1e-7
    fd = (fam_series.residuals(n, mu + eps) - fam_series.residuals(n, mu - eps)) / (2 * eps)
    assert torch.allclose(d_s, fd, rtol=1e-5)


def test_poisson_mu_guard():
    fam = PoissonFamily(mu_floor=1e-9)
    mu = fam.mu_guard(torch.tensor([[0.0], [1e-30], [2.0]]))
    assert float(mu.min()) >= 1e-9
    n = torch.tensor([[4.0], [1.0], [0.0]])
    assert torch.isfinite(fam.residuals(n, mu)).all()
    assert torch.isfinite(fam._dres_dmu(n, mu)).all()


def test_mu_guard_clamped_rows_have_consistent_linearization():
    """Rows pinned by the mu floor are locally constant: their jvp must vanish."""
    _, seg = _mk_segmented(num_segments=4, seed=13)
    linked = OutputLinkAdaptor(seg, ExpLink())
    q = 24
    x = torch.linspace(0.0, 1.0, q).unsqueeze(-1)

    # place the floor in the widest gap of the raw mu values, so FD steps
    # cannot flip rows across the clamp
    probe = ObservationModelProvider(
        linked, operator=IdentityResponse(q), family=PoissonFamily(), y=torch.zeros(q, 1), x_latent=x
    )
    mu_raw = probe.forward().reshape(-1).sort().values
    gaps = mu_raw[1:] / mu_raw[:-1]
    i = int(gaps.argmax())
    floor = float(torch.sqrt(mu_raw[i] * mu_raw[i + 1]))

    counts = torch.poisson(torch.full((q, 1), 3.0), generator=torch.Generator().manual_seed(14))
    prov = ObservationModelProvider(
        linked,
        operator=IdentityResponse(q),
        family=PoissonFamily(mu_floor=floor),
        y=counts,
        x_latent=x,
    )
    cache = prov.build_cache(None)
    clamped = cache["mu_active"] == 0
    assert bool(clamped.any()) and bool((~clamped).any())

    v = torch.randn(prov.num_parameters(), generator=torch.Generator().manual_seed(15))
    jv = prov.jvp(cache, v)
    assert torch.all(jv[clamped] == 0.0)
    assert torch.any(jv[~clamped] != 0.0)

    assert_residual_linearization(prov, cache_factory=lambda: prov.build_cache(None))


# ---------------------------------------------------------------------------
# provider: identity-window regression against SegmentedAdaptor
# ---------------------------------------------------------------------------

def test_identity_window_matches_segmented_adaptor():
    _, seg = _mk_segmented(num_segments=6, seed=4)
    q = 32
    x = torch.linspace(0.0, 1.0, q).unsqueeze(-1)
    y = torch.sin(math.pi * x)

    prov = ObservationModelProvider(
        seg,
        operator=IdentityResponse(q),
        family=GaussianFamily(),
        y=y,
        x_latent=x,
    )
    cache = prov.build_cache(None)
    child_cache = seg.build_cache((x, y, None))

    r_child = seg.residuals(child_cache, (x, y))
    assert torch.allclose(prov.residuals(cache), r_child, atol=1e-14)

    g = torch.Generator().manual_seed(5)
    v = torch.randn(prov.num_parameters(), generator=g)
    jvp_child = seg.jvp(child_cache, v)
    assert torch.allclose(prov.jvp(cache, v), jvp_child.reshape(q, 1), atol=1e-13)

    w = torch.randn(q, 1, generator=g)
    vjp_child = seg.vjp(child_cache, w).reshape(-1)
    assert torch.allclose(prov.vjp(cache, w), vjp_child, atol=1e-13)


def test_child_capability_hooks_are_blocked():
    _, seg = _mk_segmented(num_segments=4)
    q = 16
    x = torch.linspace(0.0, 1.0, q).unsqueeze(-1)
    prov = ObservationModelProvider(
        seg,
        operator=IdentityResponse(q),
        family=GaussianFamily(),
        y=torch.zeros(q, 1),
        x_latent=x,
    )
    # the child exposes SPLA hooks and amplitude refinement; the wrapper must not
    assert hasattr(seg, "spla_normal_matmat")
    assert not hasattr(prov, "spla_normal_matmat")
    assert not hasattr(prov, "spla_diag_jtj")
    assert not hasattr(prov, "linear_refinement")
    # benign attributes still fall through (audit needs the OSTP->TSOP mapper)
    assert hasattr(prov, "_provider_ostp_to_tsop")


# ---------------------------------------------------------------------------
# provider: full linearization audit through a windowed, weighted chain
# ---------------------------------------------------------------------------

def test_linearization_audit_windowed_gaussian():
    _, seg = _mk_segmented(num_segments=8, seed=6)
    x_lat, op, kept, _ = _mk_binning(q_nodes=96, n_cells=16, gap=(0.4, 0.6))

    truth = torch.sin(math.pi * x_lat)
    y = op.matvec(truth)
    sigma = 0.05 + 0.01 * torch.rand(op.num_rows, 1, generator=torch.Generator().manual_seed(7))

    prov = ObservationModelProvider(
        seg,
        operator=op,
        family=GaussianFamily(sigma),
        y=y,
        x_latent=x_lat,
    )
    assert_residual_linearization(
        prov,
        cache_factory=lambda: prov.build_cache(None),
    )


def test_linearization_audit_whitened_identity():
    _, seg = _mk_segmented(num_segments=6, seed=8)
    q = 24
    x = torch.linspace(0.0, 1.0, q).unsqueeze(-1)
    y = torch.sin(math.pi * x)
    g = torch.Generator().manual_seed(9)
    L = torch.tril(torch.randn(q, q, generator=g))
    L.diagonal().abs_().add_(0.5)

    prov = ObservationModelProvider(
        seg,
        operator=IdentityResponse(q),
        family=GaussianFamily(whitener=DenseResponse(L)),
        y=y,
        x_latent=x,
    )
    assert_residual_linearization(
        prov,
        cache_factory=lambda: prov.build_cache(None),
    )


# ---------------------------------------------------------------------------
# end-to-end: LM fit through a binning window with a completeness gap
# ---------------------------------------------------------------------------

def test_windowed_gaussian_fit_recovers_latent():
    torch.manual_seed(10)
    model, seg = _mk_segmented(num_segments=8, seed=10)
    x_lat, op, kept, completeness = _mk_binning(q_nodes=160, n_cells=20, gap=(0.4, 0.6))

    truth = torch.sin(math.pi * x_lat)
    noise_sigma = 1e-3
    y = op.matvec(truth) + noise_sigma * torch.randn(op.num_rows, 1)

    prov = ObservationModelProvider(
        seg,
        operator=op,
        family=GaussianFamily(noise_sigma),
        y=y,
        x_latent=x_lat,
    )

    def factory(_):
        return nestynet.optimizer.ResidualsModule([prov], dataloader=None, device=torch.device("cpu"))

    cfg = nestynet.optimizer.LMConfig(LM_strategy="direct_solve", max_iter=150)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(model.parameters(), [factory], cfg=cfg)
    for _ in range(150):
        opt.step()
        if opt.state.get("halt"):
            break

    # observed-space: predicted bins match the data at the noise scale
    mu_hat = prov.forward()
    chi2_dof = float(((mu_hat - y) / noise_sigma).pow(2).mean())
    assert chi2_dof < 10.0, f"windowed fit did not reach the noise floor: chi2/dof={chi2_dof:.3g}"

    # latent-space: the field is recovered where the window has support
    with torch.no_grad():
        f_hat = model(x_lat)
    covered = completeness > 0
    rel = float(
        torch.linalg.vector_norm(f_hat[covered] - truth[covered])
        / torch.linalg.vector_norm(truth[covered])
    )
    assert rel < 0.05, f"latent recovery on covered region too poor: rel L2 = {rel:.3g}"


# ---------------------------------------------------------------------------
# Poisson chain: audit and end-to-end count fit through a completeness window
# ---------------------------------------------------------------------------

def _mk_poisson_chain(*, q_nodes=160, n_cells=20, exposure=150.0, seed=12):
    """Latent log-intensity -> ExpLink -> binning with a completeness gap -> counts."""
    model, seg = _mk_segmented(num_segments=8, seed=seed)
    linked = OutputLinkAdaptor(seg, ExpLink())
    x_lat, op, kept, completeness = _mk_binning(q_nodes=q_nodes, n_cells=n_cells, gap=(0.4, 0.6))
    op = op.scaled(exposure)

    u_true = 0.5 + torch.sin(math.pi * x_lat)
    lam_true = torch.exp(u_true)
    mu_true = op.matvec(lam_true)
    torch.manual_seed(seed + 1)
    counts = torch.poisson(mu_true)
    return model, linked, x_lat, op, completeness, u_true, lam_true, mu_true, counts


def test_linearization_audit_poisson_windowed():
    _, linked, x_lat, op, _, _, _, _, counts = _mk_poisson_chain(q_nodes=96, n_cells=16)
    counts[3] = 0.0  # exercise the n = 0 branch inside the audited chain

    prov = ObservationModelProvider(
        linked,
        operator=op,
        family=PoissonFamily(),
        y=counts,
        x_latent=x_lat,
    )
    assert_residual_linearization(
        prov,
        cache_factory=lambda: prov.build_cache(None),
    )


def test_poisson_windowed_fit_recovers_intensity():
    model, linked, x_lat, op, completeness, u_true, lam_true, mu_true, counts = _mk_poisson_chain()

    prov = ObservationModelProvider(
        linked,
        operator=op,
        family=PoissonFamily(),
        y=counts,
        x_latent=x_lat,
    )
    # non-affine family must force the amplitudes out of linear refinement
    for blk in prov.blocks():
        assert not bool(blk["linear_mask"].any())

    def factory(_):
        return nestynet.optimizer.ResidualsModule([prov], dataloader=None, device=torch.device("cpu"))

    cfg = nestynet.optimizer.LMConfig(LM_strategy="direct_solve", max_iter=200)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(model.parameters(), [factory], cfg=cfg)
    for _ in range(200):
        opt.step()
        if opt.state.get("halt"):
            break

    # observed space: Poisson deviance per row at the O(1) noise scale
    dev_dof = float(prov.deviance() / counts.numel())
    assert dev_dof < 3.0, f"count fit did not reach the Poisson noise floor: deviance/dof={dev_dof:.3g}"

    # latent space: intensity recovered where the window has support
    with torch.no_grad():
        lam_hat = torch.exp(model(x_lat))
    covered = completeness > 0
    rel = float(
        torch.linalg.vector_norm(lam_hat[covered] - lam_true[covered])
        / torch.linalg.vector_norm(lam_true[covered])
    )
    assert rel < 0.08, f"intensity recovery on covered region too poor: rel L2 = {rel:.3g}"
