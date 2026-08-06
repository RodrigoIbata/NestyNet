# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for the stage-6 extended families and convolution responses:
BinomialFamily (injection-recovery completeness), CensoredGaussianFamily
(upper limits), SigmoidLink, and the banded/FFT convolution operators."""

import math

import torch

import nestynet
from nestynet.adaptors import (
    BinomialFamily,
    CensoredGaussianFamily,
    ComposedResponse,
    FFTConvolutionResponse,
    GaussianFamily,
    IdentityResponse,
    ObservationModelProvider,
    OutputLinkAdaptor,
    SegmentedAdaptor,
    SigmoidLink,
    assert_residual_linearization,
    binning_response,
    convolution_response,
)

torch.set_default_dtype(torch.float64)


def _mk_segmented(*, num_segments=6, scale=0.3, seed=0):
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


def _run_lm(params, provider, *, max_iter):
    def factory(_):
        return nestynet.optimizer.ResidualsModule([provider], dataloader=None, device=torch.device("cpu"))

    cfg = nestynet.optimizer.LMConfig(LM_strategy="direct_solve", max_iter=max_iter)
    opt = nestynet.optimizer.Predictive_LM_Optimizer(params, [factory], cfg=cfg)
    for _ in range(max_iter):
        opt.step()
        if opt.state.get("halt"):
            break


# ---------------------------------------------------------------------------
# SigmoidLink
# ---------------------------------------------------------------------------

def test_sigmoid_link_derivatives():
    link = SigmoidLink()
    u = torch.linspace(-4.0, 4.0, 17)
    eps = 1e-6
    for order, (fn, dfn) in enumerate(
        [(link.__call__, link.d1), (link.d1, link.d2), (link.d2, link.d3)]
    ):
        fd = (fn(u + eps) - fn(u - eps)) / (2 * eps)
        assert torch.allclose(dfn(u), fd, atol=1e-9), f"derivative order {order + 1}"


# ---------------------------------------------------------------------------
# Binomial family
# ---------------------------------------------------------------------------

def test_binomial_family_deviance_and_derivatives():
    n = torch.tensor([[50.0], [50.0], [200.0], [80.0], [80.0], [120.0]])
    k = torch.tensor([[0.0], [50.0], [90.0], [40.0], [40.0 + 0.0], [3.0]])
    fam = BinomialFamily(n)
    mu = torch.tensor([[0.03], [0.94], [0.5], [0.5 + 1e-9], [0.62], [0.10]])

    r = fam.residuals(k, mu)
    # direct deviance with xlogy conventions
    def xlogy(a, b):
        return torch.where(a > 0, a * torch.log(b), torch.zeros_like(a))

    dev = 2.0 * (xlogy(k, k / (n * mu)) + xlogy(n - k, (n - k) / (n * (1.0 - mu))))
    assert torch.allclose(r * r, dev, rtol=1e-10)
    # sign convention: r has the sign of (k - N mu)
    signs = torch.sign(k - n * mu)
    nonzero = signs != 0
    assert torch.all(torch.sign(r[nonzero]) == signs[nonzero])

    # analytic derivative vs FD in every regime (edges, near phat, interior)
    eps = 1e-7
    fd = (fam.residuals(k, mu + eps) - fam.residuals(k, mu - eps)) / (2 * eps)
    assert torch.allclose(fam.dres(k, mu, torch.ones_like(mu)), fd, rtol=1e-5, atol=1e-8)

    # Fisher limit at mu = k/N
    n_eq, k_eq = torch.tensor([[400.0]]), torch.tensor([[100.0]])
    fam_eq = BinomialFamily(n_eq)
    d_eq = fam_eq.dres(k_eq, torch.tensor([[0.25]]), torch.ones(1, 1))
    fisher = -math.sqrt(400.0 / (0.25 * 0.75))
    assert torch.allclose(d_eq, torch.tensor([[fisher]]), rtol=1e-10)

    # series/direct branches agree at the same offsets
    fam_series = BinomialFamily(torch.tensor([[60.0]]), series_cutoff=1e-2)
    fam_direct = BinomialFamily(torch.tensor([[60.0]]), series_cutoff=1e-12)
    k1 = torch.tensor([[24.0]])
    for off in (-3e-3, -1e-4, 1e-4, 3e-3):
        mu1 = torch.tensor([[0.4 + off]])
        assert torch.allclose(fam_series.residuals(k1, mu1), fam_direct.residuals(k1, mu1), rtol=1e-9)
        assert torch.allclose(
            fam_series._dres_dmu(k1, mu1), fam_direct._dres_dmu(k1, mu1), rtol=1e-8
        )

    # adjoint pairing
    g = torch.Generator().manual_seed(60)
    dmu = torch.randn(6, 1, generator=g)
    w = torch.randn(6, 1, generator=g)
    lhs = (fam.dres(k, mu, dmu) * w).sum()
    rhs = (dmu * fam.dres_adjoint(k, mu, w)).sum()
    assert float((lhs - rhs).abs()) < 1e-12


def test_binomial_injection_recovery_fit():
    torch.manual_seed(61)
    model, seg = _mk_segmented(num_segments=6, seed=61)

    q_nodes, n_cells, trials_per_cell = 120, 20, 400.0
    nodes = ((torch.arange(q_nodes) + 0.5) / q_nodes).unsqueeze(-1)
    cell = torch.div(nodes[:, 0] * n_cells, 1, rounding_mode="floor").long().clamp_max(n_cells - 1)
    # per-cell averaging: mu = mean completeness over the cell's nodes
    weights = torch.full((q_nodes,), float(n_cells) / q_nodes)
    op, _ = binning_response(cell, n_cells, node_weights=weights, drop_empty=True)

    u_true = 2.5 - 7.0 * nodes + torch.sin(2.0 * math.pi * nodes)
    c_true = torch.sigmoid(u_true)
    p_cell = op.matvec(c_true)
    trials = torch.full((n_cells, 1), trials_per_cell)
    k = torch.binomial(trials, p_cell)

    # warm start the latent on the empirical logit
    p_emp = (k[cell] + 0.5) / (trials_per_cell + 1.0)
    u_target = torch.log(p_emp / (1.0 - p_emp))
    warm = ObservationModelProvider(
        seg, operator=IdentityResponse(q_nodes), family=GaussianFamily(), y=u_target, x_latent=nodes
    )
    _run_lm(model.parameters(), warm, max_iter=25)

    prov = ObservationModelProvider(
        OutputLinkAdaptor(seg, SigmoidLink()),
        operator=op,
        family=BinomialFamily(trials),
        y=k,
        x_latent=nodes,
    )
    _run_lm(model.parameters(), prov, max_iter=100)

    dev_dof = float(prov.deviance()) / n_cells
    assert dev_dof < 3.0, f"injection-recovery fit off the noise floor: dev/dof={dev_dof:.3g}"
    with torch.no_grad():
        c_hat = torch.sigmoid(model(nodes))
    err = float((c_hat - c_true).abs().max())
    assert err < 0.06, f"completeness recovery too poor: max |dC| = {err:.3g}"


def test_binomial_chain_linearization_audit():
    _, seg = _mk_segmented(num_segments=5, seed=62)
    q_nodes, n_cells = 60, 12
    nodes = ((torch.arange(q_nodes) + 0.5) / q_nodes).unsqueeze(-1)
    cell = torch.div(nodes[:, 0] * n_cells, 1, rounding_mode="floor").long().clamp_max(n_cells - 1)
    weights = torch.full((q_nodes,), float(n_cells) / q_nodes)
    op, _ = binning_response(cell, n_cells, node_weights=weights, drop_empty=True)
    trials = torch.full((n_cells, 1), 150.0)
    k = torch.binomial(trials, 0.2 + 0.6 * torch.rand(n_cells, 1, generator=torch.Generator().manual_seed(63)))
    k[0] = 0.0  # exercise the k = 0 edge branch inside the audited chain

    prov = ObservationModelProvider(
        OutputLinkAdaptor(seg, SigmoidLink()),
        operator=op,
        family=BinomialFamily(trials),
        y=k,
        x_latent=nodes,
    )
    assert_residual_linearization(prov, cache_factory=lambda: prov.build_cache(None))


# ---------------------------------------------------------------------------
# censored Gaussian family
# ---------------------------------------------------------------------------

def test_censored_gaussian_family_math():
    sigma = 0.2
    censored = torch.tensor([False, False, True, True, True]).unsqueeze(-1)
    fam = CensoredGaussianFamily(sigma, censored=censored)
    y = torch.tensor([[1.0], [0.5], [0.8], [0.8], [0.8]])
    mu = torch.tensor([[0.7], [0.9], [0.2], [0.8], [1.4]])

    r = fam.residuals(y, mu)
    z = (y - mu) / sigma
    # detected rows: standardized residuals
    assert torch.allclose(r[:2], z[:2])
    # censored rows: sqrt(-2 log Phi(z)), nonnegative, increasing in mu
    dev = -2.0 * torch.special.log_ndtr(z[2:])
    assert torch.allclose(r[2:], torch.sqrt(dev))
    assert float(r[2]) < float(r[3]) < float(r[4])

    # derivative vs FD across regimes (deep satisfaction, marginal, violation)
    eps = 1e-7
    fd = (fam.residuals(y, mu + eps) - fam.residuals(y, mu - eps)) / (2 * eps)
    assert torch.allclose(fam.dres(y, mu, torch.ones_like(mu)), fd, rtol=1e-6, atol=1e-10)

    # log-space derivative agrees with FD through deep satisfaction
    fam1 = CensoredGaussianFamily(sigma, censored=torch.tensor([True]))
    y1 = torch.tensor([[0.8]])
    for z_val in (3.0, 5.0, 7.0):
        mu1 = torch.tensor([[0.8 - sigma * z_val]])
        eps1 = 1e-9
        fd1 = (fam1.residuals(y1, mu1 + eps1) - fam1.residuals(y1, mu1 - eps1)) / (2 * eps1)
        assert torch.allclose(fam1._dres_dmu(y1, mu1), fd1, rtol=1e-4), f"z={z_val}"

    # extreme satisfaction: residual and derivative are exactly finite/zero
    mu_deep = torch.tensor([[0.8 - sigma * 50.0]])
    assert float(fam1.residuals(y1, mu_deep)) == 0.0
    assert float(fam1._dres_dmu(y1, mu_deep)) == 0.0


def test_censored_gaussian_fit_respects_upper_limits():
    torch.manual_seed(64)
    model, seg = _mk_segmented(num_segments=6, seed=64)
    q = 80
    nodes = ((torch.arange(q) + 0.5) / q).unsqueeze(-1)
    sigma = 0.05
    truth = 0.9 - 0.5 * nodes - 0.4 * torch.sin(math.pi * nodes)

    detected = nodes[:, 0] < 0.5
    censored = ~detected
    y = truth + sigma * torch.randn(q, 1, generator=torch.Generator().manual_seed(65))
    # censored rows carry the limit: here the truth itself (a binding limit)
    y[censored] = truth[censored]

    prov = ObservationModelProvider(
        seg,
        operator=IdentityResponse(q),
        family=CensoredGaussianFamily(sigma, censored=censored),
        y=y,
        x_latent=nodes,
    )
    _run_lm(model.parameters(), prov, max_iter=80)

    with torch.no_grad():
        f_hat = model(nodes)
    # detected region recovered
    rel = float(
        torch.linalg.vector_norm(f_hat[detected] - truth[detected])
        / torch.linalg.vector_norm(truth[detected])
    )
    assert rel < 0.05, f"detected-region recovery too poor: {rel:.3g}"
    # upper limits respected to within a few sigma
    excess = float((f_hat[censored] - y[censored]).max())
    assert excess < 3.0 * sigma, f"fit violates upper limits by {excess:.3g}"


def test_censored_chain_linearization_audit():
    _, seg = _mk_segmented(num_segments=5, seed=66)
    q = 48
    nodes = ((torch.arange(q) + 0.5) / q).unsqueeze(-1)
    censored = nodes[:, 0] > 0.6
    y = 0.5 + 0.3 * torch.sin(2 * math.pi * nodes)
    prov = ObservationModelProvider(
        seg,
        operator=IdentityResponse(q),
        family=CensoredGaussianFamily(0.1, censored=censored),
        y=y,
        x_latent=nodes,
    )
    assert_residual_linearization(prov, cache_factory=lambda: prov.build_cache(None))


# ---------------------------------------------------------------------------
# convolution responses
# ---------------------------------------------------------------------------

def _gauss_kernel(half=6, width=2.0):
    t = torch.arange(-half, half + 1, dtype=torch.float64)
    k = torch.exp(-0.5 * (t / width) ** 2)
    return k / k.sum()


def test_convolution_response_adjoint_and_action():
    q = 40
    kern = _gauss_kernel(half=5, width=1.5)
    op = convolution_response(kern, q)
    g = torch.Generator().manual_seed(67)
    v = torch.randn(q, 2, generator=g)
    w = torch.randn(q, 2, generator=g)
    assert float(((op.matvec(v) * w).sum() - (v * op.rmatvec(w)).sum()).abs()) < 1e-12

    # interior action matches direct convolution
    x = torch.randn(q, generator=g)
    ref = torch.nn.functional.conv1d(
        x.view(1, 1, -1), kern.flip(0).view(1, 1, -1), padding=5
    ).reshape(-1)
    out = op.matvec(x)
    assert torch.allclose(out[5:-5], ref[5:-5], atol=1e-12)


def test_fft_convolution_response_adjoint_and_circulant():
    q = 32
    kern = _gauss_kernel(half=6, width=2.0)
    op = FFTConvolutionResponse(kern, q)
    g = torch.Generator().manual_seed(68)
    v = torch.randn(q, 3, generator=g)
    w = torch.randn(q, 3, generator=g)
    assert float(((op.matvec(v) * w).sum() - (v * op.rmatvec(w)).sum()).abs()) < 1e-10

    # matches the dense circulant
    C = torch.stack([op.matvec(torch.eye(q)[:, j]) for j in range(q)], dim=1)
    x = torch.randn(q, generator=g)
    assert torch.allclose(op.matvec(x), C @ x, atol=1e-12)
    assert torch.allclose(op.rmatvec(x), C.mT @ x, atol=1e-12)


def test_psf_then_binning_chain_fit():
    """Deconvolution smoke test: PSF blur + coarse binning, latent recovered."""
    torch.manual_seed(69)
    model, seg = _mk_segmented(num_segments=8, seed=69)
    q, n_cells = 120, 20
    nodes = ((torch.arange(q) + 0.5) / q).unsqueeze(-1)
    cell = torch.div(nodes[:, 0] * n_cells, 1, rounding_mode="floor").long().clamp_max(n_cells - 1)
    weights = torch.full((q,), float(n_cells) / q)
    bin_op, _ = binning_response(cell, n_cells, node_weights=weights, drop_empty=True)
    psf = convolution_response(_gauss_kernel(half=6, width=3.0), q, normalize_rows=True)
    op = ComposedResponse(bin_op, psf)

    truth = torch.sin(math.pi * nodes) + 0.3 * nodes
    noise = 1e-2
    y = op.matvec(truth) + noise * torch.randn(n_cells, 1, generator=torch.Generator().manual_seed(70))

    prov = ObservationModelProvider(
        seg, operator=op, family=GaussianFamily(noise), y=y, x_latent=nodes
    )
    assert_residual_linearization(prov, cache_factory=lambda: prov.build_cache(None))

    _run_lm(model.parameters(), prov, max_iter=150)
    dev_dof = float(prov.deviance()) / n_cells
    assert dev_dof < 3.0, f"PSF+binning fit off the noise floor: dev/dof={dev_dof:.3g}"
    with torch.no_grad():
        f_hat = model(nodes)
    interior = (nodes[:, 0] > 0.1) & (nodes[:, 0] < 0.9)
    rel = float(
        torch.linalg.vector_norm(f_hat[interior] - truth[interior])
        / torch.linalg.vector_norm(truth[interior])
    )
    assert rel < 0.1, f"deconvolved latent recovery too poor: rel L2 = {rel:.3g}"
