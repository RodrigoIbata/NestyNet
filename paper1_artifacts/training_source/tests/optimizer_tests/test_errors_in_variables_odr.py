# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""Full errors-in-variables (ODR) fitting: fit_errors_in_variables.

Unlike ordinary least squares (which attenuates a slope when x carries error) and
unlike effective-variance reweighting, the ODR routine de-biases by correcting the
input point. These tests check (i) linear de-biasing vs the attenuated OLS,
(ii) heteroscedastic per-point full input covariance, (iii) the sigma_x=0 limit.
"""
import numpy as np
import torch

from nestynet.adaptors import AutogradAdaptor
from nestynet.default_setup import initialize_environment
from nestynet.optimizer import bootstrap_errors_in_variables, fit_errors_in_variables

torch.set_default_dtype(torch.float64)
RT = torch.float64


class _LinearAB(torch.nn.Module):
    def __init__(self, d=1):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(d, dtype=RT))
        self.b = torch.nn.Parameter(torch.zeros(1, dtype=RT))

    def forward(self, x):
        return (x @ self.w).reshape(-1, 1) + self.b


def _make_linear(seed, a=2.0, b=0.5, sx=0.8, sy=0.15, N=400):
    initialize_environment(seed)
    g = torch.Generator().manual_seed(seed)
    xt = torch.rand(N, 1, generator=g, dtype=RT) * 4 - 2
    yt = a * xt + b
    xo = xt + sx * torch.randn(N, 1, generator=g, dtype=RT)
    yo = yt + sy * torch.randn(N, 1, generator=g, dtype=RT)
    return xo, yo


def test_odr_debiases_linear():
    """ODR recovers the true slope; ordinary weighted LS attenuates it."""
    A, SX, SY = 2.0, 0.8, 0.15
    var_x = (4.0 ** 2) / 12.0
    atten = A * var_x / (var_x + SX ** 2)                 # reliability-ratio prediction (~1.35)
    odr_slopes, ols_slopes = [], []
    for s in range(8):
        xo, yo = _make_linear(s, a=A, sx=SX, sy=SY)
        odr_slopes.append(float(np.polyfit(xo.numpy().ravel(), yo.numpy().ravel(), 1)[0]))  # OLS ref
        m = _LinearAB()
        fit_errors_in_variables(m, AutogradAdaptor, xo, yo, sigma_y=SY, sigma_x=SX)
        ols_slopes.append(float(m.w.item()))
    ols_ref = float(np.mean(odr_slopes))                  # plain OLS slope (attenuated)
    odr_mean = float(np.mean(ols_slopes))
    assert abs(ols_ref - atten) < 0.05          # OLS matches the attenuation prediction
    assert abs(odr_mean - A) < 0.06             # ODR recovers the truth
    assert odr_mean > ols_ref + 0.3             # ODR is decisively less attenuated


def test_odr_heteroscedastic_full_covariance():
    """Per-point full 2x2 input covariance (correlated x-errors) is recovered."""
    initialize_environment(0)
    g = torch.Generator().manual_seed(0)
    N, Nx, SY = 400, 2, 0.15
    w_true = torch.tensor([1.5, -0.8], dtype=RT)
    xt = torch.randn(N, Nx, generator=g, dtype=RT)
    yt = (xt @ w_true).reshape(-1, 1) + 0.3
    L = 0.35 * torch.randn(N, Nx, Nx, generator=g, dtype=RT)
    Sx = L @ L.transpose(1, 2) + 0.15 * torch.eye(Nx)     # per-point full covariance
    Lc = torch.linalg.cholesky(Sx)
    dxn = torch.einsum("bij,bj->bi", Lc, torch.randn(N, Nx, generator=g, dtype=RT))
    xo = xt + dxn
    yo = yt + SY * torch.randn(N, 1, generator=g, dtype=RT)
    m = _LinearAB(d=Nx)
    out = fit_errors_in_variables(m, AutogradAdaptor, xo, yo, sigma_y=SY, x_cov=Sx)
    assert torch.allclose(m.w.detach(), w_true, atol=0.08)
    assert out["delta_x"].shape == (N, Nx)


def test_odr_zero_sigma_x_is_standard_fit():
    """With exact inputs (sigma_x=0), ODR reduces to the ordinary fit and delta_x=0."""
    A, SY, N = 2.0, 0.15, 400
    initialize_environment(1)
    g = torch.Generator().manual_seed(1)
    xt = torch.rand(N, 1, generator=g, dtype=RT) * 4 - 2       # exact inputs
    yo = A * xt + 0.5 + SY * torch.randn(N, 1, generator=g, dtype=RT)
    m = _LinearAB()
    out = fit_errors_in_variables(m, AutogradAdaptor, xt, yo, sigma_y=SY, sigma_x=0.0)
    assert abs(float(m.w.item()) - A) < 0.05
    assert float(out["delta_x"].abs().max()) < 1e-8


def test_matrix_free_route_matches_dense_route():
    """The matrix-free Schur solve reaches the same fit as the dense one.

    Both routes apply the identical reduced operator; they differ only in
    whether it is materialised.  The damping metric differs (exact diagonal
    versus Hutchinson estimate), so the LM paths differ and only the converged
    parameters are required to agree.
    """
    xo, yo = _make_linear(3)
    dense_model = _LinearAB()
    dense_out = fit_errors_in_variables(
        dense_model, AutogradAdaptor, xo, yo,
        sigma_y=0.15, sigma_x=0.8, linear_solver="dense",
    )
    free_model = _LinearAB()
    free_out = fit_errors_in_variables(
        free_model, AutogradAdaptor, xo, yo,
        sigma_y=0.15, sigma_x=0.8, linear_solver="matrix_free", pcg_rtol=1e-12,
    )

    assert dense_out["linear_solver"] == "dense"
    assert free_out["linear_solver"] == "matrix_free"
    assert torch.allclose(dense_model.w.detach(), free_model.w.detach(), atol=1e-5)
    assert torch.allclose(dense_model.b.detach(), free_model.b.detach(), atol=1e-5)
    assert torch.allclose(dense_out["delta_x"], free_out["delta_x"], atol=1e-5)
    assert any(step["solver"] == "matrix_free_schur_pcg" for step in free_out["solver_history"])


def test_default_solver_is_dense_and_auto_switches_on_size():
    """The default route is unchanged; 'auto' only escalates above the threshold."""
    xo, yo = _make_linear(4)
    m = _LinearAB()
    default_out = fit_errors_in_variables(m, AutogradAdaptor, xo, yo, sigma_y=0.15, sigma_x=0.8)
    assert default_out["linear_solver"] == "dense"

    m2 = _LinearAB()
    auto_small = fit_errors_in_variables(
        m2, AutogradAdaptor, xo, yo, sigma_y=0.15, sigma_x=0.8, linear_solver="auto",
    )
    assert auto_small["linear_solver"] == "dense"      # 2 parameters, well under 4096

    m3 = _LinearAB()
    auto_large = fit_errors_in_variables(
        m3, AutogradAdaptor, xo, yo, sigma_y=0.15, sigma_x=0.8,
        linear_solver="auto", dense_threshold=1,
    )
    assert auto_large["linear_solver"] == "matrix_free"


def test_coherent_bootstrap_draws_are_aligned_and_calibrated():
    """Each bootstrap draw is internally consistent and reflects the input model."""
    xo, yo = _make_linear(5)
    N = xo.shape[0]
    m = _LinearAB()
    fit_errors_in_variables(m, AutogradAdaptor, xo, yo, sigma_y=0.15, sigma_x=0.8)

    out = bootstrap_errors_in_variables(
        m, AutogradAdaptor, xo, yo,
        sigma_y=0.15, sigma_x=0.8, n_draws=8, seed=17,
        fit_kwargs={"warm_start": False, "n_iter": 25},
    )

    P = sum(p.numel() for p in m.parameters())
    assert out.parameter_draws.shape == (8, P)
    assert out.delta_x_draws.shape == (8, N, 1)
    assert out.latent_x_draws.shape == (8, N, 1)
    assert out.prediction_draws.shape == (8, N, 1)
    assert out.converged.shape == (8,)
    assert out.n_draws == 8
    assert out.metadata["draws_are_measurement_repetitions"] is True

    # Draws must differ from one another; a collapsed bundle would silently
    # report zero uncertainty.
    assert float(out.parameter_draws.std(dim=0).min()) > 0.0

    # Re-running with the same seed must reproduce the bundle exactly.
    repeat = bootstrap_errors_in_variables(
        m, AutogradAdaptor, xo, yo,
        sigma_y=0.15, sigma_x=0.8, n_draws=8, seed=17,
        fit_kwargs={"warm_start": False, "n_iter": 25},
    )
    assert torch.allclose(out.parameter_draws, repeat.parameter_draws)
