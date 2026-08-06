# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""The sister must carry the Schur-reduced curvature after an ODR fit.

When the inputs carry measurement error, some of each residual can be absorbed
by moving the observation rather than the function.  The parameters are
therefore less well constrained than a fixed-abscissa fit implies, and a sister
built from ``H_theta_theta`` reports uncertainties that are too small.  These
tests pin the identity that makes the correction exact, and pin the direction
of the error the correction removes.
"""
import numpy as np
import pytest
import torch

import nestynet
from nestynet.default_setup import initialize_environment
from nestynet.optimizer import fit_errors_in_variables
from nestynet.optimizer.elimination import LatentInputBlock, ReducedOperator
from nestynet.stat import SisterModel

torch.set_default_dtype(torch.float64)
RT = torch.float64

SIGMA_Y = 0.05
SIGMA_X = 0.25
N_POINTS = 120
N_SEGMENTS = 6


def _fit_odr(seed=0):
    """Fit a segmented model to data with declared input and output errors."""
    initialize_environment(seed)
    rng = np.random.default_rng(seed)
    truth = rng.uniform(-1.5, 1.5, N_POINTS)
    observed_x = truth + SIGMA_X * rng.standard_normal(N_POINTS)
    observed_y = np.tanh(2.0 * truth) + SIGMA_Y * rng.standard_normal(N_POINTS)

    X = torch.tensor(observed_x, dtype=RT).unsqueeze(1)
    Y = torch.tensor(observed_y, dtype=RT).unsqueeze(1)
    model = nestynet.nets.NestyNet_Model("G_Model", 1, 1, N_SEGMENTS, 0.15, RT, "cpu")

    out = fit_errors_in_variables(
        model,
        lambda m: nestynet.adaptors.SegmentedAdaptor(m, segments=torch.arange(N_SEGMENTS)),
        X, Y, sigma_y=SIGMA_Y, sigma_x=SIGMA_X, n_iter=25, warm_epochs=40,
    )
    return model, X, Y, out["delta_x"]


def test_sister_curvature_equals_the_reduced_operator_of_the_fit():
    """``J~^T J~`` from the sister is the Schur complement the fit itself used."""
    model, X, Y, delta_x = _fit_odr()

    sister = SisterModel.from_errors_in_variables_fit(
        model, X, Y, sigma_y=SIGMA_Y, sigma_x=SIGMA_X, delta_x=delta_x,
    )

    # Independently rebuild the reduced operator at the converged fit.
    adaptor = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(N_SEGMENTS))
    cache = adaptor.build_cache((X + delta_x, Y, None))
    grad_x = adaptor.grad(cache)[:, 0, :]
    weights = torch.full((N_POINTS,), 1.0 / SIGMA_Y**2, dtype=RT)
    cov = (SIGMA_X**2) * torch.eye(1, dtype=RT).expand(N_POINTS, 1, 1).contiguous()
    block = LatentInputBlock(grad_x=grad_x, weights=weights, x_cov=cov, delta_x=delta_x)
    jacobian = adaptor.dense_jacobian((X + delta_x, Y, None))
    operator = ReducedOperator(
        block=block,
        jvp=lambda v: jacobian @ v,
        vjp=lambda w: jacobian.transpose(0, 1) @ w,
        n_params=jacobian.shape[1],
        dense_jacobian=jacobian,
    )

    assert torch.allclose(sister.curvature.H, operator.dense(), atol=1e-10, rtol=1e-8)


def test_fixed_abscissa_sister_understates_uncertainty():
    """Ignoring input error makes every derived width too small, never too large.

    ``w_eff / w = 1 / (1 + w q) <= 1`` with ``q = grad_x f Sigma_x grad_x f^T``,
    so the naive curvature is uniformly larger and its inverse uniformly
    smaller.  The gap is the whole point of the correction.
    """
    model, X, Y, delta_x = _fit_odr()

    corrected = SisterModel.from_errors_in_variables_fit(
        model, X, Y, sigma_y=SIGMA_Y, sigma_x=SIGMA_X, delta_x=delta_x,
    )
    naive = SisterModel.from_fit(
        model, X + delta_x, Y, torch.full((N_POINTS, 1), SIGMA_Y, dtype=RT),
    )

    Xq = torch.linspace(-1.2, 1.2, 40, dtype=RT).unsqueeze(1)
    Jf = corrected.prediction_jacobian(Xq)
    width_corrected = torch.stack([
        torch.tensor(corrected.scalar_std_from_gradient(Jf[i]), dtype=RT)
        for i in range(Jf.shape[0])
    ])
    width_naive = torch.stack([
        torch.tensor(naive.scalar_std_from_gradient(Jf[i]), dtype=RT)
        for i in range(Jf.shape[0])
    ])

    assert bool((width_corrected >= width_naive * (1.0 - 1e-9)).all()), (
        "the fixed-abscissa sister must never be wider than the reduced one"
    )
    assert float((width_corrected / width_naive).max()) > 1.05, (
        "fixture should exercise a regime where the correction matters"
    )


def test_zero_input_error_reproduces_the_ordinary_sister():
    """With no declared input error the reduced sister is the ordinary one."""
    model, X, Y, _delta = _fit_odr()
    zero = torch.zeros_like(X)

    reduced = SisterModel.from_errors_in_variables_fit(
        model, X, Y, sigma_y=SIGMA_Y, sigma_x=0.0, delta_x=zero,
    )
    ordinary = SisterModel.from_fit(
        model, X, Y, torch.full((N_POINTS, 1), SIGMA_Y, dtype=RT),
    )
    assert torch.allclose(reduced.curvature.H, ordinary.curvature.H, rtol=1e-6, atol=1e-10)


def test_query_input_error_is_opt_in_and_additive():
    """The query-point term is separate, non-negative and grows with the gradient."""
    model, X, Y, delta_x = _fit_odr()
    sister = SisterModel.from_errors_in_variables_fit(
        model, X, Y, sigma_y=SIGMA_Y, sigma_x=SIGMA_X, delta_x=delta_x,
    )

    Xq = torch.linspace(-1.0, 1.0, 25, dtype=RT).unsqueeze(1)
    small = sister.input_error_variance(Xq, x_cov=torch.eye(1, dtype=RT) * 1e-8)
    large = sister.input_error_variance(Xq, x_cov=torch.eye(1, dtype=RT) * SIGMA_X**2)

    assert small.shape == (25,)
    assert bool((small >= 0).all()) and bool((large >= 0).all())
    assert bool((large >= small).all())
    # The term scales with the declared covariance, so a 1e8 ratio in the
    # covariance must appear as the same ratio in the variance.
    ratio = large.sum() / small.sum()
    assert float(ratio) == pytest.approx(SIGMA_X**2 / 1e-8, rel=1e-6)


def test_errors_in_variables_sister_validates_its_inputs():
    """Shape and capability errors are raised, not silently broadcast."""
    model, X, Y, delta_x = _fit_odr()

    with pytest.raises(ValueError):
        SisterModel.from_errors_in_variables_fit(
            model, X, Y, sigma_y=SIGMA_Y, sigma_x=SIGMA_X, delta_x=delta_x[:-1],
        )
    with pytest.raises(ValueError):
        SisterModel.from_errors_in_variables_fit(
            model, X, Y, sigma_y=torch.ones(3, dtype=RT),
            sigma_x=SIGMA_X, delta_x=delta_x,
        )
    with pytest.raises(ValueError):
        SisterModel.from_errors_in_variables_fit(
            model, X, Y, sigma_y=SIGMA_Y, sigma_x=SIGMA_X,
            delta_x=delta_x, flavor="nonsense",
        )
