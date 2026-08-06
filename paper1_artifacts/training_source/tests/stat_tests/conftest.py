# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Fixtures for the in-repo ``nestynet.stat`` suite.

These tests cover the statistical core directly and must not import
``nestynet_stat``: the sibling repository is the Paper II reproducibility
package, not a dependency of NestyNet.  The single exception is the
delegation guard in ``test_shim_delegation.py``, which skips when the sibling
is absent.

Everything here is deliberately small and fast (the whole directory is a
few seconds), because this suite is meant to gate every change to the core.
The expensive validation -- exact spline posteriors, MCMC references, sealed
artifacts -- stays in the Paper II package.
"""

from __future__ import annotations

import pytest
import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment

N_DATA = 64
N_SEGMENTS = 4


@pytest.fixture(scope="session", autouse=True)
def _stat_environment():
    initialize_environment(42)
    torch.set_default_dtype(torch.float64)


@pytest.fixture(scope="session")
def device():
    return torch.device("cpu")


def _fit(model, X, Y, sigma, n_segments, *, max_iter, evidence_cfg=None, device=None):
    """Run a small LM fit to convergence and return the optimizer."""
    dataset = torch.utils.data.TensorDataset(X, Y, sigma)
    loader = torch.utils.data.DataLoader(dataset, batch_size=X.shape[0], shuffle=False)

    def factory(_optimizer):
        provider = nestynet.adaptors.SegmentedAdaptor(
            model, segments=torch.arange(n_segments)
        )
        return nestynet.optimizer.ResidualsModule(
            [provider], dataloader=loader, device=device
        )

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve", spla_enable=False, max_iter=max_iter,
        iter_info=10**9, chisq_tol=1e-16,
    )
    kwargs = {} if evidence_cfg is None else {"evidence_cfg": evidence_cfg}
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()), [factory], cfg=cfg, **kwargs
    )
    for _ in range(max_iter):
        optimizer.step()
        if optimizer.state.get("halt"):
            break
    return optimizer


@pytest.fixture(scope="session")
def fit_runner():
    """Expose :func:`_fit` to tests that need to build their own fits."""
    return _fit


@pytest.fixture(scope="session")
def small_fit(device):
    """A converged, well-behaved 1-D fit: ``(model, optimizer, X, Y, sigma)``."""
    initialize_environment(42)
    X = torch.linspace(-2.0, 2.0, N_DATA, dtype=dtype).unsqueeze(1)
    sigma = torch.full_like(X, 0.05)
    Y = torch.sin(1.3 * X) + 0.3 * X + sigma * torch.randn(
        X.shape, generator=torch.Generator().manual_seed(1), dtype=dtype
    )
    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, N_SEGMENTS, 0.1, dtype, device
    ).to(device).to(dtype)
    optimizer = _fit(model, X, Y, sigma, N_SEGMENTS, max_iter=800, device=device)
    return model, optimizer, X, Y, sigma


@pytest.fixture(scope="session")
def sister(small_fit):
    """Posterior-flavor sister of :func:`small_fit`."""
    from nestynet.stat import SisterModel

    model, _optimizer, X, Y, sigma = small_fit
    return SisterModel.from_fit(model, X, Y, sigma, flavor="posterior", rcond=1e-10)


@pytest.fixture(scope="session")
def query_points():
    return torch.linspace(-1.5, 1.5, 9, dtype=dtype).unsqueeze(1)


@pytest.fixture(scope="session")
def evidence_fit(device):
    """An over-capacity fit whose likelihood curvature alone is rank-deficient.

    ``J^T W J`` is singular here (90 parameters, 40 residual rows), so the
    persistent evidence prior is what makes the posterior exist at all.
    """
    from nestynet.optimizer.evidence import EvidenceConfig

    initialize_environment(3)
    n_segments = 30
    X = torch.linspace(-2.0, 2.0, 40, dtype=dtype).unsqueeze(1)
    sigma = torch.full_like(X, 0.05)
    Y = torch.tanh(1.5 * X) + sigma * torch.randn(
        X.shape, generator=torch.Generator().manual_seed(1), dtype=dtype
    )
    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 1, n_segments, 0.3, dtype, device
    ).to(device).to(dtype)
    optimizer = _fit(
        model, X, Y, sigma, n_segments, max_iter=150,
        evidence_cfg=EvidenceConfig(enabled=True), device=device,
    )
    return model, optimizer, X, Y, sigma
