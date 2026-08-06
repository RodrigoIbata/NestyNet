# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Shared fixtures and helpers for canonical initialisation tests."""

import pytest
import torch

import nestynet
from nestynet.default_setup import initialize_environment

SEED = 42
DEVICE = torch.device("cpu")


# ---------------------------------------------------------------------------
# Session-scoped fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session", autouse=True)
def _initialize_environment():
    """Initialize the test environment with a fixed seed."""
    initialize_environment(SEED)
    torch.set_default_dtype(torch.float64)


@pytest.fixture(scope="session")
def device():
    """Provide the device for tests (CPU)."""
    return torch.device("cpu")


@pytest.fixture(scope="session")
def dtype():
    """Provide the dtype for tests (float64)."""
    return torch.float64


# ---------------------------------------------------------------------------
# Helper functions (not fixtures — tests vary arguments)
# ---------------------------------------------------------------------------

def make_model(Nout, Nx, segments, seg_width=None, scale=0.1, device=None, dt=None):
    """Build a G_Model via NestyNet_Model."""
    device = device or torch.device("cpu")
    dt = dt or torch.float64
    kw = {} if seg_width is None else {"seg_width": seg_width}
    model = nestynet.nets.NestyNet_Model(
        'G_Model', Nout, Nx, segments, scale, dt, device, **kw
    ).to(device).to(dt)
    return model


def make_affine_data(Nx, Nout, N, beta, intercept, noise_std=0.0, device=None, dt=None):
    """Generate synthetic affine data  y = X @ beta + intercept + noise.

    Parameters
    ----------
    beta : (Nx, Nout) or (Nx,)
    intercept : (Nout,) or scalar
    Returns (x, y) on the requested device/dtype.
    """
    device = device or torch.device("cpu")
    dt = dt or torch.float64
    x = torch.randn(N, Nx, device=device, dtype=dt)
    beta_t = torch.as_tensor(beta, device=device, dtype=dt).reshape(Nx, Nout)
    intercept_t = torch.as_tensor(intercept, device=device, dtype=dt).reshape(1, Nout)
    y = x @ beta_t + intercept_t
    if noise_std > 0:
        y = y + torch.randn_like(y) * noise_std
    return x, y


def compute_mse(model, x, y):
    """Compute mean squared error between model output and target."""
    with torch.no_grad():
        pred = model(x)
        return ((pred - y) ** 2).mean().item()


def extract_K_directions(model, segments=None):
    """Return a list of (O, Nx) normalised K-direction matrices per segment."""
    base = model.base_model if hasattr(model, 'base_model') else model
    O, Nx, W = base.Nout_size, base.Nx_size, base.seg_width
    if segments is None:
        segments = range(base.num_segments)
    directions = []
    for s in segments:
        K_seg = base.K_pieces_fixed[s].view(O, Nx, W)
        a_seg = base.a_pieces_fixed[s].view(O, W)
        weights = a_seg.abs()
        eps = torch.finfo(K_seg.dtype).eps
        if weights.sum() > eps:
            d = (K_seg * weights.unsqueeze(1)).sum(dim=2) / (weights.sum(dim=1, keepdim=True) + eps)
        else:
            d = K_seg[:, :, 0]
        norms = torch.linalg.vector_norm(d, dim=1, keepdim=True).clamp_min(eps)
        directions.append((d / norms).detach().cpu())
    return directions


def pairwise_cosine(directions):
    """Compute matrix of |cos(theta)| between all segment K-directions.

    directions : list of (O, Nx) tensors
    Returns (S, S) matrix of max |cos(theta)| over outputs.
    """
    S = len(directions)
    mat = torch.zeros(S, S)
    for i in range(S):
        for j in range(i + 1, S):
            cos = (directions[i] * directions[j]).sum(dim=1).abs()
            mat[i, j] = cos.max().item()
            mat[j, i] = mat[i, j]
    return mat


def zero_all_segments(model):
    """Zero all segments so only canonical-init contributions remain."""
    base = model.base_model
    all_segs = torch.arange(base.num_segments, device=base.device)
    base._zero_segments(all_segs)
    base._refresh_parameters_from_fixed()
