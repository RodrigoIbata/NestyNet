# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.default_setup import initialize_environment


@pytest.fixture(scope="session", autouse=True)
def _initialize_environment():
    """Initialize the test environment with a fixed seed."""
    initialize_environment(42)
    torch.set_default_dtype(torch.float64)


@pytest.fixture(scope="session")
def nn():
    """Provide the nestynet module."""
    return nestynet


@pytest.fixture(scope="session")
def device():
    """Provide the device for tests (CPU)."""
    return torch.device("cpu")


@pytest.fixture(scope="session")
def dtype():
    """Provide the dtype for tests (float64)."""
    return torch.float64


@pytest.fixture(scope="session")
def rng():
    """Provide a random number generator."""
    return torch.Generator().manual_seed(42)


@pytest.fixture(scope="function", params=['G_Model', 'P_Model', 'T_Model'])
def small_model(request, device, dtype):
    """Provide a small segmented model for testing (parametrized across model types)."""
    Nout = 1
    Nx = 3
    segments = 8
    scale = 0.1

    model = nestynet.nets.NestyNet_Model(
        model_base_name=request.param,
        Nout_size=Nout,
        Nx_size=Nx,
        num_segments=segments,
        model_scale=scale,
        dtype=dtype,
        device=device
    )
    return model


@pytest.fixture(scope="function")
def provider(small_model):
    """Provide a SegmentedAdaptor wrapping the small_model."""
    return nestynet.adaptors.SegmentedAdaptor(small_model)


@pytest.fixture(scope="function")
def toy_batch(device, dtype):
    """Provide a small batch of test data (X, y)."""
    B = 4  # batch size
    Nx = 3  # input dimension
    Nout = 1  # output dimension

    X = torch.randn(B, Nx, dtype=dtype, device=device)
    y = torch.randn(B, Nout, dtype=dtype, device=device)
    return X, y
