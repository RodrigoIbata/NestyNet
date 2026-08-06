# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import pytest
import torch

import nestynet
from nestynet.default_setup import initialize_environment


@pytest.fixture(scope="session", autouse=True)
def _initialize_environment():
    initialize_environment(42)
    torch.set_default_dtype(torch.float64)


@pytest.fixture(scope="session")
def nn():
    return nestynet


@pytest.fixture(scope="session")
def device():
    return torch.device("cpu")


@pytest.fixture(scope="session")
def dtype():
    return torch.float64


@pytest.fixture(scope="session")
def rng():
    return torch.Generator().manual_seed(42)


@pytest.fixture(scope="function", params=["G_Model", "P_Model", "T_Model"])
def small_model(request, device, dtype):
    return nestynet.nets.NestyNet_Model(
        model_base_name=request.param,
        Nout_size=1,
        Nx_size=3,
        num_segments=8,
        model_scale=0.1,
        dtype=dtype,
        device=device,
    )


@pytest.fixture(scope="function")
def provider(small_model):
    return nestynet.adaptors.SegmentedAdaptor(small_model)


@pytest.fixture(scope="function")
def toy_batch(device, dtype):
    batch_size = 4
    input_dim = 3
    output_dim = 1
    x = torch.randn(batch_size, input_dim, dtype=dtype, device=device)
    y = torch.randn(batch_size, output_dim, dtype=dtype, device=device)
    return x, y
