# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

from nestynet.nets.p_time_model import P_Time_Model

torch.set_default_dtype(torch.float64)

SEED = 42
NX = 3
SEGMENTS = 4
BATCH = 6


def _mk_model():
    torch.manual_seed(SEED)
    return P_Time_Model(
        Nout_size=1,
        Nx_size=NX,
        num_segments=SEGMENTS,
        model_scale=0.1,
        dtype=torch.float64,
        device=torch.device("cpu"),
        seg_width=NX,
        time_basis_dim=2,
        t_center=0.0,
        t_scale=1.0,
    )


def _sample_data():
    x = torch.randn(BATCH, NX, dtype=torch.float64)
    t = torch.randn(BATCH, dtype=torch.float64)
    y = torch.randn(BATCH, 1, dtype=torch.float64)
    return x, t, y


@pytest.mark.parametrize(
    "segments",
    [
        torch.tensor([0, 1, 2]),       # subset (missing segment 3)
        torch.tensor([0, 1, 2, 2]),    # duplicate + missing segment 3
        torch.tensor([0, 1, 2, 4]),    # out-of-range index
    ],
)
def test_build_cache_rejects_invalid_segment_sets(segments):
    bm = _mk_model()
    x, t, y = _sample_data()
    with pytest.raises((RuntimeError, IndexError), match="segments active exactly once|index out of range"):
        bm.build_cache((x, t, y), segments)


def test_build_cache_accepts_full_permutation():
    bm = _mk_model()
    x, t, y = _sample_data()
    segments = torch.tensor([3, 1, 0, 2])
    cache = bm.build_cache((x, t, y), segments)
    assert cache["S"] == SEGMENTS
    assert cache["Pseg"] == bm.T * (1 + NX + (NX * (NX + 1)) // 2)


@pytest.mark.parametrize(
    "segments",
    [
        torch.tensor([0, 1, 2]),       # subset
        torch.tensor([0, 1, 2, 2]),    # duplicate + missing
    ],
)
def test_uncached_jacobians_reject_invalid_segment_sets(segments):
    bm = _mk_model()
    x, t, _y = _sample_data()
    with pytest.raises(RuntimeError, match="segments active exactly once"):
        bm.analytic_jacobian(x, t, segments)
    with pytest.raises(RuntimeError, match="segments active exactly once"):
        bm.grad_analytic_jacobian(x, t, segments)


def test_uncached_jacobians_accept_full_permutation():
    bm = _mk_model()
    x, t, _y = _sample_data()
    segments = torch.tensor([2, 0, 3, 1])
    J = bm.analytic_jacobian(x, t, segments)
    GJ = bm.grad_analytic_jacobian(x, t, segments)
    assert J.shape == (BATCH, 1, SEGMENTS * bm.T * (1 + NX + (NX * (NX + 1)) // 2))
    assert GJ.shape == (BATCH, 1, NX, SEGMENTS * bm.T * (1 + NX + (NX * (NX + 1)) // 2))
