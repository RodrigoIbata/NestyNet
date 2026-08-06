# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""Hermitian prediction contracts for blockwise direct solves."""

from types import SimpleNamespace

import torch

from nestynet.optimizer.predictive_lm.blocks import BlockwiseMixin, _ClusterCollected


def test_complex_batched_block_prediction_matches_dense_quadratic_model():
    torch.manual_seed(941)
    size = 5
    raw = torch.randn(size, size, dtype=torch.complex128)
    normal = raw.mH @ raw + torch.eye(size, dtype=torch.complex128)
    damping = 0.2
    system = normal + damping * torch.eye(size, dtype=torch.complex128)
    gradient = torch.randn(size, dtype=torch.complex128)
    expected_step = torch.linalg.solve(system, -gradient)
    expected_prediction = (
        -torch.vdot(gradient, expected_step)
        - 0.5 * torch.vdot(expected_step, normal @ expected_step)
    ).real

    collected = _ClusterCollected(
        cid=0,
        P_loc=size,
        A_dense=[system],
        JTJ_dense=[normal],
        g_vecs=[gradient],
        g_pure_vecs=[gradient],
        amap_rows=[torch.arange(size)],
    )
    harness = SimpleNamespace()

    BlockwiseMixin._batched_direct_solve(
        harness,
        [collected],
        damping,
        torch.device("cpu"),
        torch.complex128,
    )

    torch.testing.assert_close(collected.h_solutions[0], expected_step)
    torch.testing.assert_close(
        collected.pred_reductions[0],
        expected_prediction,
    )
