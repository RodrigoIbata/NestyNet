# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.

"""End-to-end complex matfree LM contract."""

import pytest
import torch

import nestynet
from nestynet.default_setup import initialize_environment


@pytest.mark.parametrize("spla_enable", [False, True])
def test_complex_segmented_model_decreases_with_python_matfree_pcg(spla_enable):
    device = torch.device("cpu")
    dtype = torch.complex128
    initialize_environment(seed=440)
    target = nestynet.nets.NestyNet_Model(
        "Complex_G_Model",
        Nout_size=1,
        Nx_size=2,
        num_segments=3,
        model_scale=0.08,
        dtype=dtype,
        device=device,
        seg_width=1,
    )
    generator = torch.Generator().manual_seed(441)
    x = torch.randn(32, 2, generator=generator, dtype=torch.float64).to(dtype)
    y = target(x).detach()

    initialize_environment(seed=442)
    model = nestynet.nets.NestyNet_Model(
        "Complex_G_Model",
        Nout_size=1,
        Nx_size=2,
        num_segments=3,
        model_scale=0.08,
        dtype=dtype,
        device=device,
        seg_width=1,
    )
    provider = nestynet.adaptors.SegmentedAdaptor(model)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=x.shape[0],
        shuffle=False,
    )

    def factory(_optimizer):
        return nestynet.optimizer.ResidualsModule(
            [provider],
            dataloader=loader,
            device=device,
        )

    config = nestynet.optimizer.LMConfig(
        LM_strategy="matfree",
        max_iter=6,
        chisq_tol=1e-20,
        iter_info=0,
        verbose=False,
        log_to_console=False,
        log_file=None,
        colinearity_warning_enable=False,
        spla_enable=spla_enable,
        nystrom_enable=False,
        linear_refinement=False,
        use_geodesic_acceleration=False,
        use_backtracking=False,
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [factory],
        cfg=config,
    )

    losses = []
    for _ in range(4):
        loss, _ = optimizer.step()
        losses.append(float(loss))
        if optimizer.state.get("halt"):
            break

    assert len(losses) >= 2
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < losses[0]
    expected_solver = "spla" if spla_enable else "pcg"
    assert optimizer.state["pcg_info"]["solver"] == expected_solver
