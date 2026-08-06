# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.default_setup import initialize_environment
from nestynet.optimizer import registry
from nestynet.optimizer.gauss_newton_ops import SumJTJ

DTYPE = torch.float64
DEVICE = torch.device("cpu")


def _segmented_optimizer(
    *,
    local_parallel: bool,
    cache_all_batches: bool,
    batch_size: int = 64,
    min_batches: int = 2,
):
    initialize_environment(42)
    g = torch.Generator(device="cpu").manual_seed(123)
    x = torch.randn(256, 2, dtype=DTYPE, generator=g)
    y = torch.randn(256, 1, dtype=DTYPE, generator=g)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=True)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", 1, 2, 8, 0.1, DTYPE, DEVICE,
    ).to(DEVICE).to(DTYPE)

    def seg_factory(dataloader):
        def factory(_opt):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(8))
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt],
                dataloader=dataloader,
                device=DEVICE,
                cache_all_batches=cache_all_batches,
            )
        return factory

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        verbose=False,
        max_iter=5,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        enable_parameter_scaling=False,
        auto_enable_linear_refinement=False,
        linear_refinement=False,
        enable_reseeding=False,
        local_cached_parallel_direct_enable=local_parallel,
        local_cached_parallel_direct_workers=2,
        local_cached_parallel_direct_min_batches=min_batches,
    )

    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory(dl)],
        cfg=cfg,
    )
    return model, opt


def _apply_pre_block(pr, blk, theta):
    try:
        pr.pre_block(block=blk, theta=theta)
    except TypeError:
        try:
            pr.pre_block(block=blk)
        except TypeError:
            pr.pre_block(theta, segments=blk.segments)


def _one_block_accumulate(opt):
    rm = opt.residual_modules[0]
    pr = rm.providers[0]
    with registry.use_active_registry(opt.provider_offsets):
        blk = next(rm.blocks())
        _apply_pre_block(pr, blk, opt._flat_params().detach().clone())
        g_blk, ops_blk, sep_blk, amap_blk = rm.accumulate(
            opt._flat_params().detach().clone(),
            device=DEVICE,
            global_map=blk.global_map,
            analytic_map=blk.analytic_map,
            segments=blk.segments,
            dimension_map=blk.dimension_map,
            param_mask=blk.param_mask,
            weight=blk.weight,
            max_batches=None,
            owner=getattr(blk, "owner", None),
            prefer_dense_diag=True,
        )
    assert g_blk is not None
    assert sep_blk is True
    assert amap_blk is not None
    A = SumJTJ([sh.inner for sh in ops_blk[0]])
    return g_blk, A.dense()


def _run_steps(model, opt, n_steps: int = 3):
    for _ in range(n_steps):
        opt.step()
        if opt.state.get("halt"):
            break
    return torch.cat([p.detach().clone().reshape(-1) for p in model.parameters()])


def test_local_cached_parallel_accumulate_matches_serial():
    _, opt_serial = _segmented_optimizer(local_parallel=False, cache_all_batches=False)
    _, opt_parallel = _segmented_optimizer(local_parallel=True, cache_all_batches=True)

    g_serial, H_serial = _one_block_accumulate(opt_serial)
    g_parallel, H_parallel = _one_block_accumulate(opt_parallel)

    torch.testing.assert_close(g_parallel, g_serial, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(H_parallel, H_serial, rtol=1e-10, atol=1e-12)
    assert opt_parallel.state["local_cached_parallel_direct_last_mode"] == "active"


def test_local_cached_parallel_step_matches_serial():
    model_serial, opt_serial = _segmented_optimizer(local_parallel=False, cache_all_batches=False)
    model_parallel, opt_parallel = _segmented_optimizer(local_parallel=True, cache_all_batches=True)

    p_serial = _run_steps(model_serial, opt_serial, n_steps=3)
    p_parallel = _run_steps(model_parallel, opt_parallel, n_steps=3)

    torch.testing.assert_close(p_parallel, p_serial, rtol=1e-10, atol=1e-12)
    assert opt_parallel.state["local_cached_parallel_direct_used_total"] >= 1


def test_local_cached_parallel_falls_back_for_autograd_provider():
    initialize_environment(7)
    g = torch.Generator(device="cpu").manual_seed(7)
    x = torch.randn(128, 2, dtype=DTYPE, generator=g)
    y = torch.randn(128, 1, dtype=DTYPE, generator=g)
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y),
        batch_size=32,
        shuffle=False,
        drop_last=True,
    )

    model = torch.nn.Linear(2, 1, bias=True).to(DEVICE).to(DTYPE)

    def factory(_opt):
        pr = nestynet.adaptors.AutogradAdaptor(model)
        return nestynet.optimizer.ResidualsModule(
            [pr],
            dataloader=dl,
            device=DEVICE,
            cache_all_batches=True,
        )

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        verbose=False,
        max_iter=2,
        use_backtracking=False,
        use_quadratic_extrapolation=False,
        enable_parameter_scaling=False,
        auto_enable_linear_refinement=False,
        linear_refinement=False,
        enable_reseeding=False,
        local_cached_parallel_direct_enable=True,
        local_cached_parallel_direct_workers=2,
        local_cached_parallel_direct_min_batches=2,
    )

    opt = nestynet.optimizer.Predictive_LM_Optimizer(list(model.parameters()), [factory], cfg=cfg)
    opt.step()

    assert opt.state["local_cached_parallel_direct_last_mode"] == "fallback"
    assert opt.state["local_cached_parallel_direct_fallback_total"] >= 1


def test_segmented_direct_solve_batch_partition_accumulate_matches():
    _, opt_single = _segmented_optimizer(local_parallel=False, cache_all_batches=False, batch_size=256)
    _, opt_split_serial = _segmented_optimizer(local_parallel=False, cache_all_batches=False, batch_size=128)
    _, opt_split_parallel = _segmented_optimizer(local_parallel=True, cache_all_batches=True, batch_size=128)

    g_single, H_single = _one_block_accumulate(opt_single)
    g_split_serial, H_split_serial = _one_block_accumulate(opt_split_serial)
    g_split_parallel, H_split_parallel = _one_block_accumulate(opt_split_parallel)

    torch.testing.assert_close(g_split_serial, g_single, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(H_split_serial, H_single, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(g_split_parallel, g_single, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(H_split_parallel, H_single, rtol=1e-10, atol=1e-12)
    assert opt_split_parallel.state["local_cached_parallel_direct_last_mode"] == "active"


def test_segmented_direct_solve_batch_partition_step_matches():
    model_single, opt_single = _segmented_optimizer(local_parallel=False, cache_all_batches=False, batch_size=256)
    model_split_parallel, opt_split_parallel = _segmented_optimizer(local_parallel=True, cache_all_batches=True, batch_size=128)

    p_single = _run_steps(model_single, opt_single, n_steps=3)
    p_split_parallel = _run_steps(model_split_parallel, opt_split_parallel, n_steps=3)

    torch.testing.assert_close(p_split_parallel, p_single, rtol=1e-9, atol=1e-11)
    assert opt_split_parallel.state["local_cached_parallel_direct_used_total"] >= 1


def test_segmented_direct_solve_single_batch_step_matches():
    model_serial, opt_serial = _segmented_optimizer(
        local_parallel=False,
        cache_all_batches=False,
        batch_size=256,
        min_batches=1,
    )
    model_parallel, opt_parallel = _segmented_optimizer(
        local_parallel=True,
        cache_all_batches=True,
        batch_size=256,
        min_batches=1,
    )

    p_serial = _run_steps(model_serial, opt_serial, n_steps=5)
    p_parallel = _run_steps(model_parallel, opt_parallel, n_steps=5)

    torch.testing.assert_close(p_parallel, p_serial, rtol=1e-10, atol=1e-12)
    assert opt_parallel.state["local_cached_parallel_direct_last_mode"] == "active"
