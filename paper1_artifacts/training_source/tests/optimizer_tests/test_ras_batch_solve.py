# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for batched cluster solves in the RAS segment-cluster mode.

Verifies that the batched direct_solve path produces identical parameter
updates to the sequential path, and that the config gate correctly falls
back for non-direct_solve strategies.
"""

import torch

import nestynet
from nestynet.default_setup import initialize_environment

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_optimizer(
    *,
    Nout: int = 1,
    Nx: int = 2,
    segments: int = 16,
    core_size: int = 4,
    batch_solve: bool = True,
    strategy: str = "direct_solve",
    penalty_mu0: float = 0.0,
    seed: int = 42,
    n_train: int = 512,
    batch_size: int = 512,
    dtype=torch.float64,
):
    """Build a small RAS-enabled optimizer for testing."""
    initialize_environment(seed)
    device = torch.device("cpu")

    # Synthetic data
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(n_train, Nx, dtype=dtype, generator=g)
    y = torch.randn(n_train, Nout, dtype=dtype, generator=g)
    ds = torch.utils.data.TensorDataset(x, y)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=True)

    model = nestynet.nets.NestyNet_Model(
        "G_Model", Nout, Nx, segments, 0.1, dtype, device,
    ).to(device).to(dtype)

    def seg_factory(dataloader):
        def factory(_opt):
            seg_adapt = nestynet.adaptors.SegmentedAdaptor(
                model, segments=torch.arange(segments),
            )
            return nestynet.optimizer.ResidualsModule(
                providers=[seg_adapt], dataloader=dataloader, device=device,
            )
        return factory

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy=strategy,
        spla_enable=False,
        segment_cluster_enable=True,
        segment_cluster_batch_solve=batch_solve,
        segment_cluster_rebuild_every=1,
        segment_cluster_sweeps=1,
        segment_cluster_core_size=core_size,
        segment_cluster_halo_hops=1,
        segment_cluster_halo_topk=12,
        segment_cluster_graph_batches=1,
        segment_cluster_penalty_enable=(penalty_mu0 > 0),
        segment_cluster_penalty_mu0=penalty_mu0,
        segment_cluster_log=False,
        verbose=False,
        max_iter=5,
        # Disable features that add non-determinism or complicate comparison
        use_quadratic_extrapolation=False,
        use_backtracking=False,
        enable_parameter_scaling=False,
        auto_enable_linear_refinement=False,
        linear_refinement=False,
        enable_reseeding=False,
    )

    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [seg_factory(dl)],
        cfg=cfg,
    )
    return model, opt


def _run_steps(model, opt, n_steps: int = 5):
    """Run n_steps of the optimizer and return final parameter vector."""
    for _ in range(n_steps):
        opt.step()
        if opt.state.get("halt"):
            break
    return torch.cat([p.detach().clone().view(-1) for p in model.parameters()])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRASBatchSolve:
    """Compare batched vs sequential direct_solve for RAS clusters."""

    def test_batch_vs_sequential_match(self):
        """Parameter vectors after N steps must match to float64 precision."""
        # Run with batch solve ON
        m1, opt1 = _make_optimizer(batch_solve=True, seed=42)
        p1 = _run_steps(m1, opt1, n_steps=5)

        # Run with batch solve OFF (sequential path)
        m2, opt2 = _make_optimizer(batch_solve=False, seed=42)
        p2 = _run_steps(m2, opt2, n_steps=5)

        # They should be identical (both use the same linear algebra)
        rel_err = (p1 - p2).norm() / p2.norm().clamp_min(1e-30)
        assert rel_err < 1e-10, f"Batch vs sequential relative error {rel_err:.3e} exceeds tolerance"

    def test_batch_vs_sequential_with_penalty(self):
        """Same as above but with overlap penalty enabled."""
        m1, opt1 = _make_optimizer(batch_solve=True, penalty_mu0=1e-3, seed=42)
        p1 = _run_steps(m1, opt1, n_steps=5)

        m2, opt2 = _make_optimizer(batch_solve=False, penalty_mu0=1e-3, seed=42)
        p2 = _run_steps(m2, opt2, n_steps=5)

        rel_err = (p1 - p2).norm() / p2.norm().clamp_min(1e-30)
        assert rel_err < 1e-10, f"Batch vs sequential (penalty) relative error {rel_err:.3e} exceeds tolerance"

    def test_batch_multioutput(self):
        """Test with Nout > 1 (separable per-output solves)."""
        m1, opt1 = _make_optimizer(batch_solve=True, Nout=3, Nx=2, segments=12, seed=42)
        p1 = _run_steps(m1, opt1, n_steps=3)

        m2, opt2 = _make_optimizer(batch_solve=False, Nout=3, Nx=2, segments=12, seed=42)
        p2 = _run_steps(m2, opt2, n_steps=3)

        rel_err = (p1 - p2).norm() / p2.norm().clamp_min(1e-30)
        assert rel_err < 1e-10, f"Batch vs sequential (multi-output) relative error {rel_err:.3e} exceeds tolerance"

    def test_explicit_strategy_uses_sequential(self):
        """With LM_strategy='explicit', batch path should not activate (falls back to sequential)."""
        # This just verifies it runs without error; explicit uses _lm_linear_step_local
        m1, opt1 = _make_optimizer(batch_solve=True, strategy="explicit", seed=42)
        p1 = _run_steps(m1, opt1, n_steps=3)
        # Should complete without error
        assert p1.isfinite().all(), "Non-finite parameters after explicit strategy run"

    def test_single_cluster_per_color_uses_sequential(self):
        """When core_size is large enough that each color has only 1 cluster,
        the batch gate condition (len(cids) > 1) causes fallback to sequential."""
        # core_size=100 with 16 segments means ~1 cluster -> 1 cluster per color
        m1, opt1 = _make_optimizer(batch_solve=True, core_size=100, segments=16, seed=42)
        p1 = _run_steps(m1, opt1, n_steps=3)

        m2, opt2 = _make_optimizer(batch_solve=False, core_size=100, segments=16, seed=42)
        p2 = _run_steps(m2, opt2, n_steps=3)

        rel_err = (p1 - p2).norm() / p2.norm().clamp_min(1e-30)
        assert rel_err < 1e-10, f"Single-cluster fallback relative error {rel_err:.3e} exceeds tolerance"

    def test_batch_with_parameter_scaling(self):
        """Test batch solve with parameter scaling enabled."""
        def _make_scaled(batch_solve):
            initialize_environment(42)
            device = torch.device("cpu")
            dtype = torch.float64

            g = torch.Generator(device="cpu").manual_seed(42)
            x = torch.randn(512, 2, dtype=dtype, generator=g)
            y = torch.randn(512, 1, dtype=dtype, generator=g)
            ds = torch.utils.data.TensorDataset(x, y)
            dl = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False, drop_last=True)

            model = nestynet.nets.NestyNet_Model("G_Model", 1, 2, 16, 0.1, dtype, device)

            def seg_factory(dataloader):
                def factory(_opt):
                    seg_adapt = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(16))
                    return nestynet.optimizer.ResidualsModule(
                        providers=[seg_adapt], dataloader=dataloader, device=device,
                    )
                return factory

            cfg = nestynet.optimizer.LMConfig(
                LM_strategy="direct_solve",
                spla_enable=False,
                segment_cluster_enable=True,
                segment_cluster_batch_solve=batch_solve,
                segment_cluster_rebuild_every=1,
                segment_cluster_sweeps=1,
                segment_cluster_core_size=4,
                segment_cluster_halo_hops=1,
                segment_cluster_halo_topk=12,
                segment_cluster_graph_batches=1,
                segment_cluster_penalty_enable=False,
                segment_cluster_log=False,
                verbose=False,
                max_iter=5,
                use_quadratic_extrapolation=False,
                use_backtracking=False,
                # Enable parameter scaling immediately
                enable_parameter_scaling=True,
                scaling_min_accepted_steps=0,
                parameter_scaling_iter_min=0,
                scaling_lam_over_medJ_thresh=1e30,
                # Force both local paths through the overdamped-gradient shortcut.
                overdamped_grad_ratio=-1.0,
                auto_enable_linear_refinement=False,
                linear_refinement=False,
                enable_reseeding=False,
            )

            opt = nestynet.optimizer.Predictive_LM_Optimizer(
                list(model.parameters()), [seg_factory(dl)], cfg=cfg,
            )
            # Force scaling on
            opt.parameter_scaling = True
            return model, opt

        m1, opt1 = _make_scaled(batch_solve=True)
        p1 = _run_steps(m1, opt1, n_steps=5)

        m2, opt2 = _make_scaled(batch_solve=False)
        p2 = _run_steps(m2, opt2, n_steps=5)

        rel_err = (p1 - p2).norm() / p2.norm().clamp_min(1e-30)
        assert rel_err < 1e-10, f"Batch vs sequential (param scaling) relative error {rel_err:.3e} exceeds tolerance"
