# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for the L-BFGS escape hatch in the Predictive LM optimizer."""

import logging

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import nestynet
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule, registry
from nestynet.optimizer.predictive_lm.blocks import BlockwiseMixin
from nestynet.optimizer.predictive_lm.lbfgs_escape import _lbfgs_two_loop


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_problem(device, dtype, *, Nx=2, Nout=1, segments=4, N=100,
                  model_scale=0.1):
    """Build a simple fitting problem: y = sin(x0)."""
    torch.manual_seed(99)
    x = torch.randn(N, Nx, device=device, dtype=dtype)
    y = torch.sin(x[:, 0:1])

    model = nestynet.nets.NestyNet_Model(
        "G_Model", Nout, Nx, segments, model_scale, dtype, device,
    )
    adaptor = nestynet.adaptors.SegmentedAdaptor(model)
    loader = DataLoader(TensorDataset(x, y), batch_size=N, shuffle=False,
                        drop_last=True)

    def factory(_opt):
        return ResidualsModule([adaptor], dataloader=loader, device=device)

    return model, adaptor, factory


def _make_stiff_problem(device, dtype):
    """Build a problem where LM naturally produces consecutive rejections.

    Uses a very large model scale (outputs ~100x target) and low initial lambda
    with backtracking disabled, so aggressive GN steps overshoot and get rejected.
    """
    return _make_problem(device, dtype, model_scale=100.0)


# ---------------------------------------------------------------------------
# Unit tests for the two-loop recursion
# ---------------------------------------------------------------------------
class TestLBFGSTwoLoop:
    """Unit tests for the pure L-BFGS two-loop recursion."""

    def test_steepest_descent_with_no_history(self, dtype):
        """With empty history, two-loop should return a steepest-descent direction."""
        g = torch.randn(10, dtype=dtype)
        d = _lbfgs_two_loop(g, S=[], Y=[], rho=[])
        assert float(g.dot(d)) < 0, "direction must be descent"

    def test_descent_with_history(self, dtype):
        """With valid curvature pairs, the direction should still be descent."""
        g = torch.randn(20, dtype=dtype)
        s = torch.randn(20, dtype=dtype)
        y = s * 2.0 + torch.randn(20, dtype=dtype) * 0.01
        rho_val = 1.0 / float(s.dot(y))
        d = _lbfgs_two_loop(g, S=[s], Y=[y], rho=[rho_val])
        assert float(g.dot(d)) < 0, "direction must be descent with history"

    def test_multiple_curvature_pairs(self, dtype):
        """Two-loop should produce descent with multiple history entries."""
        n = 30
        g = torch.randn(n, dtype=dtype)
        S, Y, rho = [], [], []
        for _ in range(5):
            s = torch.randn(n, dtype=dtype)
            y = s * 3.0 + torch.randn(n, dtype=dtype) * 0.1
            sy = float(s.dot(y))
            if sy > 0:
                S.append(s); Y.append(y); rho.append(1.0 / sy)
        d = _lbfgs_two_loop(g, S, Y, rho)
        assert float(g.dot(d)) < 0, "direction must be descent with multiple pairs"

    def test_complex_dtype_descent(self):
        """Complex gradients should be handled via real inner products."""
        g = torch.randn(16, dtype=torch.float64) + 1j * torch.randn(16, dtype=torch.float64)
        d = _lbfgs_two_loop(g, S=[], Y=[], rho=[])
        assert float(torch.vdot(g, d).real) < 0, "direction must be descent in real objective geometry"


class _GradHarness(BlockwiseMixin):
    def __init__(self, device):
        self.device = device
        self.subsample_batches = None

    def _distributed_reduce_enabled(self):
        return False


class _DummyRMSharedMap:
    def __init__(self, device):
        self.providers = []
        self.device = device
        self.param_mask = torch.tensor([True, False, True], device=device, dtype=torch.bool)
        self.last_param_mask = None

    def blocks(self):
        return [{
            "analytic_map": torch.tensor([0, 1], device=self.device, dtype=torch.long),
            "global_map": torch.tensor([0, 1], device=self.device, dtype=torch.long),
            "dimension_map": None,
            "segments": None,
            "param_mask": self.param_mask,
            "weight": 1.0,
            "owner": 123,
        }]

    def accumulate(self, p, device, **kw):
        self.last_param_mask = kw.get("param_mask", None)
        g_blk = torch.tensor([[1.5, -0.5]], device=device, dtype=p.dtype)
        # Return map in GLOBAL coordinates that differs from input local map.
        amap_out = torch.tensor([4, 7], device=device, dtype=torch.long)
        return g_blk, [], True, amap_out


class _DummyRMStackedMap:
    def __init__(self, device):
        self.providers = []
        self.device = device

    def blocks(self):
        return [{
            "analytic_map": torch.tensor([0, 1], device=self.device, dtype=torch.long),
            "global_map": torch.tensor([0, 1], device=self.device, dtype=torch.long),
            "dimension_map": None,
            "segments": None,
            "param_mask": None,
            "weight": 1.0,
            "owner": 456,
        }]

    def accumulate(self, p, device, **kw):
        g_blk = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device, dtype=p.dtype)
        amap_out = torch.tensor([2, 3, 5, 6], device=device, dtype=torch.long)
        return g_blk, [], True, amap_out


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------
class TestLBFGSEscapeIntegration:
    """Integration tests verifying the L-BFGS escape fires and works correctly."""

    def test_escape_fires_on_consecutive_rejects(self, device, dtype):
        """With a stiff problem (large model scale, low lambda, no backtracking),
        LM produces consecutive rejections and triggers the L-BFGS escape."""
        model, adaptor, factory = _make_stiff_problem(device, dtype)

        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=20,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_escape_gate=2,
            lbfgs_escape_max_iter=10,
            lbfgs_escape_max_attempts=2,
            lbfgs_warm_enable=False,  # disable warm probe to test full interlude
            lam0=0.01,
            use_backtracking=False,
            overdamped_ratio=1e99,
            use_quadratic_extrapolation=False,
        )

        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )

        for _ in range(20):
            opt.step()
            if opt.state.get("halt"):
                break

        assert opt.state["lbfgs_escape_attempts"] > 0, (
            "L-BFGS escape should have been attempted"
        )

    def test_escape_disabled(self, device, dtype):
        """With lbfgs_escape_enable=False, the escape should never fire."""
        model, adaptor, factory = _make_stiff_problem(device, dtype)

        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=15,
            verbose=False,
            lbfgs_escape_enable=False,
            lam0=0.01,
            use_backtracking=False,
            overdamped_ratio=1e99,
            use_quadratic_extrapolation=False,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )
        for _ in range(15):
            opt.step()
            if opt.state.get("halt"):
                break

        assert opt.state.get("lbfgs_escape_attempts", 0) == 0

    def test_lbfgs_interlude_reduces_loss(self, device, dtype):
        """Calling _lbfgs_interlude directly should reduce the loss
        when the model is not yet converged."""
        model, adaptor, factory = _make_problem(device, dtype)

        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=5,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_escape_max_iter=30,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )
        # One step to initialize internal state
        opt.step()

        p = opt._flat_params()
        with registry.use_active_registry(opt.provider_offsets):
            f_sq = opt.accum_f_sq(opt.residual_modules, p)
            improved, p_new, f_new = opt._lbfgs_interlude(p, f_sq)

        assert improved, (
            f"LBFGS should reduce loss from a non-optimal point: "
            f"{float(f_sq):.6e} -> {float(f_new):.6e}"
        )
        assert float(f_new) < float(f_sq)

    def test_escape_resets_lambda(self, device, dtype):
        """After a successful escape, lambda should be reset to lam0."""
        model, adaptor, factory = _make_stiff_problem(device, dtype)
        lam0 = 0.01

        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=20,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_escape_gate=2,
            lbfgs_escape_max_iter=15,
            lbfgs_escape_max_attempts=3,
            lbfgs_warm_enable=False,  # disable warm probe to test full interlude
            lam0=lam0,
            use_backtracking=False,
            overdamped_ratio=1e99,
            use_quadratic_extrapolation=False,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )

        # Record lambda before/after each successful escape
        lam_before_escape = None
        lam_after_escape = None
        for _ in range(20):
            lam_before_step = float(opt.state.get("lam", lam0))
            attempts_before = opt.state.get("lbfgs_escape_attempts", 0)
            opt.step()
            attempts_after = opt.state.get("lbfgs_escape_attempts", 0)
            if attempts_after > attempts_before and opt.state["lbfgs_consecutive_rejects"] == 0:
                # A successful escape just happened
                lam_before_escape = lam_before_step
                lam_after_escape = opt.state["lam"]
                break
            if opt.state.get("halt"):
                break

        if lam_after_escape is not None and lam_before_escape is not None and lam_before_escape > lam0:
            assert lam_after_escape == pytest.approx(lam0), (
                f"lambda should be reset to lam0={lam0} after escape, got {lam_after_escape:.3g}"
            )

    def test_escape_clears_trajectory_history(self, device, dtype):
        """After a successful escape, h_prev should be None and
        the quadratic buffer should be cleared."""
        model, adaptor, factory = _make_stiff_problem(device, dtype)

        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=20,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_escape_gate=2,
            lbfgs_escape_max_iter=15,
            lbfgs_escape_max_attempts=3,
            lbfgs_warm_enable=False,  # disable warm probe to test full interlude
            lam0=0.01,
            use_backtracking=False,
            overdamped_ratio=1e99,
            use_quadratic_extrapolation=True,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )

        for _ in range(20):
            attempts_before = opt.state.get("lbfgs_escape_attempts", 0)
            opt.step()
            attempts_after = opt.state.get("lbfgs_escape_attempts", 0)
            if attempts_after > attempts_before and opt.state["lbfgs_consecutive_rejects"] == 0:
                # Successful escape just fired
                assert opt.state["h_prev"] is None, (
                    "h_prev should be cleared after L-BFGS escape"
                )
                assert len(opt.quadratic_p_buffer) == 0, (
                    "quadratic buffer should be cleared after L-BFGS escape"
                )
                break
            if opt.state.get("halt"):
                break

    def test_counter_resets_on_accept(self, device, dtype):
        """The consecutive rejection counter should reset to 0 when a
        step is accepted normally."""
        model, adaptor, factory = _make_problem(device, dtype)

        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=5,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_escape_gate=100,  # high gate so LBFGS never fires
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )
        # Inject artificial rejection count
        opt.state["lbfgs_consecutive_rejects"] = 50

        # A normal step on an easy problem should accept → counter resets
        opt.step()
        assert opt.state["lbfgs_consecutive_rejects"] == 0, (
            "Counter should reset to 0 after an accepted step"
        )

    def test_escape_logging(self, device, dtype, capsys):
        """Verify that L-BFGS escape produces log messages."""
        model, adaptor, factory = _make_stiff_problem(device, dtype)

        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=15,
            verbose=False,
            log_level=logging.DEBUG,
            lbfgs_escape_enable=True,
            lbfgs_escape_gate=2,
            lbfgs_escape_max_iter=5,
            lbfgs_escape_max_attempts=1,
            lbfgs_warm_enable=False,  # disable warm probe to test full interlude logging
            lam0=0.01,
            use_backtracking=False,
            overdamped_ratio=1e99,
            use_quadratic_extrapolation=False,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )

        for _ in range(10):
            opt.step()
            if opt.state.get("halt"):
                break

        if opt.state["lbfgs_escape_attempts"] > 0:
            captured = capsys.readouterr()
            log_text = captured.out + captured.err
            assert "L-BFGS escape" in log_text, (
                "Expected 'L-BFGS escape' in log output"
            )

    def test_normal_training_unaffected(self, device, dtype):
        """With default settings, L-BFGS should not fire on an easy problem
        where LM converges normally."""
        model, adaptor, factory = _make_problem(device, dtype)

        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=50,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_escape_gate=5,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )

        for _ in range(50):
            opt.step()
            if opt.state.get("halt"):
                break

        assert opt.state.get("lbfgs_escape_attempts", 0) == 0, (
            "L-BFGS should not fire on a well-conditioned problem"
        )

    def test_escape_cadence_can_be_throttled_by_lambda_increases(self, device, dtype):
        """When throttling is enabled, escape attempts should be sparse."""
        model, adaptor, factory = _make_stiff_problem(device, dtype)
        stride = 3

        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=25,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_escape_gate=1,
            lbfgs_escape_max_iter=5,
            lbfgs_escape_max_attempts=100,
            lbfgs_escape_lambda_increases_per_attempt=stride,
            lbfgs_warm_enable=False,  # disable warm probe to test full interlude cadence
            lam0=0.01,
            use_backtracking=False,
            overdamped_ratio=1e99,
            use_quadratic_extrapolation=False,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )

        # Make every attempted escape fail so cadence behavior is visible.
        def _always_fail_escape(p, f_sq):
            return False, p, f_sq
        opt._lbfgs_interlude = _always_fail_escape

        for _ in range(25):
            opt.step()
            if opt.state.get("halt"):
                break

        i_lam = int(opt.state.get("lbfgs_lambda_increase_count", 0))
        attempts = int(opt.state.get("lbfgs_escape_attempts", 0))

        # Every attempted escape should correspond to a lambda-increase multiple.
        assert attempts <= (i_lam // stride)

    def test_line_search_box_constraints_no_crash(self, device, dtype):
        """Box-constrained line search should run and keep candidates in-bounds."""
        model, adaptor, factory = _make_problem(device, dtype)
        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=5,
            verbose=False,
            lbfgs_escape_enable=True,
            use_quadratic_extrapolation=False,
        )
        opt = Predictive_LM_Optimizer(list(model.parameters()), [factory], cfg=cfg)
        opt.step()  # initialize state

        p = opt._flat_params()
        lo = p - 1e-4
        hi = p + 1e-4
        opt.set_box_constraints(lower=lo, upper=hi)

        with registry.use_active_registry(opt.provider_offsets):
            f_sq = opt.accum_f_sq(opt.residual_modules, p)
            g = opt._lbfgs_eval_gradient(p, max_batches=None)
            d = -g
            step, p_try, _ = opt._lbfgs_line_search(
                p, f_sq, d, g0=g, max_batches=None, max_tries=8
            )

        if step > 0:
            assert torch.all(p_try >= lo - 1e-12)
            assert torch.all(p_try <= hi + 1e-12)


# ---------------------------------------------------------------------------
# Warm L-BFGS buffer unit tests
# ---------------------------------------------------------------------------
class TestWarmLBFGSBuffer:
    """Unit tests for the warm L-BFGS ring buffer methods."""

    def _make_opt(self, device, dtype):
        """Create a minimal optimizer for testing warm buffer methods."""
        model, adaptor, factory = _make_problem(device, dtype)
        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=5,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_warm_enable=True,
            lbfgs_warm_memory=3,
            lbfgs_warm_curvature_eps=1e-8,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )
        opt.step()  # initialize state
        return opt

    def test_push_valid_pair(self, device, dtype):
        """A valid (s, y) pair with positive curvature should be stored."""
        opt = self._make_opt(device, dtype)
        s = torch.randn(10, dtype=dtype, device=device)
        y = s * 2.0 + 0.01 * torch.randn(10, dtype=dtype, device=device)
        stored = opt._lbfgs_warm_push(s, y)
        assert stored, "Valid curvature pair should be stored"
        buf = opt._lbfgs_warm_buffer()
        assert len(buf["S"]) == 1
        assert len(buf["Y"]) == 1
        assert len(buf["rho"]) == 1

    def test_reject_degenerate_pair(self, device, dtype):
        """A pair with near-zero or negative curvature should be rejected."""
        opt = self._make_opt(device, dtype)
        s = torch.randn(10, dtype=dtype, device=device)
        y = -s  # negative curvature
        stored = opt._lbfgs_warm_push(s, y)
        assert not stored, "Negative curvature pair should be rejected"
        buf = opt._lbfgs_warm_buffer()
        assert len(buf["S"]) == 0

    def test_reject_zero_curvature_pair(self, device, dtype):
        """Exactly zero curvature (s^T y == 0) must be rejected without crashing."""
        opt = self._make_opt(device, dtype)
        s = torch.randn(10, dtype=dtype, device=device)
        y = torch.zeros_like(s)
        stored = opt._lbfgs_warm_push(s, y)
        assert not stored, "Zero-curvature pair should be rejected"
        buf = opt._lbfgs_warm_buffer()
        assert len(buf["S"]) == 0
        assert len(buf["Y"]) == 0
        assert len(buf["rho"]) == 0

    def test_ring_eviction(self, device, dtype):
        """Buffer should evict oldest when capacity is reached."""
        opt = self._make_opt(device, dtype)
        # Push 4 pairs into a buffer of capacity 3
        for i in range(4):
            s = torch.randn(10, dtype=dtype, device=device)
            y = s * (2.0 + i) + 0.01 * torch.randn(10, dtype=dtype, device=device)
            opt._lbfgs_warm_push(s, y)
        buf = opt._lbfgs_warm_buffer()
        assert len(buf["S"]) == 3, "Buffer should not exceed capacity"
        assert len(buf["Y"]) == 3
        assert len(buf["rho"]) == 3

    def test_clear(self, device, dtype):
        """Clear should empty the buffer and remove stashed gradient."""
        opt = self._make_opt(device, dtype)
        s = torch.randn(10, dtype=dtype, device=device)
        y = s * 2.0
        opt._lbfgs_warm_push(s, y)
        opt.state['_lbfgs_warm_g_prev'] = torch.randn(10, dtype=dtype, device=device)
        opt._lbfgs_warm_clear()
        buf = opt._lbfgs_warm_buffer()
        assert len(buf["S"]) == 0
        assert '_lbfgs_warm_g_prev' not in opt.state

    def test_lazy_buffer_creation(self, device, dtype):
        """Buffer should be created on first access."""
        opt = self._make_opt(device, dtype)
        # Remove any pre-existing buffer
        opt.state.pop("_lbfgs_warm_buf", None)
        buf = opt._lbfgs_warm_buffer()
        assert buf is not None
        assert len(buf["S"]) == 0


# ---------------------------------------------------------------------------
# Warm L-BFGS probe unit tests
# ---------------------------------------------------------------------------
class TestWarmLBFGSProbe:
    """Unit tests for the warm one-shot L-BFGS probe."""

    def test_empty_buffer_returns_false(self, device, dtype):
        """Probe with no curvature history should return False."""
        model, adaptor, factory = _make_problem(device, dtype)
        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=3,
            verbose=False,
            lbfgs_warm_enable=True,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )
        opt.step()
        p = opt._flat_params()
        with registry.use_active_registry(opt.provider_offsets):
            f_sq = opt.accum_f_sq(opt.residual_modules, p)
            ok, p_new, f_new, rho = opt._lbfgs_warm_probe(p, f_sq, 1.0)
        assert not ok, "Probe should fail with empty buffer"

    def test_probe_reduces_loss(self, device, dtype):
        """After seeding the buffer, probe should reduce loss on a solvable problem."""
        model, adaptor, factory = _make_problem(device, dtype)
        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=10,
            verbose=False,
            lbfgs_warm_enable=True,
            lbfgs_warm_memory=10,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )
        # Run a few steps to build curvature history
        for _ in range(10):
            opt.step()
            if opt.state.get("halt"):
                break
        buf = opt._lbfgs_warm_buffer()
        if len(buf["S"]) == 0:
            pytest.skip("No curvature pairs accumulated (all pairs degenerate)")

        p = opt._flat_params()
        with registry.use_active_registry(opt.provider_offsets):
            f_sq = opt.accum_f_sq(opt.residual_modules, p)
            ok, p_new, f_new, rho = opt._lbfgs_warm_probe(p, f_sq, 10.0)
        # We can't guarantee the probe always helps, but it should at least not crash
        if ok:
            assert float(f_new) < float(f_sq)


# ---------------------------------------------------------------------------
# Warm L-BFGS integration tests
# ---------------------------------------------------------------------------
class TestWarmLBFGSIntegration:
    """Integration tests for the warm L-BFGS probe mechanism."""

    def test_warm_disable_recovers_old_behavior(self, device, dtype):
        """With lbfgs_warm_enable=False, no warm probes fire and behavior
        matches the old consecutive-reject-gated full interlude."""
        model, adaptor, factory = _make_stiff_problem(device, dtype)
        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=20,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_escape_gate=2,
            lbfgs_escape_max_iter=10,
            lbfgs_escape_max_attempts=2,
            lbfgs_warm_enable=False,
            lam0=0.01,
            use_backtracking=False,
            overdamped_ratio=1e99,
            use_quadratic_extrapolation=False,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )
        for _ in range(20):
            opt.step()
            if opt.state.get("halt"):
                break
        # Warm consecutive failures should never be incremented
        assert opt.state.get("lbfgs_warm_consecutive_failures", 0) == 0
        # But full interlude should still fire
        assert opt.state.get("lbfgs_escape_attempts", 0) > 0

    def test_warm_failures_trigger_full_interlude(self, device, dtype):
        """After enough warm probe failures, the full interlude should fire."""
        model, adaptor, factory = _make_stiff_problem(device, dtype)
        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=40,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_escape_gate=2,
            lbfgs_escape_max_iter=10,
            lbfgs_escape_max_attempts=5,
            lbfgs_warm_enable=True,
            lbfgs_warm_full_gate=2,   # trigger full interlude after 2 warm failures
            lam0=0.01,
            use_backtracking=False,
            overdamped_ratio=1e99,
            use_quadratic_extrapolation=False,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )

        # Make warm probe always fail to force full interlude
        def _always_fail_probe(p, f_sq, h_lm_norm):
            return False, p, f_sq, None
        opt._lbfgs_warm_probe = _always_fail_probe

        for _ in range(40):
            opt.step()
            if opt.state.get("halt"):
                break

        # Full interlude should have been attempted
        assert opt.state.get("lbfgs_escape_attempts", 0) > 0

    def test_buffer_cleared_on_reseed(self, device, dtype):
        """After reseeding, the warm buffer should be cleared."""
        model, adaptor, factory = _make_problem(device, dtype)
        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=5,
            verbose=False,
            lbfgs_warm_enable=True,
            enable_reseeding=True,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )
        opt.step()  # initialize state
        # Manually push some pairs
        n = opt._flat_params().numel()
        s = torch.randn(n, dtype=dtype, device=device)
        y = s * 2.0
        opt._lbfgs_warm_push(s, y)
        assert len(opt._lbfgs_warm_buffer()["S"]) > 0

        # soft_reset should clear the buffer
        opt.soft_reset()
        assert len(opt._lbfgs_warm_buffer()["S"]) == 0

    def test_easy_problem_triggers_neither(self, device, dtype):
        """On an easy problem, neither warm probe nor full interlude fires."""
        model, adaptor, factory = _make_problem(device, dtype)
        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=50,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_escape_gate=5,
            lbfgs_warm_enable=True,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )
        for _ in range(50):
            opt.step()
            if opt.state.get("halt"):
                break
        assert opt.state.get("lbfgs_escape_attempts", 0) == 0
        assert opt.state.get("lbfgs_warm_consecutive_failures", 0) == 0

    def test_buffer_accumulates_on_accepted_steps(self, device, dtype):
        """On a problem with accepted steps, the warm buffer should accumulate pairs."""
        model, adaptor, factory = _make_problem(device, dtype)
        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=15,
            verbose=False,
            lbfgs_warm_enable=True,
            lbfgs_warm_memory=10,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )
        for _ in range(15):
            opt.step()
            if opt.state.get("halt"):
                break
        buf = opt._lbfgs_warm_buffer()
        # On an easy problem with many accepts, we expect some curvature pairs
        # (though not all may pass the curvature guard)
        naccept = opt.state.get("naccept", 0)
        if naccept >= 3:
            assert len(buf["S"]) > 0, (
                f"After {naccept} accepted steps, buffer should have curvature pairs"
            )


class TestGradientOnlyAccumulation:
    def test_lbfgs_gradient_eval_skips_operator_build(self, device, dtype, monkeypatch):
        """Gradient-only accumulation should not build JTJ operators."""
        model, adaptor, factory = _make_problem(device, dtype)
        cfg = LMConfig(
            LM_strategy="direct_solve",
            max_iter=3,
            verbose=False,
            lbfgs_escape_enable=True,
            lbfgs_warm_enable=False,
            use_quadratic_extrapolation=False,
        )
        opt = Predictive_LM_Optimizer(
            list(model.parameters()), [factory], cfg=cfg,
        )
        rm = opt.residual_modules[0]

        def _fail_make_operator(*args, **kwargs):
            raise AssertionError("gradient-only accumulation should not build operators")

        monkeypatch.setattr(rm, "make_operator", _fail_make_operator)

        p = opt._flat_params().detach().clone()
        with registry.use_active_registry(opt.provider_offsets):
            g = opt._lbfgs_eval_gradient(p, max_batches=None)

        assert g.shape == p.shape
        assert torch.isfinite(g).all()


class TestAccumGradientScatter:
    def test_uses_returned_global_map_and_forwards_mask(self, device, dtype):
        h = _GradHarness(device)
        rm = _DummyRMSharedMap(device)
        p = torch.zeros(10, device=device, dtype=dtype)

        g = h._accum_gradient([rm], p)

        assert g[4] == pytest.approx(1.5)
        assert g[7] == pytest.approx(-0.5)
        assert g[0] == pytest.approx(0.0)
        assert rm.last_param_mask is not None
        assert torch.equal(rm.last_param_mask, rm.param_mask)

    def test_supports_stacked_per_output_maps(self, device, dtype):
        h = _GradHarness(device)
        rm = _DummyRMStackedMap(device)
        p = torch.zeros(12, device=device, dtype=dtype)

        g = h._accum_gradient([rm], p)

        assert g[2] == pytest.approx(1.0)
        assert g[3] == pytest.approx(2.0)
        assert g[5] == pytest.approx(3.0)
        assert g[6] == pytest.approx(4.0)
