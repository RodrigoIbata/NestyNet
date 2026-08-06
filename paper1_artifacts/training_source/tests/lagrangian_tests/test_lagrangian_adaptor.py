# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Tests for LagrangianStepAdaptor."""

import pytest
import torch

import nestynet
from nestynet.adaptors import DynamicsSequentialAdaptor, LagrangianStepAdaptor, SegmentedAdaptor


@pytest.fixture(scope="module")
def setup():
    torch.set_default_dtype(torch.float64)
    device = torch.device('cpu')
    d = 1  # 1 DOF → Nx=2
    num_segments = 8
    net = nestynet.nets.NestyNet_Model(
        "G_Model", Nout_size=1, Nx_size=2,
        num_segments=num_segments, model_scale=0.1,
        dtype=torch.float64, device=device,
    ).to(device)
    lag = SegmentedAdaptor(net, segments=torch.arange(num_segments))
    adaptor = LagrangianStepAdaptor(lag, h=0.01, trainable=True)
    B = 16
    torch.manual_seed(0)
    z0 = torch.randn(B, 2, dtype=torch.float64, device=device)
    zT = z0 + 0.001 * torch.randn_like(z0)  # dummy targets
    return dict(net=net, lag=lag, adaptor=adaptor, z0=z0, zT=zT, device=device,
                B=B, d=d, num_segments=num_segments)


class TestCacheShapes:
    def test_build_cache(self, setup):
        adaptor = setup['adaptor']
        z0, zT, B, d = setup['z0'], setup['zT'], setup['B'], setup['d']
        cache = adaptor.build_cache((z0, zT))
        assert cache['f'].shape == (B, 2 * d)
        assert cache['r'].shape == (B, 2 * d)
        assert cache['acc'].shape == (B, d)
        assert cache['M'].shape == (B, d, d)
        assert cache['jac'].shape == (B, 2 * d, adaptor.num_parameters())

    def test_forward_shape(self, setup):
        adaptor = setup['adaptor']
        z0 = setup['z0']
        z1 = adaptor(z0)
        assert z1.shape == z0.shape

    def test_build_cache_accepts_triplet_data(self, setup):
        """build_cache should accept (x, y, y_sigma) by ignoring y_sigma."""
        adaptor = setup['adaptor']
        z0, zT, B, d = setup['z0'], setup['zT'], setup['B'], setup['d']
        y_sigma = torch.full_like(zT, 0.1)
        cache = adaptor.build_cache((z0, zT, y_sigma))
        assert cache['f'].shape == (B, 2 * d)
        assert cache['r'].shape == (B, 2 * d)


class TestAcceleration:
    def test_acceleration_is_finite(self, setup):
        """Acceleration should be finite for reasonable inputs."""
        adaptor = setup['adaptor']
        z0, zT = setup['z0'], setup['zT']
        cache = adaptor.build_cache((z0, zT))
        assert torch.isfinite(cache['acc']).all()


class TestJVPVJP:
    def _ostp_fd_jacobian_column(self, adaptor, z0, pidx, eps=1e-5):
        """Finite-difference ∂f/∂θ for OSTP parameter pidx."""
        bm = adaptor.lagrangian.base_model
        flat_tsop_orig = torch.nn.utils.parameters_to_vector(
            [p.detach() for p in bm.parameters()]
        )
        bm.build_global_map_for_all_segments(
            torch.arange(bm.num_segments), bm.num_segments
        )
        gmap = bm.all_global_map.long()
        flat_ostp = flat_tsop_orig[gmap]

        for sign in (+1, -1):
            fo = flat_ostp.clone()
            fo[pidx] += sign * eps
            ft = flat_tsop_orig.clone()
            ft.scatter_(0, gmap, fo)
            torch.nn.utils.vector_to_parameters(ft, bm.parameters())
            f_val = adaptor(z0)
            if sign == +1:
                f_p = f_val
            else:
                f_m = f_val

        torch.nn.utils.vector_to_parameters(flat_tsop_orig, bm.parameters())
        return (f_p - f_m) / (2 * eps)

    def test_jvp_finite_difference(self, setup):
        """Compare analytic parameter Jacobian with FD in OSTP order."""
        adaptor = setup['adaptor']
        z0, zT = setup['z0'][:4], setup['zT'][:4]
        cache = adaptor.build_cache((z0, zT))
        P = adaptor.num_parameters()
        if P == 0:
            pytest.skip("No trainable parameters")

        # Check a few columns
        max_rel = 0.0
        for pidx in [0, 1, P // 2, P - 1]:
            df_fd = self._ostp_fd_jacobian_column(adaptor, z0, pidx)
            jac_an = cache['jac'][:, :, pidx]
            err = (df_fd[:4] - jac_an[:4]).abs().max().item()
            scale = max(df_fd[:4].abs().max().item(), jac_an[:4].abs().max().item(), 1e-12)
            rel = err / scale
            max_rel = max(max_rel, rel)

        assert max_rel < 1e-4, f"Jacobian max relative error {max_rel:.3e} too large"

    def test_vjp_consistency(self, setup):
        """Check vjp(w) = J^T w matches jvp transpose."""
        adaptor = setup['adaptor']
        z0, zT = setup['z0'][:4], setup['zT'][:4]
        cache = adaptor.build_cache((z0, zT))
        P = adaptor.num_parameters()
        if P == 0:
            pytest.skip("No trainable parameters")

        torch.manual_seed(456)
        v = torch.randn(P, dtype=torch.float64)
        w = torch.randn(4, 2, dtype=torch.float64)

        jvp_val = adaptor.jvp(cache, v)   # [B, 2d]
        vjp_val = adaptor.vjp(cache, w)    # [1, P] or [O, P]

        # <w, Jv> should equal <J^T w, v>
        lhs = (w * jvp_val).sum()
        if vjp_val.dim() == 2:
            rhs = (vjp_val.sum(0) * v).sum()
        else:
            rhs = (vjp_val * v).sum()
        rel_err = (lhs - rhs).abs() / (lhs.abs() + 1e-12)
        assert rel_err.item() < 0.01, f"JVP/VJP consistency error {rel_err.item():.3e}"

    def test_residuals_lm_accepts_triplet_data(self, setup):
        """residuals_lm should accept (x, y, y_sigma) data tuples."""
        adaptor = setup['adaptor']
        z0, zT = setup['z0'][:4], setup['zT'][:4]
        y_sigma = torch.full_like(zT, 0.1)
        r = adaptor.residuals_lm(None, adaptor.forward, (z0, zT, y_sigma), track_grad=False)
        assert r.shape == zT.shape


class TestKineticEnergyBias:
    def test_mass_matrix_near_identity(self, setup):
        """With add_kinetic_energy=True and small-scale model, M ≈ I."""
        adaptor = setup['adaptor']
        z0, zT = setup['z0'], setup['zT']
        cache = adaptor.build_cache((z0, zT))
        M = cache['M']  # [B, d, d]
        d = setup['d']
        I_d = torch.eye(d, dtype=M.dtype, device=M.device).unsqueeze(0)
        # With model_scale=0.1, network contribution to M is small,
        # so M should be close to I.
        assert ((M - I_d).abs().max().item()) < 0.5, \
            f"Mass matrix deviates too much from identity: max|M-I| = {(M - I_d).abs().max().item():.3e}"

    def test_add_kinetic_energy_false(self, setup):
        """With add_kinetic_energy=False, mass matrix should NOT have identity bias."""
        lag = setup['lag']
        adaptor_no_ke = LagrangianStepAdaptor(lag, h=0.01, trainable=True,
                                               add_kinetic_energy=False)
        z0, zT = setup['z0'], setup['zT']
        cache = adaptor_no_ke.build_cache((z0, zT))
        M = cache['M']

        # Also build with KE on
        adaptor_ke = setup['adaptor']
        cache_ke = adaptor_ke.build_cache((z0, zT))
        M_ke = cache_ke['M']

        # M_ke should be M + I
        d = setup['d']
        I_d = torch.eye(d, dtype=M.dtype, device=M.device).unsqueeze(0)
        assert torch.allclose(M_ke, M + I_d, atol=1e-12)


class TestIntegration:
    def test_step_deterministic(self, setup):
        """Forward pass should be deterministic."""
        adaptor = setup['adaptor']
        z0 = setup['z0']
        z1a = adaptor(z0)
        z1b = adaptor(z0)
        assert torch.allclose(z1a, z1b)

    def test_dynamics_sequential(self, setup):
        """LagrangianStepAdaptor should work with DynamicsSequentialAdaptor."""
        lag = setup['lag']
        step0 = LagrangianStepAdaptor(lag, h=0.01, trainable=True)
        step1 = LagrangianStepAdaptor(lag, h=0.01, trainable=False)
        seq = DynamicsSequentialAdaptor(step0, step1)
        z0 = setup['z0']
        z2 = seq(z0)
        assert z2.shape == z0.shape
        # 2 steps should differ from 1 step
        z1 = step0(z0)
        assert not torch.allclose(z2, z1)


class TestRegM:
    """Tests for M_corr regularization (reg_M > 0)."""

    @pytest.fixture()
    def reg_adaptor(self, setup):
        lag = setup['lag']
        return LagrangianStepAdaptor(lag, h=0.01, trainable=True, reg_M=1e-2)

    def test_cache_shapes_with_reg(self, setup, reg_adaptor):
        """With reg_M > 0, cache r and jac have d² extra rows."""
        z0, zT, B, d = setup['z0'], setup['zT'], setup['B'], setup['d']
        cache = reg_adaptor.build_cache((z0, zT))
        expected_rows = 2 * d + d * d
        assert cache['r'].shape == (B, expected_rows), \
            f"Expected r shape ({B}, {expected_rows}), got {cache['r'].shape}"
        assert cache['jac'].shape == (B, expected_rows, reg_adaptor.num_parameters()), \
            f"Expected jac shape ({B}, {expected_rows}, P), got {cache['jac'].shape}"
        assert cache['O'] == expected_rows

    def test_default_reg_M_zero(self, setup):
        """Default reg_M=0 should produce original shapes (no extra rows)."""
        adaptor = setup['adaptor']
        z0, zT, B, d = setup['z0'], setup['zT'], setup['B'], setup['d']
        cache = adaptor.build_cache((z0, zT))
        assert cache['r'].shape == (B, 2 * d)
        assert cache['jac'].shape == (B, 2 * d, adaptor.num_parameters())

    def test_reg_jacobian_fd(self, setup, reg_adaptor):
        """FD-validate the regularization Jacobian rows against numerical perturbation."""
        z0, zT = setup['z0'][:4], setup['zT'][:4]
        d = setup['d']
        B = 4
        P = reg_adaptor.num_parameters()
        if P == 0:
            pytest.skip("No trainable parameters")

        cache = reg_adaptor.build_cache((z0, zT))
        # Regularization rows are indices [2d : 2d + d²]
        reg_start = 2 * d
        reg_end = reg_start + d * d
        jac_reg_analytic = cache['jac'][:, reg_start:reg_end, :]  # [B, d², P]

        # FD: perturb each parameter and recompute M_network
        bm = reg_adaptor.lagrangian.base_model
        flat_orig = torch.nn.utils.parameters_to_vector(
            [p.detach().clone() for p in bm.parameters()]
        )
        bm.build_global_map_for_all_segments(
            torch.arange(bm.num_segments), bm.num_segments
        )
        gmap = bm.all_global_map.long()
        flat_ostp = flat_orig[gmap]

        sqrt_lam = reg_adaptor.reg_M ** 0.5
        I_d = torch.eye(d, dtype=z0.dtype, device=z0.device).unsqueeze(0)

        eps = 1e-5
        # Check a few parameter indices
        max_rel = 0.0
        for pidx in [0, P // 2, P - 1]:
            M_vals = []
            for sign in (+1, -1):
                fo = flat_ostp.clone()
                fo[pidx] += sign * eps
                ft = flat_orig.clone()
                ft.scatter_(0, gmap, fo)
                torch.nn.utils.vector_to_parameters(ft, bm.parameters())

                y0 = torch.zeros(B, 1, dtype=z0.dtype, device=z0.device)
                lc = reg_adaptor.lagrangian.build_cache((z0, y0))
                lc['grad'] = reg_adaptor.lagrangian.grad(lc)
                lc['grad_grad'] = reg_adaptor.lagrangian.grad_grad(lc)
                _, _, M_p, _ = reg_adaptor._lagrangian_derivs(lc, d)
                M_net = M_p - I_d
                M_vals.append(M_net)

            # Restore
            torch.nn.utils.vector_to_parameters(flat_orig.clone(), bm.parameters())

            # FD Jacobian of -sqrt(λ)·M_network w.r.t. θ_pidx
            dM_fd = -sqrt_lam * (M_vals[0] - M_vals[1]).reshape(B, d * d) / (2 * eps)
            jac_col = jac_reg_analytic[:, :, pidx]  # [B, d²]

            # Recompute cache after restoring params
            cache2 = reg_adaptor.build_cache((z0, zT))
            jac_col = cache2['jac'][:, reg_start:reg_end, pidx]

            err = (dM_fd - jac_col).abs().max().item()
            scale = max(dM_fd.abs().max().item(), jac_col.abs().max().item(), 1e-12)
            rel = err / scale
            max_rel = max(max_rel, rel)

        assert max_rel < 1e-3, \
            f"Reg Jacobian FD max relative error {max_rel:.3e} too large"


class TestRegHvq:
    """Tests for H_vq gauge regularization (reg_Hvq > 0)."""

    @pytest.fixture()
    def reg_hvq_adaptor(self, setup):
        lag = setup['lag']
        return LagrangianStepAdaptor(lag, h=0.01, trainable=True, reg_Hvq=1e-2)

    def test_cache_shapes_with_reg_hvq(self, setup, reg_hvq_adaptor):
        """With reg_Hvq > 0, cache r and jac have d² extra rows."""
        z0, zT, B, d = setup['z0'], setup['zT'], setup['B'], setup['d']
        cache = reg_hvq_adaptor.build_cache((z0, zT))
        expected_rows = 2 * d + d * d
        assert cache['r'].shape == (B, expected_rows), \
            f"Expected r shape ({B}, {expected_rows}), got {cache['r'].shape}"
        assert cache['jac'].shape == (B, expected_rows, reg_hvq_adaptor.num_parameters()), \
            f"Expected jac shape ({B}, {expected_rows}, P), got {cache['jac'].shape}"
        assert cache['O'] == expected_rows

    def test_reg_hvq_jacobian_fd(self, setup, reg_hvq_adaptor):
        """FD-validate H_vq regularization Jacobian rows."""
        z0, zT = setup['z0'][:4], setup['zT'][:4]
        d = setup['d']
        B = 4
        P = reg_hvq_adaptor.num_parameters()
        if P == 0:
            pytest.skip("No trainable parameters")

        bm = reg_hvq_adaptor.lagrangian.base_model
        flat_orig = torch.nn.utils.parameters_to_vector(
            [p.detach().clone() for p in bm.parameters()]
        )
        bm.build_global_map_for_all_segments(
            torch.arange(bm.num_segments), bm.num_segments
        )
        gmap = bm.all_global_map.long()
        flat_ostp = flat_orig[gmap]

        sqrt_lam = reg_hvq_adaptor.reg_Hvq ** 0.5
        reg_start = 2 * d
        reg_end = reg_start + d * d
        eps = 1e-5
        max_rel = 0.0

        for pidx in [0, P // 2, P - 1]:
            Hvq_vals = []
            for sign in (+1, -1):
                fo = flat_ostp.clone()
                fo[pidx] += sign * eps
                ft = flat_orig.clone()
                ft.scatter_(0, gmap, fo)
                torch.nn.utils.vector_to_parameters(ft, bm.parameters())

                y0 = torch.zeros(B, 1, dtype=z0.dtype, device=z0.device)
                lc = reg_hvq_adaptor.lagrangian.build_cache((z0, y0))
                lc['grad'] = reg_hvq_adaptor.lagrangian.grad(lc)
                lc['grad_grad'] = reg_hvq_adaptor.lagrangian.grad_grad(lc)
                _, _, _, Hvq_p = reg_hvq_adaptor._lagrangian_derivs(lc, d)
                Hvq_vals.append(Hvq_p)

            torch.nn.utils.vector_to_parameters(flat_orig.clone(), bm.parameters())

            dHvq_fd = -sqrt_lam * (Hvq_vals[0] - Hvq_vals[1]).reshape(B, d * d) / (2 * eps)
            cache2 = reg_hvq_adaptor.build_cache((z0, zT))
            jac_col = cache2['jac'][:, reg_start:reg_end, pidx]

            err = (dHvq_fd - jac_col).abs().max().item()
            scale = max(dHvq_fd.abs().max().item(), jac_col.abs().max().item(), 1e-12)
            rel = err / scale
            max_rel = max(max_rel, rel)

        assert max_rel < 1e-3, \
            f"reg_Hvq Jacobian FD max relative error {max_rel:.3e} too large"


class TestDiagDense:
    def test_diag_shape(self, setup):
        adaptor = setup['adaptor']
        z0, zT = setup['z0'], setup['zT']
        cache = adaptor.build_cache((z0, zT))
        P = adaptor.num_parameters()
        d = adaptor.diag(cache)
        assert d.shape == (P,)

    def test_dense_shape(self, setup):
        adaptor = setup['adaptor']
        z0, zT = setup['z0'], setup['zT']
        cache = adaptor.build_cache((z0, zT))
        P = adaptor.num_parameters()
        D = adaptor.dense(cache)
        assert D.shape == (P, P)
