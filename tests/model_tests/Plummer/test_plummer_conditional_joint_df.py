# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

# Resolve the repo root robustly (independent of this file's depth under tests/)
# by walking up to the first ancestor that contains examples/Plummer.
ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "examples" / "Plummer").is_dir()
)
PLUMMER_DIR = ROOT / "examples" / "Plummer"
sys.path.insert(0, str(PLUMMER_DIR))

import fit_plummer_conditional_velocity as condvel  # noqa: E402
import fit_plummer_joint_density_velocity as joint  # noqa: E402
import fit_plummer_spherical_vlasov_poisson as vp  # noqa: E402
import fit_plummer_spherical_vlasov_poisson_linked as linked_vp  # noqa: E402
import plummer_utils as base  # noqa: E402


def _provider_directional_residual_jacobian(provider, z, eps=2.0e-6):
    y = torch.ones(z.shape[0], 1, dtype=base.dtype, device=base.device)
    cache = provider.build_cache((z, y))
    jacobian = cache["J"]
    params = [p for p in provider.parameters() if p.requires_grad]
    theta0 = parameters_to_vector(params).detach()
    direction = torch.linspace(-0.4, 0.5, theta0.numel(), dtype=theta0.dtype, device=theta0.device)
    direction = direction / torch.linalg.vector_norm(direction)
    analytic = (jacobian @ direction.reshape(-1, 1)).reshape(-1)

    def residual_at(theta):
        with torch.no_grad():
            vector_to_parameters(theta, params)
        return provider.build_cache((z, y))["r"].reshape(-1).detach().clone()

    try:
        plus = residual_at(theta0 + eps * direction)
        minus = residual_at(theta0 - eps * direction)
    finally:
        with torch.no_grad():
            vector_to_parameters(theta0, params)

    numeric = (plus - minus) / (2.0 * eps)
    return analytic, numeric


def _joint_args(**overrides):
    values = dict(
        density_kernel="student-t",
        density_segments=1,
        density_model_scale=0.1,
        density_student_nu=8.0,
        density_nu_floor=1.0e-3,
        density_scale_multiplier=1.0,
        density_seed_scale_floor=0.08,
        density_exact_plummer_init=True,
        density_bump_outer_radius=4.0,
        density_bump_quadrature=257,
        velocity_model="t-model",
        segments=3,
        model_scale=0.1,
        component_scale=0.35,
        initialization="sample-moments",
        init_kmeans_iters=2,
        init_covariance_scale=1.0,
        init_covariance_floor=1.0e-4,
        init_covariance_abs_floor=1.0e-6,
        student_nu=8.0,
        nu_floor=1.0e-3,
        nll_shift=16.0,
        nll_floor=1.0e-300,
        cbe_weight=0.5,
        cbe_floor=1.0e-12,
        no_cbe_normalize=False,
        predict_chunk=65536,
        xy_max=2.0,
        xy_bins=8,
        density_z_quadrature=80,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _vp_args(**overrides):
    values = dict(
        density_kernel="student-t",
        density_segments=1,
        density_model_scale=0.1,
        density_student_nu=8.0,
        density_nu_floor=1.0e-3,
        density_scale_multiplier=1.0,
        density_seed_scale_floor=0.08,
        density_exact_plummer_init=True,
        density_bump_outer_radius=4.0,
        density_bump_quadrature=257,
        potential_kernel="gaussian",
        potential_segments=2,
        potential_model_scale=0.1,
        potential_student_nu=8.0,
        potential_nu_floor=1.0e-3,
        potential_scale_multiplier=1.5,
        potential_seed_scale_floor=0.20,
        potential_bump_outer_radius=4.0,
        potential_bump_quadrature=257,
        velocity_model="p-model",
        segments=2,
        model_scale=0.1,
        component_scale=0.35,
        initialization="sample-moments",
        init_kmeans_iters=2,
        init_covariance_scale=1.0,
        init_covariance_floor=1.0e-4,
        init_covariance_abs_floor=1.0e-6,
        student_nu=8.0,
        nu_floor=1.0e-3,
        conditional_vmax=2.0,
        conditional_quadrature=5,
        conditional_norm_floor=1.0e-14,
        vt_floor=1.0e-8,
        nll_shift=16.0,
        nll_floor=1.0e-300,
        cbe_weight=0.2,
        poisson_weight=0.3,
        poisson_normalize=True,
        poisson_floor=1.0e-8,
        predict_chunk=65536,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _linked_vp_args(**overrides):
    values = dict(
        potential_components=1,
        potential_scale_min=0.05,
        potential_scale_max=8.0,
        exact_plummer_pair_init=True,
        conditional_model="quadrature",
        velocity_model="p-model",
        segments=2,
        analytic_basis_dim=1,
        analytic_radius_scale=1.0,
        analytic_precision_min=0.05,
        analytic_precision_max=8.0,
        analytic_student_nu=8.0,
        model_scale=0.1,
        component_scale=0.35,
        initialization="sample-moments",
        init_kmeans_iters=2,
        init_covariance_scale=1.0,
        init_covariance_floor=1.0e-4,
        init_covariance_abs_floor=1.0e-6,
        student_nu=8.0,
        nu_floor=1.0e-3,
        conditional_vmax=2.0,
        conditional_quadrature=5,
        conditional_r_grid=24,
        conditional_r_max=20.0,
        conditional_norm_floor=1.0e-14,
        vt_floor=1.0e-8,
        nll_shift=16.0,
        nll_floor=1.0e-300,
        cbe_weight=0.2,
        predict_chunk=65536,
        diagnostic_samples=64,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_conditional_velocity_t_model_lm_reduces_q0_nll():
    base.initialize_environment(seed=321)
    torch.manual_seed(321)
    z_train = base.sample_plummer_df(300, 40.0)
    z_val = base.sample_plummer_df(300, 40.0)
    u_train, _ = condvel.scaled_velocity_samples(z_train)
    u_val, scale_val = condvel.scaled_velocity_samples(z_val)
    args = SimpleNamespace(
        velocity_model="t-model",
        segments=4,
        model_scale=0.1,
        component_scale=0.35,
        student_nu=8.0,
        nu_floor=1.0e-3,
        epochs=2,
        iter_info=None,
        nll_shift=8.0,
        nll_floor=1.0e-300,
        predict_chunk=65536,
        print_every=0,
    )

    model = condvel.make_velocity_model(args).to(base.device).to(base.dtype)
    condvel.configure_velocity_model(model, u_train, args)
    initial_nll = condvel.negative_log_q0(model, u_val, args.predict_chunk, args.nll_floor)
    condvel.fit_velocity_model(model, u_train, u_val, args)
    fitted_nll = condvel.negative_log_q0(model, u_val, args.predict_chunk, args.nll_floor)
    conditional_nll = condvel.conditional_nll(model, u_val, scale_val, args.predict_chunk, args.nll_floor)
    exact_nll = condvel.exact_conditional_nll(u_val, scale_val, args.nll_floor)

    assert math.isfinite(fitted_nll)
    assert math.isfinite(conditional_nll)
    assert math.isfinite(exact_nll)
    assert fitted_nll < initial_nll


def test_exact_plummer_q0_satisfies_scaled_cbe_residual():
    z = torch.tensor(
        [
            [0.4, -0.2, 0.1, 0.15, -0.05, 0.08],
            [1.0, 0.3, -0.4, -0.10, 0.12, 0.04],
            [2.0, -0.8, 0.5, 0.03, -0.02, 0.01],
        ],
        dtype=base.dtype,
        device=base.device,
    )
    u, _scale = condvel.scaled_velocity_samples(z)
    q0 = condvel.exact_q0_u(u)
    grad_q0 = condvel.exact_q0_grad_u(u)

    cbe, raw = condvel.cbe_residual_from_q0(z, q0, grad_q0)

    assert torch.allclose(raw, torch.zeros_like(raw), atol=1.0e-14, rtol=1.0e-12)
    assert torch.allclose(cbe, torch.zeros_like(cbe), atol=1.0e-12, rtol=1.0e-10)


def test_conditional_velocity_cbe_provider_is_finite():
    base.initialize_environment(seed=654)
    torch.manual_seed(654)
    z = base.sample_plummer_df(64, 40.0)
    u, _scale = condvel.scaled_velocity_samples(z)
    args = SimpleNamespace(
        velocity_model="t-model",
        segments=3,
        model_scale=0.1,
        component_scale=0.35,
        student_nu=8.0,
        nu_floor=1.0e-3,
        nll_shift=8.0,
        nll_floor=1.0e-300,
        cbe_weight=0.5,
        cbe_floor=1.0e-12,
        no_cbe_normalize=False,
    )

    model = condvel.make_velocity_model(args).to(base.device).to(base.dtype)
    condvel.configure_velocity_model(model, u, args)
    provider = condvel.ConditionalVelocityDFProvider(model, args)
    cache = provider.build_cache((z, torch.ones(z.shape[0], 1, dtype=base.dtype, device=base.device)))
    residual = provider.residuals(cache)
    jacobian = cache["J"]

    assert residual.shape == (2 * z.shape[0], 1)
    assert jacobian.shape[0] == residual.shape[0]
    assert jacobian.shape[1] == provider.num_parameters()
    assert torch.isfinite(residual).all()
    assert torch.isfinite(jacobian).all()


def test_joint_density_exact_plummer_initialization_matches_density():
    args = _joint_args(density_segments=1, density_exact_plummer_init=True)
    model = joint.make_density_model(args).to(base.device).to(base.dtype)
    z = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.10, 0.20, 0.30],
            [1.0, 0.5, -0.2, 0.20, -0.10, 0.15],
            [2.0, -0.5, 0.3, 0.05, 0.02, -0.03],
        ],
        dtype=base.dtype,
        device=base.device,
    )

    joint.configure_density_model(model, z, args)
    pred = model(z[:, :3])
    exact = condvel.plummer_spatial_density(z[:, :3])

    assert torch.allclose(pred, exact, atol=1.0e-14, rtol=1.0e-12)


def test_joint_spherical_density_gradient_jacobian_matches_finite_difference():
    base.initialize_environment(seed=876)
    torch.manual_seed(876)
    args = _joint_args(density_segments=2, density_exact_plummer_init=False)
    model = joint.make_density_model(args).to(base.device).to(base.dtype)
    x = torch.tensor(
        [
            [0.15, -0.20, 0.35],
            [0.70, 0.10, -0.40],
            [1.30, -0.50, 0.25],
        ],
        dtype=base.dtype,
        device=base.device,
    )
    joint.configure_density_model(model, x, args)
    leaf = model.base_model
    y = torch.ones(x.shape[0], 1, dtype=base.dtype, device=base.device)
    segments = torch.arange(leaf.num_segments, dtype=torch.long, device=base.device)
    cache = leaf.build_cache((x, y), segments)
    jac = joint._jac_ostp_to_param_order(joint.spherical_density_grad_jacobian_from_cache(leaf, cache), leaf)

    params = [p for p in leaf.parameters() if p.requires_grad]
    direction = torch.linspace(-0.4, 0.5, sum(p.numel() for p in params), dtype=base.dtype, device=base.device)
    direction = direction / torch.linalg.vector_norm(direction)
    analytic = torch.einsum("bip,p->bi", jac, direction)

    eps = 3.0e-6
    cursor = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.add_(eps * direction[cursor : cursor + n].reshape_as(p))
            cursor += n
    plus = leaf.grad(x)[:, 0, :]

    cursor = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.add_(-2.0 * eps * direction[cursor : cursor + n].reshape_as(p))
            cursor += n
    minus = leaf.grad(x)[:, 0, :]

    cursor = 0
    with torch.no_grad():
        for p in params:
            n = p.numel()
            p.add_(eps * direction[cursor : cursor + n].reshape_as(p))
            cursor += n
    numeric = (plus - minus) / (2.0 * eps)

    assert torch.allclose(analytic, numeric, atol=2.0e-8, rtol=2.0e-5)


def test_joint_density_velocity_cbe_provider_is_finite():
    base.initialize_environment(seed=765)
    torch.manual_seed(765)
    z = base.sample_plummer_df(48, 40.0)
    args = _joint_args()

    model = joint.make_joint_model(args).to(base.device).to(base.dtype)
    joint.configure_joint_model(model, z, args)
    provider = joint.JointDensityVelocityProvider(model, args)
    cache = provider.build_cache((z, torch.ones(z.shape[0], 1, dtype=base.dtype, device=base.device)))
    residual = provider.residuals(cache)
    jacobian = cache["J"]

    assert residual.shape == (2 * z.shape[0], 1)
    assert jacobian.shape[0] == residual.shape[0]
    assert jacobian.shape[1] == provider.num_parameters()
    assert torch.allclose(cache["f"], model(z), atol=1.0e-14, rtol=1.0e-12)
    assert torch.isfinite(residual).all()
    assert torch.isfinite(jacobian).all()


def test_joint_density_velocity_nll_and_cbe_jacobians_match_finite_difference():
    base.initialize_environment(seed=4321)
    torch.manual_seed(4321)
    z = base.sample_plummer_df(12, 20.0)
    args = _joint_args(
        density_segments=2,
        density_exact_plummer_init=False,
        segments=2,
        cbe_weight=0.7,
        nll_shift=16.0,
    )

    model = joint.make_joint_model(args).to(base.device).to(base.dtype)
    joint.configure_joint_model(model, z, args)
    provider = joint.JointDensityVelocityProvider(model, args)
    analytic, numeric = _provider_directional_residual_jacobian(provider, z)

    n = z.shape[0]
    assert analytic.shape == numeric.shape == (2 * n,)
    assert torch.allclose(analytic[:n], numeric[:n], atol=2.0e-8, rtol=2.0e-5)
    assert torch.allclose(analytic[n:], numeric[n:], atol=4.0e-8, rtol=4.0e-5)


def test_spherical_density_laplacian_jacobian_matches_finite_difference():
    base.initialize_environment(seed=2468)
    torch.manual_seed(2468)
    args = _vp_args(potential_kernel="student-t", potential_segments=2)
    model = vp.make_radial_model(args, "potential").to(base.device).to(base.dtype)
    z = base.sample_plummer_df(32, 20.0)
    vp._configure_radial_with_joint_helper(model, z, args, "potential", exact=False)
    leaf = model.base_model
    x = torch.tensor(
        [
            [0.25, -0.10, 0.30],
            [0.80, 0.20, -0.40],
            [1.40, -0.35, 0.15],
        ],
        dtype=base.dtype,
        device=base.device,
    )
    y = torch.ones(x.shape[0], 1, dtype=base.dtype, device=base.device)
    cache = leaf.build_cache((x, y), torch.arange(leaf.num_segments, dtype=torch.long, device=base.device))
    jac = joint._jac_ostp_to_param_order(leaf.grad_grad_trace_analytic_jacobian_from_cache(cache, out_dim=0), leaf)
    if jac.ndim == 3:
        jac = jac[:, 0]

    params = [p for p in leaf.parameters() if p.requires_grad]
    theta0 = parameters_to_vector(params).detach()
    direction = torch.linspace(-0.3, 0.4, theta0.numel(), dtype=theta0.dtype, device=theta0.device)
    direction = direction / torch.linalg.vector_norm(direction)
    analytic = (jac @ direction.reshape(-1, 1)).reshape(-1)

    def lap_at(theta):
        with torch.no_grad():
            vector_to_parameters(theta, params)
        c = leaf.build_cache((x, y), torch.arange(leaf.num_segments, dtype=torch.long, device=base.device))
        return leaf.grad_grad_trace_from_cache(c, out_dim=0).reshape(-1).detach().clone()

    eps = 2.0e-6
    try:
        plus = lap_at(theta0 + eps * direction)
        minus = lap_at(theta0 - eps * direction)
    finally:
        with torch.no_grad():
            vector_to_parameters(theta0, params)
    numeric = (plus - minus) / (2.0 * eps)

    assert torch.allclose(analytic, numeric, atol=5.0e-8, rtol=5.0e-5)


def test_spherical_vlasov_poisson_provider_is_finite_and_matches_finite_difference():
    base.initialize_environment(seed=1357)
    torch.manual_seed(1357)
    z = base.sample_plummer_df(8, 12.0)
    args = _vp_args()

    model = vp.make_model(args).to(base.device).to(base.dtype)
    vp.configure_model(model, z, args)
    provider = vp.SphericalVlasovPoissonProvider(model, args)
    cache = provider.build_cache((z, torch.ones(z.shape[0], 1, dtype=base.dtype, device=base.device)))
    residual = provider.residuals(cache)
    jacobian = cache["J"]

    assert residual.shape == (3 * z.shape[0], 1)
    assert jacobian.shape == (residual.shape[0], provider.num_parameters())
    assert torch.isfinite(residual).all()
    assert torch.isfinite(jacobian).all()

    analytic, numeric = _provider_directional_residual_jacobian(provider, z, eps=1.5e-6)
    n = z.shape[0]
    assert analytic.shape == numeric.shape == (3 * n,)
    assert torch.allclose(analytic[:n], numeric[:n], atol=3.0e-7, rtol=2.0e-4)
    assert torch.allclose(analytic[n : 2 * n], numeric[n : 2 * n], atol=8.0e-7, rtol=8.0e-4)
    assert torch.allclose(analytic[2 * n :], numeric[2 * n :], atol=8.0e-7, rtol=8.0e-4)


def test_linked_plummer_pair_matches_exact_density_potential_and_poisson():
    pair = linked_vp.LinkedPlummerPotentialDensity(1).to(base.device).to(base.dtype)
    pair.initialize_plummer()
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.7, -0.2, 0.1],
            [1.5, 0.3, -0.4],
        ],
        dtype=base.dtype,
        device=base.device,
    )
    q = pair.quantities(pos)
    assert torch.allclose(q["rho"], condvel.plummer_spatial_density(pos), atol=1.0e-14, rtol=1.0e-12)
    assert torch.allclose(q["psi"], linked_vp.plummer_relative_potential(pos), atol=1.0e-14, rtol=1.0e-12)
    assert torch.allclose(q["poisson"], torch.zeros_like(q["poisson"]), atol=1.0e-14, rtol=1.0e-12)


def test_linked_conditional_velocity_tabulation_normalizes_random_radii():
    base.initialize_environment(seed=8642)
    torch.manual_seed(8642)
    z = base.sample_plummer_df(48, 20.0)
    args = _linked_vp_args()
    model = linked_vp.make_model(args).to(base.device).to(base.dtype)
    linked_vp.configure_model(model, z, args)
    qtab = linked_vp.TabulatedConditionalVelocity(model.velocity_model, args)

    radii = qtab.r_grid[torch.tensor([1, 3, 5], dtype=torch.long, device=base.device)]
    vr = qtab.vr_grid
    vt = qtab.vt_grid
    weights = qtab.weights
    for radius in radii:
        features = torch.stack((radius.expand_as(vr), vr, vt), dim=1)
        q = qtab.evaluate(features, need_grad=False)["q"].reshape(-1)
        mass = (q * weights).sum()
        assert torch.allclose(mass, torch.ones((), dtype=base.dtype, device=base.device), atol=5.0e-4, rtol=5.0e-4)


def test_linked_vlasov_provider_is_finite_and_matches_finite_difference():
    base.initialize_environment(seed=97531)
    torch.manual_seed(97531)
    z = base.sample_plummer_df(8, 12.0)
    args = _linked_vp_args(cbe_weight=0.25)

    model = linked_vp.make_model(args).to(base.device).to(base.dtype)
    linked_vp.configure_model(model, z, args)
    provider = linked_vp.LinkedSphericalVlasovProvider(model, args)
    cache = provider.build_cache((z, torch.ones(z.shape[0], 1, dtype=base.dtype, device=base.device)))
    residual = provider.residuals(cache)
    jacobian = cache["J"]

    assert residual.shape == (2 * z.shape[0], 1)
    assert jacobian.shape == (residual.shape[0], provider.num_parameters())
    assert torch.isfinite(residual).all()
    assert torch.isfinite(jacobian).all()
    assert torch.allclose(cache["poisson"], torch.zeros_like(cache["poisson"]), atol=1.0e-13, rtol=1.0e-12)

    analytic, numeric = _provider_directional_residual_jacobian(provider, z, eps=1.5e-6)
    n = z.shape[0]
    assert analytic.shape == numeric.shape == (2 * n,)
    assert torch.allclose(analytic[:n], numeric[:n], atol=3.0e-7, rtol=2.0e-4)
    assert torch.allclose(analytic[n:], numeric[n:], atol=1.5e-6, rtol=1.5e-3)


def test_linked_analytic_gaussian_provider_matches_finite_difference():
    base.initialize_environment(seed=24601)
    torch.manual_seed(24601)
    z = base.sample_plummer_df(8, 12.0)
    args = _linked_vp_args(
        conditional_model="analytic-gaussian",
        segments=3,
        analytic_basis_dim=1,
        cbe_weight=0.25,
    )

    model = linked_vp.make_model(args).to(base.device).to(base.dtype)
    linked_vp.configure_model(model, z, args)
    provider = linked_vp.LinkedSphericalVlasovProvider(model, args)
    cache = provider.build_cache((z, torch.ones(z.shape[0], 1, dtype=base.dtype, device=base.device)))
    residual = provider.residuals(cache)
    jacobian = cache["J"]

    assert residual.shape == (2 * z.shape[0], 1)
    assert jacobian.shape == (residual.shape[0], provider.num_parameters())
    assert torch.isfinite(residual).all()
    assert torch.isfinite(jacobian).all()

    analytic, numeric = _provider_directional_residual_jacobian(provider, z, eps=1.5e-6)
    n = z.shape[0]
    assert analytic.shape == numeric.shape == (2 * n,)
    assert torch.allclose(analytic[:n], numeric[:n], atol=3.0e-7, rtol=2.0e-4)
    assert torch.allclose(analytic[n:], numeric[n:], atol=2.0e-6, rtol=2.0e-3)

    nodes_np, weights_np = np.polynomial.legendre.leggauss(240)
    vmax = 8.0
    v_los = torch.as_tensor(vmax * nodes_np, dtype=base.dtype, device=base.device)
    weights = torch.as_tensor(vmax * weights_np, dtype=base.dtype, device=base.device)
    los_pdf = model.velocity_model.los_marginal(z[:3, :3], v_los)
    los_mass = (los_pdf * weights.reshape(1, -1)).sum(dim=1)
    assert torch.allclose(los_mass, torch.ones_like(los_mass), atol=1.0e-8, rtol=1.0e-8)


def test_linked_analytic_student_t_provider_matches_finite_difference():
    base.initialize_environment(seed=13579)
    torch.manual_seed(13579)
    z = base.sample_plummer_df(8, 12.0)
    args = _linked_vp_args(
        conditional_model="analytic-student-t",
        segments=3,
        analytic_basis_dim=1,
        analytic_student_nu=7.0,
        cbe_weight=0.25,
    )

    model = linked_vp.make_model(args).to(base.device).to(base.dtype)
    linked_vp.configure_model(model, z, args)
    provider = linked_vp.LinkedSphericalVlasovProvider(model, args)
    cache = provider.build_cache((z, torch.ones(z.shape[0], 1, dtype=base.dtype, device=base.device)))
    residual = provider.residuals(cache)
    jacobian = cache["J"]

    assert residual.shape == (2 * z.shape[0], 1)
    assert jacobian.shape == (residual.shape[0], provider.num_parameters())
    assert torch.isfinite(residual).all()
    assert torch.isfinite(jacobian).all()

    analytic, numeric = _provider_directional_residual_jacobian(provider, z, eps=1.5e-6)
    n = z.shape[0]
    assert analytic.shape == numeric.shape == (2 * n,)
    assert torch.allclose(analytic[:n], numeric[:n], atol=4.0e-7, rtol=3.0e-4)
    assert torch.allclose(analytic[n:], numeric[n:], atol=3.0e-6, rtol=3.0e-3)

    nodes_np, weights_np = np.polynomial.legendre.leggauss(260)
    angle = 0.5 * math.pi * torch.as_tensor(nodes_np, dtype=base.dtype, device=base.device)
    v_los = torch.tan(angle)
    weights = 0.5 * math.pi * torch.as_tensor(weights_np, dtype=base.dtype, device=base.device) / torch.cos(angle).square()
    los_pdf = model.velocity_model.los_marginal(z[:3, :3], v_los)
    los_mass = (los_pdf * weights.reshape(1, -1)).sum(dim=1)
    assert torch.allclose(los_mass, torch.ones_like(los_mass), atol=5.0e-8, rtol=5.0e-8)


def test_joint_projected_spatial_density_arrays_are_finite():
    base.initialize_environment(seed=987)
    torch.manual_seed(987)
    z = base.sample_plummer_df(256, 40.0)
    args = _joint_args(density_segments=1, density_exact_plummer_init=True)

    model = joint.make_joint_model(args).to(base.device).to(base.dtype)
    joint.configure_joint_model(model, z, args)
    spatial = joint.spatial_density_arrays(model, z, args)
    metrics = joint.spatial_density_metrics(spatial)

    assert spatial["target"].shape == (args.xy_bins, args.xy_bins)
    assert spatial["model"].shape == spatial["target"].shape
    assert spatial["data_minus_model"].shape == spatial["target"].shape
    assert torch.isfinite(spatial["target"]).all()
    assert torch.isfinite(spatial["model"]).all()
    assert torch.isfinite(spatial["data_minus_model"]).all()
    assert metrics["spatial_true_model_relative_rmse"] < 1.0e-7
