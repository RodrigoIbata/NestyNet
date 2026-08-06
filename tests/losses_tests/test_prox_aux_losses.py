# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import nestynet
from nestynet.losses import (
    BoxProx,
    L1Prox,
    NonPositivityProx,
    PositivityProx,
    ProxAuxProvider,
    box_prediction_block,
    make_prox_aux_module,
)


def test_prox_operator_recipes_and_edge_cases():
    x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.float64)

    assert torch.equal(PositivityProx().prox(x, rho=1.0), torch.tensor([0.0, 0.0, 0.0, 0.5, 2.0], dtype=x.dtype))
    assert torch.equal(NonPositivityProx().prox(x, rho=1.0), torch.tensor([-2.0, -0.5, 0.0, 0.0, 0.0], dtype=x.dtype))
    assert torch.equal(BoxProx(lower=-0.5, upper=0.5).prox(x, rho=1.0), torch.tensor([-0.5, -0.5, 0.0, 0.5, 0.5], dtype=x.dtype))
    assert torch.equal(BoxProx(lower=0.0).prox(x, rho=1.0), PositivityProx().prox(x, rho=1.0))
    assert torch.equal(BoxProx(upper=0.0).prox(x, rho=1.0), NonPositivityProx().prox(x, rho=1.0))

    weighted_l1 = L1Prox(lambda_value=2.0)
    w = torch.tensor([1.0, 2.0, 4.0], dtype=torch.float64)
    v = torch.tensor([-3.0, 1.0, 0.25], dtype=torch.float64)
    got = weighted_l1.prox(v, rho=2.0, weight=w)
    expected = torch.tensor([-2.0, 0.5, 0.0], dtype=torch.float64)
    assert torch.allclose(got, expected)

    with pytest.raises(ValueError):
        weighted_l1.prox(v, rho=0.0)
    with pytest.raises(ValueError):
        PositivityProx().prox(torch.ones(2, dtype=torch.complex128), rho=1.0)


def _linear_provider(weight_value=-0.5):
    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.fill_(weight_value)
    return model, nestynet.adaptors.AutogradAdaptor(model)


def test_aux_residual_jvp_matches_finite_difference_with_frozen_z():
    model, base = _linear_provider(weight_value=-0.5)
    aux = ProxAuxProvider(
        base,
        BoxProx(lower=0.0),
        name="positive_linear",
        rho_start=4.0,
        rho_final=4.0,
        weight=9.0,
    )

    x = torch.tensor([[1.0], [2.0], [3.0]], dtype=torch.float64)
    y = torch.zeros_like(x)
    data = (x, y, None)
    cache = aux.build_cache(data)
    _ = aux.residuals(cache, data)

    direction = torch.ones(1, dtype=torch.float64)
    jv = aux.jvp(cache, direction).reshape(-1)

    theta0 = model.weight.detach().clone()
    eps = 1e-6
    with torch.no_grad():
        model.weight.copy_(theta0 + eps)
    r_plus = aux.residuals(aux.build_cache(data), data).reshape(-1)
    with torch.no_grad():
        model.weight.copy_(theta0 - eps)
    r_minus = aux.residuals(aux.build_cache(data), data).reshape(-1)
    with torch.no_grad():
        model.weight.copy_(theta0)

    fd = (r_plus - r_minus) / (2.0 * eps)
    assert torch.allclose(jv, fd, rtol=1e-5, atol=1e-7)


def test_disabled_aux_block_is_zero_contribution():
    _, base = _linear_provider(weight_value=-0.5)
    aux = ProxAuxProvider(base, BoxProx(lower=0.0), enabled=False)
    x = torch.tensor([[1.0], [2.0]], dtype=torch.float64)
    y = torch.zeros_like(x)
    data = (x, y, None)
    cache = aux.build_cache(data)

    assert torch.count_nonzero(aux.residuals(cache, data)) == 0
    assert torch.count_nonzero(aux.jvp(cache, torch.ones(1, dtype=torch.float64))) == 0
    assert torch.count_nonzero(aux.dense(cache)) == 0


def test_aux_state_rejection_does_not_mutate_and_rho_ramps_on_accept():
    model, base = _linear_provider(weight_value=-1.0)
    aux = ProxAuxProvider(
        base,
        BoxProx(lower=0.0),
        name="positive_linear",
        mode="admm",
        rho_start=1.0,
        rho_final=9.0,
        ramp_start_accepted=1,
        ramp_length_accepted=3,
    )
    x = torch.ones(4, 1, dtype=torch.float64)
    y = torch.zeros_like(x)
    data = (x, y, None)
    cache = aux.build_cache(data)
    _ = aux.residuals(cache, data)
    state = aux._states["__single__"]
    z0 = state.z.clone()
    u0 = state.u.clone()
    rho0 = aux.rho

    aux.note_lm_result(accepted=False, damping=123.0)
    assert torch.equal(state.z, z0)
    assert torch.equal(state.u, u0)
    assert aux.rho == rho0

    aux.update_aux_from_cache(cache)
    assert torch.equal(state.z, torch.zeros_like(state.z))
    assert torch.all(state.u < 0)

    assert aux.update_rho(accepted_count=1) == pytest.approx(1.0)
    assert aux.update_rho(accepted_count=4) == pytest.approx(9.0)
    assert aux.update_rho(accepted_count=2) == pytest.approx(1.0 + 8.0 * 0.25)


def test_update_from_module_reports_post_ramp_rho():
    _, base = _linear_provider(weight_value=-1.0)
    aux = ProxAuxProvider(
        base,
        BoxProx(lower=0.0),
        name="positive_linear",
        rho_start=1.0,
        rho_final=9.0,
        ramp_start_accepted=0,
        ramp_length_accepted=1,
    )
    x = torch.ones(4, 1, dtype=torch.float64)
    y = torch.zeros_like(x)
    dl = DataLoader(TensorDataset(x, y), batch_size=4)
    rm = make_prox_aux_module(aux, dl, device=x.device, normalization="sum", can_cache=True)

    diagnostics = aux.update_from_module(rm, device=x.device, accepted_count=1)

    assert diagnostics
    assert diagnostics[0]["rho"] == pytest.approx(9.0)
    assert aux.diagnostics_last["rho"] == pytest.approx(9.0)


def test_batch_local_aux_weights_can_be_subset_for_jvp_sanity():
    _, base = _linear_provider(weight_value=-0.5)
    aux = ProxAuxProvider(
        base,
        BoxProx(lower=0.0),
        name="positive_linear",
        rho_start=4.0,
        rho_final=4.0,
        weight="y_sigma",
    )
    x = torch.ones(5, 1, dtype=torch.float64)
    y = torch.zeros_like(x)
    w = torch.linspace(1.0, 2.0, 5, dtype=torch.float64).unsqueeze(-1)

    full_cache = aux.build_cache((x, y, w))
    subset_cache = aux.build_cache((x[:2], y[:2], w[:2]))

    assert aux.residuals(full_cache, (x, y, w)).shape == y.shape
    jv = aux.jvp(subset_cache, torch.ones(1, dtype=torch.float64))
    assert jv.numel() == y[:2].numel()


def test_optimizer_with_no_aux_runs_unchanged_path():
    torch.manual_seed(0)
    x = torch.tensor([[0.0], [1.0], [2.0]], dtype=torch.float64)
    y = 2.0 * x
    dl = DataLoader(TensorDataset(x, y), batch_size=3)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        use_quadratic_extrapolation=False,
        linear_refinement=False,
        auto_enable_linear_refinement=False,
        use_geodesic_acceleration=False,
        lbfgs_escape_enable=False,
        max_iter=2,
    )
    model_a, base_a = _linear_provider(weight_value=0.0)
    model_b, base_b = _linear_provider(weight_value=0.0)

    def factory_a(opt):
        return nestynet.optimizer.ResidualsModule([base_a], dl, device=x.device, normalization="sum")

    def factory_b(opt):
        return nestynet.optimizer.ResidualsModule([base_b], dl, device=x.device, normalization="sum")

    opt_a = nestynet.optimizer.Predictive_LM_Optimizer(model_a.parameters(), [factory_a], cfg=cfg)
    opt_b = nestynet.optimizer.Predictive_LM_Optimizer(
        model_b.parameters(),
        [factory_b],
        aux_loss_factories=[],
        cfg=cfg,
    )
    loss_a, _ = opt_a.step()
    loss_b, _ = opt_b.step()
    assert math.isfinite(loss_a)
    assert loss_a == pytest.approx(loss_b)
    assert torch.allclose(model_a.weight, model_b.weight)
    assert not opt_a._prox_aux_units()
    assert not opt_b._prox_aux_units()


def test_synthetic_positive_prediction_aux_reduces_violation():
    torch.manual_seed(0)
    x = torch.ones(8, 1, dtype=torch.float64)
    y = -torch.ones_like(x)
    dl = DataLoader(TensorDataset(x, y), batch_size=8)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        use_quadratic_extrapolation=False,
        linear_refinement=False,
        auto_enable_linear_refinement=False,
        use_geodesic_acceleration=False,
        lbfgs_escape_enable=False,
        max_iter=20,
    )

    vanilla_model, vanilla_base = _linear_provider(weight_value=0.0)

    def vanilla_factory(opt):
        return nestynet.optimizer.ResidualsModule([vanilla_base], dl, device=x.device, normalization="sum")

    vanilla_opt = nestynet.optimizer.Predictive_LM_Optimizer(vanilla_model.parameters(), [vanilla_factory], cfg=cfg)
    for _ in range(5):
        vanilla_opt.step()
    vanilla_pred = vanilla_model(x).detach()

    aux_model, aux_base = _linear_provider(weight_value=0.0)
    aux_block = box_prediction_block(
        aux_base,
        name="positive_prediction",
        lower=0.0,
        rho_start=100.0,
        rho_final=100.0,
    )

    def data_factory(opt):
        return nestynet.optimizer.ResidualsModule([aux_base], dl, device=x.device, normalization="sum")

    def aux_factory(opt):
        return make_prox_aux_module(aux_block, dl, device=x.device, normalization="sum", can_cache=True)

    aux_opt = nestynet.optimizer.Predictive_LM_Optimizer(
        aux_model.parameters(),
        [data_factory],
        aux_loss_factories=[aux_factory],
        cfg=cfg,
    )
    for _ in range(8):
        aux_opt.step()
    aux_pred = aux_model(x).detach()

    vanilla_violation = torch.clamp(-vanilla_pred, min=0.0).max()
    aux_violation = torch.clamp(-aux_pred, min=0.0).max()
    assert aux_violation < vanilla_violation
    assert aux_opt.state["prox_aux_updates_total"] > 0
