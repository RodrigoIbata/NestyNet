# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import pytest
import torch

import nestynet
from nestynet.adaptors import LinearJetCoefficients, LinearJetPDESegmentedAdaptor

DTYPE = torch.float64
DEVICE = torch.device("cpu")


class _MovingRowsProvider(LinearJetPDESegmentedAdaptor):
    @staticmethod
    def points_for_epoch(epoch: int) -> torch.Tensor:
        return torch.tensor([[0.1 + 0.2 * int(epoch)], [0.7 - 0.1 * int(epoch)]], dtype=DTYPE)

    def prepare_epoch(self, epoch: int, *, device):
        self._ensure_global_map()
        self._x = self.points_for_epoch(epoch).to(device=device, dtype=self.dtype)
        self._xbc = None
        return True

    def linear_jet_coefficients(self, x):
        return LinearJetCoefficients(a0=1.0)


def _optimizer_with_moving_rows():
    torch.manual_seed(881)
    model = nestynet.nets.NestyNet_Model("G_Model", 1, 1, 2, 0.1, DTYPE, DEVICE)
    segmented = nestynet.adaptors.SegmentedAdaptor(model, segments=torch.arange(2))
    provider = _MovingRowsProvider(
        segmented,
        n_collocation=2,
        n_bc=0,
        pde_weight=1.0,
        dtype=DTYPE,
    )

    def factory(_optimizer):
        return nestynet.optimizer.ResidualsModule([provider], dataloader=None, device=DEVICE)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        max_iter=3,
        iter_info=0,
        verbose=False,
        log_to_console=False,
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(list(model.parameters()), [factory], cfg=cfg)
    return model, provider, optimizer


def _current_parameter_vector(model) -> torch.Tensor:
    return torch.nn.utils.parameters_to_vector(list(model.parameters())).detach().clone()


def _run_direct_solve_fit(model, x, y, *, max_iter=10, chisq_tol=1e-8):
    dataset = nestynet.dataloader.PhysDataset(
        mode="train", X_data=x.numpy(), y_data=y.numpy(), split_policy="contiguous"
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=len(dataset))
    provider = nestynet.adaptors.SegmentedAdaptor(model)

    def factory(_optimizer):
        return nestynet.optimizer.ResidualsModule([provider], dataloader=loader, device=DEVICE)

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        max_iter=max_iter,
        iter_info=1,  # run the convergence check every iteration
        chisq_tol=chisq_tol,
        verbose=False,
        log_to_console=False,
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()), [factory], cfg=cfg
    )
    for _ in range(max_iter):
        optimizer.step()
        if optimizer.state.get("halt"):
            break
    return optimizer


def test_convergence_needs_a_real_baseline_not_a_sentinel():
    """Regression for the d6fae4e chisq_old convergence-baseline overwrite.

    d6fae4e reset the convergence baseline ``chisq_old`` to the *current* chisq on
    the first LM iteration, so the initial convergence check saw
    ``chisq_diff = chisq_old - chisq ~= 0 < chisq_tol`` whenever the start was
    already near a minimum, and halted after a single step -- before the optimiser
    had compared two real objectives. That silently froze surrogate-seeded Stage-B
    leaf polishes at their initial values (SRBench_0.000: 120/120 -> 109/120).

    The convergence baseline is now ``None`` until a genuine prior objective exists,
    so the check cannot fire on the first report. Seeding a model at the exact
    data-generating parameters (initial objective ~0) reproduces the trigger: the
    buggy code halts at iteration 1; the fix must take more than one iteration.
    """
    torch.manual_seed(0)
    truth = nestynet.nets.NestyNet_Model("G_Model", 1, 2, 2, 0.1, DTYPE, DEVICE)
    x = torch.rand(150, 2, dtype=DTYPE) * 2.0 - 1.0
    with torch.no_grad():
        y = truth(x)
    model = nestynet.nets.NestyNet_Model("G_Model", 1, 2, 2, 0.1, DTYPE, DEVICE)
    model.load_state_dict(truth.state_dict())  # exact init -> initial objective ~0

    optimizer = _run_direct_solve_fit(model, x, y, max_iter=10)
    assert int(optimizer.state["iter"]) > 1


# The companion guards -- ``have_baseline`` (no convergence before a real prior
# objective; also closes the retired-sentinel inversion for objectives above 1e30)
# and ``0.0 <= chisq_diff`` (a non-positive "improvement" is not convergence) -- are
# not unit-tested via a full fit: a pathological >1e30 objective trips the lam_max /
# non-finite guards before the convergence check runs, so a fit cannot isolate them.
# They are covered by the None initial-state contract in test_config_binding_contract
# and are behaviour-identical to the old check for every monotone (accepted-step)
# objective, verified by the full optimizer suite.


def test_first_lm_candidate_uses_initialized_objective_not_sentinel():
    model, provider, optimizer = _optimizer_with_moving_rows()
    provider._x = provider.points_for_epoch(0)
    provider._xbc = None
    expected = optimizer.accum_f_sq(optimizer.residual_modules, _current_parameter_vector(model))
    assert float(optimizer.state["f_sq"]) == 1e30

    optimizer.step()

    assert abs(float(optimizer.state["_f_sq_pre_step"]) - float(expected)) < 1e-12


def test_refreshed_residual_rows_recompute_lm_baseline_at_current_parameters():
    model, provider, optimizer = _optimizer_with_moving_rows()
    optimizer.step()
    assert int(optimizer.state["iter"]) == 1

    provider._x = provider.points_for_epoch(1)
    provider._xbc = None
    expected = optimizer.accum_f_sq(optimizer.residual_modules, _current_parameter_vector(model))
    optimizer.step()

    assert abs(float(optimizer.state["_f_sq_pre_step"]) - float(expected)) < 1e-12


def test_public_parameter_vector_restore_refreshes_analytic_state():
    model, provider, optimizer = _optimizer_with_moving_rows()
    provider._x = provider.points_for_epoch(0)
    provider._xbc = None
    x = torch.tensor([[0.15], [0.55], [0.85]], dtype=DTYPE)

    saved = optimizer.parameter_vector()
    expected_value = model(x).detach().clone()
    expected_grad = provider.Kern.grad(x).detach().clone()
    expected_residual = provider.build_cache(data=None)["r"].detach().clone()

    optimizer.load_parameter_vector(saved + 0.05)
    assert not torch.equal(model(x), expected_value)
    optimizer.state["h_prev"] = torch.ones_like(saved)
    optimizer.load_parameter_vector(saved)

    assert torch.equal(optimizer.parameter_vector(), saved)
    assert torch.allclose(model(x), expected_value, atol=0.0, rtol=0.0)
    assert torch.allclose(provider.Kern.grad(x), expected_grad, atol=0.0, rtol=0.0)
    assert torch.allclose(
        provider.build_cache(data=None)["r"], expected_residual, atol=0.0, rtol=0.0
    )
    assert optimizer.state["init"] is True
    assert optimizer.state["h_prev"] is None

    saved.zero_()
    assert torch.count_nonzero(optimizer.parameter_vector()) > 0


def test_public_parameter_vector_restore_rejects_invalid_vectors():
    _model, _provider, optimizer = _optimizer_with_moving_rows()
    vector = optimizer.parameter_vector()
    with pytest.raises(ValueError, match="expected"):
        optimizer.load_parameter_vector(vector[:-1])
    vector[0] = torch.nan
    with pytest.raises(ValueError, match="non-finite"):
        optimizer.load_parameter_vector(vector)
