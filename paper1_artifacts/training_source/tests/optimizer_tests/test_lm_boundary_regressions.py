# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import pytest
import torch

import nestynet
from nestynet.optimizer.gauss_newton_ops import ResidualsModule
from nestynet.optimizer.registry import use_active_registry
from nestynet.training_utils.anneal_ops import AnnealOps

DTYPE = torch.float64
DEVICE = torch.device("cpu")


class _AnnealOptimizerStub:
    def __init__(self):
        self.params = [torch.nn.Parameter(torch.zeros(3, dtype=DTYPE))]
        self._A_ops_global = [object()]
        self.state = {"lam": 7.0}
        self.tiny = 1e-12
        self.call = None
        self.solution = torch.tensor([1.0, -2.0, 3.0], dtype=DTYPE)

    def _lm_linear_step(self, **kwargs):
        self.call = kwargs
        return self.solution, 4, torch.tensor(2.0), torch.tensor([9.0])


def test_anneal_normal_equation_solve_accepts_four_value_linear_step_result():
    optimizer = _AnnealOptimizerStub()
    rhs = torch.tensor([0.5, -1.0, 2.0], dtype=DTYPE)

    result = AnnealOps(optimizer).normal_eq_solve(rhs, lam=2.5)

    assert result is optimizer.solution
    assert optimizer.call["n"] == rhs.numel()
    assert optimizer.call["lam"] == 2.5
    torch.testing.assert_close(optimizer.call["g_total"], -rhs)


def _optimizer(*, cfg=None, **overrides):
    model = nestynet.nets.NestyNet_Model(
        "G_Model",
        1,
        1,
        2,
        1.0,
        DTYPE,
        DEVICE,
        seg_width=1,
    )
    provider = nestynet.adaptors.SegmentedAdaptor(model)
    x = torch.tensor([[0.1], [0.3]], dtype=DTYPE)
    y = torch.zeros(2, 1, dtype=DTYPE)

    def factory(_optimizer):
        return ResidualsModule([provider], [(x, y)], DEVICE)

    config = cfg or nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        verbose=False,
        log_to_console=False,
        colinearity_warning_enable=False,
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(model.parameters()),
        [factory],
        cfg=config,
        **overrides,
    )
    return optimizer


def test_empty_simultaneous_union_has_no_stale_recovered_step(monkeypatch):
    optimizer = _optimizer()
    residual_module = optimizer.residual_modules[0]

    def empty_accumulation(parameters, *, analytic_map, **_kwargs):
        parameter_map = analytic_map.reshape(-1)
        gradient = parameters.new_zeros((1, parameter_map.numel()))
        return gradient, [[]], False, parameter_map

    def unexpected_solve(*_args, **_kwargs):
        raise AssertionError("an empty normal-equation system must not be solved")

    monkeypatch.setattr(residual_module, "accumulate", empty_accumulation)
    monkeypatch.setattr(optimizer, "_lm_linear_step", unexpected_solve)
    parameters = optimizer._flat_params().detach().clone()
    updated = parameters.clone()
    linear = torch.empty_like(parameters)

    with use_active_registry(optimizer.provider_offsets):
        iterations, prediction = optimizer._blockwise_lm_update(updated, linear, 1e-2)

    assert iterations == 0
    assert prediction is None
    torch.testing.assert_close(updated, parameters)
    torch.testing.assert_close(linear, parameters)


_LIVE_OPTION_VALUES = {
    "backtrack_c1": 0.0123,
    "backtrack_quad_clip": (0.23, 0.41),
    "backtrack_shrink": 0.37,
    "ext_rhs_budget_ratio": 0.29,
    "lam_mid_decrease_factor": 1.07,
    "overdamped_ratio": 1234.0,
    "segment_cluster_batch_solve": False,
}


@pytest.mark.parametrize("via_kwargs", [False, True], ids=["config", "kwargs"])
def test_all_live_lm_options_are_bound(via_kwargs):
    config_values = {} if via_kwargs else _LIVE_OPTION_VALUES
    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        verbose=False,
        log_to_console=False,
        colinearity_warning_enable=False,
        **config_values,
    )
    optimizer = _optimizer(cfg=cfg, **(_LIVE_OPTION_VALUES if via_kwargs else {}))

    for name, expected in _LIVE_OPTION_VALUES.items():
        assert getattr(optimizer, name) == expected
