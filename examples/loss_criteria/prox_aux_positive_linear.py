# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Minimal proximal auxiliary positivity example.

The data term alone fits the negative target.  The auxiliary block constrains
the prediction observable toward f(x) >= 0 through a normal LM residual.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

import nestynet
from nestynet.losses import box_prediction_block, make_prox_aux_module


def make_cfg() -> nestynet.optimizer.LMConfig:
    return nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        use_quadratic_extrapolation=False,
        linear_refinement=False,
        auto_enable_linear_refinement=False,
        use_geodesic_acceleration=False,
        lbfgs_escape_enable=False,
        max_iter=20,
    )


def fit(with_aux: bool) -> tuple[torch.Tensor, float, dict]:
    x = torch.ones(8, 1, dtype=torch.float64)
    y = -torch.ones_like(x)
    loader = DataLoader(TensorDataset(x, y), batch_size=8)

    model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
    with torch.no_grad():
        model.weight.zero_()

    provider = nestynet.adaptors.AutogradAdaptor(model)

    def data_factory(opt):
        return nestynet.optimizer.ResidualsModule([provider], loader, device=x.device, normalization="sum")

    aux_factories = None
    if with_aux:
        aux_block = box_prediction_block(
            provider,
            name="positive_prediction",
            lower=0.0,
            rho_start=100.0,
            rho_final=100.0,
            mode="moreau",
        )

        def aux_factory(opt):
            return make_prox_aux_module(aux_block, loader, device=x.device, normalization="sum", can_cache=True)

        aux_factories = [aux_factory]

    opt = nestynet.optimizer.Predictive_LM_Optimizer(
        model.parameters(),
        [data_factory],
        aux_loss_factories=aux_factories,
        cfg=make_cfg(),
    )

    loss = float("nan")
    for _ in range(8):
        loss, _ = opt.step()

    pred = model(x).detach()
    return pred, loss, dict(opt.state)


def main() -> None:
    vanilla_pred, vanilla_loss, _ = fit(with_aux=False)
    aux_pred, aux_loss, aux_state = fit(with_aux=True)

    vanilla_violation = torch.clamp(-vanilla_pred, min=0.0).max().item()
    aux_violation = torch.clamp(-aux_pred, min=0.0).max().item()

    print(f"vanilla prediction: {vanilla_pred[0, 0].item(): .6f}, violation={vanilla_violation:.6f}, loss={vanilla_loss:.6f}")
    print(f"aux prediction:     {aux_pred[0, 0].item(): .6f}, violation={aux_violation:.6f}, loss={aux_loss:.6f}")
    print(f"aux diagnostics:    {aux_state.get('prox_aux_last')}")


if __name__ == "__main__":
    main()
