# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Modularity demo 4:
Residual-ladder network built from adaptor composition.

This example shows a "2nd order style" architecture with stacks, concatenations,
and bypasses, built entirely from adaptors:

    x --seg0--> h0
    [x, h0] --seg1--> h1
    [x, h1] --seg2--> y

where [.,.] is implemented with ConcatAdaptor + IdentityAdaptor bypasses.

For context, we compare against a 3-stage stacked model without bypasses
(SequentialAdaptor) at a similar parameter count.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

import nestynet
from nestynet.adaptors import (
    ConcatAdaptor,
    DualSegmentedAdaptor,
    IdentityAdaptor,
    SegmentedAdaptor,
    SequentialAdaptor,
)
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


def to_2d(t):
    return t.unsqueeze(-1) if t.ndim == 1 else t


def regression_metrics(y_hat, y_true):
    y_hat = to_2d(y_hat)
    rmse = torch.sqrt(torch.mean((y_hat - y_true) ** 2)).item()
    mae = torch.mean(torch.abs(y_hat - y_true)).item()
    return rmse, mae


def train_provider(provider, params, dataloader, device, max_steps=20):
    residuals = ResidualsModule([provider], dataloader=dataloader, device=device)
    cfg = LMConfig(LM_strategy="direct_solve", max_iter=max_steps, verbose=False, lam0=1e2)
    optimizer = Predictive_LM_Optimizer(params, [lambda _opt: residuals], cfg=cfg)

    for step in range(max_steps):
        out = optimizer.step()
        loss = float(out[0] if isinstance(out, tuple) else out)
        if step % 5 == 0:
            print(f"  step={step:02d} loss={loss:.6e}")
        if optimizer.state.get("halt"):
            break


def build_residual_ladder(device, num_segments=6, model_scale=0.02):
    # Stage 0: x -> h0
    model0 = nestynet.nets.NestyNet_Model("G_Model", 1, 1, num_segments, model_scale, dtype, device).to(device).to(dtype)
    seg0 = SegmentedAdaptor(model0, segments=torch.arange(num_segments, device=device))

    # Stage 1: [x, h0] -> h1
    concat0 = ConcatAdaptor([IdentityAdaptor(), seg0])  # bypass x
    model1 = nestynet.nets.NestyNet_Model("G_Model", 1, 2, num_segments, model_scale, dtype, device).to(device).to(dtype)
    seg1 = SegmentedAdaptor(model1, segments=torch.arange(num_segments, device=device))
    dual0 = DualSegmentedAdaptor(concat0, seg1)

    # Stage 2: [x, h1] -> y
    concat1 = ConcatAdaptor([IdentityAdaptor(), dual0])  # second bypass
    model2 = nestynet.nets.NestyNet_Model("G_Model", 1, 2, num_segments, model_scale, dtype, device).to(device).to(dtype)
    seg2 = SegmentedAdaptor(model2, segments=torch.arange(num_segments, device=device))
    ladder = DualSegmentedAdaptor(concat1, seg2)

    return ladder, [model0, model1, model2]


def build_stacked_baseline(device, num_segments=13, model_scale=0.02):
    # Three plain stacked stages: x -> h0 -> h1 -> y (no bypass concat).
    model0 = nestynet.nets.NestyNet_Model("G_Model", 1, 1, num_segments, model_scale, dtype, device).to(device).to(dtype)
    model1 = nestynet.nets.NestyNet_Model("G_Model", 1, 1, num_segments, model_scale, dtype, device).to(device).to(dtype)
    model2 = nestynet.nets.NestyNet_Model("G_Model", 1, 1, num_segments, model_scale, dtype, device).to(device).to(dtype)

    seg0 = SegmentedAdaptor(model0, segments=torch.arange(num_segments, device=device))
    seg1 = SegmentedAdaptor(model1, segments=torch.arange(num_segments, device=device))
    seg2 = SegmentedAdaptor(model2, segments=torch.arange(num_segments, device=device))
    stacked = SequentialAdaptor(seg0, seg1, seg2)

    return stacked, [model0, model1, model2]


def main():
    initialize_environment(seed=23)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, dtype: {dtype}")

    # Synthetic target with both smooth and higher-frequency structure.
    n_samples = 256
    x = torch.linspace(-2.0, 2.0, n_samples, dtype=dtype, device=device).unsqueeze(1)
    y = torch.sin(2.0 * x) + 0.35 * torch.sin(6.0 * x) + 0.15 * x * x

    dataloader = torch.utils.data.DataLoader(
        PhysDataset(X_data=x, y_data=y),
        batch_size=n_samples,
        shuffle=False,
    )

    stacked, _ = build_stacked_baseline(device=device, num_segments=13, model_scale=0.02)
    ladder, _ = build_residual_ladder(device=device, num_segments=6, model_scale=0.02)

    print("\nArchitecture")
    print(f"  stacked(no bypass) params = {stacked.num_parameters()}")
    print(f"  residual ladder params    = {ladder.num_parameters()}")

    print("\nTrain stacked baseline")
    train_provider(stacked, list(stacked.parameters()), dataloader, device, max_steps=20)
    with torch.no_grad():
        y_hat_stacked = stacked(x)
    rmse_stacked, mae_stacked = regression_metrics(y_hat_stacked, y)

    print("\nTrain residual ladder (concat + bypass)")
    train_provider(ladder, list(ladder.parameters()), dataloader, device, max_steps=20)
    with torch.no_grad():
        y_hat_ladder = ladder(x)
    rmse_ladder, mae_ladder = regression_metrics(y_hat_ladder, y)

    print("\nMetrics")
    print(f"  stacked baseline  rmse={rmse_stacked:.6e} mae={mae_stacked:.6e}")
    print(f"  residual ladder   rmse={rmse_ladder:.6e} mae={mae_ladder:.6e}")


if __name__ == "__main__":
    main()
