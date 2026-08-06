# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Modularity demo 1:
InputTransformAdaptor + OutputLinkAdaptor on the same base model.

We fit a strictly positive target with large dynamic range:
    y = exp(u(x))
where u depends on log(x1). The wrapped provider composes:
    x -> log(x1) -> base model -> exp(link)
without changing model architecture or optimizer code.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

import nestynet
from nestynet.adaptors import InputTransformAdaptor, OutputLinkAdaptor, SegmentedAdaptor
from nestynet.adaptors.data_transforms import ExpLink, IdentityTransform, LogTransform
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


def train_provider(provider, params, dataloader, device, max_steps=20):
    residuals = ResidualsModule([provider], dataloader=dataloader, device=device)
    cfg = LMConfig(LM_strategy="direct_solve", max_iter=max_steps, verbose=False)
    optimizer = Predictive_LM_Optimizer(params, [lambda _opt: residuals], cfg=cfg)

    for step in range(max_steps):
        out = optimizer.step()
        loss = float(out[0] if isinstance(out, tuple) else out)
        if step % 5 == 0:
            print(f"  step={step:02d} loss={loss:.6e}")
        if optimizer.state.get("halt"):
            break


def regression_metrics(y_hat, y_true):
    rmse = torch.sqrt(torch.mean((y_hat - y_true) ** 2)).item()
    rel_mae = torch.mean(torch.abs(y_hat - y_true) / (torch.abs(y_true) + 1e-12)).item()
    min_pred = float(torch.min(y_hat).item())
    return rmse, rel_mae, min_pred


def main():
    initialize_environment(seed=11)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, dtype: {dtype}")

    # Synthetic data: positive target with wide x1 dynamic range.
    n_samples = 256
    x1 = torch.exp(torch.empty(n_samples, 1, dtype=dtype, device=device).uniform_(-3.0, 3.0))
    x2 = torch.empty(n_samples, 1, dtype=dtype, device=device).uniform_(-1.0, 1.0)
    x = torch.cat([x1, x2], dim=1)
    u = 0.9 * torch.sin(torch.log(x1)) + 0.35 * x2 - 0.15 * x2 * x2
    y = torch.exp(u)

    dataloader = torch.utils.data.DataLoader(
        PhysDataset(X_data=x, y_data=y),
        batch_size=n_samples,
        shuffle=False,
    )

    print("\nBaseline: plain SegmentedAdaptor")
    model_plain = nestynet.nets.NestyNet_Model("G_Model", 1, 2, 8, 0.05, dtype, device).to(device).to(dtype)
    provider_plain = SegmentedAdaptor(model_plain, segments=torch.arange(8, device=device))
    train_provider(provider_plain, list(model_plain.parameters()), dataloader, device, max_steps=20)
    with torch.no_grad():
        y_hat_plain = provider_plain(x)
    rmse_plain, rel_plain, min_plain = regression_metrics(y_hat_plain, y)

    print("\nWrapped: log-input + exp-output link")
    model_wrapped = nestynet.nets.NestyNet_Model("G_Model", 1, 2, 8, 0.05, dtype, device).to(device).to(dtype)
    base = SegmentedAdaptor(model_wrapped, segments=torch.arange(8, device=device))
    provider_wrapped = InputTransformAdaptor(
        base,
        feature_transforms=[LogTransform(eps=1e-10), IdentityTransform()],
    )
    provider_wrapped = OutputLinkAdaptor(provider_wrapped, ExpLink())

    train_provider(provider_wrapped, list(model_wrapped.parameters()), dataloader, device, max_steps=20)
    with torch.no_grad():
        y_hat_wrapped = provider_wrapped(x)
    rmse_wrapped, rel_wrapped, min_wrapped = regression_metrics(y_hat_wrapped, y)

    print("\nMetrics")
    print(f"  plain   rmse={rmse_plain:.6e} rel_mae={rel_plain:.6e} min_pred={min_plain:.6e}")
    print(f"  wrapped rmse={rmse_wrapped:.6e} rel_mae={rel_wrapped:.6e} min_pred={min_wrapped:.6e}")
    print("  (wrapped model enforces positivity through ExpLink)")


if __name__ == "__main__":
    main()
