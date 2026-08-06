# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Modularity demo 2:
ObservationTransformAdaptor with an x-dependent linear sensor model.

The base model predicts a latent 2-vector z(x), while the measured data is
    y_obs(x) = P(x) z(x)
with a known, x-dependent projection matrix P(x).

Swapping measurement physics is done by changing the adaptor transform only.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

import nestynet
from nestynet.adaptors import (
    LinearProjectionTransform,
    ObservationTransformAdaptor,
    SegmentedAdaptor,
)
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


def sensor_matrix(x):
    """Rotation-like, x-dependent 2x2 observation matrix P(x)."""
    phi = 0.9 * x + 0.4
    c = torch.cos(phi).squeeze(-1)
    s = torch.sin(phi).squeeze(-1)
    row0 = torch.stack([c, -s], dim=-1)
    row1 = torch.stack([s, c], dim=-1)
    return torch.stack([row0, row1], dim=1)  # (B, 2, 2)


def main():
    initialize_environment(seed=13)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, dtype: {dtype}")

    # Synthetic latent field z(x).
    n_samples = 256
    x = torch.linspace(-1.0, 1.0, n_samples, dtype=dtype, device=device).unsqueeze(1)
    z1 = 0.8 * x + 0.1
    z2 = 0.5 * x * x - 0.2 * x + 0.1 * torch.sin(2.0 * x)
    z_true = torch.cat([z1, z2], dim=1)

    # Observation-space targets y_obs = P(x) z_true.
    P = sensor_matrix(x)
    y_obs = torch.einsum("boi,bi->bo", P, z_true)

    dataloader = torch.utils.data.DataLoader(
        PhysDataset(X_data=x, y_data=y_obs),
        batch_size=n_samples,
        shuffle=False,
    )

    model = nestynet.nets.NestyNet_Model("G_Model", 2, 1, 8, 0.05, dtype, device).to(device).to(dtype)
    base_provider = SegmentedAdaptor(model, segments=torch.arange(8, device=device))

    obs_transform = LinearProjectionTransform(sensor_matrix, n_outputs=2)
    provider = ObservationTransformAdaptor(base_provider, obs_transform)

    residuals = ResidualsModule([provider], dataloader=dataloader, device=device)
    cfg = LMConfig(LM_strategy="direct_solve", max_iter=25, verbose=False)
    optimizer = Predictive_LM_Optimizer(list(model.parameters()), [lambda _opt: residuals], cfg=cfg)

    print("\nTraining with observation wrapper")
    for step in range(25):
        out = optimizer.step()
        loss = float(out[0] if isinstance(out, tuple) else out)
        if step % 5 == 0:
            print(f"  step={step:02d} loss={loss:.6e}")
        if optimizer.state.get("halt"):
            break

    with torch.no_grad():
        z_hat = provider(x)  # forward() returns latent prediction from the base model
        y_hat_obs = torch.einsum("boi,bi->bo", sensor_matrix(x), z_hat)
        obs_rmse = torch.sqrt(torch.mean((y_hat_obs - y_obs) ** 2)).item()
        latent_rmse = torch.sqrt(torch.mean((z_hat - z_true) ** 2)).item()

    print("\nMetrics")
    print(f"  observation-space RMSE = {obs_rmse:.6e}")
    print(f"  latent-space RMSE      = {latent_rmse:.6e}")
    print("  (same base model; only observation adaptor encodes sensor physics)")


if __name__ == "__main__":
    main()
