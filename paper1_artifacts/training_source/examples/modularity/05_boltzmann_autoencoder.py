# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Modularity demo 5:
High-accuracy physical autoencoder for a two-level Boltzmann system.

Physical setup
--------------
For energy levels E0=0 and E1=DeltaE, equilibrium probabilities are:
    p1 / p0 = exp(-DeltaE * beta),   beta = 1/(k_B T)

We build a tiny autoencoder:
    [p1, p0] -> beta_hat -> [p1_hat, p0_hat]

with a trainable encoder and a fixed physics decoder. The latent variable beta
has direct thermodynamic meaning, so latent accuracy matters for derived
quantities like temperature.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

from nestynet.adaptors import AutogradAdaptor
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


class TwoLevelBoltzmannAutoencoder(torch.nn.Module):
    """
    Minimal autoencoder:
      encoder: linear map in log-probability space -> beta
      decoder: exact two-level Boltzmann map beta -> probabilities
    """

    def __init__(self, delta_e: float, eps: float = 1e-12):
        super().__init__()
        self.delta_e = float(delta_e)
        self.eps = float(eps)
        self.encoder_linear = torch.nn.Linear(2, 1, bias=True, dtype=dtype)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_safe = torch.clamp(x, min=self.eps)
        logp = torch.log(x_safe)
        return self.encoder_linear(logp)

    def decode(self, beta: torch.Tensor) -> torch.Tensor:
        logits = -self.delta_e * beta
        p1 = torch.sigmoid(logits)
        p0 = 1.0 - p1
        return torch.cat([p1, p0], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        beta = self.encode(x)
        return self.decode(beta)


def main():
    initialize_environment(seed=9)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, dtype: {dtype}")

    # Synthetic thermodynamic dataset.
    n_samples = 512
    delta_e = 3.0
    beta_true = torch.empty(n_samples, 1, dtype=dtype, device=device).uniform_(0.05, 6.0)
    p1 = torch.sigmoid(-delta_e * beta_true)  # excited-state probability
    p0 = 1.0 - p1                              # ground-state probability
    x = torch.cat([p1, p0], dim=1)

    dataloader = torch.utils.data.DataLoader(
        PhysDataset(X_data=x, y_data=x),
        batch_size=n_samples,
        shuffle=False,
    )

    model = TwoLevelBoltzmannAutoencoder(delta_e=delta_e).to(device)
    # Mildly sensible initialization near the analytic inverse beta = (log p0 - log p1)/DeltaE.
    with torch.no_grad():
        model.encoder_linear.weight[:] = torch.tensor([[-0.1, 0.1]], dtype=dtype, device=device)
        model.encoder_linear.bias.zero_()

    provider = AutogradAdaptor(model)
    residuals = ResidualsModule([provider], dataloader=dataloader, device=device)
    cfg = LMConfig(LM_strategy="direct_solve", max_iter=80, verbose=False, lam0=1e2)
    optimizer = Predictive_LM_Optimizer(
        list(model.parameters()),
        [lambda _opt: residuals],
        cfg=cfg,
    )

    print("\nTraining")
    for step in range(12):
        out = optimizer.step()
        loss = float(out[0] if isinstance(out, tuple) else out)
        if step % 3 == 0:
            print(f"  step={step:02d} loss={loss:.6e}")
        if optimizer.state.get("halt"):
            break

    with torch.no_grad():
        x_hat = model(x)
        beta_hat = model.encode(x)

        recon_rmse = torch.sqrt(torch.mean((x_hat - x) ** 2)).item()
        beta_mae = torch.mean(torch.abs(beta_hat - beta_true)).item()
        beta_max = torch.max(torch.abs(beta_hat - beta_true)).item()

        temp_true = 1.0 / beta_true
        temp_hat = 1.0 / torch.clamp(beta_hat, min=1e-12)
        temp_rel_err = torch.mean(torch.abs(temp_hat - temp_true) / (torch.abs(temp_true) + 1e-12)).item()

        # Sensitivity: tiny latent errors already produce measurable probability errors.
        beta_perturbed = beta_true + 1e-3
        p1_perturbed = torch.sigmoid(-delta_e * beta_perturbed)
        p1_rel_from_small_beta = torch.mean(torch.abs(p1_perturbed - p1) / (torch.abs(p1) + 1e-12)).item()

    print("\nMetrics")
    print(f"  reconstruction RMSE      = {recon_rmse:.6e}")
    print(f"  beta latent MAE          = {beta_mae:.6e}")
    print(f"  beta latent max abs err  = {beta_max:.6e}")
    print(f"  temperature mean rel err = {temp_rel_err:.6e}")
    print(f"  sensitivity: +1e-3 beta -> mean relative p1 error {p1_rel_from_small_beta:.6e}")

    w = model.encoder_linear.weight.detach().cpu().numpy()
    b = model.encoder_linear.bias.detach().cpu().numpy()
    print("\nLearned encoder parameters")
    print(f"  weight = {w}")
    print(f"  bias   = {b}")


if __name__ == "__main__":
    main()
