# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Modularity demo 6:
High-accuracy SHO action-angle autoencoder with a segmented residual encoder.

We compose:

  (q, p) --[SegmentedAdaptor residual head]--> (dJ, dtheta)
         --[ObservationTransformAdaptor + fixed SHO decoder]--> residuals in (q, p)

The observation transform carries all physics:
1) build an analytic action-angle baseline from input (q, p),
2) add learned residual corrections (dJ, dtheta),
3) decode back to (q, p) with the SHO equations.

Action accuracy matters physically because E = omega * J.
"""

import math
import os
import sys
from typing import Any, Dict, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

import nestynet
from nestynet.adaptors import ObservationTransform, ObservationTransformAdaptor, SegmentedAdaptor
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


class SHOResidualActionAngleTransform(ObservationTransform):
    """x-aware SHO residual transform with analytic baseline + learned residual latent."""

    n_outputs = 2
    coupled_provider_outputs = True

    def __init__(
        self,
        omega_true: float = 1.7,
        omega_guess: float = 1.66,
        action_residual_scale: float = 0.5,
        angle_residual_scale: float = 0.5,
        j_floor: float = 1e-8,
    ):
        self.omega_true = float(omega_true)
        self.omega_guess = float(omega_guess)
        self.action_residual_scale = float(action_residual_scale)
        self.angle_residual_scale = float(angle_residual_scale)
        self.j_floor = float(j_floor)

    def baseline_latent(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        q = x[..., 0:1]
        p = x[..., 1:2]
        og = self.omega_guess
        sqrt_og = torch.sqrt(x.new_tensor(og))
        J0 = 0.5 * (og * q * q + (p * p) / og)
        theta0 = torch.atan2(-p / sqrt_og, q * sqrt_og)
        return J0, theta0

    def latent_from_provider_output(
        self,
        x: torch.Tensor,
        f: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return corrected latent plus baseline and dJ/df0 factor."""
        J0, theta0 = self.baseline_latent(x)

        J_raw = J0 + self.action_residual_scale * f[..., 0:1]
        active = (J_raw > self.j_floor).to(dtype=f.dtype)
        J = torch.where(active > 0, J_raw, f.new_full(J_raw.shape, self.j_floor))
        dJ_df0 = self.action_residual_scale * active

        theta = theta0 + self.angle_residual_scale * f[..., 1:2]
        return J, theta, J0, theta0, dJ_df0

    def decode(self, J: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        ot = self.omega_true
        amp_q = torch.sqrt((2.0 * J) / ot)
        amp_p = torch.sqrt(2.0 * J * ot)
        q_hat = amp_q * torch.cos(theta)
        p_hat = -amp_p * torch.sin(theta)
        return torch.cat([q_hat, p_hat], dim=-1)

    def build_cache(self, x: torch.Tensor, y: torch.Tensor, f: torch.Tensor) -> Dict[str, Any]:
        J, theta, J0, theta0, dJ_df0 = self.latent_from_provider_output(x, f)
        y_hat = self.decode(J, theta)

        ot = self.omega_true
        amp_q = torch.sqrt((2.0 * J) / ot)
        amp_p = torch.sqrt(2.0 * J * ot)

        dq_dJ = torch.cos(theta) / (ot * amp_q)
        dq_dtheta = -amp_q * torch.sin(theta)

        dp_dJ = -(ot / amp_p) * torch.sin(theta)
        dp_dtheta = -amp_p * torch.cos(theta)

        dq_df0 = dq_dJ * dJ_df0
        dq_df1 = dq_dtheta * self.angle_residual_scale
        dp_df0 = dp_dJ * dJ_df0
        dp_df1 = dp_dtheta * self.angle_residual_scale

        # Jr = dr/df for r = y - y_hat
        Jr = torch.cat(
            [
                torch.cat([-dq_df0, -dq_df1], dim=-1).unsqueeze(1),
                torch.cat([-dp_df0, -dp_df1], dim=-1).unsqueeze(1),
            ],
            dim=1,
        )

        return {
            "x": x,
            "y": y,
            "f": f,
            "J": J,
            "theta": theta,
            "J0": J0,
            "theta0": theta0,
            "Jr": Jr,
            "y_hat": y_hat,
        }

    def residuals(self, x: torch.Tensor, y: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        J, theta, _, _, _ = self.latent_from_provider_output(x, f)
        y_hat = self.decode(J, theta)
        return y - y_hat

    def jvp(self, cache: Dict[str, Any], df: torch.Tensor, out_dim: Optional[int] = None) -> torch.Tensor:
        Jr = cache["Jr"]
        if out_dim is None:
            if df.ndim == 2:
                return torch.einsum("boj,bj->bo", Jr, df)
            if df.ndim == 3:
                return torch.einsum("boj,bpj->bpo", Jr, df)
            raise ValueError(f"Expected df ndim 2 or 3, got {df.ndim}")

        row = Jr[:, out_dim, :]
        if df.ndim == 2:
            return torch.einsum("bj,bj->b", row, df)
        if df.ndim == 3:
            return torch.einsum("bj,bpj->bp", row, df)
        raise ValueError(f"Expected df ndim 2 or 3, got {df.ndim}")

    def vjp(self, cache: Dict[str, Any], w: torch.Tensor, out_dim: Optional[int] = None) -> torch.Tensor:
        Jr = cache["Jr"]
        if out_dim is None:
            return torch.einsum("boj,bo->bj", Jr, w)
        row = Jr[:, out_dim, :]
        return torch.einsum("bj,b->bj", row, w)


def build_sho_phase_space(n_samples: int, omega_true: float, device: torch.device):
    J_true = torch.empty(n_samples, 1, dtype=dtype, device=device).uniform_(0.08, 2.2)
    theta_true = torch.empty(n_samples, 1, dtype=dtype, device=device).uniform_(-math.pi, math.pi)

    q = torch.sqrt((2.0 * J_true) / omega_true) * torch.cos(theta_true)
    p = -torch.sqrt(2.0 * J_true * omega_true) * torch.sin(theta_true)
    y_clean = torch.cat([q, p], dim=1)

    # Autoencoder input: same phase-space sample (clean) for this demo.
    x_obs = y_clean.clone()
    return x_obs, y_clean, J_true, theta_true


def evaluate_metrics(
    transform: SHOResidualActionAngleTransform,
    x_obs: torch.Tensor,
    y_clean: torch.Tensor,
    J_true: torch.Tensor,
    theta_true: torch.Tensor,
    f_pred: torch.Tensor,
) -> Dict[str, float]:
    with torch.no_grad():
        J_hat, theta_hat, _, _, _ = transform.latent_from_provider_output(x_obs, f_pred)
        y_hat = transform.decode(J_hat, theta_hat)

        recon_rmse = torch.sqrt(torch.mean((y_hat - y_clean) ** 2)).item()
        J_mae = torch.mean(torch.abs(J_hat - J_true)).item()
        J_max = torch.max(torch.abs(J_hat - J_true)).item()

        dtheta = wrap_angle(theta_hat - theta_true)
        theta_mae = torch.mean(torch.abs(dtheta)).item()
        theta_max = torch.max(torch.abs(dtheta)).item()

        E_true = transform.omega_true * J_true
        E_hat = transform.omega_true * J_hat
        energy_rel = torch.mean(torch.abs(E_hat - E_true) / (torch.abs(E_true) + 1e-12)).item()

    return {
        "recon_rmse": recon_rmse,
        "J_mae": J_mae,
        "J_max": J_max,
        "theta_mae": theta_mae,
        "theta_max": theta_max,
        "energy_rel": energy_rel,
    }


def main():
    initialize_environment(seed=31)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, dtype: {dtype}")

    omega_true = 1.7
    omega_guess = 1.66
    n_samples = int(os.environ.get("SHO_AA_NSAMPLES", "1024"))
    num_segments = int(os.environ.get("SHO_AA_NUM_SEGMENTS", "16"))
    model_scale = float(os.environ.get("SHO_AA_MODEL_SCALE", "0.05"))
    action_residual_scale = float(os.environ.get("SHO_AA_ACTION_SCALE", "0.5"))
    angle_residual_scale = float(os.environ.get("SHO_AA_ANGLE_SCALE", "0.5"))

    # High-accuracy defaults; override via env vars when a quicker run is preferred.
    train_steps = int(os.environ.get("SHO_AA_TRAIN_STEPS", "420"))
    lm_max_iter = int(os.environ.get("SHO_AA_LM_MAX_ITER", "1200"))
    lm_lam0 = float(os.environ.get("SHO_AA_LAM0", "1e2"))
    log_every = max(1, int(os.environ.get("SHO_AA_LOG_EVERY", "30")))

    x_obs, y_clean, J_true, theta_true = build_sho_phase_space(n_samples, omega_true, device)

    dataloader = torch.utils.data.DataLoader(
        PhysDataset(X_data=x_obs, y_data=y_clean),
        batch_size=n_samples,
        shuffle=False,
    )

    encoder_model = nestynet.nets.NestyNet_Model(
        "G_Model",
        2,
        2,
        num_segments,
        model_scale,
        dtype,
        device,
    ).to(device).to(dtype)

    # Residual head: start from exactly zero correction and let LM learn only the mismatch.
    with torch.no_grad():
        for p in encoder_model.parameters():
            p.zero_()

    base_provider = SegmentedAdaptor(encoder_model, segments=torch.arange(num_segments, device=device))
    transform = SHOResidualActionAngleTransform(
        omega_true=omega_true,
        omega_guess=omega_guess,
        action_residual_scale=action_residual_scale,
        angle_residual_scale=angle_residual_scale,
    )
    provider = ObservationTransformAdaptor(base_provider, transform)

    with torch.no_grad():
        baseline_f = provider(x_obs)
    baseline_metrics = evaluate_metrics(transform, x_obs, y_clean, J_true, theta_true, baseline_f)

    residuals = ResidualsModule([provider], dataloader=dataloader, device=device)
    cfg = LMConfig(LM_strategy="direct_solve", max_iter=lm_max_iter, verbose=False, lam0=lm_lam0)
    optimizer = Predictive_LM_Optimizer(
        list(encoder_model.parameters()),
        [lambda _opt: residuals],
        cfg=cfg,
    )

    print("\nTraining segmented residual autoencoder")
    print(
        f"  config: steps={train_steps} lm_max_iter={lm_max_iter} lam0={lm_lam0:.3e} "
        f"segments={num_segments} model_scale={model_scale:.3f}"
    )
    for step in range(train_steps):
        out = optimizer.step()
        loss = float(out[0] if isinstance(out, tuple) else out)
        if step % log_every == 0:
            print(f"  step={step:03d} loss={loss:.6e}")
        if optimizer.state.get("halt"):
            break

    with torch.no_grad():
        trained_f = provider(x_obs)
    trained_metrics = evaluate_metrics(transform, x_obs, y_clean, J_true, theta_true, trained_f)

    print("\nBaseline (analytic latent with omega guess mismatch)")
    print(f"  reconstruction RMSE        = {baseline_metrics['recon_rmse']:.6e}")
    print(f"  action J MAE               = {baseline_metrics['J_mae']:.6e}")
    print(f"  angle theta MAE (wrapped)  = {baseline_metrics['theta_mae']:.6e}")

    print("\nTrained (analytic baseline + segmented residual corrections)")
    print(f"  reconstruction RMSE        = {trained_metrics['recon_rmse']:.6e}")
    print(f"  action J MAE               = {trained_metrics['J_mae']:.6e}")
    print(f"  action J max abs err       = {trained_metrics['J_max']:.6e}")
    print(f"  angle theta MAE (wrapped)  = {trained_metrics['theta_mae']:.6e}")
    print(f"  angle theta max abs err    = {trained_metrics['theta_max']:.6e}")
    print(f"  energy mean relative error = {trained_metrics['energy_rel']:.6e}")


if __name__ == "__main__":
    main()
