# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Modularity demo 3:
ResidualTransformAdaptor to change residual geometry for periodic variables.

The model output is [angle_1, angle_2, action]. Standard least-squares on raw
angles is discontinuous at +/-pi wraps, so we compare:
  1) plain residuals: y - f
  2) wrapped-angle residuals: wrap(y_angle - f_angle), plain on non-angles
"""

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

import nestynet
from nestynet.adaptors import ResidualTransformAdaptor, SegmentedAdaptor
from nestynet.adaptors.residuals_adaptor import ResidualTransform
from nestynet.dataloader import PhysDataset
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


def circular_mae(y_hat, y_true):
    delta = (y_hat - y_true + math.pi) % (2.0 * math.pi) - math.pi
    return delta.abs().mean().item()


class WrappedAngleResidualTransform(ResidualTransform):
    """
    Output-preserving periodic residual transform:
      r_angle = wrap(y_angle - f_angle), r_other = y_other - f_other
    """

    def __init__(self, n_angles: int, n_out: int):
        self.n_angles = int(n_angles)
        self._n_out = int(n_out)

    @property
    def n_outputs(self) -> int:
        return self._n_out

    def residuals(self, y: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        d = y[..., :self.n_angles] - f[..., :self.n_angles]
        wrapped = torch.atan2(torch.sin(d), torch.cos(d))
        tail = y[..., self.n_angles:] - f[..., self.n_angles:]
        return torch.cat([wrapped, tail], dim=-1)

    def build_cache(self, y: torch.Tensor, f: torch.Tensor):
        return {"y": y, "f": f}

    def jvp(self, cache, df: torch.Tensor, out_dim=None) -> torch.Tensor:
        # d wrap(delta) / d delta = 1 almost everywhere, so dr/df ~ -1.
        if out_dim is None:
            return -df
        return -df[..., out_dim]

    def vjp(self, cache, w: torch.Tensor, out_dim=None) -> torch.Tensor:
        if out_dim is None:
            return -w
        f = cache["f"]
        out = torch.zeros_like(f)
        out[..., out_dim] = -w
        return out


def train_provider(provider, params, dataloader, device, max_steps=18):
    residuals = ResidualsModule([provider], dataloader=dataloader, device=device)
    cfg = LMConfig(LM_strategy="direct_solve", max_iter=max_steps, verbose=False)
    optimizer = Predictive_LM_Optimizer(params, [lambda _opt: residuals], cfg=cfg)

    for step in range(max_steps):
        out = optimizer.step()
        loss = float(out[0] if isinstance(out, tuple) else out)
        if step % 6 == 0:
            print(f"  step={step:02d} loss={loss:.6e}")
        if optimizer.state.get("halt"):
            break


def main():
    initialize_environment(seed=17)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, dtype: {dtype}")

    n_samples = 192
    x = torch.linspace(0.0, 1.0, n_samples, dtype=dtype, device=device).unsqueeze(1)

    # Two wrapped angles + one non-periodic channel.
    angle_1 = ((10.0 * math.pi * x + 0.2 + math.pi) % (2.0 * math.pi)) - math.pi
    angle_2 = ((7.0 * math.pi * x - 0.7 + math.pi) % (2.0 * math.pi)) - math.pi
    action = 0.4 * torch.sin(2.0 * math.pi * x) + 0.1 * x
    y = torch.cat([angle_1, angle_2, action], dim=1)

    dataloader = torch.utils.data.DataLoader(
        PhysDataset(X_data=x, y_data=y),
        batch_size=n_samples,
        shuffle=False,
    )

    print("\nBaseline: plain residual geometry")
    model_plain = nestynet.nets.NestyNet_Model("G_Model", 3, 1, 8, 0.05, dtype, device).to(device).to(dtype)
    provider_plain = SegmentedAdaptor(model_plain, segments=torch.arange(8, device=device))
    train_provider(provider_plain, list(model_plain.parameters()), dataloader, device, max_steps=18)
    with torch.no_grad():
        y_hat_plain = provider_plain(x)

    print("\nWrapped-angle residual geometry")
    model_wrap = nestynet.nets.NestyNet_Model("G_Model", 3, 1, 8, 0.05, dtype, device).to(device).to(dtype)
    base_wrap = SegmentedAdaptor(model_wrap, segments=torch.arange(8, device=device))
    wrapped_residual = WrappedAngleResidualTransform(n_angles=2, n_out=3)
    provider_wrap = ResidualTransformAdaptor(base_wrap, wrapped_residual)
    train_provider(provider_wrap, list(model_wrap.parameters()), dataloader, device, max_steps=18)
    with torch.no_grad():
        y_hat_wrap = provider_wrap(x)

    plain_angle_1 = circular_mae(y_hat_plain[:, 0:1], y[:, 0:1])
    plain_angle_2 = circular_mae(y_hat_plain[:, 1:2], y[:, 1:2])
    plain_action = torch.sqrt(torch.mean((y_hat_plain[:, 2:3] - y[:, 2:3]) ** 2)).item()

    wrap_angle_1 = circular_mae(y_hat_wrap[:, 0:1], y[:, 0:1])
    wrap_angle_2 = circular_mae(y_hat_wrap[:, 1:2], y[:, 1:2])
    wrap_action = torch.sqrt(torch.mean((y_hat_wrap[:, 2:3] - y[:, 2:3]) ** 2)).item()

    print("\nMetrics")
    print(
        f"  plain   angle1_cMAE={plain_angle_1:.6e} "
        f"angle2_cMAE={plain_angle_2:.6e} action_RMSE={plain_action:.6e}"
    )
    print(
        f"  wrapped angle1_cMAE={wrap_angle_1:.6e} "
        f"angle2_cMAE={wrap_angle_2:.6e} action_RMSE={wrap_action:.6e}"
    )


if __name__ == "__main__":
    main()
