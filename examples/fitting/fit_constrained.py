# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# NestyNet with constrained Levenberg-Marquardt optimization
# Example: two-component radioactive decay with physical box constraints

# region imports
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment

prng_global = initialize_environment(seed=42)
# endregion


# region choices
Epochs_LM = 50
batch_size = 256
n_points = 256
noise_sigma = 0.8

# fixed decay rates for the two isotope populations
lambda_fast = 0.90
lambda_slow = 0.12
# endregion


def generate_decay_data(device):
    """
    Generate synthetic counts for:
        N(t) = A_fast * exp(-lambda_fast*t) + A_slow * exp(-lambda_slow*t) + B

    Here lambda_fast/lambda_slow are known from calibration, and we fit
    A_fast, A_slow, and B with positivity constraints.
    """
    true_params = {
        "A_fast": 36.0,
        "A_slow": 84.0,
        "B": 2.5,
    }

    t = torch.linspace(0.0, 10.0, n_points, device=device, dtype=dtype).unsqueeze(1)

    clean = (
        true_params["A_fast"] * torch.exp(-lambda_fast * t)
        + true_params["A_slow"] * torch.exp(-lambda_slow * t)
        + true_params["B"]
    )
    noisy = clean + noise_sigma * torch.randn_like(clean)
    return t, noisy, clean, true_params


class FixedRateTwoComponentDecay(torch.nn.Module):
    """Analytic model with only the amplitudes/background free."""

    def __init__(self, device):
        super().__init__()
        # Intentionally violate positivity at initialization.
        self.A_fast = torch.nn.Parameter(torch.tensor([-5.0], device=device, dtype=dtype))
        self.A_slow = torch.nn.Parameter(torch.tensor([130.0], device=device, dtype=dtype))
        self.B = torch.nn.Parameter(torch.tensor([-2.0], device=device, dtype=dtype))

    def forward(self, t):
        return (
            self.A_fast * torch.exp(-lambda_fast * t)
            + self.A_slow * torch.exp(-lambda_slow * t)
            + self.B
        )


def flat_from_named(named_params):
    return torch.cat([p.detach().reshape(-1) for _, p in named_params])


def box_constraint_residuals(flat_params, lower, upper):
    lower_violation = torch.clamp(lower - flat_params, min=0.0).max().item()
    upper_violation = torch.clamp(flat_params - upper, min=0.0).max().item()
    return {
        "box_lower_max": lower_violation,
        "box_upper_max": upper_violation,
    }


def loss_to_float(value):
    if isinstance(value, (float, int)):
        return float(value)
    if torch.is_tensor(value):
        return float(value.detach().item())
    if isinstance(value, dict):
        for key in ("chisq", "f_sq", "loss", "objective", "value"):
            if key in value:
                return loss_to_float(value[key])
        for v in value.values():
            try:
                return loss_to_float(v)
            except Exception:
                continue
    raise TypeError(f"Cannot convert loss value to float: type={type(value)}")


def setup(cfg=None):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, data type: {dtype}")

    # Data
    t, y_noisy, y_clean, true_params = generate_decay_data(device)
    ds_train = torch.utils.data.TensorDataset(t, y_noisy)
    datagen_train = torch.utils.data.DataLoader(
        ds_train, batch_size=batch_size, shuffle=False, drop_last=False
    )

    # Model
    model = FixedRateTwoComponentDecay(device).to(device).to(dtype)
    named_params = list(model.named_parameters())
    params = [p for _, p in named_params]

    def rm_factory(dataloader):
        def factory(_optim):
            adapt = nestynet.adaptors.AutogradAdaptor(model)
            # Expose a base model so the optimizer registry builds a global
            # parameter vector (needed by set_box_constraints).
            adapt.base_model = model
            return nestynet.optimizer.ResidualsModule(
                providers=[adapt],
                dataloader=dataloader,
                device=device,
            )

        return factory

    residual_module_factories = [rm_factory(datagen_train)]

    if cfg is None:
        cfg = nestynet.optimizer.LMConfig(
            LM_strategy="direct_solve",
            lam0=1.0,
            max_iter=Epochs_LM,
            verbose=False,
            log_file="optimizer.log",
        )

    lm_optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        params,
        residual_module_factories,
        cfg=cfg,
    )

    # Build non-negativity box constraints in optimizer parameter order.
    P = len(named_params)
    idx = {name: i for i, (name, _) in enumerate(named_params)}

    lower = torch.full((P,), -float("inf"), device=device, dtype=dtype)
    upper = torch.full((P,), float("inf"), device=device, dtype=dtype)

    lower[idx["A_fast"]] = 0.0
    lower[idx["A_slow"]] = 0.0
    lower[idx["B"]] = 0.0

    upper[idx["A_fast"]] = 200.0
    upper[idx["A_slow"]] = 200.0
    upper[idx["B"]] = 50.0

    lm_optimizer.set_box_constraints(lower=lower, upper=upper)

    context = {
        "model": model,
        "named_params": named_params,
        "t": t,
        "y_noisy": y_noisy,
        "y_clean": y_clean,
        "true_params": true_params,
        "bounds": (lower, upper),
    }

    return lm_optimizer, context


if __name__ == "__main__":
    lm_optimizer, ctx = setup()

    model = ctx["model"]
    named_params = ctx["named_params"]
    lower, upper = ctx["bounds"]
    y_noisy = ctx["y_noisy"]
    y_clean = ctx["y_clean"]
    true_params = ctx["true_params"]

    p0 = flat_from_named(named_params)
    checks0 = box_constraint_residuals(p0, lower, upper)

    print("\nInitial parameter values:")
    for name, p in named_params:
        print(f"  {name:8s} = {float(p.item()): .6f}")

    print("\nInitial box-constraint residuals:")
    print(f"  box lower max violation: {checks0['box_lower_max']:.3e}")
    print(f"  box upper max violation: {checks0['box_upper_max']:.3e}")

    training_losses = []

    for epoch in range(Epochs_LM + 1):
        loss, _ = lm_optimizer.step()
        loss_f = loss_to_float(loss)
        training_losses.append(loss_f)

        if epoch % 25 == 0:
            print(
                f"epoch={epoch:4d} train_chisq={loss_f:.6e} "
                f"lambda={lm_optimizer.state['lam']:.3e}"
            )

        if lm_optimizer.state.get("halt", False):
            print(f"Training halted at epoch {epoch + 1}")
            break

    with torch.no_grad():
        y_pred = model(ctx["t"])
        mse_noisy = torch.mean((y_pred - y_noisy) ** 2).item()
        mse_clean = torch.mean((y_pred - y_clean) ** 2).item()

    p1 = flat_from_named(named_params)
    checks1 = box_constraint_residuals(p1, lower, upper)

    print("\nFitted parameter values vs truth:")
    for name, p in named_params:
        fitted = float(p.item())
        truth = true_params[name]
        print(f"  {name:8s} = {fitted: .6f}   (true {truth: .6f})")

    print("\nFinal fit quality:")
    print(f"  MSE on noisy training data: {mse_noisy:.6e}")
    print(f"  MSE vs clean ground truth:  {mse_clean:.6e}")

    print("\nFinal box-constraint residuals:")
    print(f"  box lower max violation: {checks1['box_lower_max']:.3e}")
    print(f"  box upper max violation: {checks1['box_upper_max']:.3e}")
