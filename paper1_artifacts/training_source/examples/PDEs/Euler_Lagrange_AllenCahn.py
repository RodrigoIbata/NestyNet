# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

r"""
Euler-Lagrange demo: nonlinear Allen-Cahn phase-field interface on [0, 1]^2.

We minimize the Ginzburg-Landau energy

    E[u] = \int_\Omega [ 0.5 * eps^2 * |grad u|^2 + 0.25 * (u^2 - 1)^2 ] dA

whose Euler-Lagrange equation is

    eps^2 * Delta u - (u^3 - u) = 0.

This is the equilibrium Allen-Cahn phase-transition model: u is an order
parameter and the double-well potential favors two stable phases near u = ±1.

A manufactured exact solution is a planar interface:

    u*(x, y) = tanh((x - x0) / (sqrt(2) * eps))

which depends only on x and satisfies the PDE exactly in 2D.
Boundary values are set from u* on all four edges.
"""

import math
import os
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

import nestynet
from nestynet.adaptors import EulerLagrangePDESegmentedAdaptor, SegmentedAdaptor
from nestynet.default_setup import dtype, initialize_environment
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule


def configure_runtime_caches():
    cache_root = os.path.join(os.path.dirname(__file__), ".runtime_cache")
    mpl_dir = os.path.join(cache_root, "mpl")
    xdg_dir = os.path.join(cache_root, "xdg")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(xdg_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", xdg_dir)


configure_runtime_caches()

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def getenv_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def getenv_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def make_square_boundary_points(n_per_edge: int, device, dt):
    s = torch.linspace(0.0, 1.0, n_per_edge, device=device, dtype=dt)
    top = torch.stack([s, torch.ones_like(s)], dim=-1)
    right = torch.stack([torch.ones_like(s[1:]), s[1:]], dim=-1)
    bottom = torch.stack([s.flip(0), torch.zeros_like(s)], dim=-1)
    left = torch.stack([torch.zeros_like(s[1:]), s.flip(0)[1:]], dim=-1)
    return torch.cat([top, right, bottom, left], dim=0)


def unit_square_sampler(n, nx, dev, dt):
    return torch.rand(n, nx, device=dev, dtype=dt)


def allen_cahn_true(xy, eps: float, x0: float):
    x = xy[..., 0:1]
    arg = (x - x0) / (math.sqrt(2.0) * eps)
    return torch.tanh(arg)


def grad_allen_cahn_true(xy, eps: float, x0: float):
    u = allen_cahn_true(xy, eps=eps, x0=x0)
    dudx = (1.0 - u.square()) / (math.sqrt(2.0) * eps)
    dudy = torch.zeros_like(dudx)
    return torch.cat([dudx, dudy], dim=-1)


def main():
    seed = getenv_int("AC_SEED", 11)
    initialize_environment(seed=seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(dtype)

    # Model/training knobs
    eps = getenv_float("AC_EPS", 0.25)
    x0 = getenv_float("AC_INTERFACE_X0", 0.5)
    num_segments = getenv_int("AC_NUM_SEGMENTS", 24)
    model_scale = getenv_float("AC_MODEL_SCALE", 0.1)
    n_coll = getenv_int("AC_COLL", 4096)
    n_per_edge = getenv_int("AC_BC_PER_EDGE", 80)
    pde_weight = getenv_float("AC_PDE_WEIGHT", 1.0)
    bc_weight = getenv_float("AC_BC_WEIGHT", 6.0)
    max_epochs = getenv_int("AC_EPOCHS", 80)
    print_every = getenv_int("AC_PRINT_EVERY", 5)
    ngrid = getenv_int("AC_GRID", 140)
    warmup_epochs = getenv_int("AC_WARMUP_EPOCHS", 20)
    pin_collocation = bool(getenv_int("AC_PIN_COLL", 1))
    # Smaller eps makes a sharper interface and typically needs more collocation and epochs.

    print("=" * 72)
    print("Euler-Lagrange Allen-Cahn Interface (2D)")
    print("=" * 72)
    print(f"device={device}")
    print(
        f"eps={eps:.4f}, x0={x0:.3f}, segments={num_segments}, coll={n_coll}, "
        f"bc_per_edge={n_per_edge}, w_pde={pde_weight}, w_bc={bc_weight}, "
        f"epochs={max_epochs}, warmup={warmup_epochs}, pin_coll={int(pin_collocation)}"
    )
    print("-" * 72)

    def lagrangian_density(_x, u, g):
        grad_sq = g.square().sum((-1, -2)) if g.ndim == 3 else g.square().sum(-1)
        u0 = u[..., 0]
        potential = 0.25 * (u0.square() - 1.0).square()
        return 0.5 * (eps * eps) * grad_sq + potential

    def bc_target_fn(x):
        return allen_cahn_true(x, eps=eps, x0=x0)

    model = nestynet.nets.NestyNet_Model(
        "G_Model",
        1,
        2,
        num_segments,
        model_scale,
        dtype,
        device,
    ).to(device).to(dtype)
    adapt = SegmentedAdaptor(model, segments=torch.arange(num_segments, device=device))
    bc_pts_train = make_square_boundary_points(n_per_edge=n_per_edge, device=device, dt=dtype)
    y_bc_train = bc_target_fn(bc_pts_train)

    fixed_coll = None
    if pin_collocation:
        fixed_coll = unit_square_sampler(n_coll, 2, device, dtype).detach().clone()

    def pde_sampler(n, nx, dev, dt):
        if fixed_coll is None:
            return unit_square_sampler(n, nx, dev, dt)
        if n <= fixed_coll.size(0):
            return fixed_coll[:n].to(device=dev, dtype=dt)
        reps = int((n + fixed_coll.size(0) - 1) // fixed_coll.size(0))
        return fixed_coll.repeat(reps, 1)[:n].to(device=dev, dtype=dt)

    def residual_factory(_optim):
        provider = EulerLagrangePDESegmentedAdaptor(
            adapt,
            lagrangian_density,
            n_collocation=n_coll,
            n_bc=bc_pts_train.size(0),
            bc_points=bc_pts_train,
            pde_weight=pde_weight,
            bc_weight=bc_weight,
            bc_target=bc_target_fn,
            sampler=pde_sampler,
            dtype=dtype,
            structure="general",
        ).to(device)
        return ResidualsModule(providers=[provider], dataloader=None, device=device)

    if warmup_epochs > 0:
        warm_loader = DataLoader(
            TensorDataset(bc_pts_train, y_bc_train),
            batch_size=bc_pts_train.size(0),
            shuffle=False,
        )

        def warmup_factory(_optim):
            warm_adapt = SegmentedAdaptor(model, segments=torch.arange(num_segments, device=device))
            return ResidualsModule(providers=[warm_adapt], dataloader=warm_loader, device=device)

        warm_cfg = LMConfig(
            verbose=False,
            iter_info=max(1, warmup_epochs // 4),
            max_iter=warmup_epochs,
            LM_strategy="direct_solve",
            chisq_tol=1e-12,
            max_lam_at_cap_rejects=180,
            use_rho_with_marquardt=True,
            rho_hi=0.6,
            rho_lo=0.1,
        )
        warm_opt = Predictive_LM_Optimizer(list(model.parameters()), [warmup_factory], cfg=warm_cfg)
        for epoch in range(warmup_epochs):
            warm_loss, _ = warm_opt.step()
            if epoch % max(1, warmup_epochs // 4) == 0:
                print(f"[warmup] epoch={epoch:4d}  chi2={float(warm_loss):.6e}")
            if warm_opt.state.get("halt", False):
                break

    cfg = LMConfig(
        verbose=False,
        iter_info=print_every,
        max_iter=max_epochs,
        LM_strategy="direct_solve",
        chisq_tol=1e-12,
        max_lam_at_cap_rejects=240,
        use_rho_with_marquardt=True,
        rho_hi=0.6,
        rho_lo=0.1,
    )
    optim = Predictive_LM_Optimizer(list(model.parameters()), [residual_factory], cfg=cfg)

    for epoch in range(max_epochs):
        loss, _ = optim.step()
        if epoch % print_every == 0:
            print(f"epoch={epoch:4d}  chi2={float(loss):.6e}")
        if optim.state.get("halt", False):
            print(f"halted at epoch={epoch}")
            break
    print(f"final chi2={float(loss):.6e}")
    print("-" * 72)

    with torch.no_grad():
        xs = torch.linspace(0.0, 1.0, ngrid, device=device, dtype=dtype)
        ys = torch.linspace(0.0, 1.0, ngrid, device=device, dtype=dtype)
        X, Y = torch.meshgrid(xs, ys, indexing="ij")
        XY = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=-1)

        u_pred = adapt.forward(XY).reshape(ngrid, ngrid)
        u_ref = allen_cahn_true(XY, eps=eps, x0=x0).reshape(ngrid, ngrid)
        err = u_pred - u_ref

        grad_pred = adapt.grad(XY).reshape(ngrid, ngrid, 1, 2)[..., 0, :]
        grad_ref = grad_allen_cahn_true(XY, eps=eps, x0=x0).reshape(ngrid, ngrid, 2)

        hess_pred = adapt.grad_grad(XY).reshape(ngrid, ngrid, 1, 2, 2)[..., 0, :, :]
        lap_pred = hess_pred[..., 0, 0] + hess_pred[..., 1, 1]
        pde_res = (eps * eps) * lap_pred - (u_pred.pow(3) - u_pred)

        rel_l2 = torch.linalg.norm(err) / torch.linalg.norm(u_ref)
        linf = err.abs().max()
        grad_rel_l2 = torch.linalg.norm(grad_pred - grad_ref) / torch.linalg.norm(grad_ref)
        pde_rms = pde_res.square().mean().sqrt()

        # Boundary mismatch
        top_pts = torch.stack([xs, torch.ones_like(xs)], dim=-1)
        bot_pts = torch.stack([xs, torch.zeros_like(xs)], dim=-1)
        left_pts = torch.stack([torch.zeros_like(ys), ys], dim=-1)
        right_pts = torch.stack([torch.ones_like(ys), ys], dim=-1)

        bc_res = torch.cat(
            [
                adapt.forward(top_pts) - bc_target_fn(top_pts),
                adapt.forward(bot_pts) - bc_target_fn(bot_pts),
                adapt.forward(left_pts) - bc_target_fn(left_pts),
                adapt.forward(right_pts) - bc_target_fn(right_pts),
            ],
            dim=0,
        )
        bc_max = bc_res.abs().max()

    print(f"rel L2(u)    = {float(rel_l2):.3e}")
    print(f"Linf(u)      = {float(linf):.3e}")
    print(f"rel L2(grad) = {float(grad_rel_l2):.3e}")
    print(f"PDE RMS      = {float(pde_rms):.3e}")
    print(f"BC max error = {float(bc_max):.3e}")

    # Plot: field, error, lineouts, and energy density
    u_pred_np = u_pred.detach().cpu().numpy()
    err_np = err.abs().detach().cpu().numpy()
    xs_np = xs.detach().cpu().numpy()
    grad_sq_np = grad_pred.square().sum(-1).detach().cpu().numpy()
    energy_density_np = 0.5 * (eps * eps) * grad_sq_np + 0.25 * (u_pred_np * u_pred_np - 1.0) ** 2

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    (ax1, ax2), (ax3, ax4) = axs

    im1 = ax1.imshow(
        u_pred_np.T,
        origin="lower",
        extent=[0, 1, 0, 1],
        aspect="equal",
        cmap="coolwarm",
        vmin=-1.05,
        vmax=1.05,
    )
    ax1.axvline(x=x0, color="k", linestyle="--", linewidth=1.0, alpha=0.75)
    ax1.set_title("Learned Phase Field u(x,y)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    fig.colorbar(im1, ax=ax1, shrink=0.88)

    im2 = ax2.imshow(
        err_np.T,
        origin="lower",
        extent=[0, 1, 0, 1],
        aspect="equal",
        cmap="magma",
    )
    ax2.set_title(r"Absolute Error $|u-u^*|$")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im2, ax=ax2, shrink=0.88)

    for yv in [0.2, 0.5, 0.8]:
        ycol = torch.full_like(xs, yv)
        xy_line = torch.stack([xs, ycol], dim=-1)
        pred_line = adapt.forward(xy_line).squeeze(1).detach().cpu().numpy()
        ref_line = allen_cahn_true(xy_line, eps=eps, x0=x0).squeeze(1).detach().cpu().numpy()
        ax3.plot(xs_np, ref_line, "-", linewidth=2.0, label=f"analytic y={yv:.2f}")
        ax3.plot(xs_np, pred_line, "--", linewidth=1.6, label=f"model y={yv:.2f}")
    ax3.axvline(x=x0, color="k", linestyle=":", linewidth=1.0, alpha=0.8)
    ax3.set_title("Interface Lineouts")
    ax3.set_xlabel("x")
    ax3.set_ylabel("u")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8, ncol=2)

    im4 = ax4.imshow(
        energy_density_np.T,
        origin="lower",
        extent=[0, 1, 0, 1],
        aspect="equal",
        cmap="viridis",
    )
    ax4.axvline(x=x0, color="w", linestyle="--", linewidth=1.0, alpha=0.8)
    ax4.set_title("Learned Energy Density")
    ax4.set_xlabel("x")
    ax4.set_ylabel("y")
    fig.colorbar(im4, ax=ax4, shrink=0.88)

    fig.suptitle(
        "Euler-Lagrange Allen-Cahn  |  "
        f"relL2(u)={float(rel_l2):.2e}, relL2(grad)={float(grad_rel_l2):.2e}, "
        f"PDErms={float(pde_rms):.2e}",
        fontsize=11,
    )
    fig.tight_layout()

    out = os.path.join(os.path.dirname(__file__), "euler_lagrange_allen_cahn.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"Saved: {out}")
    print("=" * 72)


if __name__ == "__main__":
    main()
