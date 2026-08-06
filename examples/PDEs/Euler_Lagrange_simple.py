# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Euler-Lagrange physics demo: electrostatic potential in a square cavity.

We solve for phi(x, y) on [0, 1] x [0, 1] from the variational principle

    minimize integral 0.5 * |grad phi|^2 dA

with Dirichlet boundary conditions:
    phi(x, 1) = sin(pi x), and phi = 0 on the other 3 sides.

This corresponds to the static electric potential that minimizes field energy.
The analytic solution is:
    phi*(x,y) = sin(pi x) sinh(pi y) / sinh(pi)
"""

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


def phi_true(xy, pi_t):
    x = xy[..., 0:1]
    y = xy[..., 1:2]
    return torch.sin(pi_t * x) * torch.sinh(pi_t * y) / torch.sinh(pi_t)


def grad_phi_true(xy, pi_t):
    x = xy[..., 0:1]
    y = xy[..., 1:2]
    dphidx = pi_t * torch.cos(pi_t * x) * torch.sinh(pi_t * y) / torch.sinh(pi_t)
    dphidy = pi_t * torch.sin(pi_t * x) * torch.cosh(pi_t * y) / torch.sinh(pi_t)
    return torch.cat([dphidx, dphidy], dim=-1)


def main():
    seed = getenv_int("EL_SEED", 42)
    initialize_environment(seed=seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_default_dtype(dtype)
    pi_t = torch.tensor(torch.pi, device=device, dtype=dtype)

    # Model/training knobs
    num_segments = getenv_int("EL_NUM_SEGMENTS", 24)
    model_scale = getenv_float("EL_MODEL_SCALE", 0.1)
    n_coll = getenv_int("EL_COLL", 4096)
    n_per_edge = getenv_int("EL_BC_PER_EDGE", 200)
    pde_weight = getenv_float("EL_PDE_WEIGHT", 1.0)
    bc_weight = getenv_float("EL_BC_WEIGHT", 5.0)
    max_epochs = getenv_int("EL_EPOCHS", 200)
    print_every = getenv_int("EL_PRINT_EVERY", 20)
    ngrid = getenv_int("EL_GRID", 160)
    warmup_epochs = getenv_int("EL_WARMUP_EPOCHS", 60)
    pin_collocation = bool(getenv_int("EL_PIN_COLL", 1))

    print("=" * 72)
    print("Euler-Lagrange Electrostatics (Square Cavity)")
    print("=" * 72)
    print(f"device={device}")
    print(
        f"segments={num_segments}, coll={n_coll}, bc_per_edge={n_per_edge}, "
        f"w_pde={pde_weight}, w_bc={bc_weight}, epochs={max_epochs}, "
        f"warmup={warmup_epochs}, pin_coll={int(pin_collocation)}"
    )
    print("-" * 72)

    # Lagrangian density: electrostatic field energy
    def lagrangian_density(_x, _u, g):
        # Works with both [B,O,Nx] and squeezed forms
        gg = g.square().sum((-1, -2)) if g.ndim == 3 else g.square().sum(-1)
        return 0.5 * gg

    def bc_target_fn(x):
        xv = x[..., 0:1]
        yv = x[..., 1:2]
        on_top = torch.isclose(yv, yv.new_tensor(1.0), atol=1e-12, rtol=0.0)
        return torch.where(on_top, torch.sin(pi_t * xv), torch.zeros_like(xv))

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
            structure="dirichlet",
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

        phi_pred = adapt.forward(XY).reshape(ngrid, ngrid)
        phi_ref = phi_true(XY, pi_t).reshape(ngrid, ngrid)
        err = phi_pred - phi_ref

        grad_pred = adapt.grad(XY).reshape(ngrid, ngrid, 1, 2)[..., 0, :]
        grad_ref = grad_phi_true(XY, pi_t).reshape(ngrid, ngrid, 2)

        e_pred = -grad_pred
        e_ref = -grad_ref

        rel_l2 = torch.linalg.norm(err) / torch.linalg.norm(phi_ref)
        linf = err.abs().max()
        field_rel_l2 = torch.linalg.norm(e_pred - e_ref) / torch.linalg.norm(e_ref)

        # Boundary mismatch
        top_pts = torch.stack([xs, torch.ones_like(xs)], dim=-1)
        bot_pts = torch.stack([xs, torch.zeros_like(xs)], dim=-1)
        left_pts = torch.stack([torch.zeros_like(ys), ys], dim=-1)
        right_pts = torch.stack([torch.ones_like(ys), ys], dim=-1)

        bc_res = torch.cat(
            [
                adapt.forward(top_pts) - torch.sin(pi_t * xs).unsqueeze(1),
                adapt.forward(bot_pts),
                adapt.forward(left_pts),
                adapt.forward(right_pts),
            ],
            dim=0,
        )
        bc_max = bc_res.abs().max()

    print(f"rel L2(phi)  = {float(rel_l2):.3e}")
    print(f"Linf(phi)    = {float(linf):.3e}")
    print(f"rel L2(E)    = {float(field_rel_l2):.3e}")
    print(f"BC max error = {float(bc_max):.3e}")

    # Plot: potential, error map, lineouts, and field quiver
    phi_pred_np = phi_pred.detach().cpu().numpy()
    phi_ref_np = phi_ref.detach().cpu().numpy()
    err_np = err.abs().detach().cpu().numpy()
    xs_np = xs.detach().cpu().numpy()
    ys_np = ys.detach().cpu().numpy()
    e_pred_np = e_pred.detach().cpu().numpy()

    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    (ax1, ax2), (ax3, ax4) = axs

    im1 = ax1.imshow(
        phi_pred_np.T,
        origin="lower",
        extent=[0, 1, 0, 1],
        aspect="equal",
        cmap="viridis",
    )
    ax1.set_title("Learned Potential $\\phi(x,y)$")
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
    ax2.set_title(r"Absolute Error $|\phi-\phi^*|$")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    fig.colorbar(im2, ax=ax2, shrink=0.88)

    for yv in [0.25, 0.5, 0.75]:
        ycol = torch.full_like(xs, yv)
        xy_line = torch.stack([xs, ycol], dim=-1)
        pred_line = adapt.forward(xy_line).squeeze(1).detach().cpu().numpy()
        ref_line = phi_true(xy_line, pi_t).squeeze(1).detach().cpu().numpy()
        ax3.plot(xs_np, ref_line, "-", linewidth=2.0, label=f"analytic y={yv:.2f}")
        ax3.plot(xs_np, pred_line, "--", linewidth=1.6, label=f"model y={yv:.2f}")
    ax3.set_title("Horizontal Lineouts")
    ax3.set_xlabel("x")
    ax3.set_ylabel(r"$\phi$")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8, ncol=2)

    stride = max(1, ngrid // 24)
    Xq = X.detach().cpu().numpy()[::stride, ::stride]
    Yq = Y.detach().cpu().numpy()[::stride, ::stride]
    Uq = e_pred_np[::stride, ::stride, 0]
    Vq = e_pred_np[::stride, ::stride, 1]
    ax4.contour(
        xs_np,
        ys_np,
        phi_ref_np.T,
        levels=10,
        colors="gray",
        linewidths=0.8,
        alpha=0.7,
    )
    ax4.quiver(Xq, Yq, Uq, Vq, color="C0", alpha=0.8, pivot="mid", scale=40.0)
    ax4.set_title(r"Electric Field $\mathbf{E}=-\nabla\phi$ (learned)")
    ax4.set_xlabel("x")
    ax4.set_ylabel("y")
    ax4.set_aspect("equal")

    fig.suptitle(
        "Euler-Lagrange Electrostatics  |  "
        f"relL2(phi)={float(rel_l2):.2e}, relL2(E)={float(field_rel_l2):.2e}",
        fontsize=11,
    )
    fig.tight_layout()

    out = os.path.join(os.path.dirname(__file__), "euler_lagrange_electrostatics.png")
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"Saved: {out}")
    print("=" * 72)


if __name__ == "__main__":
    main()
