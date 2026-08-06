# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Plummer sphere demo linking Euler-Lagrange dynamics and the action integral.

The planar Plummer potential is
    V(r) = -GM / sqrt(r^2 + b^2)
with Lagrangian
    L(q, qdot) = T - V = 0.5 |qdot|^2 - V(q).

This script integrates one bound orbit and reports:
1) Euler-Lagrange residual from the trajectory:
       qdd + grad(V) ~= 0
2) Canonical action identity:
       S = int L dt ~= int p.dq - int H dt
3) Coordinate-form invariance of abbreviated action:
       int p.dq ~= int p_r dr + int p_phi dphi
4) Stationarity check around the physical path (fixed endpoints):
       dS/deps|_{eps=0} ~= 0

It also saves a 2x2 diagnostic plot.
"""

import math
import os
import sys
from typing import List

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from nestynet.default_setup import dtype, initialize_environment


def configure_runtime_caches():
    cache_root = os.path.join(os.path.dirname(__file__), ".runtime_cache")
    mpl_dir = os.path.join(cache_root, "mpl")
    xdg_dir = os.path.join(cache_root, "xdg")
    os.makedirs(mpl_dir, exist_ok=True)
    os.makedirs(xdg_dir, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", mpl_dir)
    os.environ.setdefault("XDG_CACHE_HOME", xdg_dir)


configure_runtime_caches()

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception as exc:  # pragma: no cover - optional dependency handling
    plt = None
    PLOT_IMPORT_ERROR = exc
else:
    PLOT_IMPORT_ERROR = None


def getenv_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def getenv_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def getenv_float_list(name: str, default: str) -> List[float]:
    vals = [v.strip() for v in os.environ.get(name, default).split(",") if v.strip()]
    return [float(v) for v in vals]


def plummer_potential(q: torch.Tensor, gm: float, soft_b: float) -> torch.Tensor:
    r2 = (q * q).sum(dim=-1)
    return -gm / torch.sqrt(r2 + soft_b * soft_b)


def plummer_gradV(q: torch.Tensor, gm: float, soft_b: float) -> torch.Tensor:
    r2 = (q * q).sum(dim=-1)
    denom = torch.pow(r2 + soft_b * soft_b, 1.5).unsqueeze(-1)
    return gm * q / denom


def plummer_acc(q: torch.Tensor, gm: float, soft_b: float) -> torch.Tensor:
    return -plummer_gradV(q, gm, soft_b)


def velocity_verlet_orbit(
    q0: torch.Tensor, v0: torch.Tensor, dt: float, n_steps: int, gm: float, soft_b: float
):
    q = q0.clone()
    v = v0.clone()
    a = plummer_acc(q, gm, soft_b)

    q_hist = [q.clone()]
    v_hist = [v.clone()]
    for _ in range(n_steps):
        v_half = v + 0.5 * dt * a
        q_new = q + dt * v_half
        a_new = plummer_acc(q_new, gm, soft_b)
        v_new = v_half + 0.5 * dt * a_new

        q = q_new
        v = v_new
        a = a_new

        q_hist.append(q.clone())
        v_hist.append(v.clone())

    return torch.stack(q_hist, dim=0), torch.stack(v_hist, dim=0)


def unwrap_angle(phi: torch.Tensor) -> torch.Tensor:
    d = phi[1:] - phi[:-1]
    d = (d + math.pi) % (2.0 * math.pi) - math.pi
    out = torch.empty_like(phi)
    out[0] = phi[0]
    out[1:] = phi[0] + torch.cumsum(d, dim=0)
    return out


def action_from_path(q_path: torch.Tensor, dt: float, gm: float, soft_b: float) -> float:
    dq = q_path[1:] - q_path[:-1]
    v_fd = dq / dt
    q_mid = 0.5 * (q_path[1:] + q_path[:-1])
    kinetic = 0.5 * (v_fd * v_fd).sum(dim=-1)
    potential = plummer_potential(q_mid, gm, soft_b)
    return float(((kinetic - potential) * dt).sum())


def make_endpoint_fixed_mode(n: int, device, dt) -> torch.Tensor:
    t = torch.linspace(0.0, 1.0, n, device=device, dtype=dt)
    envelope = torch.sin(math.pi * t)
    eta_x = envelope * torch.cos(3.0 * math.pi * t)
    eta_y = envelope * torch.sin(2.0 * math.pi * t)
    eta = torch.stack([eta_x, eta_y], dim=-1)
    rms = torch.sqrt((eta * eta).sum(dim=-1).mean()).clamp_min(1e-15)
    return eta / rms


def first_two_pericenters(r: torch.Tensor):
    mins = ((r[1:-1] < r[:-2]) & (r[1:-1] <= r[2:])).nonzero(as_tuple=False).flatten() + 1
    if mins.numel() < 2:
        return None
    return int(mins[0].item()), int(mins[1].item())


def main():
    seed = getenv_int("PLUMMER_SEED", 7)
    initialize_environment(seed=seed)
    torch.set_default_dtype(dtype)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    gm = getenv_float("PLUMMER_GM", 1.0)
    soft_b = getenv_float("PLUMMER_B", 0.3)
    dt = getenv_float("PLUMMER_DT", 3e-3)
    n_steps = getenv_int("PLUMMER_STEPS", 6000)

    r0 = getenv_float("PLUMMER_R0", 1.0)
    vt_factor = getenv_float("PLUMMER_VT_FACTOR", 0.82)
    vr_factor = getenv_float("PLUMMER_VR_FACTOR", 0.18)

    eps_list = getenv_float_list("PLUMMER_STATIONARY_EPS", "2e-3,4e-3,8e-3")
    plot_path = os.environ.get(
        "PLUMMER_PLOT_PATH",
        os.path.join(os.path.dirname(__file__), "plummer_el_action.png"),
    )
    show_plot = os.environ.get("PLUMMER_SHOW_PLOT", "0") == "1"

    vcirc = math.sqrt(gm * r0 * r0 / ((r0 * r0 + soft_b * soft_b) ** 1.5))
    q0 = torch.tensor([r0, 0.0], dtype=dtype, device=device)
    v0 = torch.tensor([vr_factor * vcirc, vt_factor * vcirc], dtype=dtype, device=device)

    q, v = velocity_verlet_orbit(q0, v0, dt, n_steps, gm, soft_b)
    t = torch.arange(q.size(0), device=device, dtype=dtype) * dt

    kinetic = 0.5 * (v * v).sum(dim=-1)
    potential = plummer_potential(q, gm, soft_b)
    hamiltonian = kinetic + potential
    lagrangian = kinetic - potential
    lz = q[:, 0] * v[:, 1] - q[:, 1] * v[:, 0]

    # Euler-Lagrange residual from finite differences of the trajectory.
    q_dd_fd = (q[2:] - 2.0 * q[1:-1] + q[:-2]) / (dt * dt)
    grad_v = plummer_gradV(q[1:-1], gm, soft_b)
    el_res = q_dd_fd + grad_v
    el_norm = torch.sqrt((el_res * el_res).sum(dim=-1))
    el_rms = float(torch.sqrt((el_norm * el_norm).mean()))
    el_max = float(el_norm.max())

    dq = q[1:] - q[:-1]
    p_mid = 0.5 * (v[1:] + v[:-1])
    w_cart_steps = (p_mid * dq).sum(dim=-1)
    w_cart = float(w_cart_steps.sum())

    h_mid = 0.5 * (hamiltonian[1:] + hamiltonian[:-1])
    l_mid = 0.5 * (lagrangian[1:] + lagrangian[:-1])
    s_td = float((l_mid * dt).sum())
    h_dt = float((h_mid * dt).sum())
    action_identity_err = abs(s_td - (w_cart - h_dt))

    r = torch.sqrt((q * q).sum(dim=-1).clamp_min(1e-16))
    pr = (q * v).sum(dim=-1) / r
    phi = unwrap_angle(torch.atan2(q[:, 1], q[:, 0]))
    dr = r[1:] - r[:-1]
    dphi = phi[1:] - phi[:-1]
    pr_mid = 0.5 * (pr[1:] + pr[:-1])
    pphi_mid = 0.5 * (lz[1:] + lz[:-1])
    w_r_steps = pr_mid * dr
    w_phi_steps = pphi_mid * dphi
    w_polar = float((w_r_steps + w_phi_steps).sum())
    coord_form_err = abs(w_cart - w_polar)

    # Optional radial-cycle action estimate (if two pericenters are available).
    cycle = first_two_pericenters(r)
    jr_cycle = None
    delta_phi_cycle = None
    if cycle is not None:
        i0, i1 = cycle
        w_r_cycle = float(w_r_steps[i0:i1].sum())
        delta_phi_cycle = float(phi[i1] - phi[i0])
        jr_cycle = abs(w_r_cycle) / (2.0 * math.pi)

    # Stationarity check: fixed-endpoint perturbation q +/- eps*eta.
    s0 = action_from_path(q, dt, gm, soft_b)
    eta = make_endpoint_fixed_mode(q.size(0), device=device, dt=dtype)
    stationarity_rows = []
    for eps in eps_list:
        q_plus = q + eps * eta
        q_minus = q - eps * eta
        s_plus = action_from_path(q_plus, dt, gm, soft_b)
        s_minus = action_from_path(q_minus, dt, gm, soft_b)
        first_order = (s_plus - s_minus) / (2.0 * eps)
        second_order = (s_plus + s_minus - 2.0 * s0) / (eps * eps)
        stationarity_rows.append((eps, first_order, second_order))

    e0 = float(hamiltonian[0])
    lz0 = float(lz[0])
    rel_e = ((hamiltonian - e0) / (abs(e0) + 1e-15)).detach()
    rel_lz = ((lz - lz0) / (abs(lz0) + 1e-15)).detach()

    print("=" * 76)
    print("Plummer Sphere: Euler-Lagrange and Action Integral")
    print("=" * 76)
    print(f"device={device}")
    print(
        f"GM={gm:.4f}, b={soft_b:.4f}, dt={dt:.4e}, steps={n_steps}, "
        f"r0={r0:.3f}, vt_factor={vt_factor:.3f}, vr_factor={vr_factor:.3f}"
    )
    print("-" * 76)
    print(f"E0={e0:.8e}, Lz0={lz0:.8e}")
    print(f"max |ΔE/E0| = {float(rel_e.abs().max()):.3e}")
    print(f"max |ΔLz/Lz0| = {float(rel_lz.abs().max()):.3e}")
    print("-" * 76)
    print(f"Euler-Lagrange residual RMS = {el_rms:.3e}")
    print(f"Euler-Lagrange residual max = {el_max:.3e}")
    print("-" * 76)
    print(f"S = ∫L dt                      = {s_td:.8e}")
    print(f"W = ∫p·dq                      = {w_cart:.8e}")
    print(f"∫H dt                          = {h_dt:.8e}")
    print(f"|S - (W - ∫H dt)|              = {action_identity_err:.3e}")
    print(f"|∫p·dq - (∫p_r dr + ∫p_phi dphi)| = {coord_form_err:.3e}")
    print("-" * 76)
    if jr_cycle is not None and delta_phi_cycle is not None:
        print("One radial-cycle summary (pericenter -> pericenter):")
        print(f"Δphi_cycle = {delta_phi_cycle:.6f} rad")
        print(f"J_r_cycle  = (1/2π)∮ p_r dr = {jr_cycle:.8e}")
    else:
        print("Radial-cycle summary: could not find two pericenters in this run.")
    print("-" * 76)
    print("Stationary-action check (fixed endpoints, q +/- eps*eta):")
    print("eps         dS/deps|0 approx         second-order term")
    for eps, fo, so in stationarity_rows:
        print(f"{eps:8.2e}   {fo: .8e}   {so: .8e}")
    print("-" * 76)
    print("Path-integral link: classical trajectories are stationary-phase paths of exp(i S / hbar).")
    print("=" * 76)

    if plt is None:
        print(f"Plot skipped (matplotlib import failed: {PLOT_IMPORT_ERROR})")
        return

    t_np = t.detach().cpu().numpy()
    q_np = q.detach().cpu().numpy()
    rel_e_np = rel_e.cpu().numpy()
    rel_lz_np = rel_lz.cpu().numpy()
    el_t_np = t[1:-1].detach().cpu().numpy()
    el_norm_np = el_norm.detach().cpu().numpy()
    cum_w_cart_np = torch.cumsum(w_cart_steps, dim=0).detach().cpu().numpy()
    cum_w_polar_np = torch.cumsum(w_r_steps + w_phi_steps, dim=0).detach().cpu().numpy()
    cum_w_r_np = torch.cumsum(w_r_steps, dim=0).detach().cpu().numpy()
    cum_w_phi_np = torch.cumsum(w_phi_steps, dim=0).detach().cpu().numpy()

    fig, axs = plt.subplots(2, 2, figsize=(12, 9))
    ax1, ax2, ax3, ax4 = axs.reshape(-1)

    ax1.plot(q_np[:, 0], q_np[:, 1], linewidth=1.2, color="tab:blue")
    ax1.scatter([0.0], [0.0], c="k", s=28, label="center")
    ax1.set_title("Plummer Orbit")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_aspect("equal")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    ax2.plot(t_np, rel_e_np, label="(E-E0)/|E0|", linewidth=1.5)
    ax2.plot(t_np, rel_lz_np, label="(Lz-Lz0)/|Lz0|", linewidth=1.3)
    ax2.set_title("Conservation Diagnostics")
    ax2.set_xlabel("t")
    ax2.set_ylabel("relative drift")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")

    ax3.plot(el_t_np, el_norm_np, linewidth=1.2, color="tab:red")
    ax3.set_yscale("log")
    ax3.set_title(r"Euler-Lagrange Residual $\| \ddot{q} + \nabla V \|$")
    ax3.set_xlabel("t")
    ax3.set_ylabel("residual norm")
    ax3.grid(True, alpha=0.3)

    ax4.plot(t_np[1:], cum_w_cart_np, label=r"$\int p \cdot dq$", linewidth=1.8)
    ax4.plot(t_np[1:], cum_w_polar_np, "--", label=r"$\int p_r\,dr + \int p_\phi\,d\phi$", linewidth=1.5)
    ax4.plot(t_np[1:], cum_w_r_np, label=r"$\int p_r\,dr$", linewidth=1.0, alpha=0.85)
    ax4.plot(t_np[1:], cum_w_phi_np, label=r"$\int p_\phi\,d\phi$", linewidth=1.0, alpha=0.85)
    ax4.set_title("Action Integral Decomposition")
    ax4.set_xlabel("t")
    ax4.set_ylabel("cumulative action")
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="best")

    fig.suptitle("Plummer Sphere: Euler-Lagrange and Action Integral", fontsize=13)
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    print(f"Saved plot: {plot_path}")
    if show_plot:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
