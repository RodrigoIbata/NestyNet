# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Export a Plummer-orbit action dataset for symbolic regression.

For each accepted bound orbit, the script extracts one radial cycle
(pericenter -> next pericenter) and saves:

Core SR targets:
    J_r      = (1 / (2*pi)) * integral p_r dr
    T_r      = radial period
    DeltaPhi = azimuth advance over one radial cycle

Canonical action components on the same cycle:
    W_cart = integral p . dq
    W_r    = integral p_r dr
    W_phi  = integral p_phi dphi
    H_dt   = integral H dt
    S_td   = integral L dt

Consistency diagnostics:
    action_identity_error = | S_td - (W_cart - H_dt) |
    coord_form_error      = | W_cart - (W_r + W_phi) |

Dimensionless variables are also saved:
    epsilon = E * b / (G M)
    ell     = L / sqrt(G M b)
    j_r     = J_r / sqrt(G M b)
    tau_r   = T_r * sqrt(G M / b^3)
"""

import argparse
import math
import os
import sys
from typing import Dict, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from nestynet.default_setup import dtype, initialize_environment


def plummer_potential(q: torch.Tensor, gm: float, soft_b: float) -> torch.Tensor:
    r2 = (q * q).sum(dim=-1)
    return -gm / torch.sqrt(r2 + soft_b * soft_b)


def plummer_grad_v(q: torch.Tensor, gm: float, soft_b: float) -> torch.Tensor:
    r2 = (q * q).sum(dim=-1)
    denom = torch.pow(r2 + soft_b * soft_b, 1.5).unsqueeze(-1)
    return gm * q / denom


def plummer_acc(q: torch.Tensor, gm: float, soft_b: float) -> torch.Tensor:
    return -plummer_grad_v(q, gm, soft_b)


def unwrap_angle(phi: torch.Tensor) -> torch.Tensor:
    d = phi[1:] - phi[:-1]
    d = (d + math.pi) % (2.0 * math.pi) - math.pi
    out = torch.empty_like(phi)
    out[0] = phi[0]
    out[1:] = phi[0] + torch.cumsum(d, dim=0)
    return out


def velocity_verlet_batch(
    q0: torch.Tensor, v0: torch.Tensor, dt_step: float, n_steps: int, gm: float, soft_b: float
):
    q = q0.clone()
    v = v0.clone()
    a = plummer_acc(q, gm, soft_b)

    q_hist = [q.clone()]
    v_hist = [v.clone()]
    for _ in range(n_steps):
        v_half = v + 0.5 * dt_step * a
        q_new = q + dt_step * v_half
        a_new = plummer_acc(q_new, gm, soft_b)
        v_new = v_half + 0.5 * dt_step * a_new

        q = q_new
        v = v_new
        a = a_new
        q_hist.append(q.clone())
        v_hist.append(v.clone())

    return torch.stack(q_hist, dim=0), torch.stack(v_hist, dim=0)


def sample_initial_conditions(
    n_orbits: int,
    gm: float,
    soft_b: float,
    r_min: float,
    r_max: float,
    vt_factor_min: float,
    vt_factor_max: float,
    vr_factor_max: float,
    device: torch.device,
    dt: torch.dtype,
):
    r = torch.empty(n_orbits, device=device, dtype=dt).uniform_(r_min, r_max)
    ang = torch.empty(n_orbits, device=device, dtype=dt).uniform_(0.0, 2.0 * math.pi)

    er = torch.stack((torch.cos(ang), torch.sin(ang)), dim=1)
    et = torch.stack((-torch.sin(ang), torch.cos(ang)), dim=1)
    pos = r.unsqueeze(1) * er

    vcirc = torch.sqrt(gm * r * r / torch.pow(r * r + soft_b * soft_b, 1.5))
    vt_factor = torch.empty(n_orbits, device=device, dtype=dt).uniform_(vt_factor_min, vt_factor_max)
    vr_factor = torch.empty(n_orbits, device=device, dtype=dt).uniform_(-vr_factor_max, vr_factor_max)
    vt = vt_factor * vcirc
    vr = vr_factor * vcirc
    vel = vt.unsqueeze(1) * et + vr.unsqueeze(1) * er
    return pos, vel


def find_radial_cycle_indices(r: torch.Tensor, min_cycle_steps: int) -> Optional[tuple]:
    mins = ((r[1:-1] < r[:-2]) & (r[1:-1] <= r[2:])).nonzero(as_tuple=False).flatten() + 1
    if mins.numel() < 2:
        return None

    for j in range(int(mins.numel()) - 1):
        i0 = int(mins[j].item())
        i1 = int(mins[j + 1].item())
        if i1 - i0 < min_cycle_steps:
            continue
        if i1 - i0 < 3:
            continue
        # Require at least one interior point above each endpoint radius.
        interior = r[i0 + 1 : i1]
        if interior.numel() == 0:
            continue
        if bool((interior > r[i0]).any().item()) and bool((interior > r[i1]).any().item()):
            return i0, i1
    return None


def orbit_cycle_metrics(
    q: torch.Tensor,
    v: torch.Tensor,
    dt_step: float,
    gm: float,
    soft_b: float,
    min_cycle_steps: int,
    min_radial_contrast: float,
) -> Optional[Dict[str, float]]:
    tiny = 1e-15
    r = torch.sqrt((q * q).sum(dim=-1).clamp_min(1e-16))
    contrast = float((r.max() - r.min()) / (r.mean() + tiny))
    if contrast < min_radial_contrast:
        return None

    cyc = find_radial_cycle_indices(r, min_cycle_steps=min_cycle_steps)
    if cyc is None:
        return None
    i0, i1 = cyc

    phi = unwrap_angle(torch.atan2(q[:, 1], q[:, 0]))
    lz = q[:, 0] * v[:, 1] - q[:, 1] * v[:, 0]
    kin = 0.5 * (v * v).sum(dim=-1)
    pot = plummer_potential(q, gm, soft_b)
    ham = kin + pot
    lag = kin - pot

    # Cycle step range: k = i0 ... i1-1
    q0 = q[i0:i1]
    q1 = q[i0 + 1 : i1 + 1]
    v0 = v[i0:i1]
    v1 = v[i0 + 1 : i1 + 1]
    dq = q1 - q0
    p_mid = 0.5 * (v1 + v0)
    w_cart = float((p_mid * dq).sum(dim=-1).sum())

    r0 = r[i0:i1]
    r1 = r[i0 + 1 : i1 + 1]
    dr = r1 - r0
    pr = (q * v).sum(dim=-1) / r
    pr_mid = 0.5 * (pr[i0 + 1 : i1 + 1] + pr[i0:i1])
    w_r = float((pr_mid * dr).sum())

    dphi = phi[i0 + 1 : i1 + 1] - phi[i0:i1]
    pphi_mid = 0.5 * (lz[i0 + 1 : i1 + 1] + lz[i0:i1])
    w_phi = float((pphi_mid * dphi).sum())

    h_mid = 0.5 * (ham[i0 + 1 : i1 + 1] + ham[i0:i1])
    l_mid = 0.5 * (lag[i0 + 1 : i1 + 1] + lag[i0:i1])
    h_dt = float((h_mid * dt_step).sum())
    s_td = float((l_mid * dt_step).sum())

    identity_err = abs(s_td - (w_cart - h_dt))
    coord_err = abs(w_cart - (w_r + w_phi))

    t_r = float((i1 - i0) * dt_step)
    delta_phi = float(phi[i1] - phi[i0])
    j_r = abs(w_r) / (2.0 * math.pi)

    r_cycle = r[i0 : i1 + 1]
    r_p = float(r_cycle.min())
    r_a = float(r_cycle.max())

    e0 = float(ham[i0])
    l0 = float(lz[i0])
    rel_e_max = float((((ham[i0 : i1 + 1] - e0) / (abs(e0) + tiny)).abs()).max())
    rel_l_max = float((((lz[i0 : i1 + 1] - l0) / (abs(l0) + tiny)).abs()).max())

    # Discrete Euler-Lagrange residual on this segment.
    if i1 - i0 >= 3:
        q_dd = (q[i0 + 2 : i1 + 1] - 2.0 * q[i0 + 1 : i1] + q[i0:i1 - 1]) / (dt_step * dt_step)
        grad_v = plummer_grad_v(q[i0 + 1 : i1], gm, soft_b)
        el_res = q_dd + grad_v
        el_norm = torch.sqrt((el_res * el_res).sum(dim=-1))
        el_rms = float(torch.sqrt((el_norm * el_norm).mean()))
        el_max = float(el_norm.max())
    else:
        el_rms = float("nan")
        el_max = float("nan")

    energy = float(ham[i0])
    l_abs = abs(float(lz[i0]))
    omega_r = 2.0 * math.pi / t_r
    omega_phi = delta_phi / t_r

    return {
        "energy": energy,
        "L": l_abs,
        "r_p": r_p,
        "r_a": r_a,
        "T_r": t_r,
        "DeltaPhi": delta_phi,
        "Omega_r": omega_r,
        "Omega_phi": omega_phi,
        "J_r": j_r,
        "W_cart": w_cart,
        "W_r": w_r,
        "W_phi": w_phi,
        "H_dt": h_dt,
        "S_td": s_td,
        "action_identity_error": identity_err,
        "coord_form_error": coord_err,
        "rel_energy_drift_cycle": rel_e_max,
        "rel_angmom_drift_cycle": rel_l_max,
        "el_res_rms_cycle": el_rms,
        "el_res_max_cycle": el_max,
        "radial_contrast": contrast,
        "cycle_i0": float(i0),
        "cycle_i1": float(i1),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Export Plummer action dataset for symbolic regression.")
    parser.add_argument("--output", type=str, default="examples/ODEs/plummer_action_dataset.npz")
    parser.add_argument("--n-orbits", type=int, default=256)
    parser.add_argument("--max-trials", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=64)

    parser.add_argument("--gm", type=float, default=1.0, help="G*M in the Plummer potential.")
    parser.add_argument("--b", type=float, default=0.3, help="Plummer softening length.")
    parser.add_argument("--dt", type=float, default=3e-3, help="Integrator time step.")
    parser.add_argument("--steps", type=int, default=6000, help="Integration steps per trial orbit.")

    parser.add_argument("--r-min", type=float, default=0.6)
    parser.add_argument("--r-max", type=float, default=1.8)
    parser.add_argument("--vt-factor-min", type=float, default=0.55)
    parser.add_argument("--vt-factor-max", type=float, default=1.05)
    parser.add_argument("--vr-factor-max", type=float, default=0.45)

    parser.add_argument("--eps-min", type=float, default=-0.95, help="Min epsilon = E*b/(GM).")
    parser.add_argument("--eps-max", type=float, default=-0.03, help="Max epsilon = E*b/(GM).")

    parser.add_argument("--min-cycle-steps", type=int, default=40)
    parser.add_argument("--min-radial-contrast", type=float, default=5e-3)

    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def main():
    args = parse_args()

    initialize_environment(seed=args.seed)
    torch.set_default_dtype(dtype)

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device("cuda:0")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("=" * 80)
    print("Plummer Action Dataset Export")
    print("=" * 80)
    print(f"device={device}, dtype={dtype}")
    print(
        f"n_orbits={args.n_orbits}, max_trials={args.max_trials}, batch_size={args.batch_size}, "
        f"dt={args.dt}, steps={args.steps}, GM={args.gm}, b={args.b}"
    )
    print(
        f"r in [{args.r_min}, {args.r_max}], vt_factor in [{args.vt_factor_min}, {args.vt_factor_max}], "
        f"|vr_factor| <= {args.vr_factor_max}"
    )
    print(
        f"epsilon window: [{args.eps_min}, {args.eps_max}], "
        f"min_cycle_steps={args.min_cycle_steps}, min_radial_contrast={args.min_radial_contrast}"
    )
    print("-" * 80)

    records = []
    n_trials = 0

    while len(records) < args.n_orbits and n_trials < args.max_trials:
        this_batch = min(args.batch_size, args.max_trials - n_trials)
        q0, v0 = sample_initial_conditions(
            n_orbits=this_batch,
            gm=args.gm,
            soft_b=args.b,
            r_min=args.r_min,
            r_max=args.r_max,
            vt_factor_min=args.vt_factor_min,
            vt_factor_max=args.vt_factor_max,
            vr_factor_max=args.vr_factor_max,
            device=device,
            dt=dtype,
        )
        n_trials += this_batch

        with torch.no_grad():
            q_hist, v_hist = velocity_verlet_batch(
                q0=q0,
                v0=v0,
                dt_step=args.dt,
                n_steps=args.steps,
                gm=args.gm,
                soft_b=args.b,
            )

        # Per-orbit post-processing.
        for bidx in range(this_batch):
            if len(records) >= args.n_orbits:
                break
            qb = q_hist[:, bidx, :]
            vb = v_hist[:, bidx, :]

            kin0 = 0.5 * float((vb[0] * vb[0]).sum())
            pot0 = float(plummer_potential(qb[0:1], args.gm, args.b)[0])
            e0 = kin0 + pot0
            eps0 = e0 * args.b / args.gm
            if eps0 < args.eps_min or eps0 > args.eps_max:
                continue

            metrics = orbit_cycle_metrics(
                q=qb,
                v=vb,
                dt_step=args.dt,
                gm=args.gm,
                soft_b=args.b,
                min_cycle_steps=args.min_cycle_steps,
                min_radial_contrast=args.min_radial_contrast,
            )
            if metrics is None:
                continue

            energy = metrics["energy"]
            l_abs = metrics["L"]
            eps = energy * args.b / args.gm
            ell = l_abs / math.sqrt(args.gm * args.b)
            j_r = metrics["J_r"] / math.sqrt(args.gm * args.b)
            tau_r = metrics["T_r"] * math.sqrt(args.gm / (args.b**3))

            metrics["epsilon"] = eps
            metrics["ell"] = ell
            metrics["j_r"] = j_r
            metrics["tau_r"] = tau_r
            records.append(metrics)

        if n_trials % max(1, 4 * args.batch_size) == 0 or len(records) >= args.n_orbits:
            print(f"trials={n_trials:6d}  accepted={len(records):5d}")

    if not records:
        raise RuntimeError(
            "No usable orbits were accepted. Increase --max-trials or relax filters "
            "(e.g. epsilon window / radial contrast / cycle steps)."
        )

    keys = sorted(records[0].keys())
    out = {k: np.array([rec[k] for rec in records], dtype=np.float64) for k in keys}
    out["GM"] = np.array(args.gm, dtype=np.float64)
    out["b"] = np.array(args.b, dtype=np.float64)
    out["dt"] = np.array(args.dt, dtype=np.float64)
    out["steps"] = np.array(args.steps, dtype=np.int64)
    out["seed"] = np.array(args.seed, dtype=np.int64)
    out["n_trials"] = np.array(n_trials, dtype=np.int64)
    out["n_accepted"] = np.array(len(records), dtype=np.int64)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(args.output, **out)

    # Summary printout for quick QA.
    jr_arr = out["J_r"]
    tr_arr = out["T_r"]
    dp_arr = out["DeltaPhi"]
    aerr = out["action_identity_error"]
    cerr = out["coord_form_error"]

    print("-" * 80)
    print(f"Saved dataset: {args.output}")
    print(f"accepted={len(records)} / trials={n_trials}")
    print(
        f"J_r: mean={jr_arr.mean():.6e}, std={jr_arr.std():.6e}, "
        f"min={jr_arr.min():.6e}, max={jr_arr.max():.6e}"
    )
    print(
        f"T_r: mean={tr_arr.mean():.6e}, std={tr_arr.std():.6e}, "
        f"min={tr_arr.min():.6e}, max={tr_arr.max():.6e}"
    )
    print(
        f"DeltaPhi: mean={dp_arr.mean():.6e}, std={dp_arr.std():.6e}, "
        f"min={dp_arr.min():.6e}, max={dp_arr.max():.6e}"
    )
    print(
        f"|S-(W-Hdt)|: mean={aerr.mean():.3e}, max={aerr.max():.3e}; "
        f"|W-(Wr+Wphi)|: mean={cerr.mean():.3e}, max={cerr.max():.3e}"
    )
    print("=" * 80)


if __name__ == "__main__":
    main()
