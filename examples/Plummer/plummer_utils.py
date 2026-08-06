# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Shared Plummer DF utilities for the Plummer examples."""

from __future__ import annotations

import math

import numpy as np
import torch

from nestynet import default_setup as _default_setup

PLUMMER_DF_NORM = 24.0 * math.sqrt(2.0) / (7.0 * math.pi**3)

dtype = _default_setup.dtype
initialize_environment = _default_setup.initialize_environment

torch.set_default_dtype(torch.float64)
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def plummer_df(z):
    """Isotropic Plummer DF for G=M=a=1, using z=(x,y,z,vx,vy,vz)."""
    pos = z[..., :3]
    vel = z[..., 3:]
    r2 = (pos * pos).sum(dim=-1)
    v2 = (vel * vel).sum(dim=-1)
    psi = (1.0 + r2).rsqrt()
    eps = psi - 0.5 * v2
    return PLUMMER_DF_NORM * torch.clamp(eps, min=0.0).pow(3.5)


def random_directions(n, dim=3):
    x = torch.randn(int(n), int(dim), dtype=dtype, device=device)
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1.0e-300)


def plummer_radius_from_cdf(u):
    u = torch.as_tensor(u, dtype=dtype, device=device).clamp(0.0, 1.0 - 1.0e-12)
    y = u.pow(1.0 / 3.0)
    return y / torch.sqrt(torch.clamp(1.0 - y * y, min=1.0e-300))


def sample_plummer_positions(n, rmax):
    out = []
    needed = int(n)
    while needed > 0:
        draw = max(2 * needed, 256)
        u = torch.rand(draw, dtype=dtype, device=device).clamp_max(1.0 - 1.0e-12)
        r = plummer_radius_from_cdf(u)
        if rmax is not None and rmax > 0.0:
            r = r[r <= float(rmax)]
        if r.numel() == 0:
            continue
        take = min(needed, int(r.numel()))
        out.append(r[:take, None] * random_directions(take))
        needed -= take
    return torch.cat(out, dim=0)


def sample_plummer_velocities_for_positions(pos):
    r2 = (pos * pos).sum(dim=-1)
    psi = (1.0 + r2).rsqrt()
    beta = torch.distributions.Beta(1.5, 4.5)
    q2 = beta.sample((int(pos.shape[0]),)).to(device=device, dtype=dtype)
    speed = torch.sqrt(2.0 * psi * q2)
    vel = speed[:, None] * random_directions(pos.shape[0])
    return torch.cat([pos, vel], dim=-1)


def sample_plummer_df(n, rmax):
    return sample_plummer_velocities_for_positions(sample_plummer_positions(n, rmax))


def exact_projected_plummer_area_density(r_centers, v_centers, n_z):
    """Return p(x,y,v_los) as a function of R=sqrt(x^2+y^2) and v_los."""
    nodes_np, weights_np = np.polynomial.legendre.leggauss(int(n_z))
    u = torch.as_tensor(nodes_np, dtype=dtype, device=device)
    w = torch.as_tensor(weights_np, dtype=dtype, device=device)
    tan_arg = 0.5 * math.pi * u
    tan_u = torch.tan(tan_arg)
    sec2 = 1.0 / torch.cos(tan_arg).square()

    coeff = 4.0 * math.pi * PLUMMER_DF_NORM / 9.0
    rows = []
    for radius in r_centers:
        z_scale = torch.sqrt(1.0 + radius.square())
        z = z_scale * tan_u
        dz_du = z_scale * 0.5 * math.pi * sec2
        r2 = radius.square() + z.square()
        psi = (1.0 + r2).rsqrt()
        eps = psi.reshape(1, -1) - 0.5 * v_centers.square().reshape(-1, 1)
        integrand = coeff * torch.clamp(eps, min=0.0).pow(4.5) * dz_du.reshape(1, -1)
        rows.append((integrand * w.reshape(1, -1)).sum(dim=1))
    return torch.stack(rows, dim=0)


def exact_projected_plummer_spatial_density(x_centers, y_centers):
    x_grid, y_grid = torch.meshgrid(x_centers, y_centers, indexing="xy")
    r2 = x_grid.square() + y_grid.square()
    return 1.0 / (math.pi * (1.0 + r2).square())


def make_projection_grid(args):
    d_r = float(args.rproj_max) / float(args.rproj_bins)
    d_v = 2.0 * float(args.vlos_max) / float(args.vlos_bins)
    r = torch.linspace(0.5 * d_r, float(args.rproj_max) - 0.5 * d_r, int(args.rproj_bins), dtype=dtype, device=device)
    v = torch.linspace(
        -float(args.vlos_max) + 0.5 * d_v,
        float(args.vlos_max) - 0.5 * d_v,
        int(args.vlos_bins),
        dtype=dtype,
        device=device,
    )
    return r, v, d_r, d_v


def los_dispersion(area_density, v, dv):
    weight = (area_density * float(dv)).sum(dim=1).clamp_min(1.0e-300)
    second = (area_density * v.square().reshape(1, -1) * float(dv)).sum(dim=1)
    return torch.sqrt(second / weight)
