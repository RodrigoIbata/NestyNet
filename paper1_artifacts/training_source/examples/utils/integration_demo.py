# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Validate G_Model integration utilities against high-order Gauss-Legendre quadrature.

Checks:
1) integrate_dim along one Cartesian axis.
2) integrate_mapped_axis along an axis in rotated coordinates.
"""

import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from nestynet.coords.maps import RotateMap
from nestynet.nets.g_model import G_Model


def getenv_int(name: str, default: int) -> int:
    return int(os.environ.get(name, str(default)))


def getenv_float(name: str, default: float) -> float:
    return float(os.environ.get(name, str(default)))


def main():
    seed = getenv_int("INTEGRATION_DEMO_SEED", 42)
    q_order = getenv_int("INTEGRATION_DEMO_Q", 80)
    batch = getenv_int("INTEGRATION_DEMO_BATCH", 5)
    tol = getenv_float("INTEGRATION_DEMO_TOL", 1e-10)
    theta = getenv_float("INTEGRATION_DEMO_THETA", 0.7)

    lo_axis = getenv_float("INTEGRATION_DEMO_AXIS_LO", -0.7)
    hi_axis = getenv_float("INTEGRATION_DEMO_AXIS_HI", 1.2)
    lo_map = getenv_float("INTEGRATION_DEMO_MAP_LO", -0.5)
    hi_map = getenv_float("INTEGRATION_DEMO_MAP_HI", 1.3)

    device = torch.device("cpu")
    dt = torch.float64
    torch.manual_seed(seed)

    model = G_Model(1, 2, 3, 1.0, dt, device)
    x = torch.randn(batch, 2, dtype=dt, device=device)

    pts, wts = np.polynomial.legendre.leggauss(q_order)
    pts_t = torch.tensor(pts, dtype=dt, device=device)
    wts_t = torch.tensor(wts, dtype=dt, device=device)

    # 1) axis integral
    i_axis = model.integrate_dim(x, 0, lo_axis, hi_axis)
    t_axis = 0.5 * (hi_axis - lo_axis) * pts_t + 0.5 * (hi_axis + lo_axis)
    w_axis = 0.5 * (hi_axis - lo_axis) * wts_t
    xq = x.unsqueeze(1).repeat(1, q_order, 1)
    xq[:, :, 0] = t_axis
    i_axis_num = (model(xq.reshape(-1, 2)).reshape(batch, q_order, 1).squeeze(-1) * w_axis).sum(1, keepdim=True)
    err_axis = float((i_axis - i_axis_num).abs().max())

    # 2) mapped-axis integral (rotation)
    r = torch.tensor(
        [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
        dtype=dt,
        device=device,
    )
    cmap = RotateMap(r)
    i_map = model.integrate_mapped_axis(x, cmap, 0, lo_map, hi_map)

    t_map = 0.5 * (hi_map - lo_map) * pts_t + 0.5 * (hi_map + lo_map)
    w_map = 0.5 * (hi_map - lo_map) * wts_t
    z0 = cmap.forward(x)
    zq = z0.unsqueeze(1).repeat(1, q_order, 1)
    zq[:, :, 0] = t_map
    xq_map = zq @ r
    i_map_num = (model(xq_map.reshape(-1, 2)).reshape(batch, q_order, 1).squeeze(-1) * w_map).sum(1, keepdim=True)
    err_map = float((i_map - i_map_num).abs().max())

    print(f"axis max|err|       = {err_axis:.3e}")
    print(f"mapped-axis max|err|= {err_map:.3e}")
    print(f"tolerance           = {tol:.1e}")

    if err_axis > tol or err_map > tol:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
