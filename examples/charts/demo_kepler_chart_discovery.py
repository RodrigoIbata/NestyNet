# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Blind chart discovery on synthetic asteroid-like data.

The discovery loop sees only (t, y). It must decide by itself whether a
periodic chart helps, estimate and refine the frequency, and return a
ChartedModel whose analytic time derivative (the acceleration, when y is a
velocity channel) is evaluated in raw coordinates. The scorer -- which is
NOT part of discovery -- then compares that acceleration against the exact
truth and against the finite-difference baseline.

Cases:
  python demo_kepler_chart_discovery.py                 # Kepler vx, 30 yr daily
  python demo_kepler_chart_discovery.py --case control  # aperiodic: must find nothing
  python demo_kepler_chart_discovery.py --case torus    # + incommensurate 2nd frequency
  python demo_kepler_chart_discovery.py --quick         # 8 yr, small fits (~1 min)
"""

# region imports
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from kepler_orbit_utils import fd_acceleration, kepler_orbit

from nestynet.charts import (
    ChartSearchConfig,
    FitConfig,
    SharpnessConfig,
    discover_charted_model,
    rel_rmse,
)

# endregion


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--case", choices=("kepler", "control", "torus"), default="kepler")
    p.add_argument("--quick", action="store_true",
                   help="8 yr, a=1 AU (8 periods), small fits (~1 min)")
    args = p.parse_args()

    orb = kepler_orbit(a=1.0 if args.quick else 2.7, years=8.0 if args.quick else 30.0)
    t = orb["t"]

    if args.case == "control":
        y = 0.7 * np.exp(-(((t - 0.5 * t[-1]) / (0.2 * t[-1])) ** 2)) + 1e-4 * t
        d1_true = None
    elif args.case == "kepler":
        y = orb["vx"]
        d1_true = orb["ax"]
    else:
        om2 = orb["n"] * 1.6180339887
        y = orb["vx"] + 0.25 * orb["vx"].std() * (
            0.8 * np.sin(om2 * t + 0.7) + 0.3 * np.sin(2 * om2 * t + 0.2)
        )
        d1_true = orb["ax"] + 0.25 * orb["vx"].std() * (
            0.8 * om2 * np.cos(om2 * t + 0.7) + 0.6 * om2 * np.cos(2 * om2 * t + 0.2)
        )

    if args.quick:
        cfg = ChartSearchConfig(
            cheap=FitConfig(segments=12, epochs=150),
            deep=FitConfig(segments=32, epochs=800),
            baseline_segments=(16, 32),
            sharpness=SharpnessConfig(deltas=(1e-3, 1e-2, 1e-1)),
        )
    else:
        cfg = ChartSearchConfig()

    print(f"case {args.case}: {orb['n_periods']:.1f} orbital periods, N={len(t)}")
    t0 = time.time()
    res = discover_charted_model(t, y, cfg)
    for line in res.log:
        print("  " + line)
    print(
        f"discovered {len(res.omegas)} circle(s)"
        + (f", omegas {[f'{o:.6e}' for o in res.omegas]}" if res.omegas else "")
        + f"; val relRMSE {res.val_rel_rmse:.2e}  ({time.time() - t0:.0f}s)"
    )

    if d1_true is not None:
        X = torch.as_tensor(t, dtype=torch.float64).unsqueeze(1)
        with torch.no_grad():
            d1 = res.model.grad(X).squeeze(1).squeeze(1).cpu().numpy()
        fd, sl = fd_acceleration(y, t)
        surro = rel_rmse(d1[sl], d1_true[sl])
        base = rel_rmse(fd[sl], d1_true[sl])
        print(
            f"scorer: analytic-derivative accel relRMSE {surro:.2e} "
            f"vs finite-difference {base:.2e} "
            f"({'BEATS' if surro < base else 'does not beat'} the FD baseline)"
        )


if __name__ == "__main__":
    main()
