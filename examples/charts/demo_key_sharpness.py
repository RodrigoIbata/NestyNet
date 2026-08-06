# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""The key-sharpness selection principle, demonstrated.

The right transformation acts as a key in a flexible lock: variations
around a WRONG key are roughly equally wrong, while variations around a
RIGHT key are not. The profiled validation loss L(omega*(1+delta)) -- the
network refits at each perturbation -- is flat at all scales for a non-key
and develops a well for a key. Two numbers summarize each candidate:
C_max (the contrast plateau) measures the FRACTION of the signal the key
unlocks, and delta* (where the well opens) is the identifiability scale.

Four candidate keys are profiled on synthetic asteroid-like data:
  a) the true frequency n            -> needle-sharp well;
  b) the subharmonic n/3             -> a valid but non-primitive key
                                        (higher floor, much wider well);
  c) a wrong frequency 1.37 n        -> flat at every scale;
  d) the true n on a two-frequency   -> a wide but real well: the key
     signal (second frequency not       opens PART of the lock, and C_max
     yet discovered)                    measures how much.

Run: python demo_key_sharpness.py [--quick]
"""

# region imports
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from kepler_orbit_utils import kepler_orbit

from nestynet.charts import CircleChart, FitConfig, SharpnessConfig, key_sharpness

# endregion


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="8 yr, a=1 AU (8 periods), small fits (~1 min)")
    args = p.parse_args()

    orb = kepler_orbit(a=1.0 if args.quick else 2.7, years=8.0 if args.quick else 30.0)
    t, n = orb["t"], orb["n"]
    y_kep = orb["vx"]
    om2 = n * 1.6180339887
    y_tor = y_kep + 0.25 * y_kep.std() * (
        0.8 * np.sin(om2 * t + 0.7) + 0.3 * np.sin(2 * om2 * t + 0.2)
    )
    x0 = 0.5 * (t[0] + t[-1])

    fit_cfg = FitConfig(segments=12 if args.quick else 16,
                        epochs=150 if args.quick else 300)
    sh_cfg = SharpnessConfig(deltas=(1e-4, 1e-3, 1e-2, 1e-1))

    cases = [
        ("a) true key n", y_kep, n),
        ("b) subharmonic n/3 (valid, non-primitive)", y_kep, n / 3.0),
        ("c) wrong key 1.37n", y_kep, 1.37 * n),
        ("d) two-frequency signal, true n", y_tor, n),
    ]
    t0 = time.time()
    print(f"{'candidate':>44} {'floor':>10} {'C_max':>8} {'delta*':>8}  verdict")
    for label, y, om in cases:
        rep = key_sharpness(t, y, CircleChart(omega=om, x0=x0), "omega", fit_cfg, sh_cfg)
        ds = "--" if rep.delta_star is None else f"{rep.delta_star:.0e}"
        print(
            f"{label:>44} {rep.floor:>10.2e} {rep.c_max:>8.1f} {ds:>8}  "
            f"{'KEY' if rep.is_key else 'not a key'}"
        )
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
