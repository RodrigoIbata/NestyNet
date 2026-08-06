# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
"""GP dense-solve fit time vs N on AI Feynman #29 (pb029): fixed kernel, optimizer off
=> O(N^3) time.

Companion to ``gp_baseline_pb029.py`` for Sec. VIII.C: the GP matches NestyNet's
accuracy on this smooth 3D case but scales cubically in time and quadratically in
memory (the dense kernel at N=1e5 alone is ~80 GB = 1e5^2 x 8 bytes), which is why it
cannot reach the large-sample regime where the segmented surrogate stays linear in N.

Requires scikit-learn.  Run from the repo root:
    python examples/derivatives/gp_scaling_pb029.py
"""
import time
import warnings

import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

warnings.filterwarnings("ignore")
df = pd.read_csv("data/pb029_I_30_3_data.csv")
xc = [c for c in df.columns if c.startswith("x")]
X = df[xc].to_numpy()
Y = df["y"].to_numpy()
# fixed kernel (values near the N=5000 optimum); optimizer=None -> pure O(N^3) solve
kern = ConstantKernel(5e3, "fixed") * RBF([29.5, 0.75, 0.6], "fixed") + WhiteKernel(1e-6, "fixed")
Ns = [500, 1000, 2000, 4000, 8000, 16000]
print(f"{'N':>7}{'fit_s':>10}{'ratio/prev':>14}  (fixed kernel, optimizer=None; -> O(N^3))")
print("# O(N^2) memory: the dense kernel at N=1e5 is ~80 GB (1e5^2 x 8 bytes).")
prev_t = prev_n = None
for N in Ns:
    if N > len(X):
        break
    Xt, yt = X[:N], Y[:N]
    t0 = time.perf_counter()
    GaussianProcessRegressor(kernel=kern, optimizer=None, alpha=1e-8, normalize_y=True).fit(Xt, yt)
    dt = time.perf_counter() - t0
    r = f"{dt / prev_t:.1f}x (Nx{N / prev_n:.0f})" if prev_t else "-"
    print(f"{N:>7}{dt:>10.3f}{r:>14}", flush=True)
    prev_t, prev_n = dt, N
