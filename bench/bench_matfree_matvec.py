# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Microbenchmark: matfree JTJ matvec (jvp+vjp).

Compares the reference (pre-fusion) analytic kernels against the fused
production kernels, with two explicit GEMVs against a materialized Jacobian
as the theoretical floor.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import nestynet
from nestynet.default_setup import dtype, initialize_environment

initialize_environment(seed=42)
device = torch.device("cpu")

SEGMENTS = 57
B = 2000

filepath = str(ROOT / "data" / "pb011_I_12_11_data.csv")
x_data, y_data, Nx = nestynet.dataloader.get_csv_data_as_pandas(filepath)
Nout = y_data.shape[1]

model = nestynet.nets.NestyNet_Model("G_Model", Nout, Nx, SEGMENTS, 0.1, dtype, device)
leaf = getattr(model, model.model_attr_name)

x = torch.tensor(x_data.values[:B], dtype=dtype)
y = torch.tensor(y_data.values[:B], dtype=dtype)
cache = leaf.build_cache((x, y), torch.arange(SEGMENTS))

S, Pseg, W, O = cache["S"], cache["Pseg"], cache["W"], cache["O"]
P = S * Pseg
print(f"B={B} Nx={Nx} O={O} W={W} S={S} Pseg={Pseg} P={P}")

v = torch.randn(P, dtype=dtype)


def matvec_reference(v):
    """Pre-fusion kernels, preserved as *_reference on the model."""
    Jv = leaf.analytic_jvp_from_cache_reference(cache, v, out_dim=0)
    return leaf.analytic_vjp_from_cache_reference(cache, Jv, out_dim=0).flatten()


def matvec_production(v):
    """Current fused production kernels."""
    Jv = leaf.analytic_jvp_from_cache(cache, v, out_dim=0)
    return leaf.analytic_vjp_from_cache(cache, Jv, out_dim=0).flatten()


r_ref = matvec_reference(v)
r_new = matvec_production(v)
rel = (r_ref - r_new).norm() / r_ref.norm()
print(f"agreement rel.err = {rel:.3e}")


def bench(fn, n=200):
    fn(v)
    t0 = time.perf_counter()
    for _ in range(n):
        fn(v)
    return (time.perf_counter() - t0) / n * 1000


t_ref = bench(matvec_reference)
t_new = bench(matvec_production)
print(f"reference : {t_ref:.3f} ms/matvec")
print(f"production: {t_new:.3f} ms/matvec   speedup x{t_ref/t_new:.1f}")

# theoretical floor: two GEMVs against an explicit (B,P) Jacobian
J = torch.randn(B, P, dtype=dtype)


def gemv2(v):
    return J.t() @ (J @ v)


t_gemv = bench(gemv2)
print(f"explicit 2xGEMV floor: {t_gemv:.3f} ms")
