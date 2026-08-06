# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Regenerate the AI Feynman benchmark CSVs with the correct per-variable domains.

The benchmark data files (``pbXXX_<label>_data.csv``) are large and are not
shipped with the code submission.  This script reproduces them from the two
small files that *are* shipped:

  * ``equations.txt``      -- the formula and the published *per-variable*
                              sampling range ``[xmin_i, xmax_i]`` for each of
                              the 120 AI Feynman equations.
  * ``pb*_metadata.txt``   -- one tiny file per equation; its *filename* carries
                              the equation label used by the loader.

For each metadata file it looks up the ranges by equation id, samples every
variable uniformly over its own ``[xmin_i, xmax_i]`` (this is the key point --
the ranges differ from variable to variable), evaluates the formula, and writes
``pbXXX_<label>_data.csv`` with columns ``y`` first, then ``x0, x1, ...`` --
the layout expected by ``nestynet.dataloader.get_csv_data_as_pandas``.

Important
---------
The CSVs written by this script are **not** the exact static datasets that were
used to produce the results reported in the paper and exercised by the tests.
They are fresh pseudo-random draws from the *same* published per-variable
domains, provided purely for ease of use and pipeline reproducibility.  Because
the draws use a different RNG sequence, regenerated data reproduces the paper's
setup statistically (identical formulas and sampling domains) but not
sample-for-sample, so small numerical differences in downstream results are to
be expected.

This is distinct from the generic ``generate_data.py``, which applies a single
shared ``[x_min, x_max]`` to all variables and therefore cannot reproduce the
AI Feynman domains.

Usage
-----
    python data/regenerate_feynman_data.py                 # all equations, 100k samples
    python data/regenerate_feynman_data.py --only 000,004  # just a couple
    python data/regenerate_feynman_data.py --samples 20000 --seed 7
"""

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import sympy

THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# Matches a numpy-style float token such as "1", "1.", "-3.0", "1e3".
_FLOAT = re.compile(r"[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?")

# A line of equations.txt:  id  [vars]  [xmin]  [xmax]  eqn  [y_units]  [x_units]
# vars/xmin/xmax are flat (no nested ']'); the formula contains no '[' so the
# units sections are the first thing after the formula that opens a bracket.
_LINE = re.compile(r"^(\d+)\s+(\[[^\]]*\])\s+(\[[^\]]*\])\s+(\[[^\]]*\])\s+(.*?)\s+(\[.*)$")


def parse_equations(path):
    """Return {id (3-digit str): {vars, xmin, xmax, eqn}} from equations.txt."""
    eqs = {}
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            m = _LINE.match(s)
            if not m:
                continue
            eid = m.group(1).zfill(3)
            var_block, xmin_block, xmax_block, eqn = (
                m.group(2), m.group(3), m.group(4), m.group(5).strip(),
            )
            var_names = re.findall(r"'([^']+)'", var_block) or re.findall(r"x\d+", var_block)
            xmin = [float(v) for v in _FLOAT.findall(xmin_block)]
            xmax = [float(v) for v in _FLOAT.findall(xmax_block)]
            eqs[eid] = {"vars": var_names, "xmin": xmin, "xmax": xmax, "eqn": eqn}
    return eqs


def regenerate_one(eq, data_path, n_samples, seed):
    """Sample one equation over its per-variable domain and write the CSV."""
    var_names, xmin, xmax, eqn = eq["vars"], eq["xmin"], eq["xmax"], eq["eqn"]
    if not (len(var_names) == len(xmin) == len(xmax)):
        raise ValueError(
            f"variable/range length mismatch for {os.path.basename(data_path)}: "
            f"{len(var_names)} vars, {len(xmin)} xmin, {len(xmax)} xmax"
        )

    rng = np.random.default_rng(seed)
    X = {v: rng.uniform(lo, hi, n_samples) for v, lo, hi in zip(var_names, xmin, xmax)}

    syms = sympy.symbols(var_names)
    if not isinstance(syms, (list, tuple)):
        syms = (syms,)
    f = sympy.lambdify(syms, sympy.sympify(eqn), modules="numpy")
    y = np.asarray(f(*[X[v] for v in var_names]), dtype=float)
    if y.ndim == 0 or y.size == 1:
        y = np.full(n_samples, float(y))

    n_bad = int(np.count_nonzero(~np.isfinite(y)))
    if n_bad:
        print(f"  WARNING: {n_bad}/{n_samples} non-finite y values "
              f"(check the domain for this equation)")

    cols = {"y": y}
    cols.update({v: X[v] for v in var_names})
    pd.DataFrame(cols).to_csv(data_path, index=False)
    return var_names, xmin, xmax


def main():
    ap = argparse.ArgumentParser(
        description="Regenerate AI Feynman benchmark CSVs with published per-variable ranges."
    )
    ap.add_argument("--data-dir", default=THIS_DIR,
                    help="directory holding pb*_metadata.txt (default: this script's dir)")
    ap.add_argument("--equations", default=os.path.join(THIS_DIR, "equations.txt"),
                    help="path to equations.txt")
    ap.add_argument("--samples", type=int, default=100000, help="samples per equation")
    ap.add_argument("--seed", type=int, default=42, help="base random seed")
    ap.add_argument("--only", default=None,
                    help="comma-separated equation ids to regenerate, e.g. 000,004")
    args = ap.parse_args()

    print(
        "NOTE: these CSVs are fresh pseudo-random draws from the published\n"
        "      per-variable domains -- NOT the exact static datasets used in the\n"
        "      paper and tests. They are provided for ease of use; downstream\n"
        "      results will match statistically but not sample-for-sample.\n"
    )

    eqs = parse_equations(args.equations)
    if not eqs:
        raise SystemExit(f"No equations parsed from {args.equations}")

    meta_files = sorted(glob.glob(os.path.join(args.data_dir, "pb*_metadata.txt")))
    if not meta_files:
        raise SystemExit(f"No pb*_metadata.txt files found in {args.data_dir}")

    only = {s.strip().zfill(3) for s in args.only.split(",")} if args.only else None
    n_done = n_skip = 0
    for k, meta in enumerate(meta_files):
        base = os.path.basename(meta)
        m = re.match(r"pb(\d+)_", base)
        if not m:
            continue
        eid = m.group(1).zfill(3)
        if only and eid not in only:
            continue
        if eid not in eqs:
            print(f"[skip] no ranges in equations.txt for id {eid} ({base})")
            n_skip += 1
            continue
        data_path = meta.replace("_metadata.txt", "_data.csv")
        var_names, xmin, xmax = regenerate_one(eqs[eid], data_path, args.samples, args.seed + k)
        n_done += 1
        rng_str = ", ".join(f"[{lo:g},{hi:g}]" for lo, hi in zip(xmin, xmax))
        print(f"[{n_done:3d}] {os.path.basename(data_path)}  ({len(var_names)} vars) ranges {rng_str}")

    print(f"\nDone: {n_done} file(s) written, {n_skip} skipped, into {args.data_dir}")


if __name__ == "__main__":
    main()
