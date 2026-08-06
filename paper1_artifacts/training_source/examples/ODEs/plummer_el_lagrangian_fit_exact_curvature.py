# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
# ruff: noqa: E402, I001

"""Convenience wrapper for the Plummer Lagrangian fit with Exact Curvature enabled."""

import os

os.environ.setdefault("PLF_EXACT_CURVATURE", "1")
os.environ.setdefault("PLF_LOCAL_MANIFOLD_ENABLE", "1")
os.environ.setdefault("PLF_LOCAL_MANIFOLD_WARMUP_ITERS", "0")
os.environ.setdefault("PLF_LM_SUBSPACE_MIN_N", "1")
os.environ.setdefault("PLF_LM_SUBSPACE_RANK", "8")
os.environ.setdefault("PLF_EXACT_CURVATURE_MAX_BATCHES", "1")
os.environ.setdefault("PLF_EXACT_CURVATURE_MIN_STABLE_ACCEPTS", "0")
os.environ.setdefault("PLF_DIRECT_PREDICTOR_ENABLE", "0")

from plummer_el_lagrangian_fit import main


if __name__ == "__main__":
    main()
