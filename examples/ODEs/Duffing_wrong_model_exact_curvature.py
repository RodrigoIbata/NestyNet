# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
# ruff: noqa: E402, I001

"""Convenience wrapper for the wrong-model Duffing benchmark with Exact Curvature enabled."""

import os

os.environ.setdefault("DUFFING_WRONG_MODEL_EXACT_CURVATURE", "1")
os.environ.setdefault("DUFFING_WRONG_MODEL_EXACT_CURVATURE_APPLY_CORRECTION", "1")
os.environ.setdefault("DUFFING_WRONG_MODEL_LOCAL_MANIFOLD_ENABLE", "1")
os.environ.setdefault("DUFFING_WRONG_MODEL_LOCAL_MANIFOLD_WARMUP_ITERS", "0")
os.environ.setdefault("DUFFING_WRONG_MODEL_LM_SUBSPACE_MIN_N", "1")
os.environ.setdefault("DUFFING_WRONG_MODEL_LM_SUBSPACE_RANK", "8")
os.environ.setdefault("DUFFING_WRONG_MODEL_LM_SUBSPACE_RANDOM_COLS", "4")
os.environ.setdefault("DUFFING_WRONG_MODEL_LM_SUBSPACE_USE_SECANT_GLOBAL", "1")
os.environ.setdefault("DUFFING_WRONG_MODEL_LM_SUBSPACE_SECANT_TOP_K", "2")
os.environ.setdefault("DUFFING_WRONG_MODEL_TRAIN_ROLLOUT_STEPS", "8")
os.environ.setdefault("DUFFING_WRONG_MODEL_EXACT_PROBE_COLS", "2")
os.environ.setdefault("DUFFING_WRONG_MODEL_EXACT_CURVATURE_MAX_BATCHES", "1")
os.environ.setdefault("DUFFING_WRONG_MODEL_EXACT_CURVATURE_MIN_STABLE_ACCEPTS", "0")
os.environ.setdefault("DUFFING_WRONG_MODEL_DIRECT_PREDICTOR_ENABLE", "0")

from Duffing_wrong_model import main


if __name__ == "__main__":
    main()
