# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.
# ruff: noqa: E402, I001

"""fit_simple.py variant that enables the reduced exact-curvature lane."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from examples.fitting import fit_simple


def _make_cfg():
    return fit_simple.nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        spla_enable=False,
        direct_predictor_enable=False,
        local_manifold_enable=True,
        local_manifold_warmup_iters=int(os.environ.get("FIT_SIMPLE_EXACT_WARMUP_ITERS", "0")),
        lm_subspace_min_n=int(os.environ.get("FIT_SIMPLE_EXACT_SUBSPACE_MIN_N", "1")),
        lm_subspace_rank=int(os.environ.get("FIT_SIMPLE_EXACT_SUBSPACE_RANK", "8")),
        exact_curvature_enable=True,
        exact_curvature_max_batches=int(os.environ.get("FIT_SIMPLE_EXACT_MAX_BATCHES", "1")),
        exact_curvature_min_stable_accepts=int(os.environ.get("FIT_SIMPLE_EXACT_MIN_STABLE_ACCEPTS", "0")),
        exact_curvature_min_lomj=float(os.environ.get("FIT_SIMPLE_EXACT_MIN_LOMJ", "1e-12")),
        exact_curvature_max_lomj=float(os.environ.get("FIT_SIMPLE_EXACT_MAX_LOMJ", "1e12")),
        exact_curvature_eig_floor_rel=float(os.environ.get("FIT_SIMPLE_EXACT_EIG_FLOOR_REL", "1e-8")),
        exact_curvature_shift_rel=float(os.environ.get("FIT_SIMPLE_EXACT_SHIFT_REL", "1e-8")),
        log_file=os.environ.get("FIT_SIMPLE_EXACT_LOG_FILE", "optimizer.fit_simple_exact.log"),
    )


def _configure_from_env():
    if "FIT_SIMPLE_BATCH_SIZE" in os.environ:
        fit_simple.batch_size = int(os.environ["FIT_SIMPLE_BATCH_SIZE"])
    if "FIT_SIMPLE_N_TRAIN" in os.environ:
        fit_simple.ndata_select = int(os.environ["FIT_SIMPLE_N_TRAIN"])
    if "FIT_SIMPLE_N_VAL" in os.environ:
        fit_simple.ndata_select_val = int(os.environ["FIT_SIMPLE_N_VAL"])


if __name__ == "__main__":
    _configure_from_env()
    epochs = int(os.environ.get("FIT_SIMPLE_MAX_EPOCHS", str(fit_simple.Epochs_LM)))
    filepath = os.environ.get("FIT_SIMPLE_FILEPATH", fit_simple.default_filepath)
    cfg = _make_cfg()
    lm_optimizer = fit_simple.setup(cfg=cfg, filepath=filepath)

    training_losses_LM = []
    validation_losses_LM = []
    exact_assembled_hits = 0
    exact_accepted_hits = 0
    exact_reasons = {}

    print(
        "Exact Curvature: enabled "
        f"(rank={cfg.lm_subspace_rank}, max_batches={cfg.exact_curvature_max_batches}, "
        f"stable_accepts={cfg.exact_curvature_min_stable_accepts})"
    )

    for epoch in range(epochs + 1):
        loss, loss_val = lm_optimizer.step()
        training_losses_LM.append(loss)
        validation_losses_LM.append(loss_val)

        reason = str(lm_optimizer.state.get("exact_curvature_last_reason", "n/a"))
        exact_reasons[reason] = 1 + int(exact_reasons.get(reason, 0))
        if bool(lm_optimizer.state.get("local_subspace_exact_correction_used", False)):
            exact_assembled_hits += 1
            if bool(lm_optimizer.state.get("local_subspace_used", False)):
                exact_accepted_hits += 1

        if lm_optimizer.state["halt"]:
            print(f"Training halted at epoch {epoch + 1}")
            break

    info = lm_optimizer.state.get("exact_curvature_last_info", {}) or {}
    print(
        "Exact-curvature summary: "
        f"assembled={exact_assembled_hits}, "
        f"accepted={exact_accepted_hits}, "
        f"local_subspace_success={int(lm_optimizer.state.get('lm_subspace_success', 0) or 0)}/"
        f"{int(lm_optimizer.state.get('lm_subspace_attempts', 0) or 0)}, "
        f"last_reason={lm_optimizer.state.get('exact_curvature_last_reason', 'n/a')}, "
        f"last_provider_hits={info.get('provider_hits', 0)}, "
        f"last_batch_hits={info.get('batch_hits', 0)}"
    )
    print(f"Exact-curvature reasons: {exact_reasons}")
