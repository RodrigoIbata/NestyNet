# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import argparse
import json

from Duffing_wrong_model import probe_duffing_wrong_model_exact_blindness


def build_argparser():
    p = argparse.ArgumentParser(description="Probe eta_omega and beta_blind on a frozen wrong-model Duffing iterate.")
    p.add_argument("--model-seed", type=int, default=2)
    p.add_argument("--data-seed", type=int, default=42)
    p.add_argument("--max-iter", type=int, default=24)
    p.add_argument("--num-segments", type=int, default=20)
    p.add_argument("--damping-true", type=float, default=0.18)
    p.add_argument("--train-rollout-steps", type=int, default=8)
    p.add_argument("--train-amplitudes", type=int, default=8)
    p.add_argument("--train-phases", type=int, default=12)
    p.add_argument("--lm-subspace-rank", type=int, default=8)
    p.add_argument("--lm-subspace-random-cols", type=int, default=0)
    p.add_argument("--lm-subspace-secant-top-k", type=int, default=2)
    p.add_argument("--exact-probe-cols", type=int, default=2)
    p.add_argument("--exact-max-batches", type=int, default=1)
    p.add_argument("--freeze-on-reason", type=str, default="ready")
    p.add_argument("--freeze-allow-zero-provider-hit", action="store_true")
    return p


def main():
    args = build_argparser().parse_args()
    row = probe_duffing_wrong_model_exact_blindness(
        model_seed=args.model_seed,
        data_seed=args.data_seed,
        max_iter=args.max_iter,
        num_segments=args.num_segments,
        damping_true=args.damping_true,
        train_rollout_steps=args.train_rollout_steps,
        train_amplitudes=args.train_amplitudes,
        train_phases=args.train_phases,
        lm_subspace_rank=args.lm_subspace_rank,
        lm_subspace_random_cols=args.lm_subspace_random_cols,
        lm_subspace_use_secant_top=args.lm_subspace_secant_top_k,
        exact_curvature_probe_cols=args.exact_probe_cols,
        exact_curvature_max_batches=args.exact_max_batches,
        freeze_on_reason=args.freeze_on_reason,
        freeze_require_provider_hit=(not args.freeze_allow_zero_provider_hit),
    )
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
