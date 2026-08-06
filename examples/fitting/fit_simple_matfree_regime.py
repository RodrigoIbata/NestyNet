# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Show a practical regime where matrix-free LM is useful.

This script reuses the ``fit_simple`` setup and sweeps segment counts.
For each segment count, it runs a few LM steps with:

- ``LM_strategy='direct_solve'``
- ``LM_strategy='matfree'``

In large systems, ``direct_solve`` can become infeasible because dense J^T J
construction is intentionally guarded, while ``matfree`` remains viable.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

from nestynet.default_setup import initialize_environment


def _parse_segments(text: str) -> list[int]:
    vals: list[int] = []
    for chunk in str(text).split(","):
        s = chunk.strip()
        if not s:
            continue
        vals.append(int(s))
    if not vals:
        raise ValueError("Expected at least one segment count.")
    return vals


def _build_cfg(fit_simple_mod, strategy: str):
    return fit_simple_mod.nestynet.optimizer.LMConfig(
        LM_strategy=strategy,
        spla_enable=False,
        log_file=None,
        log_to_console=False,
        verbose=False,
        max_iter=200,
        iter_check=10_000,
        use_quadratic_extrapolation=False,
        acceptance_eval_mode="staged",
        acceptance_probe_batches=1,
        acceptance_confirm_batches=1,
        acceptance_full_on_accept=False,
        acceptance_early_stop_enable=True,
    )


def _run_one(
    fit_simple_mod,
    *,
    strategy: str,
    num_segments: int,
    train_size: int,
    batch_size: int,
    steps: int,
    seed: int,
) -> dict:
    initialize_environment(seed=int(seed))
    fit_simple_mod.batch_size = int(batch_size)
    fit_simple_mod.ndata_select = int(train_size)
    fit_simple_mod.ndata_select_val = int(train_size)
    fit_simple_mod.num_segments = int(num_segments)

    cfg = _build_cfg(fit_simple_mod, strategy)

    t0 = time.perf_counter()
    opt = fit_simple_mod.setup(cfg=cfg)
    setup_s = time.perf_counter() - t0
    p_total = int(getattr(opt, "total_parameters", -1))

    step_times: list[float] = []
    losses: list[float] = []
    for _ in range(max(1, int(steps))):
        t1 = time.perf_counter()
        out = opt.step()
        step_times.append(time.perf_counter() - t1)
        if isinstance(out, (tuple, list)) and len(out) >= 1:
            losses.append(float(out[0]))
        else:
            losses.append(float(out))
        if bool(opt.state.get("halt", False)):
            break

    row = {
        "ok": True,
        "strategy": strategy,
        "segments": int(num_segments),
        "p_total": p_total,
        "setup_s": float(setup_s),
        "mean_step_s": float(sum(step_times) / max(1, len(step_times))),
        "steps_done": int(len(step_times)),
        "final_loss": float(losses[-1]) if losses else float("nan"),
        "lm_strategy_last": str(opt.state.get("lm_strategy_last", "")),
        "pcg_its_last": opt.state.get("_pcg_last_its", None),
    }
    return row


def _format_sec(v: float | None) -> str:
    if v is None:
        return "-"
    return f"{v:.3f}"


def _load_fit_simple_module():
    here = Path(__file__).resolve()
    fit_path = here.with_name("fit_simple.py")
    spec = importlib.util.spec_from_file_location("fit_simple_matfree_base", fit_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec from {fit_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--segments",
        type=str,
        default="120,300,450,600",
        help="Comma-separated segment counts to sweep.",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=128,
        help="Training and validation subset size used by fit_simple.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Batch size used by fit_simple dataloaders.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=1,
        help="LM steps per run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Seed reset before every run for reproducibility.",
    )
    parser.add_argument(
        "--json-out",
        type=str,
        default="",
        help="Optional path to write JSON results.",
    )
    args = parser.parse_args()

    fit_simple_mod = _load_fit_simple_module()
    segments = _parse_segments(args.segments)
    strategies = ("direct_solve", "matfree")

    results: list[dict] = []
    for nseg in segments:
        print(f"\n=== num_segments={nseg} ===")
        for strategy in strategies:
            try:
                row = _run_one(
                    fit_simple_mod,
                    strategy=strategy,
                    num_segments=nseg,
                    train_size=int(args.train_size),
                    batch_size=int(args.batch_size),
                    steps=int(args.steps),
                    seed=int(args.seed),
                )
                results.append(row)
                print(
                    f"{strategy:12s} OK "
                    f"P={row['p_total']:>6d} "
                    f"setup={_format_sec(row['setup_s'])}s "
                    f"step={_format_sec(row['mean_step_s'])}s "
                    f"pcg_its={row['pcg_its_last']}"
                )
            except Exception as exc:
                row = {
                    "ok": False,
                    "strategy": strategy,
                    "segments": int(nseg),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                results.append(row)
                print(f"{strategy:12s} FAIL {type(exc).__name__}: {exc}")

    direct_fail = next(
        (r for r in results if r.get("strategy") == "direct_solve" and not bool(r.get("ok"))),
        None,
    )
    if direct_fail is not None:
        print(
            "\nSummary: first direct_solve failure at "
            f"num_segments={direct_fail['segments']} "
            f"({direct_fail['error_type']})."
        )
    else:
        print("\nSummary: direct_solve succeeded for all tested segment counts.")

    if args.json_out:
        out_path = Path(args.json_out).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"results": results}, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
