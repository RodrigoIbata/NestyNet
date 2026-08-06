# LM + L-BFGS Escape Mini-Suite

This folder contains a compact benchmark to demonstrate the utility of combining Levenberg-Marquardt (LM) with the L-BFGS escape interlude in the NestyNet optimizer stack.

Benchmark script:

- `bench_lm_lbfgs_escape.py`

It keeps the exact optimizer integration path:

- `ResidualsModule`
- `AutogradAdaptor`

Configuration policy:

- Hybrid run uses pure optimizer defaults (`LMConfig()`).
- LM-only ablation keeps optimizer defaults except disabling L-BFGS (`lbfgs_escape_enable=False`, `lbfgs_warm_enable=False`).

## What the suite measures

For each classic nonlinear least-squares residual problem:

- Rosenbrock (2D residual form)
- Powell singular (4D)
- Brown almost-linear (8D by default)
- Helical valley (3D)

the script samples multiple random initializations and reports:

- success rate (reaching an `f_sq` tolerance),
- median outer iterations,
- median rejection count,
- how often L-BFGS fired,
- and rejection reductions versus LM-only.

## Reproducing the current figure

Run from repo root:

```bash
MPLCONFIGDIR=/tmp/mpl python bench/bench_lm_lbfgs_escape.py \
  --n-inits 12 \
  --max-steps 80 \
  --seed 0 \
  --json-out bench/lm_lbfgs_mini_suite_results.json \
  --plot-out bench/lm_lbfgs_mini_suite_results.png
```

Generated artifacts:

- `bench/lm_lbfgs_mini_suite_results.json`
- `bench/lm_lbfgs_mini_suite_results.png`

## Snapshot (generated on 2026-02-23)

Aggregate from `bench/lm_lbfgs_mini_suite_results.json`:

- LM-only: success `6.2%`, median outer iterations `80.0`, median rejects `29.0`
- LM+L-BFGS: success `8.3%`, median outer iterations `80.0`, median rejects `25.0`
- L-BFGS fired in `48/48` runs (`100.0%`)
- net rejections avoided vs LM-only: `42`

![LM vs LM+L-BFGS mini-suite summary](lm_lbfgs_mini_suite_results.png)
