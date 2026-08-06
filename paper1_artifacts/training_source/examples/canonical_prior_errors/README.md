# Canonical Prior Benchmark With Noisy Targets

This directory mirrors `examples/canonical_prior`, but replaces the noiseless
AI Feynman targets with synthetic noisy observations generated from the same CSV
files.

The six benchmark variants are:

- `single_plain`
- `single_canonical_prior_decay`
- `single_canonical_prior_decay_whiten`
- `dual_plain`
- `dual_canonical_prior_decay`
- `dual_canonical_prior_decay_whiten`

In this naming, the `prior_decay` arms mean:

- canonical initialization is applied first,
- the canonical segment prior is enabled initially,
- the global prior multiplier decays smoothly to zero over the chosen window.

The `*_whiten` arms add the evidence patch / residual-whitening terms on top of
that same prior-decay recipe.

## Noise Model

By default the script adds Gaussian target noise with

```text
sigma_noise = noise_fraction * sqrt(mean(y^2))
```

computed per problem from the full clean CSV, with `noise_fraction=0.01`.
This matches the SRBench-style convention `sigma * RMS(y)`.

This is configurable through:

- `--noise-fraction`
- `--noise-scale-mode`
- `--noise-scale-scope`

The benchmark passes a constant `y_sigma` to the optimiser so the evidence
machinery can use the declared noise level. The reported comparison metric is
still the raw validation-data MSE on the noisy observations, not the
sigma-normalised objective.

## Recommended Run

Use the parallel wrapper rather than launching the worker directly over all
datasets in one process:

```bash
JOBS=8 OUTPUT_DIR=examples/canonical_prior_errors/results_0.01 \
bash examples/canonical_prior_errors/run_benchmark_all.sh --max-iters 2000
```

Useful environment variables:

- `JOBS=8`: number of parallel workers
- `START_ID=0`: first `pb` id
- `END_ID=119`: last `pb` id
- `SKIP_IDS="101 111"`: ids to skip, also accepts `pb101,pb111`
- `OUTPUT_DIR=...`: merged output directory
- `OUTPUT_STEM=...`: output file stem
- `PYTHON_BIN=python`: Python executable

Any extra CLI arguments are forwarded to each worker invocation of
`benchmark_aifeynman.py`, for example:

```bash
JOBS=4 bash examples/canonical_prior_errors/run_benchmark_all.sh \
  --max-iters 1000 \
  --noise-fraction 0.01 \
  --variants dual_plain dual_canonical_prior_decay dual_canonical_prior_decay_whiten
```

Common full-sweep commands for the three named noise levels are:

```bash
# 0.1% noise
JOBS=8 OUTPUT_DIR=examples/canonical_prior_errors/results_0.001 \
bash examples/canonical_prior_errors/run_benchmark_all.sh \
  --max-iters 2000 \
  --noise-fraction 0.001

# 1% noise (this is also the default noise level)
JOBS=8 OUTPUT_DIR=examples/canonical_prior_errors/results_0.01 \
bash examples/canonical_prior_errors/run_benchmark_all.sh \
  --max-iters 2000 \
  --noise-fraction 0.01

# 10% noise
JOBS=8 OUTPUT_DIR=examples/canonical_prior_errors/results_0.1 \
bash examples/canonical_prior_errors/run_benchmark_all.sh \
  --max-iters 2000 \
  --noise-fraction 0.1
```

For non-default runs, point any later merge or preview command at the same
`OUTPUT_DIR`, for example `results_0.001/workers` or `results_0.1/workers`.

## Layout

For the default 1\% run, the parallel wrapper writes one worker directory per
dataset under:

```text
examples/canonical_prior_errors/results_0.01/workers/pbXYZ/
```

Each worker directory contains its own:

- `*.manifest.csv`
- `*.rows.jsonl`
- `*.summary.csv`

After all workers finish, `merge_benchmark_results.py` combines them into one
top-level:

- `*.manifest.csv`
- `*.rows.jsonl`
- `*.summary.csv`

## Single-Dataset Runs

To inspect one dataset interactively:

```bash
python examples/canonical_prior_errors/benchmark_aifeynman.py \
  --datasets pb028 \
  --max-iters 1000
```

The worker script is not intended for concurrent multi-process writes into the
same output directory. For parallel runs, use `run_benchmark_all.sh`.
