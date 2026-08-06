# Canonical Prior Benchmark

This directory contains the AI Feynman benchmark for the eight fit variants:

- single-layer
- single-layer + canonical init
- single-layer + canonical init + prior
- single-layer + canonical init + prior with a smooth 800->1000 cosine fade to zero
- dual-layer
- dual-layer + canonical init
- dual-layer + canonical init + prior
- dual-layer + canonical init + prior with a smooth 800->1000 cosine fade to zero

## Recommended Run

Use the parallel wrapper rather than launching `benchmark_aifeynman.py` over the
full dataset range in one process:

```bash
JOBS=8 OUTPUT_DIR=examples/canonical_prior/results_parallel \
bash examples/canonical_prior/run_benchmark_all.sh --max-iters 2000
```

This mirrors the `xargs -P` pattern used by the SR driver scripts.

If you already have an older six-variant run in the same `OUTPUT_DIR`, rerunning
the wrapper after pulling the updated benchmark will reuse the existing cached
rows and only compute the missing decay arm, provided the core benchmark
settings such as `--max-iters`, segment counts, seed, and `--nparam-max` are
unchanged.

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
JOBS=4 bash examples/canonical_prior/run_benchmark_all.sh \
  --max-iters 1000 \
  --variants dual_plain dual_canonical dual_canonical_prior \
  --nparam-max 4000
```

## Layout

The parallel wrapper writes one worker directory per dataset under:

```text
examples/canonical_prior/results_parallel/workers/pbXYZ/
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

If you want to inspect one dataset interactively, call the worker script
directly:

```bash
python examples/canonical_prior/benchmark_aifeynman.py \
  --datasets pb028 \
  --max-iters 1000
```

The worker script is not intended for concurrent multi-process writes into the
same output directory. For parallel runs, use `run_benchmark_all.sh`.
