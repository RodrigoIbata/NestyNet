# PINNacle Benchmark Result Schema

The unified benchmark harness lives in `run_benchmark.py`. It writes one
timestamped run bundle under `examples/PINNacle/runs/<timestamp>/` with these
artifacts:

- `benchmark_results.json`: canonical machine-readable benchmark bundle
- `benchmark_results.csv`: flat per-run table for spreadsheets and plotting
- `benchmark_results.md`: compact human-readable summary
- `logs/`: one combined stdout/stderr log per case/seed run
- `summaries/`: copied per-run case summaries so later runs do not overwrite
  earlier ones

## JSON Bundle

The canonical output file is `benchmark_results.json`. Its top-level structure
is:

- `schema_version`: version string for the aggregate result format
- `generated_at_utc`: UTC timestamp when the bundle was written
- `started_at_utc`: UTC timestamp when the harness started
- `profile`: benchmark budget preset used for the run (`smoke`, `dev`, `full`)
- `seeds`: list of integer seeds included in the bundle
- `requested_cases`: case names requested on the command line
- `runner`: runner metadata
- `aggregate`: normalized aggregate summary across all child runs
- `runs`: one normalized record per `(case, seed)` execution

## Run Record

Each item in `runs` contains:

- `case_name`: benchmark case label, for example `Burgers1d`
- `case_slug`: local script stem, for example `burgers1d`
- `script`: local script path relative to repo root
- `env_prefix`: environment-variable prefix used to control the child script
- `seed`: integer seed used for this run
- `profile`: budget preset used for this run
- `status`: `ok`, `failed`, or `missing_summary`
- `returncode`: child process return code
- `started_at_utc`: child-run start time
- `finished_at_utc`: child-run finish time
- `process_wall_s`: harness-measured subprocess wall time in seconds
- `log_path`: relative path to the captured child log
- `summary_source_path`: original fixed summary path used by the child script
- `copied_summary_path`: copied per-run summary path inside the bundle, if any
- `fidelity_tier`: current fidelity audit tier (`exact`, `near_exact`,
  `surrogate`)
- `fidelity`: raw fidelity string reported by the child summary
- `device`: device string reported by the child summary
- `parameter_count`: reported model parameter count
- `reported_wall_s`: wall-clock reported by the child summary itself
- `final_loss`: normalized final loss if the child summary exposes one
- `primary_metric`: normalized headline metric for the case
- `headline_metrics`: additional important metrics lifted from the raw summary
- `error`: harness-level error string if the run failed
- `log_tail`: trailing log excerpt for quick diagnosis
- `raw_summary`: parsed child summary JSON, if available

## Aggregate Section

The `aggregate` object contains:

- `run_count`: total number of attempted child runs
- `case_count`: number of distinct cases included
- `status_counts`: counts by run status
- `case_rows`: per-case aggregation across all requested seeds

Each item in `case_rows` contains:

- `case_name`
- `case_slug`
- `fidelity_tier`
- `run_count`
- `ok_count`
- `failed_count`
- `primary_metric_name`
- `primary_metric_mean`
- `primary_metric_min`
- `primary_metric_max`
- `mean_process_wall_s`

## Design Notes

- The child scripts remain the source of truth for case-specific metrics.
- The harness does not force every script into one identical metric payload.
  Instead, it normalizes the run envelope and lifts a case-specific primary
  metric plus a few headline metrics.
- The copied summaries in `summaries/` are part of the benchmark contract.
  This avoids the current fixed summary filenames from overwriting earlier
  seeds or earlier benchmark runs.
