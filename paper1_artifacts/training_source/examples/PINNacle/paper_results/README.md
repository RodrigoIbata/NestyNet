# PINNacle Paper Results

This folder keeps the small set of benchmark artifacts that are directly
useful for the two end-to-end PINNacle results.  The compact, separately
labelled oracle-reachability aggregates live one directory above beside their
public runners, registries, and result-format documentation.

Files:

- `pnd_polish_protocol_results.md`
  3-seed `PNd` polish summary comparing `Adam-continue` against `Adam->LM`.
- `pnd_seed42_postfix.json`
  Confirmed `PNd` seed-42 postfix summary.
- `pnd_seed123_postfix.json`
  Confirmed `PNd` seed-123 postfix summary.
- `pnd_seed314159_postfix.json`
  Confirmed `PNd` seed-314159 postfix summary.
- `hnd_seed42_scale009_officialcounts_static_coll16384_adam300_lm1500.json`
  Confirmed `HNd` summary for the paper-winning configuration.
- `hnd_seed42_scale009_officialcounts_static_coll16384_adam300_lm1500_official_multidraw.json`
  Official-style `20,000`-point random-draw confirmation over 10 draws.
- `hnd_seed42_scale009_officialcounts_static_coll16384_adam300_lm1500.pt`
  Checkpoint for the confirmed `HNd` run.
Excluded on purpose:

- failed or obsolete exploratory artifacts
- pre-fix bug reproductions
- unsuccessful physics-only `Wave1d-C` sweeps
- transient `*_summary.json` files written during development
