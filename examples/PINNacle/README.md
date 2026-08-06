# PINNacle

This directory contains NestyNet reproductions and experiments for the
PINNacle PDE benchmark suite.

For the paper, the important current exact-fidelity wins are:

- `PNd`
- `HNd`

The small curated artifact set for those claims lives in
[`paper_results/`](./paper_results).

Most useful files:

- `poisson_nd.py`
  Exact-fidelity `PNd` reproduction.
- `heat_nd.py`
  Exact-fidelity `HNd` reproduction.
- `official_heatnd_repro.py`
  Thin wrapper around the official PINNacle `HeatND` baseline code.
- `run_benchmark.py`
  Unified fixed-budget benchmark harness.
- `run_polish_protocol.py`
  Asymptotic `Adam-continue` vs `Adam->LM` study.
- `run_poisson2d_c_physics_screen.py`
  Reference-blind Poisson2d-C strong/Dirichlet screening runner with an
  independent confirmation monitor and opt-in `diagnose` or
  `harmonic_on_conflict` cone modes.  The cone ablation failed its seed-42
  physics gate and remains disabled by default.
- `run_poisson2d_c_soft_cone_screen.py`
  Paired reference-blind soft-boundary runner with separate PDE, outer-BC,
  and inner-BC means.  It compares ordinary LM diagnostics with full
  `harmonic_on_violation` intervention under a predeclared two-monitor gate.
  The full intervention failed the seed-42 gate, so cross-seed and FEM stages
  were not run.
- `poisson2d_c_oracle.py` / `certify_poisson2d_c_oracle.py`
  Boundary-derived harmonic MFS oracle, source-clearance/conditioning report,
  source-count and offset convergence, and a sampled maximum-principle
  certificate.  No official solution values enter the certification.
- `run_poisson2d_c_supervised_capacity.py`
  Pure MFS-trained raw-model reachability check.  Its default path uses
  independent training/validation/test coordinates and reveals the official
  mesh only after selection and frozen testing.  The seed-42 24-segment result
  is `0.007207` on the untouched area-uniform oracle test and `0.01428` on the
  subsequently revealed FEM nodes; this is not a PINN benchmark result or an
  official-protocol match.
- `poisson2d_c_oracle_reachability_seed42.json`
  Compact auditable result and oracle-certificate record for that clean run.
- `summarize_poisson2d_c_oracle_reachability.py` /
  `poisson2d_c_oracle_reachability_s24_5seed.json`
  Validated five-seed aggregate.  The untouched area-uniform mean is
  `0.007932 +/- 0.001307` with four of five seeds below `0.0094`; the
  subsequently revealed FEM-node mean is `0.01487 +/- 0.002063`, with no
  official-protocol matches.
- `oracle_reachability_registry.py` / `run_oracle_reachability.py`
  Leakage-separated analytic-oracle value, first-order Sobolev, and
  second-order Sobolev reachability for PNd, HNd, Wave1d-C, Heat2d-MS, and
  Wave2d-MS, PInv, and Burgers1d.
  Heat2d-MS also supports a generic Fourier coordinate map and a strictly
  post-selection reveal of the official COMSOL table.  These are supervised
  representation/optimizer diagnostics, not PINN results.
- `summarize_oracle_reachability.py`
  Validates and aggregates like-for-like reachability runs across sampling
  seeds.
- `oracle_reachability_wave1d_c_value_s24_5seed.json`
  Curated five-seed analytic value-reachability aggregate.
- `oracle_reachability_wave1d_c_sobolev2_warm_s24_5seed.json`
  Curated five-seed warm-start Sobolev diagnostic aggregate; retained to
  document the remaining operator-reachability gap.
- `oracle_reachability_heat2d_ms_fourier_s16w2_5seed.json`
  Curated five-seed Heat2d-MS aggregate.  All five analytic-test and
  post-reveal official-node scores clear the named `0.0173` target.
- `oracle_reachability_wave2d_ms_fourier_s24w3_5seed.json`
  Curated five-seed Wave2d-MS aggregate.  All five untouched analytic-test
  scores clear the named `0.982` target.  The official reference and the PDE
  carry a sign inconsistency, which the artifact records.
- `oracle_reachability_pinv_raw_s16w2_5seed.json`
  Curated five-seed joint state/coefficient PInv aggregate, with separate
  channel errors and the official source-term inconsistency recorded.
- `oracle_reachability_burgers1d_raw_s24w3_5seed.json`
  Curated five-seed independent Cole--Hopf population result plus strictly
  post-selection official COMSOL-node audit.
- `run_reference_table_reachability.py`
  Predeclared held-out spatial/time-block fitting for cases that currently
  have only a supplied numerical reference.  These runs are labelled as table
  fits, not independent-oracle experiments or PINN solves.
- `reference_reachability_heat2d_vc_fourier_s16w2_5seed.json`
  Five-seed strict-block Heat2d-VC aggregate; all seeds clear `0.212`.
- `reference_reachability_ks_fourier_s16w2_5seed.json`
  Five-seed strict-block KS aggregate; all seeds clear `0.957`.
- `oracle_reachability_hinv_raw_s16w2_5seed.json`
  Five-seed analytic joint state/coefficient HInv aggregate; all seeds clear
  `0.0509`.
- `reference_reachability_poisson2d_cg_fourier_s16w2_n2048_5seed.json`
  Five-seed Poisson2d-CG held-out irregular-node aggregate; all seeds clear
  `0.0143` using genuinely seed-varying 2,048-node training subsets.
- `reference_reachability_poisson2d_ms_raw_s24w3_5seed.json`
  Five-seed Poisson2d-MS held-out-node aggregate; all seeds clear `0.590`
  without a coordinate map.
- `reference_reachability_heat2d_cg_fourier_interp_s16w2_5seed.json`
  Five-seed Heat2d-CG held-out space-time interpolation aggregate; all seeds
  clear `0.0239`.  The unseen-endpoint extrapolation control failed and is not
  claimed.
- `burgers2d_reachability_diagnostics.json`
  Compact record of the single- and dual-layer Burgers2d screens, including
  the failed strict protocols and the retained pointwise-table qualification.
- `reference_reachability_burgers2d_dual_fourier4_h24_s4w6_n16384_5seed.json`
  Five-seed dual-layer Burgers2d aggregate.  All seeds clear the combined
  `0.260` target; separate channel errors expose the weaker `u` reconstruction.
- `reference_reachability_poisson3d_cg_raw_s24w3_5seed.json`
  Five-seed Poisson3d-CG held-out-node aggregate; all seeds clear `0.102` with
  a raw 360-parameter model.
- `reference_reachability_wave2d_cg_raw_s24w3_5seed.json`
  Five-seed strict spatial/time-block Wave2d-CG aggregate; all seeds clear
  `0.794`.
- `reference_reachability_ns2d_c_raw_s32w3_n6144_5seed.json`
  Five-seed joint `u,v,p` NS2d-C aggregate with separate channel errors; all
  seeds clear the combined `0.0360` target.
- `reference_reachability_ns2d_cg_raw_s32w3_5seed.json`
  Five-seed joint `u,v,p` NS2d-CG aggregate with separate channel errors; all
  seeds clear `0.0824`.
- `reference_reachability_heat2d_lt_fourier_s16w2_5seed.json`
  Five-seed strict-block Heat2d-LT aggregate over `t=0..100`; all seeds clear
  the rounded `0.999` comparison scale with mean error about `0.127`.
- `reference_reachability_ns2d_lt_raw_point_s32w3_5seed.json`
  Five-seed NS2d-LT pointwise table-interpolation aggregate.  All seeds clear
  the rounded combined `0.970` scale, but strict-node controls and the two
  velocity-channel errors are retained as explicit limitations.
- `reference_reachability_gs_fourier_strict_s16w2_5seed.json`
  Five-seed strict spatial/time-block Gray--Scott aggregate; all seeds clear
  `0.0799` in the combined norm.  The artifact also exposes the substantially
  weaker relative error of the smaller-amplitude `v` channel.
- `benchmark_registry.py`
  Case registry for the unified benchmark harness.
- `polish_registry.py`
  Case registry for the polish protocol.
- `RESULT_SCHEMA.md`
  Aggregate harness output format.

Notes:

- The other case scripts remain as ongoing coverage and engineering work, not
  as paper-grade benchmark claims.
- Top-level `*_summary.json` files are transient run outputs and are not part
  of the curated paper artifact set.
- The curated `PNd`/`HNd` evidence bundle is kept under `paper_results/`, while
  the 22 supervised reachability aggregates covering 20 cases live beside the
  public runners, registries, and result-format documentation.  The directory
  does not need to double as a scratch run cache.
