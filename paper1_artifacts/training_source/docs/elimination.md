# Schur elimination of structured variable blocks

## Why this package exists

NestyNet profiles variables out of a Gauss-Newton step in four places. All four
compute the same object,

```
S = H_kk - H_kz (H_zz)^-1 H_zk
```

but they fall into **two families that must not be merged**. See
[The boundary](#the-boundary) below; it is the most important thing on this
page.

| Where | Eliminated block | Family |
|---|---|---|
| `gauss_newton_ops.SchurJTJ` | linear substructure (VarPro) | solver elimination |
| `predictive_lm.hard_schur` | adaptively selected hard coordinates | solver elimination |
| `optimizer.errors_in_variables` | per-datum latent inputs | statistical marginalization |
| `elimination.GroupNuisanceBlock` | per-group nuisance parameters | statistical marginalization |

This package covers the **second family only**. It states that contract once
(`protocol`), writes the reduced operator once (`reduced`), and supplies the
two block-diagonal implementations that did not previously exist: per-datum
latent inputs and per-group nuisance parameters.

## The boundary

The two families share an algebraic identity and nothing else.

**Solver eliminations** eliminate to condition the solve. The eliminated
variables are *parameters of interest*: `SchurJTJ.recover_full_step` and
`HardSchurOperatorContext.harmonic_lift` exist precisely to put them back into
the parameter vector, and their uncertainty is reported.

**Statistical marginalizations** eliminate variables nobody wants. Latent
inputs and group nuisances never rejoin the parameter vector, and the reduced
curvature `H~` *is* the curvature to report.

A shared contract was considered and rejected. It is technically achievable:
both families reduce to five primitives (`apply_hkk`, `cross_matvec`,
`cross_rmatvec`, `apply_inverse`, `block_rhs`), with this package's row-coupled
form as a specialization. It was rejected because a shared type makes it
natural to hand a `SchurJTJ` to `SisterModel`, and that would be wrong in a
specific way: treating VarPro's linear coefficients as *known* rather than
*fitted* understates every derived uncertainty, by exactly the mechanism
`from_errors_in_variables_fit` exists to fix. Same algebra, opposite
correctness, and no type error to catch it.

The cost of this decision is that the reduced-operator formula is written
twice. That was judged cheaper than a hazard with no compile-time signal.

If you are here to unify them: the reason not to is the paragraph above, not
that nobody thought of it.

## The contract

`protocol.EliminableBlock` expresses a block through four primitives rather
than explicit `H_kz` / `H_zz` matrices, because none of the interesting cases
wants to materialise those.

| Primitive | Meaning | Shape |
|---|---|---|
| `project_rows(u)` | row space to block coordinates, i.e. `H_zk` with weights | `[B] -> [G, k]` |
| `apply_inverse(w)` | apply `(H_zz)^-1`; the only piece that must be cheap | `[G, k] -> [G, k]` |
| `expand_groups(s)` | block coordinates back to row space | `[G, k] -> [B]` |
| `block_rhs(r0)` | the block's own gradient including its penalty | `[B] -> [G, k]` |

Implementations must satisfy the interface **without inheriting from it**.
`Protocol` method bodies are `...`, so inheriting yields `None` from any stub
left unoverridden. `_protocols.JTJOperator` carries the same warning.

## The reduced operator

`reduced.ReducedOperator` takes a block plus the retained-coordinate Jacobian
as a matrix-free `(jvp, vjp)` pair and provides everything downstream:

```
S v      = J^T W_eff J v
g_tilde  = J^T (W_eff r0 + w * expand(H_zz^-1 Lambda z))
dz       = H_zz^-1 (g_z - H_zk dtheta)
```

It satisfies the structural interface of `JTJOperator` (`shape`, `has_dense`,
`matvec`, `matmat`, `diag`) so existing solver machinery can consume it, again
without inheriting the protocol.

`pcg_solve` is the standalone Jacobi-preconditioned CG used with it.
`predictive_lm.linalg` has a PCG, but it is a bound method of the solver class
and cannot be reused without constructing that solver.

## Block-diagonal blocks

`blockdiag.BlockDiagonalBlock` covers both new cases. Per-group nuisances are
the general case; per-datum latent inputs are the special case where every
group owns exactly one row.

- `LatentInputBlock` -- errors-in-variables. `k` is the input dimension.
- `GroupNuisanceBlock` -- zero points, per-night calibration, per-experiment
  constants. `k` is the nuisance dimension, `G` the number of groups.

Cost is `O(G k^3)` to factor and `O(G k^2)` per application, so for latent
inputs elimination is linear in the number of observations.

### The numerical point

When a group owns one row the reduced weighting is diagonal and can be written
two ways:

```
naive:     w_eff = w * (1 - leverage)          (leverage -> 1 cancels)
Woodbury:  w_eff = w / (1 + w * jz Sigma jz^T) (a ratio of positive terms)
```

They are algebraically identical by a rank-one Sherman-Morrison step. The naive
form loses precision exactly when the eliminated coordinates absorb most of a
row's residual freedom, which is the large-input-error regime this machinery
exists to serve. In the package's test fixture the naive form produces negative
reduced weights on 32 of 60 rows, making the Gauss-Newton operator indefinite;
the Woodbury form stays positive throughout. `LatentInputBlock` uses the
Woodbury form whenever the caller supplies the prior covariance, which it
always does.

With multi-row groups the reduced weighting genuinely couples the rows of a
group, so no weight vector exists. `has_diagonal_reduced_weight` reports this,
and `ReducedOperator.has_dense` is then `False` rather than silently returning
a wrong matrix.

## Use from the ODR fitter

`fit_errors_in_variables` now builds a `LatentInputBlock` each iteration and
drives it through `ReducedOperator`. Two routes share that contract:

- `linear_solver="dense"` (the default) forms the reduced normal matrix, as
  before. Behaviour for existing callers is unchanged.
- `linear_solver="matrix_free"` applies the reduced operator through the
  provider's analytic JVP/VJP with PCG and never materialises anything `P x P`.
- `linear_solver="auto"` picks by parameter count against `dense_threshold`.

The matrix-free route is opt-in because its damping metric is a Hutchinson
diagonal estimate rather than the exact diagonal, which changes the
Levenberg-Marquardt path (not the stationary point it seeks).

## Coherent joint (x, y) bootstrap

`bootstrap_errors_in_variables` perturbs inputs and targets from the declared
joint measurement model, refits a private model copy per draw, and returns
parameters, latent corrections, corrected inputs and predictions that all
belong to the same realisation.

Draws are **measurement repetitions, not independent observations**. Averaging
them within an experimental unit is meaningful; counting them as extra units is
not, and `EIVBootstrapResult.metadata` records this explicitly.

## A standing constraint

`Sigma_x` must be declared from outside the fit. It is the only term stopping
the model from driving the residual to zero by sliding every observation onto
the curve. Estimating it from the residuals would collapse the method, so no
code path here derives it from data.

## Status and next steps

Implemented: the contract, the reduced operator, the two block-diagonal
blocks, the ODR rewiring, and the coherent bootstrap.

Considered and closed:

1. Adapters presenting `SchurJTJ` and `HardSchurOperatorContext` under this
   package's contract. **Rejected**; see [The boundary](#the-boundary).
2. Routing the existing solver paths through a shared wrapper. Moot given (1),
   and it would in any case have to contend with `isinstance(base, SchurJTJ)`
   in `linalg.py`, which the solver uses to find the instance for full-step
   recovery.

## The sister after an errors-in-variables fit

`SisterModel.from_errors_in_variables_fit` builds the sister from the reduced
curvature. Because `Curvature` is Jacobian-based (`H = J^T J + P`) and the
latent-input reduction is exactly a reweighting, no change to `Curvature` or to
the sister internals was needed:

```
w_eff = 1 / (sigma_y^2 + grad_x f Sigma_x grad_x f^T)
J~    = sqrt(w_eff) * J        evaluated at the corrected inputs x + delta_x
J~^T J~ = H~                   the same Schur complement the fit used
```

A test asserts that identity directly against `ReducedOperator.dense()`
rebuilt at the converged fit, so the sister and the fit cannot drift apart.

**Why this is a correctness fix.** `w_eff / w = 1 / (1 + w q) <= 1`, so a
sister built from the fixed-abscissa curvature always has weights that are too
large, a curvature that is too large, and uncertainties that are too small. In
the test fixture (`sigma_y = 0.05`, `sigma_x = 0.25`) the fixed-abscissa sister
is a median factor 2.5 and up to 9.2 too narrow.

**Query-point input error is separate.** `SisterModel.input_error_variance`
returns `grad_x f Sigma_x grad_x f^T` at *new* query points, to be added in
quadrature by the caller. It is deliberately not folded into the sister's own
bands: those answer "given these data, what is the function", whereas the query
term answers "what will I measure at a new, itself-uncertain abscissa". Folding
them together would inflate every curve band by an amount depending on a
query-point error model the sister was never told about.
