# Canonical Initialisation

Canonical initialisation is a **deterministic, data-driven** method for setting
the parameters of a segmented softplus network *before* Levenberg-Marquardt
training begins.  Instead of starting from random weights, each segment is
placed so that its gate region covers a portion of the data distribution and its
amplitude fits the current residual.

## Why it helps

| Property | Random init | Canonical init |
|----------|-------------|----------------|
| **Starting MSE** | high (random output) | low (affine fit + residual boosting) |
| **K-direction overlap** | arbitrary | orthogonalised, low cosine similarity |
| **Gate participation ratio** | high | low (exclusive activations) |
| **Jacobian conditioning** | poor | well-conditioned from the first LM step |
| **Convergence** | many epochs | fewer epochs to same accuracy |

## Three API levels

Canonical init is built from three composable primitives, from lowest to highest
level:

### 1. `canonical_init_affine_ls(x, y)`

Embeds an **exact affine function** `y = X @ beta + intercept` into a softplus
network using the identity `softplus(z) - softplus(-z) = z`.  This gives the
best possible linear fit with zero approximation error.

```python
model.base_model.canonical_init_affine_ls(
    x, y,
    segments=[0],           # which segment(s) to use
    include_intercept=True, # fit intercept via a constant unit
    ridge=1e-8,             # regularisation for ill-conditioned X^T X
)
```

### 2. `canonical_init_segment_from_residual(seg_idx, x, residual)`

Initialises **one segment** to fit the current residual (greedy boosting).
Solves `X @ k ~ r` for the K-direction, orthogonalises against earlier
segments, and places bias knots at data quantiles.

```python
with torch.no_grad():
    residual = y - model(x)
model.base_model.canonical_init_segment_from_residual(
    seg_idx=1, x=x, r=residual,
    orthogonalize=True,     # Gram-Schmidt against earlier segments
    bias_mode="quantile",   # place knots at data quantiles
)
```

### 3. `canonical_init_greedy(x, y)`

One-call pipeline: applies `canonical_init_affine_ls` for segment 0 (if
`affine_first=True`), then iterates `canonical_init_segment_from_residual`
for the remaining segments.

```python
info = model.base_model.canonical_init_greedy(
    x, y,
    segments=list(range(num_segments)),
    affine_first=True,
    orthogonalize=True,
    collect_metrics=True,   # returns per-segment diagnostics
)
```

## Progressive training with segment introduction

For the best results, combine canonical init with **progressive segment
addition**: start with 1 segment, train it, add a second segment initialised
from the residual, train both, and so on.

```python
base = model.base_model
base.enable_segment_introduction(True, reset_state=True, zero_all=True)

for n in range(1, num_segments + 1):
    active = torch.arange(n, device=device)
    base.set_active_segments(active)

    if n == 1:
        base.canonical_init_affine_ls(x, y, segments=[0], update_seed=True)
    else:
        with torch.no_grad():
            residual = y - model(x)
        base.canonical_init_segment_from_residual(
            n - 1, x, residual, update_seed=True
        )

    # train all active segments with LM ...
```

## Running the demo

```bash
python canonical_init_demo.py          # prints a comparison table
python canonical_init_demo.py --plot   # also shows a matplotlib figure
```

The demo compares random init, one-shot greedy init, and progressive canonical
init on a synthetic 1-D target (`sin(2x) + 0.3 x^2`).

## Tests

The full test suite for canonical initialisation lives in `tests/canonical_init/`:

```bash
pytest tests/canonical_init/ -v                # all tests
pytest tests/canonical_init/ -v -m "not slow"  # skip tests needing external data
```
