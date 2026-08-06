# Quick start: C++ PCG solver

This is the short operational guide to the optional C++ preconditioned
conjugate gradient solver.  `README.md` in this directory describes the
implementation itself.

## Installation

The extension is compiled just-in-time on first import, so a normal editable
install is enough:

```bash
pip install -e .
```

A working C++ toolchain and `ninja` are required.  On success, importing
NestyNet reports the compiled solver:

```python
import nestynet
# [NestyNet] C++ PCG solver compiled and loaded successfully.
```

If compilation fails, the optimizer falls back to the Python implementation
and continues to run.

## Precision handling

The C++ code reads the tensor dtype and dispatches to the matching template,
so a `torch.float64` workload is solved in native `double` throughout:

| Input tensors | C++ type | Arithmetic |
|---|---|---|
| `torch.float64` | `double` | 64-bit |
| `torch.float32` | `float` | 32-bit |
| `torch.float16` | `float` | upcast to 32-bit for stability |

NestyNet defaults to `torch.float64`, which is the intended configuration for
scientific accuracy.

## Verification

```python
from nestynet.optimizer.predictive_lm.cpp_extensions import is_cpp_available

if is_cpp_available():
    print("C++ PCG available")
else:
    print("Using the Python PCG implementation")
```

## When the C++ path is used

Enabled automatically for:

- explicit matrix mode (`A` supplied)
- matrix-free mode (`matvec` callable)
- diagonal preconditioner (1-D tensor)
- standard PCG

Falls back to Python for:

- SPLA/Woodbury preconditioner (`spla_enable=True`)
- block preconditioner (`enable_block_precond=True`)
- flexible PCG

To use the C++ path in matrix-free mode, set `spla_enable=False`.

## Disabling

```python
optimizer.use_cpp_pcg = False
```

## Performance

The extension is intended for large problems, where the reported speedup over
the Python solver is roughly 2-5x for `n > 10,000`.  The actual figure depends
on problem size, preconditioner, and iteration count, and should be measured
per problem rather than assumed.  See `bench/` for the benchmark harnesses.

## Troubleshooting

**Compilation failed.**

- macOS: `xcode-select --install`
- Linux: `sudo apt-get install build-essential`
- Windows: install the Visual Studio Build Tools

**The C++ path is not being taken.** Check that the solve is in explicit
matrix mode, and that neither SPLA nor the block preconditioner is enabled.

**Small numerical differences from the Python path.** Differences at the level
of `1e-12` are expected and are not significant for the optimizer.
