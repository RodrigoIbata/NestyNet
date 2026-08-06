# C++ Extensions for NestyNet Optimizer

This directory contains C++ extensions for performance-critical operations in the Predictive Levenberg-Marquardt optimizer.

## PCG Solver

The `pcg_solver.cpp` implements a highly optimized Preconditioned Conjugate Gradient solver in C++ for improved performance on large-scale problems.

### Features

- **Optimized for speed**: Uses efficient C++ linear algebra with compiler optimizations (-O3, -march=native, -ffast-math)
- **Automatic fallback**: If compilation fails, automatically falls back to Python implementation
- **JIT compilation**: Compiled on-the-fly when first imported
- **Compatible interface**: Drop-in replacement for the Python `_pcg_solve` function

### Compilation

The C++ extension is automatically compiled when you first import NestyNet:

```python
import nestynet
```

If you see a message like:
```
[NestyNet] C++ PCG solver compiled and loaded successfully.
```

Then the C++ version is being used.

### Manual Compilation

To manually compile the extension:

```bash
cd nestynet/optimizer/predictive_lm/cpp_extensions
python setup.py install
```

### Performance

Expected speedup on large problems (n > 10,000):
- **2-5x faster** on CPU for explicit matrix mode
- Reduces overhead from Python interpreter
- Better cache utilization from native code

### Requirements

- C++14 compatible compiler (gcc, clang, or MSVC)
- PyTorch >= 2.6 with C++ extensions support
- On Windows: Visual Studio 2019 or later
- On Linux/macOS: gcc >= 5.0 or clang >= 3.8

### Troubleshooting

If compilation fails:
- Check that you have a C++ compiler installed
- On Windows, ensure Visual Studio C++ build tools are installed
- On Linux, install: `sudo apt-get install build-essential`
- On macOS, install Xcode command line tools: `xcode-select --install`

The optimizer will automatically fall back to the Python implementation if compilation fails.

### Implementation Notes

The C++ version implements the same algorithm as the Python `_pcg_solve` but with optimizations:

1. **Reduced memory allocations**: Reuses buffers where possible
2. **Inlined operations**: Critical inner loops are inlined
3. **Native precision**: Uses native double-precision arithmetic
4. **Optimized linear algebra**: Leverages PyTorch's ATen C++ API

Currently the C++ version only supports explicit matrix mode. Matrix-free and flexible PCG modes still use the Python implementation.
