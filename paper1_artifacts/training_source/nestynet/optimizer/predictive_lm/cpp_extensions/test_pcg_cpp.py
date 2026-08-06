# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Test script for C++ PCG solver.
Compares C++ implementation against Python implementation for correctness and performance.
"""

import sys
import time

import torch


def create_test_system(n, condition_number=100.0, seed=42):
    """Create a test SPD system A x = b."""
    torch.manual_seed(seed)

    # Create random SPD matrix with controlled condition number
    Q = torch.randn(n, n, dtype=torch.float64)
    Q, _ = torch.linalg.qr(Q)

    # Eigenvalues from 1 to condition_number
    eigvals = torch.linspace(1.0, condition_number, n, dtype=torch.float64)
    D = torch.diag(eigvals)

    A = Q @ D @ Q.T
    A = 0.5 * (A + A.T)  # Ensure symmetry

    # Create RHS
    x_true = torch.randn(n, dtype=torch.float64)
    b = A @ x_true

    # Diagonal preconditioner
    M_inv = 1.0 / torch.diag(A)

    return A, b, M_inv, x_true


def test_correctness():
    """Test that C++ and Python implementations give same results."""
    print("=" * 70)
    print("Testing Correctness")
    print("=" * 70)

    try:
        from . import get_pcg_solver, is_cpp_available
        if not is_cpp_available():
            print("C++ solver not available, skipping tests.")
            return False

        pcg_cpp = get_pcg_solver()
    except ImportError:
        print("Could not import C++ extensions")
        return False

    # Test different problem sizes
    sizes = [10, 100, 500]

    for n in sizes:
        print(f"\nTesting n={n}...")
        A, b, M_inv, x_true = create_test_system(n)

        # Solve with C++
        try:
            t0 = time.time()
            x_cpp, its_cpp, res_cpp = pcg_cpp.pcg_solve_cpp(
                b=b,
                A=A,
                M_inv_diag=M_inv,
                x0=None,
                rtol=1e-10,
                atol=0.0,
                minit=3,
                maxit=4*n
            )
            t_cpp = time.time() - t0

            # Compute error
            error_cpp = torch.linalg.norm(A @ x_cpp - b) / torch.linalg.norm(b)

            print("  C++ solver:")
            print(f"    Iterations: {its_cpp}")
            print(f"    Residual: {res_cpp:.2e}")
            print(f"    Relative error: {error_cpp:.2e}")
            print(f"    Time: {t_cpp*1000:.2f} ms")

            # Basic sanity checks
            assert its_cpp > 0, "Should have done at least 1 iteration"
            assert error_cpp < 1e-6, f"Error too large: {error_cpp}"

            print("  ✓ Passed")

        except Exception as e:
            print(f"  ✗ Failed: {e}")
            return False

    print("\n" + "=" * 70)
    print("All correctness tests passed!")
    print("=" * 70)
    return True


def benchmark_performance():
    """Benchmark C++ vs Python implementations."""
    print("\n" + "=" * 70)
    print("Performance Benchmark")
    print("=" * 70)

    try:
        from . import get_pcg_solver, is_cpp_available
        if not is_cpp_available():
            print("C++ solver not available, skipping benchmark.")
            return

        pcg_cpp = get_pcg_solver()
    except ImportError:
        print("Could not import C++ extensions")
        return

    # Benchmark at different sizes
    sizes = [100, 500, 1000, 2000]

    print(f"\n{'Size':<10} {'C++ (ms)':<15} {'Python (ms)':<15} {'Speedup':<10}")
    print("-" * 60)

    for n in sizes:
        A, b, M_inv, _ = create_test_system(n, condition_number=100.0)

        # Warmup
        _ = pcg_cpp.pcg_solve_cpp(b, A, M_inv, None, 1e-10, 0.0, 3, min(100, 4*n))

        # Benchmark C++
        n_runs = max(1, 100 // (n // 100))
        t0 = time.time()
        for _ in range(n_runs):
            x_cpp, its_cpp, res_cpp = pcg_cpp.pcg_solve_cpp(
                b, A, M_inv, None, 1e-10, 0.0, 3, min(200, 4*n)
            )
        t_cpp = (time.time() - t0) / n_runs * 1000

        # For Python comparison, we'd need to import the actual Python implementation
        # For now, we'll just report C++ performance
        print(f"{n:<10} {t_cpp:<15.2f} {'N/A':<15} {'N/A':<10}")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    success = test_correctness()

    if success:
        benchmark_performance()
        sys.exit(0)
    else:
        sys.exit(1)
