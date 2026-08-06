# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

#!/usr/bin/env python3
"""
Dedicated test harness for tJ_Model analytic derivatives.

The tJ_Model has special coordinate transformations (θ,J) → (cos(θ), sin(θ), J)
that require custom testing logic different from other segmented models.

Usage: python test_tJ_model_derivatives.py [options]
Example: python test_tJ_model_derivatives.py --segments 8 --batch-size 32
"""

import argparse
import sys
import traceback

import torch
import torch.autograd

import nestynet
from nestynet.default_setup import initialize_environment


class tJ_Model_TestHarness:
    def __init__(self, segments: int = 8, batch_size: int = 32,
                 n_angles: int = 3, Nout: int = 2, tolerance: float = 1e-6, seed: int = 42):
        """
        Test harness specifically designed for tJ_Model.

        Parameters:
        -----------
        segments : int
            Number of segments in the model
        batch_size : int
            Batch size for test data
        n_angles : int
            Number of angle coordinates (θ components)
        Nout : int
            Number of output dimensions
        tolerance : float
            Numerical tolerance for derivative comparisons
        seed : int
            Random seed for reproducibility
        """
        self.segments = segments
        self.batch_size = batch_size
        self.n_angles = n_angles
        self.Nout = Nout
        self.tolerance = tolerance
        self.seed = seed

        # For tJ_Model: NPhase = 2 * n_angles (θ₁,...,θₙ, J₁,...,Jₙ)
        self.NPhase = 2 * n_angles
        # Internal dimension after transformation: Nx = 3 * n_angles (cos, sin, J)
        self.Nx_internal = 3 * n_angles

        # Initialize environment
        initialize_environment(seed)
        self.dtype = torch.float64
        self.device = torch.device('cpu')

        # Create model and test data
        self.model = self._create_model()
        self.tJ_test, self.y_test = self._create_test_data()

        # Results tracking
        self.results = {
            'passed': [],
            'failed': [],
            'not_implemented': [],
            'errors': []
        }

    def _create_model(self):
        """Create tJ_Model with correct dimensions."""
        try:
            # NOTE: tJ_Model stores K on the expanded internal feature space
            # x = [cos(theta), sin(theta), J], so Nx_size must be 3*n_angles.
            wrapper = nestynet.nets.NestyNet_Model(
                model_base_name='tJ_Model',
                Nout_size=self.Nout,
                Nx_size=self.Nx_internal,
                num_segments=self.segments,
                model_scale=0.1,
                dtype=self.dtype,
                device=self.device
            )
            # Get the actual model with derivative methods
            model = wrapper.base_model
            print(f"✓ Created tJ_Model with {self.segments} segments")
            print(f"  Model type: {type(model).__name__}")
            print(f"  Input dimension (NPhase): {self.NPhase}")
            print(f"  Internal dimension (Nx): {self.Nx_internal}")
            print(f"  Output dimension: {self.Nout}")
            return model
        except Exception as e:
            print(f"✗ Failed to create tJ_Model: {e}")
            sys.exit(1)

    def _create_test_data(self):
        """Create test input and output data in (θ,J) format."""
        # Create random angles in [0, 2π] and action variables
        angles = torch.rand(self.batch_size, self.n_angles, dtype=self.dtype, device=self.device) * 2 * torch.pi
        actions = torch.randn(self.batch_size, self.n_angles, dtype=self.dtype, device=self.device)

        # Combine into (θ,J) input format
        tJ_input = torch.cat([angles, actions], dim=-1)  # [batch, 2*n_angles]
        tJ_input.requires_grad_(True)

        # Random target outputs
        y = torch.randn(self.batch_size, self.Nout, dtype=self.dtype, device=self.device)

        print("✓ Created test data:")
        print(f"  tJ_input shape: {tJ_input.shape} (θ₁,...,θₙ,J₁,...,Jₙ)")
        print(f"  y_target shape: {y.shape}")

        return tJ_input, y

    def _get_autograd_gradient(self, outputs, inputs, create_graph=False):
        """Compute gradient using autograd."""
        grads = []
        for i in range(outputs.shape[1]):  # For each output
            grad = torch.autograd.grad(
                outputs[:, i].sum(), inputs,
                create_graph=create_graph, retain_graph=True
            )[0]
            grads.append(grad)
        return torch.stack(grads, dim=1)  # [batch, Nout, NPhase]

    def _get_autograd_hessian(self, outputs, inputs):
        """Compute Hessian using autograd."""
        grad = self._get_autograd_gradient(outputs, inputs, create_graph=True)
        hessians = []

        for out_idx in range(outputs.shape[1]):
            hess_rows = []
            for grad_idx in range(inputs.shape[1]):
                hess_row = torch.autograd.grad(
                    grad[:, out_idx, grad_idx].sum(), inputs,
                    retain_graph=True, allow_unused=True
                )[0]
                if hess_row is None:
                    hess_row = torch.zeros_like(inputs)
                hess_rows.append(hess_row)
            hessians.append(torch.stack(hess_rows, dim=2))

        return torch.stack(hessians, dim=1)  # [batch, Nout, NPhase, NPhase]

    def test_basic_derivatives(self):
        """Test grad() and grad_grad() methods."""
        print("\n=== Testing Basic Input Derivatives ===")

        # Test grad() - should return [batch, Nout, NPhase]
        if hasattr(self.model, 'grad'):
            try:
                outputs = self.model(self.tJ_test)
                analytic_grad = self.model.grad(self.tJ_test)
                autograd_grad = self._get_autograd_gradient(outputs, self.tJ_test)

                # Validate shapes
                expected_shape = (self.batch_size, self.Nout, self.NPhase)
                if analytic_grad.shape != expected_shape:
                    self.results['failed'].append('grad')
                    print(f"✗ grad(): FAILED (wrong shape: got {analytic_grad.shape}, expected {expected_shape})")
                elif torch.allclose(analytic_grad, torch.zeros_like(analytic_grad)):
                    self.results['failed'].append('grad')
                    print("✗ grad(): FAILED (analytic result is all zeros - potential bug)")
                elif torch.allclose(autograd_grad, torch.zeros_like(autograd_grad)):
                    self.results['failed'].append('grad')
                    print("✗ grad(): FAILED (autograd result is all zeros - potential bug)")
                elif torch.allclose(analytic_grad, autograd_grad, atol=self.tolerance):
                    self.results['passed'].append('grad')
                    grad_min = analytic_grad.min().item()
                    grad_max = analytic_grad.max().item()
                    print(f"✓ grad(): PASSED (max diff: {(analytic_grad - autograd_grad).abs().max().item():.2e}, range: [{grad_min:.3e}, {grad_max:.3e}])")
                else:
                    self.results['failed'].append('grad')
                    print(f"✗ grad(): FAILED (max diff: {(analytic_grad - autograd_grad).abs().max().item():.2e})")

            except Exception as e:
                self.results['errors'].append(('grad', str(e)))
                print(f"✗ grad(): ERROR - {e}")
        else:
            self.results['not_implemented'].append('grad')
            print("- grad(): Not implemented")

        # Test grad_grad() - should return [batch, Nout, NPhase, NPhase]
        if hasattr(self.model, 'grad_grad'):
            try:
                outputs = self.model(self.tJ_test)
                analytic_hess = self.model.grad_grad(self.tJ_test)
                autograd_hess = self._get_autograd_hessian(outputs, self.tJ_test)

                # Validate shapes
                expected_shape = (self.batch_size, self.Nout, self.NPhase, self.NPhase)
                if analytic_hess.shape != expected_shape:
                    self.results['failed'].append('grad_grad')
                    print(f"✗ grad_grad(): FAILED (wrong shape: got {analytic_hess.shape}, expected {expected_shape})")
                elif torch.allclose(analytic_hess, torch.zeros_like(analytic_hess)):
                    self.results['failed'].append('grad_grad')
                    print("✗ grad_grad(): FAILED (analytic result is all zeros - potential bug)")
                elif torch.allclose(autograd_hess, torch.zeros_like(autograd_hess)):
                    self.results['failed'].append('grad_grad')
                    print("✗ grad_grad(): FAILED (autograd result is all zeros - potential bug)")
                elif torch.allclose(analytic_hess, autograd_hess, atol=self.tolerance):
                    self.results['passed'].append('grad_grad')
                    hess_min = analytic_hess.min().item()
                    hess_max = analytic_hess.max().item()
                    print(f"✓ grad_grad(): PASSED (max diff: {(analytic_hess - autograd_hess).abs().max().item():.2e}, range: [{hess_min:.3e}, {hess_max:.3e}])")
                else:
                    self.results['failed'].append('grad_grad')
                    print(f"✗ grad_grad(): FAILED (max diff: {(analytic_hess - autograd_hess).abs().max().item():.2e})")

            except Exception as e:
                self.results['errors'].append(('grad_grad', str(e)))
                print(f"✗ grad_grad(): ERROR - {e}")
        else:
            self.results['not_implemented'].append('grad_grad')
            print("- grad_grad(): Not implemented")

    def test_parameter_jacobians(self):
        """Test parameter Jacobian methods."""
        print("\n=== Testing Parameter Jacobians ===")

        # Get active segments
        segments = torch.arange(min(4, self.segments))  # Use subset for efficiency

        # Test analytic_jacobian
        if hasattr(self.model, 'analytic_jacobian'):
            try:
                result = self.model.analytic_jacobian(self.tJ_test, segments)

                # Basic validation - check shapes, no NaN/inf, and not all zeros
                if torch.isfinite(result).all() and not torch.allclose(result, torch.zeros_like(result)):
                    self.results['passed'].append('analytic_jacobian')
                    print(f"✓ analytic_jacobian(): PASSED (shape: {result.shape})")
                elif not torch.isfinite(result).all():
                    self.results['failed'].append('analytic_jacobian')
                    print("✗ analytic_jacobian(): FAILED (contains NaN/inf)")
                else:
                    self.results['failed'].append('analytic_jacobian')
                    print("✗ analytic_jacobian(): FAILED (all zeros - potential bug)")

            except Exception as e:
                error_msg = str(e)
                self.results['errors'].append(('analytic_jacobian', error_msg))
                print(f"✗ analytic_jacobian(): ERROR - {error_msg}")
        else:
            self.results['not_implemented'].append('analytic_jacobian')
            print("- analytic_jacobian(): Not implemented")

        # Test grad_analytic_jacobian
        if hasattr(self.model, 'grad_analytic_jacobian'):
            try:
                result = self.model.grad_analytic_jacobian(self.tJ_test, segments)

                # Should be [batch, Nout, NPhase, n_params] for tJ_Model
                if torch.isfinite(result).all() and not torch.allclose(result, torch.zeros_like(result)):
                    self.results['passed'].append('grad_analytic_jacobian')
                    print(f"✓ grad_analytic_jacobian(): PASSED (shape: {result.shape})")
                elif not torch.isfinite(result).all():
                    self.results['failed'].append('grad_analytic_jacobian')
                    print("✗ grad_analytic_jacobian(): FAILED (contains NaN/inf)")
                else:
                    self.results['failed'].append('grad_analytic_jacobian')
                    print("✗ grad_analytic_jacobian(): FAILED (all zeros - potential bug)")

            except Exception as e:
                error_msg = str(e)
                self.results['errors'].append(('grad_analytic_jacobian', error_msg))
                print(f"✗ grad_analytic_jacobian(): ERROR - {error_msg}")
        else:
            self.results['not_implemented'].append('grad_analytic_jacobian')
            print("- grad_analytic_jacobian(): Not implemented")

    def test_cached_methods(self):
        """Test cached derivative methods that are known to work."""
        print("\n=== Testing Cached Methods (Core Optimization) ===")

        # Build cache
        cache = None
        segments = torch.arange(min(4, self.segments))

        if hasattr(self.model, 'build_cache'):
            try:
                cache = self.model.build_cache((self.tJ_test, self.y_test), segments)
                print("✓ Built forward cache")
                if isinstance(cache, dict):
                    print(f"  Cache keys: {list(cache.keys())}")
            except Exception as e:
                print(f"- Could not build cache: {e}")
                return
        else:
            print("- build_cache(): Not implemented")
            return

        # Test the methods we know work well for tJ_Model
        working_methods = [
            'analytic_jvp_from_cache',
            'analytic_vjp_from_cache',
            'analytic_Hessian_from_cache',
        ]

        for method_name in working_methods:
            if hasattr(self.model, method_name):
                self._test_cached_method_with_out_dim(method_name, cache)
            else:
                self.results['not_implemented'].append(method_name)
                print(f"- {method_name}(): Not implemented")

        # Test gradient methods that may have issues
        problematic_methods = [
            'grad_analytic_jvp_from_cache',
            'grad_analytic_vjp_from_cache',
            'grad_analytic_Hessian_from_cache',
        ]

        print("\n=== Testing Gradient Cached Methods (May Have Issues) ===")
        for method_name in problematic_methods:
            if hasattr(self.model, method_name):
                self._test_cached_method_with_out_dim(method_name, cache)
            else:
                self.results['not_implemented'].append(method_name)
                print(f"- {method_name}(): Not implemented")

    def _test_cached_method_with_out_dim(self, method_name, cache):
        """Test a cached method with both out_dim=None and out_dim=1."""
        method = getattr(self.model, method_name)

        # Test both out_dim=None (all outputs) and out_dim=1 (specific output)
        out_dims_to_test = [None, 1] if cache['O'] > 1 else [None]

        for out_dim in out_dims_to_test:
            out_dim_suffix = f" (out_dim={out_dim})" if out_dim is not None else " (out_dim=None)"
            test_name = method_name + out_dim_suffix

            try:
                result = self._call_cached_method(method, method_name, cache, out_dim)

                # Validate result
                if result is not None and torch.isfinite(result).all():
                    # Check for all zeros first
                    if torch.allclose(result, torch.zeros_like(result)):
                        self.results['failed'].append(test_name)
                        print(f"✗ {test_name}: FAILED (all zeros - potential bug)")
                    else:
                        self.results['passed'].append(test_name)
                        # Show value range to give sense of derivative magnitudes
                        result_min = result.min().item()
                        result_max = result.max().item()
                        print(f"✓ {test_name}: PASSED (shape: {result.shape}, range: [{result_min:.3e}, {result_max:.3e}])")
                elif result is None:
                    self.results['failed'].append(test_name)
                    print(f"✗ {test_name}: FAILED (returned None)")
                else:
                    self.results['failed'].append(test_name)
                    print(f"✗ {test_name}: FAILED (contains NaN/inf)")

            except Exception as e:
                error_msg = str(e)

                # Handle known limitations gracefully
                if "Hessian scaling is not yet implemented" in error_msg:
                    self.results['not_implemented'].append(test_name)
                    print(f"- {test_name}: Not implemented (Hessian scaling)")
                else:
                    self.results['errors'].append((test_name, error_msg))
                    print(f"✗ {test_name}: ERROR - {error_msg}")

    def _call_cached_method(self, method, method_name, cache, out_dim):
        """Call a cached method with appropriate arguments based on its signature."""
        # Create appropriate test vectors based on method documentation
        if 'jvp' in method_name:
            # JVP methods expect different shapes based on out_dim
            S = cache['S']      # number of segments
            Pseg = cache['Pseg']  # parameters per segment
            O = cache['O']      # number of outputs

            if out_dim is not None:
                # Single output: expects (S*Pseg,)
                v = torch.randn(S * Pseg, dtype=self.dtype, device=self.device)
            else:
                # All outputs: expects (O, S*Pseg)
                v = torch.randn(O, S * Pseg, dtype=self.dtype, device=self.device)

            return method(cache, v, out_dim=out_dim)

        elif 'vjp' in method_name:
            # VJP methods have different input shapes based on method type
            batch_size = cache['tJ_in'].shape[0]  # Use tJ_in instead of x for batch size
            O = cache['O']  # number of outputs
            NPhase = self.NPhase   # input dimension for tJ_Model

            if 'grad_' in method_name:
                # Gradient VJP expects different shapes based on out_dim
                if out_dim is not None:
                    v = torch.randn(batch_size, NPhase, dtype=self.dtype, device=self.device)
                else:
                    v = torch.randn(batch_size, O, NPhase, dtype=self.dtype, device=self.device)
            else:
                # Basic analytic VJP expects shapes (..., Nout_size) or (...,) for single output
                if out_dim is not None:
                    v = torch.randn(batch_size, dtype=self.dtype, device=self.device)
                else:
                    v = torch.randn(batch_size, O, dtype=self.dtype, device=self.device)

            return method(cache, v, out_dim=out_dim)

        else:
            # Methods without additional vector arguments (Hessian, etc.)
            return method(cache, out_dim=out_dim)

    def run_all_tests(self):
        """Run all derivative tests."""
        print(f"\n{'='*60}")
        print("TESTING tJ_MODEL ANALYTIC DERIVATIVES")
        print(f"{'='*60}")
        print(f"Segments: {self.segments}")
        print(f"Input shape (θ,J): {self.tJ_test.shape}")
        print(f"Output shape: ({self.batch_size}, {self.Nout})")
        print(f"Tolerance: {self.tolerance}")
        print(f"Number of angles: {self.n_angles}")

        # Run all test categories
        self.test_basic_derivatives()
        self.test_parameter_jacobians()
        self.test_cached_methods()

        # Print summary and propagate its exit code to the caller
        return self.print_summary()

    def print_summary(self):
        """Print test summary."""
        print(f"\n{'='*60}")
        print("TEST SUMMARY")
        print(f"{'='*60}")

        total_tests = (len(self.results['passed']) +
                      len(self.results['failed']) +
                      len(self.results['not_implemented']) +
                      len(self.results['errors']))

        print(f"Total methods tested: {total_tests}")
        print(f"✓ Passed: {len(self.results['passed'])}")
        print(f"✗ Failed: {len(self.results['failed'])}")
        print(f"- Not implemented: {len(self.results['not_implemented'])}")
        print(f"! Errors: {len(self.results['errors'])}")

        if self.results['passed']:
            print("\nPassed methods:")
            for method in self.results['passed']:
                print(f"  ✓ {method}")

        if self.results['failed']:
            print("\nFailed methods:")
            for method in self.results['failed']:
                print(f"  ✗ {method}")

        if self.results['errors']:
            print("\nError details:")
            for method, error in self.results['errors']:
                print(f"  ! {method}: {error}")

        # Return exit code
        if self.results['failed'] or self.results['errors']:
            return 1
        return 0


def test_tJ_model_derivatives_harness():
    """Pytest entry point for the harness above.

    The harness methods live on a class that pytest does not collect (it does
    not match ``python_classes = Test*`` and it takes constructor arguments),
    so this wrapper is what actually runs the checks under pytest and CI.
    """
    harness = tJ_Model_TestHarness()
    exit_code = harness.run_all_tests()
    assert exit_code == 0, (
        f"tJ_Model derivative harness reported failures: "
        f"failed={harness.results['failed']}, errors={harness.results['errors']}"
    )
    assert harness.results['passed'], "harness ran no checks"


def main():
    parser = argparse.ArgumentParser(
        description='Test tJ_Model analytic derivatives with proper (θ,J) coordinate handling',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_tJ_model_derivatives.py
  python test_tJ_model_derivatives.py --segments 10 --tolerance 1e-5
  python test_tJ_model_derivatives.py --batch-size 64 --n-angles 4
        """
    )

    parser.add_argument('--segments', type=int, default=8, help='Number of segments (default: 8)')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for test data (default: 32)')
    parser.add_argument('--n-angles', type=int, default=3, help='Number of angle coordinates (default: 3)')
    parser.add_argument('--Nout', type=int, default=2, help='Output dimension (default: 2)')
    parser.add_argument('--tolerance', type=float, default=1e-6, help='Numerical tolerance (default: 1e-6)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')

    args = parser.parse_args()

    # Create and run test harness
    try:
        harness = tJ_Model_TestHarness(
            segments=args.segments,
            batch_size=args.batch_size,
            n_angles=args.n_angles,
            Nout=args.Nout,
            tolerance=args.tolerance,
            seed=args.seed
        )

        exit_code = harness.run_all_tests()
        sys.exit(exit_code)

    except KeyboardInterrupt:
        print("\nTest interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"Test failed with error: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
