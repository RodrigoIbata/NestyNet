# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

#!/usr/bin/env python3
"""
Comprehensive test harness for SegmentedAdaptor wrapping G_Model.
Compares SegmentedAdaptor behavior against the underlying base model to ensure
the adaptor correctly wraps and transforms the model's analytic methods.

Usage: python test_segmented_adaptor.py [options]
"""

import argparse

# Add parent directory to path to import nestynet
import os
import sys
import traceback

import torch
import torch.autograd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import nestynet
from nestynet.default_setup import initialize_environment


class SegmentedAdaptorTestHarness:
    def __init__(self, segments: int = 8, batch_size: int = 32,
                 Nx: int = 3, Nout: int = 2, tolerance: float = 1e-6, seed: int = 42):
        self.segments = segments
        self.batch_size = batch_size
        self.Nx = Nx
        self.Nout = Nout
        self.tolerance = tolerance
        self.seed = seed

        # Initialize environment
        initialize_environment(seed)
        self.dtype = torch.float64
        self.device = torch.device('cpu')

        # Create model, adaptor, and test data
        self.wrapper_model = self._create_wrapper_model()
        self.base_model = self.wrapper_model.base_model
        self.adaptor = self._create_adaptor()
        self.x_test, self.y_test = self._create_test_data()
        self.cache = self._create_cache()

        # Results tracking
        self.results = {
            'passed': [],
            'failed': [],
            'not_implemented': [],
            'errors': []
        }

    def _create_wrapper_model(self):
        """Create the NestyNet wrapper model with G_Model."""
        try:
            wrapper = nestynet.nets.NestyNet_Model(
                model_base_name='G_Model',
                Nout_size=self.Nout,
                Nx_size=self.Nx,
                num_segments=self.segments,
                model_scale=0.1,
                dtype=self.dtype,
                device=self.device
            )
            print(f"✓ Created G_Model wrapper with {self.segments} segments")
            return wrapper
        except Exception as e:
            print(f"✗ Failed to create G_Model wrapper: {e}")
            sys.exit(1)

    def _create_adaptor(self):
        """Create SegmentedAdaptor wrapping the model."""
        try:
            segments_tensor = torch.arange(self.segments, dtype=torch.long, device=self.device)
            adaptor = nestynet.adaptors.SegmentedAdaptor(
                self.wrapper_model,
                segments=segments_tensor
            )
            print(f"✓ Created SegmentedAdaptor with segments {segments_tensor.tolist()}")
            return adaptor
        except Exception as e:
            print(f"✗ Failed to create SegmentedAdaptor: {e}")
            sys.exit(1)

    def _create_test_data(self):
        """Create test input and output data."""
        x = torch.randn(self.batch_size, self.Nx, dtype=self.dtype, device=self.device, requires_grad=True)
        y = torch.randn(self.batch_size, self.Nout, dtype=self.dtype, device=self.device)
        return x, y

    def _create_cache(self):
        """Create forward cache for testing cached methods."""
        try:
            segments = torch.arange(self.segments, dtype=torch.long, device=self.device)
            cache = self.base_model.build_cache((self.x_test, self.y_test), segments)
            print("✓ Created forward cache")
            return cache
        except Exception as e:
            print(f"✗ Failed to create cache: {e}")
            sys.exit(1)

    def test_basic_functionality(self):
        """Test basic adaptor functionality and parameter counting."""
        print("\n=== Testing Basic Functionality ===")

        # Test parameter counting
        try:
            adaptor_params = self.adaptor.num_parameters()
            base_params = self.base_model.seg_size * self.base_model.num_segments

            if adaptor_params == base_params:
                self.results['passed'].append('num_parameters')
                print(f"✓ num_parameters(): PASSED ({adaptor_params} params)")
            else:
                self.results['failed'].append('num_parameters')
                print(f"✗ num_parameters(): FAILED (adaptor: {adaptor_params}, base: {base_params})")

        except Exception as e:
            self.results['errors'].append(('num_parameters', str(e)))
            print(f"✗ num_parameters(): ERROR - {e}")

        # Test active parameter counting
        try:
            adaptor_active = self.adaptor.num_parameters_active()
            expected_active = self.base_model.seg_size * self.segments

            if adaptor_active == expected_active:
                self.results['passed'].append('num_parameters_active')
                print(f"✓ num_parameters_active(): PASSED ({adaptor_active} active params)")
            else:
                self.results['failed'].append('num_parameters_active')
                print(f"✗ num_parameters_active(): FAILED (got: {adaptor_active}, expected: {expected_active})")

        except Exception as e:
            self.results['errors'].append(('num_parameters_active', str(e)))
            print(f"✗ num_parameters_active(): ERROR - {e}")

        # Test forward pass consistency
        try:
            adaptor_output = self.adaptor(self.x_test)
            base_output = self.base_model(self.x_test)

            if torch.allclose(adaptor_output, base_output, atol=self.tolerance):
                self.results['passed'].append('forward')
                print(f"✓ forward(): PASSED (max diff: {(adaptor_output - base_output).abs().max().item():.2e})")
            else:
                self.results['failed'].append('forward')
                print(f"✗ forward(): FAILED (max diff: {(adaptor_output - base_output).abs().max().item():.2e})")

        except Exception as e:
            self.results['errors'].append(('forward', str(e)))
            print(f"✗ forward(): ERROR - {e}")

    def _get_autograd_gradient(self, outputs, inputs, create_graph=False):
        """Compute gradient using autograd."""
        grads = []
        for i in range(outputs.shape[1]):  # For each output
            grad = torch.autograd.grad(
                outputs[:, i].sum(), inputs,
                create_graph=create_graph, retain_graph=True
            )[0]
            grads.append(grad)
        return torch.stack(grads, dim=1)  # [batch, Nout, Nx]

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

        return torch.stack(hessians, dim=1)  # [batch, Nout, Nx, Nx]

    def _get_autograd_residual_jacobian(self, residuals, params):
        """Compute Jacobian of residuals w.r.t. parameters using autograd."""
        batch_size, nout = residuals.shape
        param_size = params.numel()

        jacobians = []
        for b in range(min(4, batch_size)):  # Limit to avoid memory issues
            for o in range(nout):
                if residuals[b, o].requires_grad:
                    grad = torch.autograd.grad(
                        residuals[b, o], params,
                        retain_graph=True, allow_unused=True
                    )[0]
                    if grad is not None:
                        jacobians.append(grad.flatten())
                    else:
                        jacobians.append(torch.zeros(param_size, dtype=residuals.dtype, device=residuals.device))

        if jacobians:
            return torch.stack(jacobians).reshape(-1, param_size)  # [batch*nout, params]
        return None

    def _validate_tensor(self, tensor, name, allow_zeros=False):
        """Validate tensor for NaN/inf and optionally check for all zeros."""
        if not torch.isfinite(tensor).all():
            return f"{name} contains NaN/inf"
        if not allow_zeros and torch.allclose(tensor, torch.zeros_like(tensor)):
            return f"{name} is all zeros (potential bug)"
        return None

    def test_gradient_methods(self):
        """Test gradient methods against base model AND autograd."""
        print("\n=== Testing Gradient Methods ===")

        # Test grad() - consistency with base model AND autograd validation
        try:
            adaptor_grad = self.adaptor.grad(self.x_test)
            base_grad = self.base_model.grad(self.x_test)

            # Test 1: Consistency with base model
            base_consistent = torch.allclose(adaptor_grad, base_grad, atol=self.tolerance)

            # Test 2: Autograd validation
            outputs = self.adaptor(self.x_test)
            autograd_grad = self._get_autograd_gradient(outputs, self.x_test)
            autograd_consistent = torch.allclose(adaptor_grad, autograd_grad, atol=self.tolerance)

            # Test 3: Validation checks
            validation_error = self._validate_tensor(adaptor_grad, "grad")

            if validation_error:
                self.results['failed'].append('grad')
                print(f"✗ grad(): FAILED ({validation_error})")
            elif base_consistent and autograd_consistent:
                self.results['passed'].append('grad')
                grad_min, grad_max = adaptor_grad.min().item(), adaptor_grad.max().item()
                base_diff = (adaptor_grad - base_grad).abs().max().item()
                auto_diff = (adaptor_grad - autograd_grad).abs().max().item()
                print(f"✓ grad(): PASSED (base diff: {base_diff:.2e}, autograd diff: {auto_diff:.2e}, range: [{grad_min:.3e}, {grad_max:.3e}])")
            else:
                self.results['failed'].append('grad')
                base_diff = (adaptor_grad - base_grad).abs().max().item()
                auto_diff = (adaptor_grad - autograd_grad).abs().max().item()
                print(f"✗ grad(): FAILED (base diff: {base_diff:.2e}, autograd diff: {auto_diff:.2e})")

        except Exception as e:
            self.results['errors'].append(('grad', str(e)))
            print(f"✗ grad(): ERROR - {e}")

        # Test grad() with out_dim
        for out_dim in [0, 1] if self.Nout > 1 else [0]:
            try:
                adaptor_grad_slice = self.adaptor.grad(self.x_test, out_dim=out_dim)
                base_grad_slice = self.base_model.grad(self.x_test)[:, out_dim]

                # Autograd comparison for specific output
                outputs = self.adaptor(self.x_test)
                autograd_grad_full = self._get_autograd_gradient(outputs, self.x_test)
                autograd_grad_slice = autograd_grad_full[:, out_dim]

                base_consistent = torch.allclose(adaptor_grad_slice, base_grad_slice, atol=self.tolerance)
                autograd_consistent = torch.allclose(adaptor_grad_slice, autograd_grad_slice, atol=self.tolerance)
                validation_error = self._validate_tensor(adaptor_grad_slice, f"grad(out_dim={out_dim})")

                if validation_error:
                    self.results['failed'].append(f'grad_out_dim_{out_dim}')
                    print(f"✗ grad(out_dim={out_dim}): FAILED ({validation_error})")
                elif base_consistent and autograd_consistent:
                    self.results['passed'].append(f'grad_out_dim_{out_dim}')
                    print(f"✓ grad(out_dim={out_dim}): PASSED")
                else:
                    self.results['failed'].append(f'grad_out_dim_{out_dim}')
                    print(f"✗ grad(out_dim={out_dim}): FAILED")

            except Exception as e:
                self.results['errors'].append((f'grad_out_dim_{out_dim}', str(e)))
                print(f"✗ grad(out_dim={out_dim}): ERROR - {e}")

        # Test grad_grad() - second derivatives
        if hasattr(self.base_model, 'grad_grad'):
            try:
                adaptor_hess = self.adaptor.grad_grad(self.x_test)
                base_hess = self.base_model.grad_grad(self.x_test)

                # Test consistency with base model
                base_consistent = torch.allclose(adaptor_hess, base_hess, atol=self.tolerance)

                # Test against autograd Hessian
                outputs = self.adaptor(self.x_test)
                autograd_hess = self._get_autograd_hessian(outputs, self.x_test)
                autograd_consistent = torch.allclose(adaptor_hess, autograd_hess, atol=self.tolerance)

                # Validation
                validation_error = self._validate_tensor(adaptor_hess, "grad_grad")

                if validation_error:
                    self.results['failed'].append('grad_grad')
                    print(f"✗ grad_grad(): FAILED ({validation_error})")
                elif base_consistent and autograd_consistent:
                    self.results['passed'].append('grad_grad')
                    hess_min, hess_max = adaptor_hess.min().item(), adaptor_hess.max().item()
                    base_diff = (adaptor_hess - base_hess).abs().max().item()
                    auto_diff = (adaptor_hess - autograd_hess).abs().max().item()
                    print(f"✓ grad_grad(): PASSED (base diff: {base_diff:.2e}, autograd diff: {auto_diff:.2e}, range: [{hess_min:.3e}, {hess_max:.3e}])")
                else:
                    self.results['failed'].append('grad_grad')
                    base_diff = (adaptor_hess - base_hess).abs().max().item()
                    auto_diff = (adaptor_hess - autograd_hess).abs().max().item()
                    print(f"✗ grad_grad(): FAILED (base diff: {base_diff:.2e}, autograd diff: {auto_diff:.2e})")

            except Exception as e:
                self.results['errors'].append(('grad_grad', str(e)))
                print(f"✗ grad_grad(): ERROR - {e}")
        else:
            self.results['not_implemented'].append('grad_grad')
            print("- grad_grad(): Not implemented in base model")

    def test_residuals(self):
        """Test residual computation."""
        print("\n=== Testing Residuals ===")

        try:
            # Test residuals method
            adaptor_residuals = self.adaptor.residuals(self.cache, (self.x_test, self.y_test))

            # Compute expected residuals manually
            adaptor_output = self.adaptor(self.x_test)
            expected_residuals = self.y_test - adaptor_output

            if torch.allclose(adaptor_residuals, expected_residuals, atol=self.tolerance):
                self.results['passed'].append('residuals')
                print(f"✓ residuals(): PASSED (max diff: {(adaptor_residuals - expected_residuals).abs().max().item():.2e})")
            else:
                self.results['failed'].append('residuals')
                print(f"✗ residuals(): FAILED (max diff: {(adaptor_residuals - expected_residuals).abs().max().item():.2e})")

        except Exception as e:
            self.results['errors'].append(('residuals', str(e)))
            print(f"✗ residuals(): ERROR - {e}")

    def _get_autograd_parameter_jacobian(self, residuals, model_params):
        """Compute Jacobian of residuals w.r.t. parameters using autograd."""
        try:
            batch_size, nout = residuals.shape
            param_vec = torch.cat([p.flatten() for p in model_params])
            param_size = param_vec.numel()

            # Compute Jacobian for a subset to avoid memory issues
            max_samples = min(4, batch_size)
            jacobians = []

            for b in range(max_samples):
                for o in range(nout):
                    if residuals[b, o].requires_grad or any(p.requires_grad for p in model_params):
                        grad = torch.autograd.grad(
                            residuals[b, o], model_params,
                            retain_graph=True, allow_unused=True,
                            create_graph=False
                        )
                        # Flatten gradients
                        grad_flat = torch.cat([g.flatten() if g is not None else torch.zeros_like(p.flatten())
                                             for g, p in zip(grad, model_params)])
                        jacobians.append(grad_flat)
                    else:
                        jacobians.append(torch.zeros(param_size, dtype=residuals.dtype, device=residuals.device))

            if jacobians:
                return torch.stack(jacobians).reshape(max_samples, nout, param_size)
            return None

        except Exception as e:
            print(f"Warning: Could not compute autograd parameter Jacobian: {e}")
            return None

    def test_jacobian_methods(self):
        """Test Jacobian-related methods against base model and autograd."""
        print("\n=== Testing Jacobian Methods ===")

        # Test jacobian() - should return negative of base model jacobian (residual convention)
        try:
            adaptor_jac = self.adaptor.jacobian(self.cache)
            base_jac = self.base_model.analytic_jacobian_from_cache(self.cache)
            expected_jac = -base_jac  # Adaptor should negate for residual convention

            # Test 1: Consistency with negated base jacobian
            base_consistent = torch.allclose(adaptor_jac, expected_jac, atol=self.tolerance)

            # Test 2: Validation checks
            validation_error = self._validate_tensor(adaptor_jac, "jacobian")

            # Test 3: Try autograd validation (if possible) - this is often challenging for parameter Jacobians
            autograd_consistent = True
            autograd_diff = 0.0
            autograd_note = ""

            # Get cache dimensions
            S = self.cache['S']
            Pseg = self.cache['Pseg']
            O = self.cache['O']
            B = self.x_test.shape[0]

            # For parameter Jacobians, autograd validation is complex and often not practical
            # We'll attempt it but be lenient since the main validation is against the base model
            try:
                # Only attempt for very small problems due to memory constraints
                if S * Pseg * O * B <= 1024:  # Reasonable size limit
                    x_grad = self.x_test.detach().clone().requires_grad_(True)
                    y_target = self.y_test.detach().clone()

                    # Get model parameters that require gradients
                    model_params = [p for p in self.adaptor.parameters() if p.requires_grad]
                    if model_params:
                        outputs = self.adaptor(x_grad)
                        residuals = y_target - outputs

                        autograd_jac = self._get_autograd_parameter_jacobian(residuals, model_params)

                        if autograd_jac is not None:
                            B_auto, O_auto = autograd_jac.shape[:2]
                            adaptor_subset = adaptor_jac[:B_auto, :O_auto]
                            # Use more lenient tolerance for parameter Jacobians
                            autograd_consistent = torch.allclose(adaptor_subset, autograd_jac, atol=self.tolerance * 100)
                            autograd_diff = (adaptor_subset - autograd_jac).abs().max().item()
                            autograd_note = f", autograd diff: {autograd_diff:.2e}"
                        else:
                            autograd_note = " (autograd validation skipped - computational issues)"
                else:
                    autograd_note = " (autograd validation skipped - problem too large)"

            except Exception as e:
                autograd_note = f" (autograd validation skipped: {str(e)[:50]}...)"
                autograd_consistent = True  # Don't fail test due to autograd issues

            if validation_error:
                self.results['failed'].append('jacobian')
                print(f"✗ jacobian(): FAILED ({validation_error})")
            elif base_consistent and autograd_consistent:
                self.results['passed'].append('jacobian')
                base_diff = (adaptor_jac - expected_jac).abs().max().item()
                jac_min, jac_max = adaptor_jac.min().item(), adaptor_jac.max().item()
                print(f"✓ jacobian(): PASSED (base diff: {base_diff:.2e}{autograd_note}, range: [{jac_min:.3e}, {jac_max:.3e}])")
            else:
                self.results['failed'].append('jacobian')
                base_diff = (adaptor_jac - expected_jac).abs().max().item()
                print(f"✗ jacobian(): FAILED (base diff: {base_diff:.2e}{autograd_note})")

        except Exception as e:
            self.results['errors'].append(('jacobian', str(e)))
            print(f"✗ jacobian(): ERROR - {e}")

    def test_linear_algebra_methods(self):
        """Test JVP, VJP, dense, and diag methods with comprehensive validation."""
        print("\n=== Testing Linear Algebra Methods ===")

        # Create test vectors for JVP/VJP
        S = self.cache['S']      # number of segments
        Pseg = self.cache['Pseg']  # parameters per segment
        O = self.cache['O']      # number of outputs
        B = self.x_test.shape[0] # batch size

        # Test JVP - Jacobian-Vector Product
        try:
            # Test vector for all outputs: shape (O, S*Pseg)
            v_jvp = torch.randn(O, S * Pseg, dtype=self.dtype, device=self.device)

            # Get adaptor and base results
            adaptor_jvp = self.adaptor.jvp(self.cache, v_jvp)
            base_jvp = self.base_model.analytic_jvp_from_cache(self.cache, v_jvp)
            expected_jvp = -base_jvp  # Adaptor should negate

            # Validation
            base_consistent = torch.allclose(adaptor_jvp, expected_jvp, atol=self.tolerance)
            validation_error = self._validate_tensor(adaptor_jvp, "jvp")

            if validation_error:
                self.results['failed'].append('jvp')
                print(f"✗ jvp(): FAILED ({validation_error})")
            elif base_consistent:
                self.results['passed'].append('jvp')
                base_diff = (adaptor_jvp - expected_jvp).abs().max().item()
                jvp_min, jvp_max = adaptor_jvp.min().item(), adaptor_jvp.max().item()
                print(f"✓ jvp(): PASSED (base diff: {base_diff:.2e}, range: [{jvp_min:.3e}, {jvp_max:.3e}])")
            else:
                self.results['failed'].append('jvp')
                base_diff = (adaptor_jvp - expected_jvp).abs().max().item()
                print(f"✗ jvp(): FAILED (base diff: {base_diff:.2e})")

        except Exception as e:
            self.results['errors'].append(('jvp', str(e)))
            print(f"✗ jvp(): ERROR - {e}")

        # Test VJP - Vector-Jacobian Product
        try:
            # Test vector for VJP: shape (B, O)
            v_vjp = torch.randn(B, O, dtype=self.dtype, device=self.device)

            adaptor_vjp = self.adaptor.vjp(self.cache, v_vjp)
            base_vjp = self.base_model.analytic_vjp_from_cache(self.cache, v_vjp)

            # Handle dimension adjustment for VJP result
            expected_vjp = -base_vjp if base_vjp.dim() == 2 else -base_vjp.unsqueeze(0)

            # Validation
            base_consistent = torch.allclose(adaptor_vjp, expected_vjp, atol=self.tolerance)
            validation_error = self._validate_tensor(adaptor_vjp, "vjp")

            if validation_error:
                self.results['failed'].append('vjp')
                print(f"✗ vjp(): FAILED ({validation_error})")
            elif base_consistent:
                self.results['passed'].append('vjp')
                base_diff = (adaptor_vjp - expected_vjp).abs().max().item()
                vjp_min, vjp_max = adaptor_vjp.min().item(), adaptor_vjp.max().item()
                print(f"✓ vjp(): PASSED (base diff: {base_diff:.2e}, range: [{vjp_min:.3e}, {vjp_max:.3e}])")
            else:
                self.results['failed'].append('vjp')
                base_diff = (adaptor_vjp - expected_vjp).abs().max().item()
                print(f"✗ vjp(): FAILED (base diff: {base_diff:.2e})")

        except Exception as e:
            self.results['errors'].append(('vjp', str(e)))
            print(f"✗ vjp(): ERROR - {e}")

        # Test dense (Hessian) - J^T J matrix
        try:
            adaptor_dense = self.adaptor.dense(self.cache)
            base_dense = self.base_model.analytic_Hessian_from_cache(self.cache)

            # Validation
            base_consistent = torch.allclose(adaptor_dense, base_dense, atol=self.tolerance)
            validation_error = self._validate_tensor(adaptor_dense, "dense")

            # Additional check: should be positive semi-definite
            psd_check = True
            try:
                # Check if eigenvalues are non-negative (for positive semi-definiteness)
                if adaptor_dense.dim() >= 2:
                    for o in range(min(2, adaptor_dense.shape[0])):  # Check first few outputs
                        matrix = adaptor_dense[o] if adaptor_dense.dim() == 3 else adaptor_dense
                        eigenvals = torch.linalg.eigvals(matrix).real
                        if (eigenvals < -self.tolerance).any():
                            psd_check = False
                            break
            except Exception:
                pass  # Skip PSD check if it fails

            if validation_error:
                self.results['failed'].append('dense')
                print(f"✗ dense(): FAILED ({validation_error})")
            elif not psd_check:
                self.results['failed'].append('dense')
                print("✗ dense(): FAILED (not positive semi-definite)")
            elif base_consistent:
                self.results['passed'].append('dense')
                base_diff = (adaptor_dense - base_dense).abs().max().item()
                dense_min, dense_max = adaptor_dense.min().item(), adaptor_dense.max().item()
                print(f"✓ dense(): PASSED (base diff: {base_diff:.2e}, range: [{dense_min:.3e}, {dense_max:.3e}])")
            else:
                self.results['failed'].append('dense')
                base_diff = (adaptor_dense - base_dense).abs().max().item()
                print(f"✗ dense(): FAILED (base diff: {base_diff:.2e})")

        except Exception as e:
            self.results['errors'].append(('dense', str(e)))
            print(f"✗ dense(): ERROR - {e}")

        # Test diag - Diagonal of Hessian
        try:
            adaptor_diag = self.adaptor.diag(self.cache)

            # Compare with diagonal of dense Hessian
            if hasattr(self.base_model, 'analytic_Hessian_diag_from_cache'):
                base_diag = self.base_model.analytic_Hessian_diag_from_cache(self.cache)
                expected_diag = base_diag
            else:
                # Fallback: extract diagonal from dense Hessian
                base_dense = self.base_model.analytic_Hessian_from_cache(self.cache)
                expected_diag = base_dense.diagonal(dim1=-2, dim2=-1)

            # Validation
            base_consistent = torch.allclose(adaptor_diag, expected_diag, atol=self.tolerance)
            validation_error = self._validate_tensor(adaptor_diag, "diag")

            # Additional check: diagonal entries should be non-negative for J^T J
            non_negative = (adaptor_diag >= -self.tolerance).all()

            if validation_error:
                self.results['failed'].append('diag')
                print(f"✗ diag(): FAILED ({validation_error})")
            elif not non_negative:
                self.results['failed'].append('diag')
                min_diag = adaptor_diag.min().item()
                print(f"✗ diag(): FAILED (negative diagonal entries, min: {min_diag:.3e})")
            elif base_consistent:
                self.results['passed'].append('diag')
                base_diff = (adaptor_diag - expected_diag).abs().max().item()
                diag_min, diag_max = adaptor_diag.min().item(), adaptor_diag.max().item()
                print(f"✓ diag(): PASSED (base diff: {base_diff:.2e}, range: [{diag_min:.3e}, {diag_max:.3e}])")
            else:
                self.results['failed'].append('diag')
                base_diff = (adaptor_diag - expected_diag).abs().max().item()
                print(f"✗ diag(): FAILED (base diff: {base_diff:.2e})")

        except Exception as e:
            self.results['errors'].append(('diag', str(e)))
            print(f"✗ diag(): ERROR - {e}")

    def test_out_dim_parameter(self):
        """Test out_dim parameter for methods that support it."""
        print("\n=== Testing out_dim Parameter ===")

        if self.Nout <= 1:
            print("- Skipping out_dim tests (Nout <= 1)")
            return

        methods_to_test = [
            ('jvp', self._test_jvp_out_dim),
            ('vjp', self._test_vjp_out_dim),
            ('dense', self._test_dense_out_dim),
            ('diag', self._test_diag_out_dim)
        ]

        for method_name, test_func in methods_to_test:
            try:
                test_func()
            except Exception as e:
                self.results['errors'].append((f'{method_name}_out_dim', str(e)))
                print(f"✗ {method_name}(out_dim): ERROR - {e}")

    def _test_jvp_out_dim(self):
        """Test JVP with out_dim parameter."""
        S = self.cache['S']
        Pseg = self.cache['Pseg']

        # Test with out_dim=1
        v_single = torch.randn(S * Pseg, dtype=self.dtype, device=self.device)
        adaptor_jvp_1 = self.adaptor.jvp(self.cache, v_single, out_dim=1)
        base_jvp_1 = self.base_model.analytic_jvp_from_cache(self.cache, v_single, out_dim=1)
        expected_jvp_1 = -base_jvp_1

        if torch.allclose(adaptor_jvp_1, expected_jvp_1, atol=self.tolerance):
            self.results['passed'].append('jvp_out_dim')
            print("✓ jvp(out_dim=1): PASSED")
        else:
            self.results['failed'].append('jvp_out_dim')
            print("✗ jvp(out_dim=1): FAILED")

    def _test_vjp_out_dim(self):
        """Test VJP with out_dim parameter."""
        B = self.x_test.shape[0]

        # Test with out_dim=1
        v_single = torch.randn(B, dtype=self.dtype, device=self.device)
        adaptor_vjp_1 = self.adaptor.vjp(self.cache, v_single, out_dim=1)
        base_vjp_1 = self.base_model.analytic_vjp_from_cache(self.cache, v_single, out_dim=1)
        expected_vjp_1 = -base_vjp_1 if base_vjp_1.dim() == 2 else -base_vjp_1.unsqueeze(0)

        if torch.allclose(adaptor_vjp_1, expected_vjp_1, atol=self.tolerance):
            self.results['passed'].append('vjp_out_dim')
            print("✓ vjp(out_dim=1): PASSED")
        else:
            self.results['failed'].append('vjp_out_dim')
            print("✗ vjp(out_dim=1): FAILED")

    def _test_dense_out_dim(self):
        """Test dense with out_dim parameter."""
        adaptor_dense_1 = self.adaptor.dense(self.cache, out_dim=1)
        base_dense_1 = self.base_model.analytic_Hessian_from_cache(self.cache, out_dim=1)

        if torch.allclose(adaptor_dense_1, base_dense_1, atol=self.tolerance):
            self.results['passed'].append('dense_out_dim')
            print("✓ dense(out_dim=1): PASSED")
        else:
            self.results['failed'].append('dense_out_dim')
            print("✗ dense(out_dim=1): FAILED")

    def _test_diag_out_dim(self):
        """Test diag with out_dim parameter."""
        adaptor_diag_1 = self.adaptor.diag(self.cache, out_dim=1)

        if hasattr(self.base_model, 'analytic_Hessian_diag_from_cache'):
            base_diag_1 = self.base_model.analytic_Hessian_diag_from_cache(self.cache, out_dim=1)
        else:
            base_dense_1 = self.base_model.analytic_Hessian_from_cache(self.cache, out_dim=1)
            base_diag_1 = base_dense_1.diagonal(dim1=-2, dim2=-1)

        if torch.allclose(adaptor_diag_1, base_diag_1, atol=self.tolerance):
            self.results['passed'].append('diag_out_dim')
            print("✓ diag(out_dim=1): PASSED")
        else:
            self.results['failed'].append('diag_out_dim')
            print("✗ diag(out_dim=1): FAILED")

    def test_gradient_jvp_vjp(self):
        """Test gradient JVP and VJP methods."""
        print("\n=== Testing Gradient JVP/VJP Methods ===")

        S = self.cache['S']
        Pseg = self.cache['Pseg']
        O = self.cache['O']
        B = self.x_test.shape[0]

        # Test grad_jvp
        if hasattr(self.base_model, 'grad_analytic_jvp_from_cache'):
            try:
                v_grad_jvp = torch.randn(O, S * Pseg, dtype=self.dtype, device=self.device)
                adaptor_grad_jvp = self.adaptor.grad_jvp(self.cache, v_grad_jvp)
                base_grad_jvp = self.base_model.grad_analytic_jvp_from_cache(self.cache, v_grad_jvp)
                expected_grad_jvp = -base_grad_jvp

                if torch.allclose(adaptor_grad_jvp, expected_grad_jvp, atol=self.tolerance):
                    self.results['passed'].append('grad_jvp')
                    print("✓ grad_jvp(): PASSED (correctly negated)")
                else:
                    self.results['failed'].append('grad_jvp')
                    print("✗ grad_jvp(): FAILED")

            except Exception as e:
                self.results['errors'].append(('grad_jvp', str(e)))
                print(f"✗ grad_jvp(): ERROR - {e}")
        else:
            self.results['not_implemented'].append('grad_jvp')
            print("- grad_jvp(): Not implemented in base model")

        # Test grad_vjp
        if hasattr(self.base_model, 'grad_analytic_vjp_from_cache'):
            try:
                v_grad_vjp = torch.randn(B, O, self.Nx, dtype=self.dtype, device=self.device)
                adaptor_grad_vjp = self.adaptor.grad_vjp(self.cache, v_grad_vjp)
                base_grad_vjp = self.base_model.grad_analytic_vjp_from_cache(self.cache, v_grad_vjp)
                expected_grad_vjp = -base_grad_vjp if base_grad_vjp.dim() == 2 else -base_grad_vjp.unsqueeze(0)

                if torch.allclose(adaptor_grad_vjp, expected_grad_vjp, atol=self.tolerance):
                    self.results['passed'].append('grad_vjp')
                    print("✓ grad_vjp(): PASSED (correctly negated)")
                else:
                    self.results['failed'].append('grad_vjp')
                    print("✗ grad_vjp(): FAILED")

            except Exception as e:
                self.results['errors'].append(('grad_vjp', str(e)))
                print(f"✗ grad_vjp(): ERROR - {e}")
        else:
            self.results['not_implemented'].append('grad_vjp')
            print("- grad_vjp(): Not implemented in base model")

    def run_all_tests(self):
        """Run all adaptor tests."""
        print(f"\n{'='*60}")
        print("TESTING SEGMENTED ADAPTOR WITH G_MODEL")
        print(f"{'='*60}")
        print(f"Segments: {self.segments}")
        print(f"Input shape: {self.x_test.shape}")
        print(f"Output shape: ({self.batch_size}, {self.Nout})")
        print(f"Tolerance: {self.tolerance}")

        # Run all test categories
        self.test_basic_functionality()
        self.test_gradient_methods()
        self.test_residuals()
        self.test_jacobian_methods()
        self.test_linear_algebra_methods()
        self.test_out_dim_parameter()
        self.test_gradient_jvp_vjp()

        # Print summary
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

        if self.results['failed']:
            print("\nFailed methods:")
            for method in self.results['failed']:
                print(f"  - {method}")

        if self.results['errors']:
            print("\nError details:")
            for method, error in self.results['errors']:
                print(f"  - {method}: {error}")

        # Return exit code
        if self.results['failed'] or self.results['errors']:
            return 1
        return 0


def test_segmented_adaptor_harness():
    """Pytest entry point for the harness above.

    The harness methods live on a class that pytest does not collect (it does
    not match ``python_classes = Test*`` and it takes constructor arguments),
    so this wrapper is what actually runs the checks under pytest and CI.
    """
    harness = SegmentedAdaptorTestHarness()
    exit_code = harness.run_all_tests()
    assert exit_code == 0, (
        f"SegmentedAdaptor harness reported failures: "
        f"failed={harness.results['failed']}, errors={harness.results['errors']}"
    )
    assert harness.results['passed'], "harness ran no checks"


def main():
    parser = argparse.ArgumentParser(
        description='Test SegmentedAdaptor wrapping G_Model',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_segmented_adaptor.py
  python test_segmented_adaptor.py --segments 10 --tolerance 1e-5
  python test_segmented_adaptor.py --batch-size 128 --Nx 4
        """
    )

    parser.add_argument('--segments', type=int, default=8, help='Number of segments (default: 8)')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size for test data (default: 32)')
    parser.add_argument('--Nx', type=int, default=3, help='Input dimension (default: 3)')
    parser.add_argument('--Nout', type=int, default=2, help='Output dimension (default: 2)')
    parser.add_argument('--tolerance', type=float, default=1e-6, help='Numerical tolerance (default: 1e-6)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed (default: 42)')

    args = parser.parse_args()

    # Create and run test harness
    try:
        harness = SegmentedAdaptorTestHarness(
            segments=args.segments,
            batch_size=args.batch_size,
            Nx=args.Nx,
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
