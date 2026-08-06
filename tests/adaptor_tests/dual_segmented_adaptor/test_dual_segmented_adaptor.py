# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

#!/usr/bin/env python3
"""
Test script for DualSegmentedAdaptor.
Creates two SegmentedAdaptors in series and tests basic functionality.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch

import nestynet
from nestynet.default_setup import initialize_environment


def test_dual_segmented_adaptor():
    """Test DualSegmentedAdaptor combining two SegmentedAdaptors."""

    # Initialize environment
    initialize_environment(42)
    dtype = torch.float64
    device = torch.device('cpu')

    print("Testing DualSegmentedAdaptor...")
    print("=" * 60)

    # Test parameters
    Nx = 3          # Input dimension
    Nmid = 4        # Intermediate dimension
    Nout = 1        # Final output dimension (required for stage1)
    segments = 4    # Number of segments for each stage
    batch_size = 16

    # Create test data
    x_test = torch.randn(batch_size, Nx, dtype=dtype, device=device)
    y_test = torch.randn(batch_size, Nout, dtype=dtype, device=device)

    print(f"Input shape: {x_test.shape}")
    print(f"Output shape: {y_test.shape}")
    print(f"Intermediate dimension: {Nmid}")
    print(f"Segments per stage: {segments}")

    try:
        # Create stage 0: Nx -> Nmid
        model0 = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=Nmid,
            Nx_size=Nx,
            num_segments=segments,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )
        seg_adapt0 = nestynet.adaptors.SegmentedAdaptor(
            model0,
            segments=torch.arange(segments)
        )
        print(f"✓ Created stage0 SegmentedAdaptor ({Nx} -> {Nmid})")

        # Create stage 1: Nmid -> Nout (must have Nout=1)
        model1 = nestynet.nets.NestyNet_Model(
            model_base_name='G_Model',
            Nout_size=Nout,  # Must be 1 for DualSegmentedAdaptor
            Nx_size=Nmid,
            num_segments=segments,
            model_scale=0.1,
            dtype=dtype,
            device=device
        )
        seg_adapt1 = nestynet.adaptors.SegmentedAdaptor(
            model1,
            segments=torch.arange(segments)
        )
        print(f"✓ Created stage1 SegmentedAdaptor ({Nmid} -> {Nout})")

        # Create DualSegmentedAdaptor
        dual_adapt = nestynet.adaptors.DualSegmentedAdaptor(seg_adapt0, seg_adapt1)
        print("✓ Created DualSegmentedAdaptor")

        # Test basic properties
        P0 = seg_adapt0.num_parameters()
        P1 = seg_adapt1.num_parameters()
        P_total = dual_adapt.num_parameters()

        print("\n=== Parameter Counts ===")
        print(f"Stage0 parameters: {P0}")
        print(f"Stage1 parameters: {P1}")
        print(f"Total parameters: {P_total}")
        print(f"Expected total: {P0 + P1}")

        assert P_total == P0 + P1, f"Parameter count mismatch: {P_total} != {P0 + P1}"
        print("✓ Parameter counting PASSED")

        # Test forward pass
        print("\n=== Forward Pass ===")
        output = dual_adapt(x_test)
        print(f"Output shape: {output.shape}")
        print(f"Expected shape: ({batch_size}, {Nout})")

        assert output.shape == (batch_size, Nout), f"Output shape mismatch: {output.shape}"
        print("✓ Forward pass PASSED")

        # Test manual composition vs DualSegmentedAdaptor
        h_manual = seg_adapt0(x_test)
        output_manual = seg_adapt1(h_manual)

        assert torch.allclose(output, output_manual, atol=1e-10), "DualSegmentedAdaptor != manual composition"
        print("✓ Composition consistency PASSED")

        # Test cache building
        print("\n=== Cache Building ===")
        cache = dual_adapt.build_cache((x_test, y_test))

        required_keys = ['stage0', 'stage1', 'x', 'y', 'f', 'S', 'Pseg', 'O']
        for key in required_keys:
            assert key in cache, f"Missing cache key: {key}"

        assert cache['f'].shape == output.shape, "Cache output shape mismatch"
        assert torch.allclose(cache['f'], output, atol=1e-10), "Cache output != forward output"
        print("✓ Cache building PASSED")

        # Test residuals
        print("\n=== Residuals ===")
        residuals = dual_adapt.residuals(cache, (x_test, y_test))
        expected_residuals = y_test - output

        assert torch.allclose(residuals, expected_residuals, atol=1e-10), "Residuals computation failed"
        print("✓ Residuals PASSED")

        # Test gradients
        print("\n=== Gradients ===")
        grad_dual = dual_adapt.grad(x_test)
        print(f"Gradient shape: {grad_dual.shape}")
        print(f"Expected shape: ({batch_size}, {Nout}, {Nx})")

        assert grad_dual.shape == (batch_size, Nout, Nx), f"Gradient shape mismatch: {grad_dual.shape}"
        print("✓ Gradient computation PASSED")

        # Test JVP (Jacobian-vector product)
        print("\n=== Linear Algebra Methods ===")
        # For DualSegmentedAdaptor, the parameter vector should have shape (P_total,) not (Nout, P_total)
        # since the dual adaptor has scalar output (Nout=1)
        v_jvp = torch.randn(P_total, dtype=dtype, device=device)
        jvp_result = dual_adapt.jvp(cache, v_jvp)
        print(f"JVP result shape: {jvp_result.shape}")
        print(f"Expected shape: ({batch_size}, {Nout})")

        assert jvp_result.shape == (batch_size, Nout), f"JVP shape mismatch: {jvp_result.shape}"
        print("✓ JVP PASSED")

        # Test VJP (Vector-Jacobian product)
        v_vjp = torch.randn(batch_size, Nout, dtype=dtype, device=device)
        vjp_result = dual_adapt.vjp(cache, v_vjp)
        print(f"VJP result shape: {vjp_result.shape}")
        print(f"Expected shape: (1, {P_total})")

        assert vjp_result.shape == (1, P_total), f"VJP shape mismatch: {vjp_result.shape}"
        print("✓ VJP PASSED")

        # Test Jacobian
        jacobian = dual_adapt.jacobian(cache)
        print(f"Jacobian shape: {jacobian.shape}")
        print(f"Expected shape: ({batch_size}, {Nout}, {P_total})")

        assert jacobian.shape == (batch_size, Nout, P_total), f"Jacobian shape mismatch: {jacobian.shape}"
        print("✓ Jacobian PASSED")

        # Test dense Hessian approximation (J^T J)
        dense_hessian = dual_adapt.dense(cache)
        print(f"Dense Hessian shape: {dense_hessian.shape}")
        print(f"Expected shape: ({P_total}, {P_total})")

        assert dense_hessian.shape == (P_total, P_total), f"Dense Hessian shape mismatch: {dense_hessian.shape}"
        print("✓ Dense Hessian PASSED")

        # Test diagonal Hessian
        diag_hessian = dual_adapt.diag(cache)
        print(f"Diagonal Hessian shape: {diag_hessian.shape}")
        print(f"Expected shape: ({P_total},)")

        assert diag_hessian.shape == (P_total,), f"Diagonal Hessian shape mismatch: {diag_hessian.shape}"
        print("✓ Diagonal Hessian PASSED")

        # Test optimization integration
        print("\n=== Optimization Integration ===")

        # Create synthetic training data for optimization test
        batch_size_opt = 32
        n_batches = 4
        x_train = torch.randn(batch_size_opt * n_batches, Nx, dtype=dtype, device=device)
        # Create a simple target function: sum of squares
        y_train = (x_train**2).sum(dim=1, keepdim=True)

        dataset = torch.utils.data.TensorDataset(x_train, y_train)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size_opt, shuffle=True, drop_last=True)

        # Create ResidualsModule
        residuals_module = nestynet.optimizer.ResidualsModule(
            providers=[dual_adapt],
            dataloader=dataloader,
            device=device
        )
        print("✓ ResidualsModule creation PASSED")

        # Create optimizer with proper factory function
        cfg = nestynet.optimizer.LMConfig(LM_strategy='direct_solve', iter_info=1)

        def residual_factory(optimizer):
            return residuals_module

        optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
            list(dual_adapt.parameters()),
            [residual_factory],
            cfg=cfg
        )
        print("✓ LM Optimizer creation PASSED")

        # Test optimizer steps (suppress detailed output)
        initial_loss = float('inf')
        final_loss = float('inf')

        for epoch in range(3):  # Just a few steps to verify it works
            result = optimizer.step()
            # LM optimizer returns (train_loss, val_loss) tuple
            if isinstance(result, tuple):
                loss = result[0]  # training loss
            else:
                loss = result

            if epoch == 0:
                initial_loss = loss
            final_loss = loss

            if optimizer.state.get('halt'):
                break

        # Verify optimization worked (loss should decrease)
        improvement_ratio = initial_loss / final_loss if final_loss > 0 else float('inf')
        print(f"✓ Optimization: loss {initial_loss:.3f} → {final_loss:.3f} (×{improvement_ratio:.1f} improvement)")

        assert improvement_ratio > 1.1, f"Loss should improve during optimization (ratio: {improvement_ratio:.3f})"
        print("✓ Optimization convergence PASSED")

        print(f"\n{'='*60}")
        print("ALL TESTS PASSED. DualSegmentedAdaptor is working correctly.")
        print("   - Basic functionality ✓")
        print("   - Linear algebra methods ✓")
        print("   - Optimization integration ✓")
        print(f"{'='*60}")

    except Exception as e:
        print(f"\n{'='*60}")
        print(f"TEST FAILED: {str(e)}")
        print(f"{'='*60}")
        import traceback
        traceback.print_exc()
        raise

if __name__ == '__main__':
    try:
        test_dual_segmented_adaptor()
        sys.exit(0)
    except Exception:
        sys.exit(1)
