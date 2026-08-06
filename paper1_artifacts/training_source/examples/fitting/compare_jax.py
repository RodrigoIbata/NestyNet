# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
JAX implementation of NestyNet G_Model fitting for performance comparison.
Requires: jax, jaxlib
"""

import sys
import time

import numpy as np

# Add project root to path to import nestynet
import pandas as pd


# Data choices (copied from internal logic of NestyNet)
def get_csv_data_as_pandas(csv_flname_read, y_prefix='y'):
    """Replication of nestynet.dataloader.get_csv_data_as_pandas"""
    data = pd.read_csv(csv_flname_read)
    y_columns = [col for col in data.columns if col.startswith(y_prefix)]
    y_data = data[y_columns]
    x_data = data.drop(y_columns, axis=1)

    num_xcolumns = x_data.shape[1]

    return x_data, y_data, num_xcolumns

# JAX imports
# We wrap them in try-except to allow the script to exist even if JAX isn't installed yet
try:
    import jax
    import jax.numpy as jnp
    from jax import jacfwd, jit
    # Use float64 for fair comparison with PyTorch default in NestyNet (which often uses float64)
    # or match the system default. NestyNet default_setup uses float32 or float64.
    # We will force double precision if NestyNet is using it.
    jax.config.update("jax_enable_x64", True)
except ImportError as e:
    print(f"Error: JAX is not installed or import failed: {e}")
    sys.exit(1)

# Configuration matching best defaults from fit_simple.py
FILEPATH = 'data/pb011_I_12_11_data.csv'
BATCH_SIZE = 2000
EPOCHS = 1000
NUM_SEGMENTS = 20
MODEL_SCALE = 0.1
NDATA_SELECT = BATCH_SIZE * 1

def g_model_forward(params, x, Nx_size, num_segments, seg_width, Nout_size):
    """
    JAX implementation of G_Model forward pass.

    G(x) = sum_segments [ a_s * Softplus( K_s * x + b_s ) ]
         = a_{ow} * Softplus( (x_{m} * K_{omw}) + b_{ow} )
         (summed over w, implied by shapes)

    Structure of params:
       a: [Nout, seg_width, num_segments]
       b: [Nout, seg_width, num_segments]
       K: [Nout, Nx, seg_width, num_segments]
    """
    a = params['a'] # [O, W, S]
    b = params['b'] # [O, W, S]
    K = params['K'] # [O, Nx, W, S]

    # x shape: [Batch, Nx]
    # We want z shape: [Batch, O, W, S]

    # z_{bows} = sum_m x_{bm} * K_{omws} + b_{ows}
    # einsum: bm,omws->bows
    z = jnp.einsum('bm,omws->bows', x, K) + b

    # Softplus
    soft = jax.nn.softplus(z)

    # G_{bo} = sum_{w,s} a_{ows} * soft_{bows}
    # einsum: ows,bows->bo
    G = jnp.einsum('ows,bows->bo', a, soft)

    return G

def initialize_params(key, Nout, Nx, W, S, scale):
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        'a': jax.random.uniform(k1, (Nout, W, S), minval=-scale, maxval=scale),
        'b': jax.random.uniform(k2, (Nout, W, S), minval=-scale, maxval=scale),
        'K': jax.random.uniform(k3, (Nout, Nx, W, S), minval=-scale/Nx, maxval=scale/Nx)
    }

def main():
    print(f"JAX Device: {jax.devices()}")

    # 1. Load Data (Inlined pandas loading to avoid Torch dependency)
    print("Loading data...")
    x_data, y_data, Nxvars = get_csv_data_as_pandas(FILEPATH)

    # Convert to numpy for JAX
    x_np = x_data.to_numpy(dtype=np.float64)[:NDATA_SELECT]
    y_np = y_data.to_numpy(dtype=np.float64)[:NDATA_SELECT]

    x_jax = jnp.array(x_np)
    y_jax = jnp.array(y_np)

    print(f"Data shapes: X {x_jax.shape}, Y {y_jax.shape}")

    Nout = y_jax.shape[1]
    Nx = x_jax.shape[1]
    W = Nx # Standard default seg_width = Nx
    S = NUM_SEGMENTS

    # 2. Initialize Model
    key = jax.random.PRNGKey(42)
    params = initialize_params(key, Nout, Nx, W, S, MODEL_SCALE)

    from jax.flatten_util import ravel_pytree
    flat_init, unravel_fn = ravel_pytree(params)

    def model_fn_flat(p_flat, x):
        p_tree = unravel_fn(p_flat)
        return g_model_forward(p_tree, x, Nx, S, W, Nout)

    def residuals_flat(p_flat, x, y):
        pred = model_fn_flat(p_flat, x)
        return (pred - y).ravel()

    # JIT-compile core ops
    jac_fn = jit(jacfwd(residuals_flat, argnums=0))
    res_fn = jit(residuals_flat)

    print(f"Model parameters: {flat_init.size}")

    # 3. LM Loop
    damping = 1.0
    current_params = flat_init

    # Warmup
    print("JIT Warmup...")
    _ = res_fn(current_params, x_jax[:10], y_jax[:10])
    _ = jac_fn(current_params, x_jax[:10], y_jax[:10])
    print("Warmup done.")

    start_time = time.time()

    for epoch in range(EPOCHS):
        # 1. Compute Residuals and Jacobian
        r = res_fn(current_params, x_jax, y_jax)
        J = jac_fn(current_params, x_jax, y_jax)

        loss = jnp.sum(r**2)

        # 2. Solve Normal Equations
        # (J^T J + lambda I) d = -J^T r
        # Note: residuals define usually r = y - f so J is negative gradient.
        # Here we defined r = f - y. So we want to minimize r^2.
        # Update is usually - H^-1 g.
        # g = 2 J^T r. H ~ 2 J^T J.
        # So step ~ -(J^T J)^-1 J^T r.

        jt_r = J.T @ r
        jt_j = J.T @ J

        # Use a simple adaptive damping rule for this comparison.
        identity = jnp.eye(current_params.size)

        # Solve
        H_aug = jt_j + damping * identity
        delta = jnp.linalg.solve(H_aug, -jt_r)

        # Proposed update
        new_params = current_params + delta
        r_new = res_fn(new_params, x_jax, y_jax)
        loss_new = jnp.sum(r_new**2)

        # Accept/Reject
        if loss_new < loss:
            current_params = new_params
            damping *= 0.1
            accepted = True

            # Very basic clamp
            damping = max(damping, 1e-7)
        else:
            damping *= 10.0
            accepted = False
            # Check for very high damping -> halt?

        if epoch % 50 == 0 or epoch == EPOCHS - 1:
            print(f"Epoch {epoch}: Loss {loss:.6e} Lambda {damping:.1e} Accepted {accepted}")

    total_time = time.time() - start_time
    print(f"Final Loss: {loss:.6e}")
    print(f"Total Time: {total_time:.4f}s")
    print(f"Avg Time/Epoch: {total_time/EPOCHS:.4f}s")


if __name__ == "__main__":
    main()
