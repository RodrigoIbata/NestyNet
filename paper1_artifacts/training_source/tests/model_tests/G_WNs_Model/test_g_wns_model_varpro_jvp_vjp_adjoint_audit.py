# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import os
import sys

import pytest
import torch

# Make repo root importable (so `import nestynet` works when running from tests/)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import nestynet  # noqa: E402
from nestynet.default_setup import (  # noqa: E402
    dtype as default_dtype,
)
from nestynet.default_setup import (
    initialize_environment,
    np_dtype,
)

torch.set_default_dtype(torch.float64)


def _resolve_data_csv() -> str:
    """
    Try a couple of likely locations for the CSV used by the example.
    Skip the test if not found (keeps CI happy when data isn't bundled).
    """
    candidates = [
        os.path.join(ROOT, "examples", "fitting", "data", "pb029_I_30_3_data.csv"),
        os.path.join(ROOT, "data", "pb029_I_30_3_data.csv"),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    pytest.skip("CSV file 'pb029_I_30_3_data.csv' not found in expected locations.")


@pytest.fixture(scope="module")
def setup_batch_and_cache():
    # Reproducibility & dtype/device setup
    initialize_environment(seed=42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dt = default_dtype  # typically torch.float64 from your setup

    # --- Data ---
    filepath = _resolve_data_csv()
    x_df, y_df, Nxvars = nestynet.dataloader.get_csv_data_as_pandas(filepath)
    Nyvars = y_df.shape[1]

    # Datasets / single-batch dataloaders (keep batch=dataset size for speed)
    batch_size = 2000
    n_train = batch_size
    n_val = batch_size

    dataset_train = nestynet.dataloader.PhysDataset(
        filepath,
        mode="train",
        data_loader=nestynet.dataloader.get_csv_data_as_pandas,
        ndata_select=n_train,
        ndata_select_val=n_val,
        Nxvars=Nxvars,
        np_dtype=np_dtype,
    )
    dl = torch.utils.data.DataLoader(dataset_train, batch_size=batch_size, shuffle=False, drop_last=True)

    # --- Model ---
    model_base_name = "G_WNs_Model_varpro"
    num_segments = 30
    model_scale = 0.1

    model = nestynet.nets.NestyNet_Model(
        model_base_name,
        Nyvars,      # Nout_size
        Nxvars,      # Nx_size
        num_segments,
        model_scale,
        dt,
        device,
        seg_width=None,
    ).to(device)
    model.to(dt)
    model.setup_parameter_blocks()
    model.set_all_parameters_to_fit()

    # Analytic segmented adaptor (will route to the VarPro model's analytic_* helpers)
    seg_adapt = nestynet.adaptors.SegmentedAdaptor(model)

    # One batch
    x_batch, y_batch = next(iter(dl))
    x_batch = x_batch.to(device=device, dtype=dt)
    y_batch = y_batch.to(device=device, dtype=dt)

    # Build a cache for this batch. We pass a small λ to keep H SPD & stable.
    cache = seg_adapt.build_cache((x_batch, y_batch), lambda_reg=1e-4)

    return dict(
        device=device, dtype=dt,
        x_batch=x_batch, y_batch=y_batch,
        adaptor=seg_adapt, base_model=seg_adapt.base_model, cache=cache
    )


def test_varpro_wns_adjoint_per_output(setup_batch_and_cache):
    """
    Adjoint test for the *full VarPro* map exposed by SegmentedAdaptor.
    For each output o, checks <J v, w> == <v, J^T w> with out_dim=o.
    """
    torch.manual_seed(123)

    d = setup_batch_and_cache
    device, dt = d["device"], d["dtype"]
    adaptor = d["adaptor"]
    cache = d["cache"]
    base = d["base_model"]

    O = int(base.Nout_size)
    Nx = int(base.Nx_size)
    W = int(base.seg_width)
    S = int(cache["S"])            # number of segments in the current block
    B = int(cache["x"].shape[0])

    # Per-segment parameter count for G_WNs basis: [b, c, K (Nx-vector)]
    Pseg = W * (2 + Nx)
    P_o = S * Pseg

    tol = 1e-8

    for o in range(O):
        v = torch.randn(P_o, device=device, dtype=dt)   # parameter-space vector for output o
        w = torch.randn(B,   device=device, dtype=dt)   # residual-space vector for output o

        # Residual-semantics operators (adaptor-level)
        Jv  = adaptor.jvp(cache, v, out_dim=o)          # shape (B,)
        JTw = adaptor.vjp(cache, w, out_dim=o)          # shape (P_o,)

        # Bilinear forms
        lhs = torch.dot(Jv.reshape(-1), w.reshape(-1))
        rhs = torch.dot(JTw.reshape(-1), v.reshape(-1))

        err = (lhs - rhs).abs().item()
        assert err < tol, f"Adjoint mismatch at out_dim={o}: |<Jv,w>-<v,J^T w>| = {err:.3e} (tol={tol})"


def test_varpro_wns_basis_isolation_adjoint(setup_batch_and_cache):
    """
    Isolation test for the *basis-only* Jacobian:
        < J_G v, w > == < v, J_G^T w >
    using analytic_G_jvp_from_cache / analytic_G_vjp_from_cache on the model.
    """
    torch.manual_seed(456)

    d = setup_batch_and_cache
    device, dt = d["device"], d["dtype"]
    base = d["base_model"]                   # G_WNs_Model_varpro
    cache = d["cache"]

    W = int(base.seg_width)
    S = int(cache["S"])
    Nx = int(base.Nx_size)
    B = int(cache["x"].shape[0])

    # Per-segment parameter count for the basis
    Pseg = W * (2 + Nx)
    P_o = S * Pseg

    # v in parameter-space (for one output); w in basis-output space (B * W * S)
    v = torch.randn(P_o, device=device, dtype=dt)
    w = torch.randn(B * W * S, device=device, dtype=dt)

    # JVP/VJP for the *basis* (pick out_dim=0; any o works if O==1)
    Jv  = base.analytic_G_jvp_from_cache(cache, v, out_dim=0)                   # (B, W*S)
    JTw = base.analytic_G_vjp_from_cache(cache, w.view(B, -1), out_dim=0, v_is_per_basis=False)  # (S*Pseg,)

    lhs = torch.dot(Jv.reshape(-1), w.reshape(-1))
    rhs = torch.dot(v.reshape(-1), JTw.reshape(-1))

    err = (lhs - rhs).abs().item()
    # Basis adjoint test can be slightly looser than full VarPro (1e-8 usually passes, keep 1e-6)
    assert err <= 1e-6, f"Basis adjoint mismatch: |<Jv,w>-<v,J^T w>| = {err:.3e} (tol=1e-6)"
