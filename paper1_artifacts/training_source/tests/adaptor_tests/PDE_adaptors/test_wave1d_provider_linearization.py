# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import importlib.util
import uuid
from pathlib import Path

import pytest
import torch

from nestynet.adaptors.param_order import ostp_to_tsop

torch.set_default_dtype(torch.float64)

REPO_ROOT = Path(__file__).resolve().parents[3]
WAVE1D_PATH = REPO_ROOT / "examples" / "PINNacle" / "wave1d_c.py"


def _load_wave1d_module(monkeypatch: pytest.MonkeyPatch, *, model_family: str):
    monkeypatch.syspath_prepend(str(WAVE1D_PATH.parent))
    common_env = {
        "PINNACLE_WAVE1D_C_PLOTS": "0",
        "PINNACLE_WAVE1D_C_MODEL_BASE_NAME": "G_Model",
        "PINNACLE_WAVE1D_C_MODEL_FAMILY": model_family,
        "PINNACLE_WAVE1D_C_OPT_SCHEDULE": "lm",
        "PINNACLE_WAVE1D_C_NUM_SEGMENTS": "3",
        "PINNACLE_WAVE1D_C_MODEL_SCALE": "0.1",
        "PINNACLE_WAVE1D_C_COLL": "6",
        "PINNACLE_WAVE1D_C_N_BC": "4",
        "PINNACLE_WAVE1D_C_N_IC": "4",
        "PINNACLE_WAVE1D_C_N_IV": "4",
        "PINNACLE_WAVE1D_C_GRID_NX": "16",
        "PINNACLE_WAVE1D_C_GRID_NT": "8",
        "PINNACLE_WAVE1D_C_SEED": "123",
    }
    dual_env = {
        "PINNACLE_WAVE1D_C_DUAL_MID_DIM": "2",
        "PINNACLE_WAVE1D_C_DUAL_STAGE0_NUM_SEGMENTS": "3",
        "PINNACLE_WAVE1D_C_DUAL_STAGE1_NUM_SEGMENTS": "3",
    }
    for name, value in common_env.items():
        monkeypatch.setenv(name, value)
    if model_family == "dual":
        for name, value in dual_env.items():
            monkeypatch.setenv(name, value)

    module_name = f"wave1d_c_test_{model_family}_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, WAVE1D_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _flatten_tsop_parameters(base_model) -> torch.Tensor:
    a_pieces, b_pieces, c_pieces, k_pieces = base_model.get_parameters()
    parts = [piece.reshape(-1) for piece in [*a_pieces, *b_pieces, *c_pieces, *k_pieces] if piece.numel() > 0]
    if not parts:
        return torch.zeros(0, device=base_model.device, dtype=base_model.dtype)
    return torch.cat(parts)


def _fd_residual_jvp(provider, v: torch.Tensor, *, eps: float, wave_module) -> torch.Tensor:
    dual_kernel = getattr(provider.Kern, "target", None)
    if wave_module._is_dual_segmented_kernel(dual_kernel):
        _, primals, tangents = wave_module._dual_ostp_tangent_to_named_tangents(
            dual_kernel,
            v,
            dtype=v.dtype,
            device=v.device,
        )
        saved = [param.detach().clone() for param in primals]

        with torch.no_grad():
            for param, base, tangent in zip(primals, saved, tangents):
                param.copy_(base + eps * tangent)
        r_plus = provider.build_cache()["r"].reshape(-1).detach()

        with torch.no_grad():
            for param, base, tangent in zip(primals, saved, tangents):
                param.copy_(base - eps * tangent)
        r_minus = provider.build_cache()["r"].reshape(-1).detach()

        with torch.no_grad():
            for param, base in zip(primals, saved):
                param.copy_(base)
        return (r_plus - r_minus) / (2.0 * eps)

    base_model = provider.base_model
    base_tsop = _flatten_tsop_parameters(base_model)
    delta_tsop = ostp_to_tsop(v.reshape(-1), base_model)

    base_model.update_model_parameters(base_tsop + eps * delta_tsop)
    base_model._refresh_parameters_from_fixed()
    r_plus = provider.build_cache()["r"].reshape(-1).detach()

    base_model.update_model_parameters(base_tsop - eps * delta_tsop)
    base_model._refresh_parameters_from_fixed()
    r_minus = provider.build_cache()["r"].reshape(-1).detach()

    base_model.update_model_parameters(base_tsop)
    base_model._refresh_parameters_from_fixed()
    return (r_plus - r_minus) / (2.0 * eps)


def _jtj_from_basis_jvp(provider, cache, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    p_total = int(provider.num_parameters())
    eye = torch.eye(p_total, device=device, dtype=dtype)
    cols = []
    for p_idx in range(p_total):
        cols.append(provider.jvp(cache, eye[p_idx], out_dim=None).reshape(-1))
    j = torch.stack(cols, dim=1)
    return j.t().matmul(j)


@pytest.mark.parametrize("model_family", ["single", "dual"])
def test_wave1d_provider_jvp_vjp_are_consistent(monkeypatch: pytest.MonkeyPatch, model_family: str):
    torch.manual_seed(20260331)
    mod = _load_wave1d_module(monkeypatch, model_family=model_family)

    provider = mod.wave_factory(None).providers[0]
    provider.prepare_epoch(0, device=mod.device)
    cache = provider.build_cache()

    n_pde = int(provider._pde_bc_counts(cache)[2])
    n_bc = int(provider._pde_bc_counts(cache)[5])
    n_ic = int(cache.get("n_ic", 0))
    n_iv = int(cache.get("n_iv", 0))
    assert n_pde > 0
    assert n_iv > 0

    total_rows = cache["r"].numel()
    base_rows = n_pde + n_bc + n_ic
    pde_slice = slice(0, n_pde)
    iv_slice = slice(base_rows, base_rows + n_iv)
    assert iv_slice.stop <= total_rows

    v = torch.randn(provider.num_parameters(), device=mod.device, dtype=mod.dtype)
    Jv = provider.jvp(cache, v).reshape(-1)
    Jv_fd = _fd_residual_jvp(provider, v, eps=1e-6, wave_module=mod)

    if model_family == "single":
        assert torch.allclose(Jv[pde_slice], Jv_fd[pde_slice], atol=5e-6, rtol=2e-4), (
            f"{model_family} PDE-row FD mismatch: "
            f"max|Δ|={float((Jv[pde_slice] - Jv_fd[pde_slice]).abs().max())}"
        )
    assert torch.allclose(Jv[iv_slice], Jv_fd[iv_slice], atol=5e-6, rtol=2e-4), (
        f"{model_family} IV-row FD mismatch: "
        f"max|Δ|={float((Jv[iv_slice] - Jv_fd[iv_slice]).abs().max())}"
    )

    w_pde = torch.randn(n_pde, device=mod.device, dtype=mod.dtype)
    w_full = torch.zeros(total_rows, device=mod.device, dtype=mod.dtype)
    w_full[pde_slice] = w_pde
    lhs_pde = torch.dot(Jv[pde_slice], w_pde)
    rhs_pde = torch.dot(v.reshape(-1), provider.vjp(cache, w_full).reshape(-1))
    assert torch.allclose(lhs_pde, rhs_pde, atol=1e-9, rtol=0.0), (
        f"{model_family} PDE-row adjoint mismatch: |Δ|={float((lhs_pde - rhs_pde).abs())}"
    )

    w_iv = torch.randn(n_iv, device=mod.device, dtype=mod.dtype)
    w_full.zero_()
    w_full[iv_slice] = w_iv
    lhs_iv = torch.dot(Jv[iv_slice], w_iv)
    rhs_iv = torch.dot(v.reshape(-1), provider.vjp(cache, w_full).reshape(-1))
    if model_family == "single":
        assert torch.allclose(lhs_iv, rhs_iv, atol=1e-9, rtol=0.0), (
            f"{model_family} IV-row adjoint mismatch: |Δ|={float((lhs_iv - rhs_iv).abs())}"
        )
    else:
        assert torch.allclose(lhs_iv, rhs_iv, atol=1e-6, rtol=2e-2), (
            f"{model_family} IV-row adjoint mismatch: |Δ|={float((lhs_iv - rhs_iv).abs())}"
        )


@pytest.mark.parametrize("model_family", ["single", "dual"])
def test_wave1d_provider_dense_diag_match_basis_jvp(monkeypatch: pytest.MonkeyPatch, model_family: str):
    torch.manual_seed(20260401)
    mod = _load_wave1d_module(monkeypatch, model_family=model_family)

    provider = mod.wave_factory(None).providers[0]
    provider.prepare_epoch(0, device=mod.device)
    cache = provider.build_cache()

    h_ref = _jtj_from_basis_jvp(provider, cache, device=mod.device, dtype=mod.dtype)
    d_ref = torch.diag(h_ref)

    h_an = provider.dense(cache, out_dim=None)
    d_an = provider.diag(cache, out_dim=None)

    assert torch.allclose(d_an, d_ref, atol=1e-8, rtol=0.0), (
        f"{model_family} Wave1D diag mismatch: max|Δ|={float((d_an - d_ref).abs().max())}"
    )
    assert torch.allclose(h_an, h_ref, atol=1e-8, rtol=0.0), (
        f"{model_family} Wave1D dense mismatch: max|Δ|={float((h_an - h_ref).abs().max())}"
    )
