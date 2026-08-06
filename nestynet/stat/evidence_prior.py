# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Recover the persistent evidence prior precision P from a fitted optimizer.

Paper I's evidence-based regularization realizes a Gaussian stage prior as a
block-diagonal precision P = blockdiag(alpha_s R_s) over the segment-local
parameter families.  This prior is a genuine inferential prior (row-taxonomy:
"proper Gaussian prior" -- it enters both the MAP objective and the posterior
curvature), so the sister model must use it in H = J^T W J + P.  Transient LM
damping, by contrast, is never recovered here.

The prior lives in the segment-local native (TSOP) global map; this helper
returns it in the adaptor-facing OSTP order that the sister's Jacobian columns
use, ready to pass as ``SisterModel.from_fit(..., prior_precision=...)``.

Scope: the diagonal segment prior, which is the dominant regularizer.  If the
Laplace patch families (residual-space smoothness, the ``Q`` of Eq. eb_Q) are
active (``patch_lambda>0``), this helper raises rather than silently omit them
-- validate against perturbed refits before trusting a prior it cannot yet
reconstruct.
"""

from __future__ import annotations

import torch

from nestynet.adaptors.param_order import tsop_to_ostp

__all__ = [
    "evidence_conditioning_metadata",
    "evidence_prior_gradient",
    "evidence_prior_precision",
]


def evidence_conditioning_metadata(optimizer) -> dict:
    """Describe which evidence quantities were fixed or data-updated.

    The result is plain-data metadata suitable for caches and reproducibility
    records. Continuous alpha updates and discrete pruning capability are
    reported separately: fixed alpha strengths do not imply a fixed active set.
    """
    ctrl = getattr(optimizer, "evidence_controller", None)
    if ctrl is None:
        return {"enabled": False}
    cfg = ctrl.cfg
    update_every = int(getattr(cfg, "update_alpha_every_accepted", 0))
    active = tuple(int(v) for v in ctrl._active_prior_segments())
    all_prior = tuple(int(v) for v in ctrl._all_prior_segment_ids())
    pruning_configured = bool(getattr(cfg, "prune_enabled", False))
    active_set_reduced = len(active) < len(all_prior)
    anchor_mode = str(getattr(cfg, "prior_anchor_mode", "seed"))
    scale_mode = str(getattr(cfg, "prior_scale_mode", "family_rms"))
    return {
        "enabled": True,
        "alpha_updates_enabled": update_every > 0,
        "alpha_updates_performed": False if update_every <= 0 else None,
        "alpha_update_every_accepted": update_every,
        "segment_alphas": {int(s): float(ctrl.segment_alpha(int(s))) for s in active},
        "active_prior_segments": active,
        "all_prior_segments": all_prior,
        "prior_anchor_mode": anchor_mode,
        "prior_scale_mode": scale_mode,
        "prior_anchor_source": (
            "deterministic_model_seed" if anchor_mode == "seed" else anchor_mode
        ),
        "prior_anchor_data_dependent": False if anchor_mode == "seed" else None,
        "prior_template_data_dependent": (
            False if anchor_mode == "seed" and scale_mode == "family_rms" else None
        ),
        "pruning_enabled": pruning_configured,
        "pruning_configured": pruning_configured,
        # The controller proposes pruning but does not apply it.  A smaller
        # active set can also mean staged/delayed activation, so pruning cannot
        # be inferred from active counts alone without trainer provenance.
        "active_set_reduced": active_set_reduced,
        "pruning_observed": None,
        "accepted_steps": int(ctrl.state.accepted_steps),
    }


def evidence_prior_precision(optimizer, model, *, require_no_patch: bool = True) -> torch.Tensor:
    """Return the OSTP diagonal prior precision P of a fitted optimizer.

    Parameters
    ----------
    optimizer:
        A converged ``Predictive_LM_Optimizer`` fitted with
        ``evidence_cfg=EvidenceConfig(enabled=True)``.
    model:
        The fitted ``NestyNet_Model`` (for the OSTP/TSOP global map).
    require_no_patch:
        If True (default), raise when any patch family has nonzero lambda,
        since the residual-space patch precision Q is not reconstructed here.

    Returns
    -------
    A length-P tensor: the diagonal of P in OSTP order.
    """
    ctrl = getattr(optimizer, "evidence_controller", None)
    if ctrl is None:
        raise ValueError(
            "optimizer has no evidence_controller; fit with "
            "evidence_cfg=EvidenceConfig(enabled=True) to use an evidence prior"
        )
    bm = model.base_model
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if require_no_patch:
        active_patch = []
        for family, op in getattr(ctrl, "patch_operators", {}).items():
            lam = float(ctrl.patch_lambda(family))
            if lam > 0.0 and op is not None:
                active_patch.append((family, lam))
        if active_patch:
            raise NotImplementedError(
                f"active patch families {active_patch} contribute a residual-space "
                "precision Q not reconstructed here; extend evidence_prior_precision "
                "or validate against refits"
            )

    dtype = next(model.parameters()).dtype
    device = next(model.parameters()).device
    p_tsop = torch.zeros(n_params, dtype=dtype, device=device)
    for s in ctrl._active_prior_segments():
        gmap = torch.as_tensor(ctrl.segment_maps[s], device=device).long()
        alpha = float(ctrl.segment_alpha(s))
        r_diag = torch.as_tensor(ctrl.prior_scale_diag(s), dtype=dtype, device=device)
        p_tsop[gmap] = alpha * r_diag
    return tsop_to_ostp(p_tsop, bm)


def evidence_prior_gradient(optimizer, model, *, require_no_patch: bool = True) -> torch.Tensor:
    """Return the gradient of the persistent quadratic prior in OSTP order."""
    ctrl = getattr(optimizer, "evidence_controller", None)
    if ctrl is None:
        raise ValueError(
            "optimizer has no evidence_controller; fit with "
            "evidence_cfg=EvidenceConfig(enabled=True) to use an evidence prior"
        )
    if require_no_patch:
        active_patch = []
        for family, op in getattr(ctrl, "patch_operators", {}).items():
            lam = float(ctrl.patch_lambda(family))
            if lam > 0.0 and op is not None:
                active_patch.append((family, lam))
        if active_patch:
            raise NotImplementedError(
                f"active patch families {active_patch} add residual-space terms "
                "not represented by the segment-prior gradient"
            )

    bm = model.base_model
    theta = ctrl._current_theta_full().detach()
    dtype = next(model.parameters()).dtype
    device = next(model.parameters()).device
    theta = theta.to(dtype=dtype, device=device)
    gradient_tsop = torch.zeros_like(theta)
    for s in ctrl._active_prior_segments():
        gmap = torch.as_tensor(ctrl.segment_maps[s], device=device).long()
        alpha = float(ctrl.segment_alpha(s))
        center = ctrl.prior_center(int(s)).to(dtype=dtype, device=device)
        scale_diag = ctrl.prior_scale_diag(int(s)).to(dtype=dtype, device=device)
        delta = theta.index_select(0, gmap) - center
        gradient_tsop.index_add_(0, gmap, alpha * scale_diag * delta)
    return tsop_to_ostp(gradient_tsop, bm)
