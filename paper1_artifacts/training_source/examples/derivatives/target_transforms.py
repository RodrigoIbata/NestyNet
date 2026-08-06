# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Target-coordinate transforms for MLP baselines."""

from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
import torch

IDENTITY_TRANSFORM: Dict[str, object] = {"name": "identity"}


def normalize_target_transform_name(name: Optional[str]) -> str:
    """Normalize a target transform name from CLI/checkpoint metadata."""
    if name is None:
        return "identity"
    text = str(name).strip().lower().replace("-", "_")
    if text in {"", "none", "id", "identity", "raw", "y"}:
        return "identity"
    if text in {"centered_asinh", "asinh_centered", "robust_asinh"}:
        return "centered_asinh"
    raise ValueError(
        f"Unknown target transform {name!r}. Supported: identity, centered_asinh"
    )


def robust_centered_asinh_metadata(y_train: np.ndarray) -> Dict[str, object]:
    """
    Build z = asinh((y - y0) / scale) metadata from training targets only.

    The default robust scale is 1.4826 * MAD, with conservative fallbacks for
    nearly constant targets.
    """
    y = np.asarray(y_train, dtype=np.float64).reshape(-1)
    finite = y[np.isfinite(y)]
    if finite.size == 0:
        raise ValueError("Cannot build target transform from non-finite training targets")

    y0 = float(np.median(finite))
    abs_dev = np.abs(finite - y0)
    mad = float(np.median(abs_dev))

    scale = 1.4826 * mad
    scale_source = "mad"
    if not np.isfinite(scale) or scale <= 1e-30:
        q25, q75 = np.percentile(finite, [25.0, 75.0])
        scale = float((q75 - q25) / 1.349)
        scale_source = "iqr"
    if not np.isfinite(scale) or scale <= 1e-30:
        scale = float(np.std(finite))
        scale_source = "std"
    if not np.isfinite(scale) or scale <= 1e-30:
        scale = float(np.max(np.abs(finite - y0)))
        scale_source = "max_abs_dev"
    if not np.isfinite(scale) or scale <= 1e-30:
        scale = 1.0
        scale_source = "unit_fallback"

    return {
        "name": "centered_asinh",
        "y0": y0,
        "scale": float(scale),
        "scale_source": scale_source,
        "median_abs_deviation": mad,
        "defined_from": "training_targets",
    }


def build_target_transform_metadata(
    y_train: np.ndarray,
    name: Optional[str],
) -> Dict[str, object]:
    """Create checkpoint metadata for the requested target transform."""
    normalized = normalize_target_transform_name(name)
    if normalized == "identity":
        return dict(IDENTITY_TRANSFORM)
    if normalized == "centered_asinh":
        return robust_centered_asinh_metadata(y_train)
    raise ValueError(f"Unhandled target transform {name!r}")


def target_transform_from_checkpoint(checkpoint: Dict) -> Dict[str, object]:
    """Return normalized target-transform metadata from a checkpoint."""
    meta = checkpoint.get("target_transform")
    if not meta:
        return dict(IDENTITY_TRANSFORM)
    if isinstance(meta, str):
        return {"name": normalize_target_transform_name(meta)}
    if not isinstance(meta, dict):
        raise TypeError(f"target_transform must be dict or str, got {type(meta).__name__}")

    normalized = dict(meta)
    normalized["name"] = normalize_target_transform_name(normalized.get("name"))
    if normalized["name"] == "identity":
        return dict(IDENTITY_TRANSFORM)
    if normalized["name"] == "centered_asinh":
        if "scale" not in normalized:
            raise KeyError("centered_asinh target_transform is missing 'scale'")
        if "y0" not in normalized:
            raise KeyError("centered_asinh target_transform is missing 'y0'")
        scale = float(normalized["scale"])
        if not np.isfinite(scale) or abs(scale) <= 1e-30:
            raise ValueError(f"Invalid centered_asinh scale {scale!r}")
        normalized["scale"] = scale
        normalized["y0"] = float(normalized["y0"])
        return normalized
    raise ValueError(f"Unhandled target transform metadata {meta!r}")


def transform_targets_np(y: np.ndarray, metadata: Dict[str, object]) -> np.ndarray:
    """Map physical y targets into the checkpoint training coordinate."""
    meta = target_transform_from_checkpoint({"target_transform": metadata})
    y_arr = np.asarray(y, dtype=np.float64)
    if meta["name"] == "identity":
        return y_arr
    if meta["name"] == "centered_asinh":
        return np.arcsinh((y_arr - float(meta["y0"])) / float(meta["scale"]))
    raise ValueError(f"Unhandled target transform {meta['name']!r}")


def inverse_targets_np(z: np.ndarray, metadata: Dict[str, object]) -> np.ndarray:
    """Map model outputs from training coordinate back to physical y."""
    meta = target_transform_from_checkpoint({"target_transform": metadata})
    z_arr = np.asarray(z, dtype=np.float64)
    if meta["name"] == "identity":
        return z_arr
    if meta["name"] == "centered_asinh":
        return float(meta["y0"]) + float(meta["scale"]) * np.sinh(z_arr)
    raise ValueError(f"Unhandled target transform {meta['name']!r}")


def make_torch_forward_transform(
    metadata: Dict[str, object],
) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
    """Return y = g(z) for checkpoint model outputs, or None for identity."""
    meta = target_transform_from_checkpoint({"target_transform": metadata})
    if meta["name"] == "identity":
        return None
    if meta["name"] == "centered_asinh":
        y0 = float(meta["y0"])
        scale = float(meta["scale"])

        def _forward(z: torch.Tensor) -> torch.Tensor:
            y0_t = z.new_tensor(y0)
            scale_t = z.new_tensor(scale)
            return y0_t + scale_t * torch.sinh(z)

        return _forward
    raise ValueError(f"Unhandled target transform {meta['name']!r}")


def checkpoint_transform_forward(checkpoint: Dict) -> Optional[Callable[[torch.Tensor], torch.Tensor]]:
    """Build a forward transform from checkpoint metadata."""
    return make_torch_forward_transform(target_transform_from_checkpoint(checkpoint))
