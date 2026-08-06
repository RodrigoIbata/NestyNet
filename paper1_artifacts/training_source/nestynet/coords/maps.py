# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Differentiable coordinate / feature maps.

These maps are meant to be *small*, torch-native building blocks that can be
inserted in front of any residual-oriented provider.

Design goals
------------
* Support common physics coordinate needs (angles, frames, safe spherical reps).
* Provide Jacobians and (weighted) Hessians so that wrappers can apply
  chain-rule correct input-derivative operators.

All maps follow the same convention:
    x : (B, Nx)
    z : (B, Nz) = map.forward(x)
    J : (B, Nz, Nx) = ∂z/∂x

The ``weighted_hessian`` method computes a contraction of the map's second
derivatives with an upstream weight vector ``w``:

    H_w(x) = Σ_k w_k * ∂² z_k / ∂x²

so that higher-order chain rules can be written without building full per-output
Hessians.
"""

from __future__ import annotations

import math
from itertools import product
from typing import List, Optional, Sequence

import torch
from torch import Tensor


class CoordinateMap:
    """Protocol-ish base class for coordinate maps.

    Subclasses should implement ``forward`` and either implement analytic
    ``jacobian`` / ``weighted_hessian`` or accept the default implementations
    (which raise NotImplementedError).
    """

    name: str = "coordinate_map"

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def jacobian(self, x: Tensor) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__}.jacobian not implemented")

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        """Return Σ_k w_k * H_x(z_k).

        Parameters
        ----------
        x : Tensor
            Input coordinates, shape (B, Nx).
        w : Tensor
            Upstream weights, shape (B, ..., Nz).

        Returns
        -------
        Tensor
            Weighted Hessian, shape (B, ..., Nx, Nx).
        """
        raise NotImplementedError(f"{type(self).__name__}.weighted_hessian not implemented")

    # Convenience
    def __call__(self, x: Tensor) -> Tensor:
        return self.forward(x)


class IdentityMap(CoordinateMap):
    name = "identity"

    def forward(self, x: Tensor) -> Tensor:
        return x

    def jacobian(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("IdentityMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        I = torch.eye(Nx, device=x.device, dtype=x.dtype)
        return I.unsqueeze(0).expand(B, Nx, Nx).contiguous()

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("IdentityMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        lead = w.shape[:-1]
        out = torch.zeros(*lead, Nx, Nx, device=x.device, dtype=x.dtype)
        return out


class SelectMap(CoordinateMap):
    """Select a subset of input columns."""

    def __init__(self, idxs: Sequence[int], *, name: Optional[str] = None):
        self.idxs = [int(i) for i in idxs]
        self.name = name or f"select[{','.join(map(str, self.idxs))}]"

    def forward(self, x: Tensor) -> Tensor:
        return x.index_select(-1, torch.as_tensor(self.idxs, device=x.device))

    def jacobian(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("SelectMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        Nz = len(self.idxs)
        J = torch.zeros(B, Nz, Nx, device=x.device, dtype=x.dtype)
        for r, j in enumerate(self.idxs):
            J[:, r, j] = 1.0
        return J

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("SelectMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        lead = w.shape[:-1]
        return torch.zeros(*lead, Nx, Nx, device=x.device, dtype=x.dtype)


class AffineMap(CoordinateMap):
    """Elementwise affine transform: z = (x - center) / scale."""

    def __init__(self, center: float | Tensor | None = None, scale: float | Tensor | None = None, *, name: str | None = None):
        self.center = center
        self.scale = scale
        self.name = name or "affine"

    def forward(self, x: Tensor) -> Tensor:
        c = 0.0 if self.center is None else self._as_like(self.center, x)
        s = 1.0 if self.scale is None else self._as_like(self.scale, x)
        s = torch.as_tensor(s, device=x.device, dtype=x.dtype)
        if torch.any(s == 0):
            raise ValueError("AffineMap: scale contains zeros")
        return (x - c) / s

    def jacobian(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("AffineMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        s = 1.0 if self.scale is None else self._as_like(self.scale, x)
        s = torch.as_tensor(s, device=x.device, dtype=x.dtype)
        if s.ndim == 0:
            diag = (1.0 / s) * torch.ones(Nx, device=x.device, dtype=x.dtype)
        else:
            if s.shape[-1] != Nx:
                raise ValueError("AffineMap: scale must be scalar or shape (Nx,)")
            diag = 1.0 / s
        I = torch.eye(Nx, device=x.device, dtype=x.dtype)
        J0 = I * diag.view(-1, 1)  # (Nx,Nx)
        return J0.unsqueeze(0).expand(B, Nx, Nx).contiguous()

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("AffineMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        lead = w.shape[:-1]
        return torch.zeros(*lead, Nx, Nx, device=x.device, dtype=x.dtype)

    @staticmethod
    def _as_like(v: float | Tensor, x: Tensor) -> Tensor:
        t = torch.as_tensor(v, device=x.device, dtype=x.dtype)
        return t


class LinearAffineMap(CoordinateMap):
    """Rectangular affine projection: ``z = (x - center) @ matrix.T + offset``.

    Unlike :class:`AffineMap`, this map can change dimension. It is the generic
    linear coordinate primitive used for projections, oblique coordinates, and
    centered quotient charts.
    """

    def __init__(
        self,
        matrix: Tensor,
        *,
        center: float | Tensor | None = None,
        offset: float | Tensor | None = None,
        name: str | None = None,
    ):
        M = torch.as_tensor(matrix)
        if M.ndim != 2:
            raise ValueError("LinearAffineMap expects matrix with shape (Nz,Nx)")
        self.matrix = M
        self.center = center
        self.offset = offset
        self.name = name or "linear_affine"

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("LinearAffineMap expects x with shape (B,Nx)")
        M = self.matrix.to(device=x.device, dtype=x.dtype)
        if M.shape[1] != x.shape[1]:
            raise ValueError(f"LinearAffineMap: matrix input dim {M.shape[1]} != x dim {x.shape[1]}")
        c = _as_vector_like(self.center, x, x.shape[1], "center") if self.center is not None else 0.0
        z = (x - c) @ M.T
        if self.offset is not None:
            z = z + _as_vector_like(self.offset, x, M.shape[0], "offset")
        return z

    def jacobian(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("LinearAffineMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        M = self.matrix.to(device=x.device, dtype=x.dtype)
        if M.shape[1] != Nx:
            raise ValueError(f"LinearAffineMap: matrix input dim {M.shape[1]} != x dim {Nx}")
        return M.unsqueeze(0).expand(B, M.shape[0], Nx).contiguous()

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("LinearAffineMap expects x with shape (B,Nx)")
        M = self.matrix.to(device=x.device, dtype=x.dtype)
        if w.shape[-1] != M.shape[0]:
            raise ValueError(f"LinearAffineMap.weighted_hessian: w last dim {w.shape[-1]} != Nz={M.shape[0]}")
        lead = w.shape[:-1]
        return torch.zeros(*lead, x.shape[1], x.shape[1], device=x.device, dtype=x.dtype)


class RotateMap(CoordinateMap):
    """Linear rotation / mixing: z = x @ Rᵀ.

    Parameters
    ----------
    R : Tensor
        Matrix of shape (Nx,Nx). Rows correspond to output axes.
    """

    def __init__(self, R: Tensor, *, name: str | None = None):
        R = torch.as_tensor(R)
        if R.ndim != 2 or R.shape[0] != R.shape[1]:
            raise ValueError("RotateMap expects a square matrix R")
        self.R = R
        self.name = name or "rotate"

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("RotateMap expects x with shape (B,Nx)")
        R = self.R.to(device=x.device, dtype=x.dtype)
        return x @ R.T

    def jacobian(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("RotateMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        R = self.R.to(device=x.device, dtype=x.dtype)
        return R.unsqueeze(0).expand(B, Nx, Nx).contiguous()

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("RotateMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        lead = w.shape[:-1]
        return torch.zeros(*lead, Nx, Nx, device=x.device, dtype=x.dtype)


class QuadraticFormMap(CoordinateMap):
    """Quadratic-form coordinates: ``z_k = (x-center)^T Q_k (x-center)``.

    ``forms`` may have shape ``(Nx,Nx)`` for one coordinate or
    ``(Nz,Nx,Nx)`` for several coordinates. Forms are symmetrized by default
    because the antisymmetric part does not contribute to the scalar quadratic
    form.
    """

    def __init__(
        self,
        forms: Tensor,
        *,
        center: float | Tensor | None = None,
        symmetrize: bool = True,
        name: str | None = None,
    ):
        Q = torch.as_tensor(forms)
        if Q.ndim == 2:
            Q = Q.unsqueeze(0)
        if Q.ndim != 3 or Q.shape[-1] != Q.shape[-2]:
            raise ValueError("QuadraticFormMap expects forms with shape (Nx,Nx) or (Nz,Nx,Nx)")
        if symmetrize:
            Q = 0.5 * (Q + Q.transpose(-1, -2))
        self.forms = Q
        self.center = center
        self.symmetrize = bool(symmetrize)
        self.name = name or f"quadratic_form({Q.shape[0]})"

    def _shifted(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if x.ndim != 2:
            raise ValueError("QuadraticFormMap expects x with shape (B,Nx)")
        Q = self.forms.to(device=x.device, dtype=x.dtype)
        if Q.shape[-1] != x.shape[1]:
            raise ValueError(f"QuadraticFormMap: form dim {Q.shape[-1]} != x dim {x.shape[1]}")
        c = _as_vector_like(self.center, x, x.shape[1], "center") if self.center is not None else 0.0
        return x - c, Q

    def forward(self, x: Tensor) -> Tensor:
        v, Q = self._shifted(x)
        return torch.einsum("bi,kij,bj->bk", v, Q, v)

    def jacobian(self, x: Tensor) -> Tensor:
        v, Q = self._shifted(x)
        return 2.0 * torch.einsum("bi,kij->bkj", v, Q)

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("QuadraticFormMap expects x with shape (B,Nx)")
        Q = self.forms.to(device=x.device, dtype=x.dtype)
        if Q.shape[-1] != x.shape[1]:
            raise ValueError(f"QuadraticFormMap: form dim {Q.shape[-1]} != x dim {x.shape[1]}")
        if w.shape[-1] != Q.shape[0]:
            raise ValueError(f"QuadraticFormMap.weighted_hessian: w last dim {w.shape[-1]} != Nz={Q.shape[0]}")
        return 2.0 * torch.einsum("...k,kij->...ij", w, Q)


class LogMonomialMap(CoordinateMap):
    """Log-power-product coordinates with explicit domain policy.

    For powers ``P`` with shape ``(Nz,Nx)``, this map computes

    ``z_k = sum_j P[k,j] * log(arg_j)``.

    With ``domain='signed'``, ``arg_j = sign_j * (x_j - center_j)`` and all
    arguments must be larger than ``eps``. With ``domain='abs'``, the map uses
    ``arg_j = abs(x_j - center_j)`` and requires ``abs(x_j-center_j) > eps``.
    The derivative formula is the same away from the excluded singular strata.
    """

    def __init__(
        self,
        powers: Tensor,
        *,
        signs: float | Tensor | None = None,
        center: float | Tensor | None = None,
        eps: float = 0.0,
        domain: str = "signed",
        name: str | None = None,
    ):
        P = torch.as_tensor(powers)
        if P.ndim == 1:
            P = P.unsqueeze(0)
        if P.ndim != 2:
            raise ValueError("LogMonomialMap expects powers with shape (Nx,) or (Nz,Nx)")
        if domain not in {"signed", "abs"}:
            raise ValueError("LogMonomialMap domain must be 'signed' or 'abs'")
        self.powers = P
        self.signs = signs
        self.center = center
        self.eps = float(eps)
        self.domain = str(domain)
        self.name = name or f"log_monomial({P.shape[0]})"

    def _shifted(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if x.ndim != 2:
            raise ValueError("LogMonomialMap expects x with shape (B,Nx)")
        P = self.powers.to(device=x.device, dtype=x.dtype)
        if P.shape[1] != x.shape[1]:
            raise ValueError(f"LogMonomialMap: powers input dim {P.shape[1]} != x dim {x.shape[1]}")
        c = _as_vector_like(self.center, x, x.shape[1], "center") if self.center is not None else 0.0
        v = x - c
        if self.domain == "abs":
            arg = v.abs()
        else:
            s = _as_vector_like(self.signs, x, x.shape[1], "signs") if self.signs is not None else 1.0
            arg = v * s
        if bool(torch.any(arg <= self.eps).item()):
            raise ValueError("LogMonomialMap: input violates domain or eps exclusion")
        return v, arg, P

    def forward(self, x: Tensor) -> Tensor:
        _v, arg, P = self._shifted(x)
        return torch.log(arg) @ P.T

    def jacobian(self, x: Tensor) -> Tensor:
        v, _arg, P = self._shifted(x)
        return P.unsqueeze(0) / v.unsqueeze(1)

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        v, _arg, P = self._shifted(x)
        if w.shape[-1] != P.shape[0]:
            raise ValueError(f"LogMonomialMap.weighted_hessian: w last dim {w.shape[-1]} != Nz={P.shape[0]}")
        coeff = torch.einsum("...k,kj->...j", w, P)
        diag = -coeff / (v * v).view(v.shape[0], *([1] * (coeff.ndim - 2)), v.shape[1])
        H = torch.zeros(*w.shape[:-1], v.shape[1], v.shape[1], device=x.device, dtype=x.dtype)
        idx = torch.arange(v.shape[1], device=x.device)
        H[..., idx, idx] = diag
        return H


class AngleFourierMap(CoordinateMap):
    """Encode selected angular coordinates with Fourier features.

    Output ordering
    ---------------
    1) All non-angle input dimensions in their original order (if keep_other=True)
    2) For each angle index (in the provided order):
         [theta] (optional) + [sin(kωθ), cos(kωθ)] for k=1..K

    This map is intentionally simple and stable; it avoids discontinuities at 2π.
    """

    def __init__(
        self,
        angle_idxs: Sequence[int],
        K: int = 1,
        *,
        period: float = 2.0 * math.pi,
        include_raw: bool = False,
        keep_other: bool = True,
        name: str | None = None,
    ):
        if K <= 0:
            raise ValueError("AngleFourierMap: K must be >= 1")
        self.angle_idxs = [int(i) for i in angle_idxs]
        self.K = int(K)
        self.period = float(period)
        self.include_raw = bool(include_raw)
        self.keep_other = bool(keep_other)
        self.name = name or f"angle_fourier(K={K},n={len(self.angle_idxs)})"

    def _omega(self, x: Tensor) -> Tensor:
        return x.new_tensor(2.0 * math.pi / self.period)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("AngleFourierMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        dev = x.device
        ang = torch.as_tensor(self.angle_idxs, device=dev, dtype=torch.long)
        # non-angle columns
        if self.keep_other:
            mask = torch.ones(Nx, device=dev, dtype=torch.bool)
            mask[ang] = False
            other = x[:, mask]
        else:
            other = x[:, :0]

        theta = x.index_select(-1, ang)  # (B,Na)
        ω = self._omega(x)
        feats: List[Tensor] = []
        if self.include_raw:
            feats.append(theta)
        # Build [sin, cos] pairs for k=1..K
        ks = torch.arange(1, self.K + 1, device=dev, dtype=x.dtype).view(1, 1, -1)
        a = theta.unsqueeze(-1) * (ω * ks)  # (B,Na,K)
        feats.append(torch.sin(a).reshape(B, -1))
        feats.append(torch.cos(a).reshape(B, -1))
        ang_feats = torch.cat(feats, dim=-1) if len(feats) > 1 else feats[0]
        return torch.cat([other, ang_feats], dim=-1)

    def jacobian(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("AngleFourierMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        dev = x.device
        ang = torch.as_tensor(self.angle_idxs, device=dev, dtype=torch.long)
        Na = int(ang.numel())
        ω = self._omega(x)

        # Determine output dimension
        n_other = Nx - Na if self.keep_other else 0
        per_angle = (1 if self.include_raw else 0) + 2 * self.K
        Nz = n_other + Na * per_angle

        J = torch.zeros(B, Nz, Nx, device=dev, dtype=x.dtype)

        # other dims: identity rows
        if self.keep_other:
            mask = torch.ones(Nx, device=dev, dtype=torch.bool)
            mask[ang] = False
            other_idxs = torch.arange(Nx, device=dev, dtype=torch.long)[mask]
            for r, j in enumerate(other_idxs.tolist()):
                J[:, r, j] = 1.0

        theta = x.index_select(-1, ang)  # (B,Na)
        ks = torch.arange(1, self.K + 1, device=dev, dtype=x.dtype).view(1, 1, -1)
        a = theta.unsqueeze(-1) * (ω * ks)  # (B,Na,K)
        # Derivatives w.r.t each theta column
        d_sin = (ω * ks) * torch.cos(a)  # (B,Na,K)
        d_cos = -(ω * ks) * torch.sin(a)  # (B,Na,K)

        row0 = n_other
        for ia, j in enumerate(self.angle_idxs):
            base = row0 + ia * per_angle
            off = 0
            if self.include_raw:
                J[:, base, j] = 1.0
                off = 1
            # sin block
            for k in range(self.K):
                J[:, base + off + k, j] = d_sin[:, ia, k]
            # cos block
            for k in range(self.K):
                J[:, base + off + self.K + k, j] = d_cos[:, ia, k]
        return J

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("AngleFourierMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        dev = x.device
        ang = torch.as_tensor(self.angle_idxs, device=dev, dtype=torch.long)
        Na = int(ang.numel())
        ω = self._omega(x)

        lead = w.shape[:-1]
        # Determine output dim and row offsets
        n_other = Nx - Na if self.keep_other else 0
        per_angle = (1 if self.include_raw else 0) + 2 * self.K
        Nz = n_other + Na * per_angle
        if w.shape[-1] != Nz:
            raise ValueError(f"AngleFourierMap.weighted_hessian: w last dim {w.shape[-1]} != Nz={Nz}")

        # We'll build only a diagonal Hessian in x-space
        H = torch.zeros(*lead, Nx, Nx, device=dev, dtype=x.dtype)
        if Na == 0:
            return H

        theta = x.index_select(-1, ang)  # (B,Na)
        ks = torch.arange(1, self.K + 1, device=dev, dtype=x.dtype).view(1, 1, -1)
        a = theta.unsqueeze(-1) * (ω * ks)  # (B,Na,K)

        # second derivatives for features
        d2_sin = -((ω * ks) ** 2) * torch.sin(a)  # (B,Na,K)
        d2_cos = -((ω * ks) ** 2) * torch.cos(a)  # (B,Na,K)

        row0 = n_other
        # weights can have extra leading dims beyond B; broadcast theta terms accordingly
        # We'll iterate over angles (Na is typically small) and use broadcasting for lead dims.
        for ia, j in enumerate(self.angle_idxs):
            base = row0 + ia * per_angle
            off = 1 if self.include_raw else 0
            # w_sin : (...,K), w_cos : (...,K)
            w_sin = w[..., base + off : base + off + self.K]
            w_cos = w[..., base + off + self.K : base + off + 2 * self.K]

            # d2 terms broadcast to lead dims: (B,1..,K)
            d2s = d2_sin[:, ia, :].view(B, *([1] * (len(lead) - 1)), self.K) if len(lead) > 1 else d2_sin[:, ia, :]
            d2c = d2_cos[:, ia, :].view(B, *([1] * (len(lead) - 1)), self.K) if len(lead) > 1 else d2_cos[:, ia, :]

            contrib = (w_sin * d2s).sum(dim=-1) + (w_cos * d2c).sum(dim=-1)  # (lead)
            # place on diagonal for this input coordinate
            H[..., j, j] = H[..., j, j] + contrib
        return H


class SafeUnitVectorMap(CoordinateMap):
    """Stable spherical-like features from a 3-vector.

    Given indices (ix,iy,iz) inside x, compute:
        r = sqrt(x^2 + y^2 + z^2 + eps^2)
        u = (x,y,z)/r

    Output ordering:
      1) all non-(ix,iy,iz) dims in original order (if keep_other=True)
      2) radial feature (r or log(r))
      3) u_x, u_y, u_z
    """

    def __init__(
        self,
        idxs_xyz: Sequence[int],
        *,
        eps: float = 1e-8,
        log_r: bool = True,
        keep_other: bool = True,
        name: str | None = None,
    ):
        if len(idxs_xyz) != 3:
            raise ValueError("SafeUnitVectorMap expects exactly 3 indices")
        self.idxs_xyz = [int(i) for i in idxs_xyz]
        self.eps = float(eps)
        self.log_r = bool(log_r)
        self.keep_other = bool(keep_other)
        self.name = name or ("safe_unitvec_logr" if self.log_r else "safe_unitvec_r")

    def _split(self, x: Tensor):
        if x.ndim != 2:
            raise ValueError("SafeUnitVectorMap expects x with shape (B,Nx)")
        dev = x.device
        idx = torch.as_tensor(self.idxs_xyz, device=dev, dtype=torch.long)
        p = x.index_select(-1, idx)  # (B,3)
        return idx, p

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("SafeUnitVectorMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        idx, p = self._split(x)
        s = (p * p).sum(dim=-1, keepdim=True) + (p.new_tensor(self.eps) ** 2)
        r = torch.sqrt(s)
        u = p / r
        radial = torch.log(r) if self.log_r else r

        if self.keep_other:
            mask = torch.ones(Nx, device=x.device, dtype=torch.bool)
            mask[idx] = False
            other = x[:, mask]
        else:
            other = x[:, :0]
        return torch.cat([other, radial, u], dim=-1)

    def jacobian(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("SafeUnitVectorMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        dev = x.device
        idx, p = self._split(x)
        s = (p * p).sum(dim=-1, keepdim=True) + (p.new_tensor(self.eps) ** 2)
        r = torch.sqrt(s)  # (B,1)
        r1 = 1.0 / r
        r2 = r1 * r1
        r3 = r2 * r1

        # output dims
        n_other = Nx - 3 if self.keep_other else 0
        Nz = n_other + 4
        J = torch.zeros(B, Nz, Nx, device=dev, dtype=x.dtype)

        # other dims identity
        if self.keep_other:
            mask = torch.ones(Nx, device=dev, dtype=torch.bool)
            mask[idx] = False
            other_idxs = torch.arange(Nx, device=dev, dtype=torch.long)[mask]
            for rrow, j in enumerate(other_idxs.tolist()):
                J[:, rrow, j] = 1.0

        # radial row
        if self.log_r:
            # d log r / d p_j = p_j / r^2
            d_rad = p * r2
        else:
            # d r / d p_j = p_j / r
            d_rad = p * r1

        # u rows: du_i/dp_j = δ_ij/r - p_i p_j / r^3
        I = torch.eye(3, device=dev, dtype=x.dtype).unsqueeze(0).expand(B, 3, 3)
        outer = p.unsqueeze(-1) * p.unsqueeze(-2)  # (B,3,3)
        du = I * r1.unsqueeze(-1) - outer * r3.unsqueeze(-1)  # (B,3,3)

        # scatter into full J
        jx, jy, jz = (int(self.idxs_xyz[0]), int(self.idxs_xyz[1]), int(self.idxs_xyz[2]))
        cols = [jx, jy, jz]
        base = n_other
        for c, j in enumerate(cols):
            J[:, base + 0, j] = d_rad[:, c]
        # u rows
        for i in range(3):
            for c, j in enumerate(cols):
                J[:, base + 1 + i, j] = du[:, i, c]
        return J

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("SafeUnitVectorMap expects x with shape (B,Nx)")
        B, Nx = x.shape
        dev = x.device
        idx, p = self._split(x)
        s = (p * p).sum(dim=-1, keepdim=True) + (p.new_tensor(self.eps) ** 2)
        r = torch.sqrt(s)  # (B,1)

        n_other = Nx - 3 if self.keep_other else 0
        Nz = n_other + 4
        if w.shape[-1] != Nz:
            raise ValueError(f"SafeUnitVectorMap.weighted_hessian: w last dim {w.shape[-1]} != Nz={Nz}")

        lead = w.shape[:-1]
        # Output Hessian in full x-space
        H = torch.zeros(*lead, Nx, Nx, device=dev, dtype=x.dtype)

        # Extract weights for [radial, u]
        w_rad = w[..., n_other + 0]  # (B, ...)
        w_u = w[..., n_other + 1 : n_other + 4]  # (B, ..., 3)

        # Broadcast p and r factors to match lead dims
        extra = w_rad.shape[1:]  # lead dims after B
        pB = p.view(B, *([1] * len(extra)), 3)
        rB = r.view(B, *([1] * len(extra)), 1)
        r1 = 1.0 / rB
        r2 = r1 * r1
        r3 = r2 * r1
        r4 = r2 * r2
        r5 = r4 * r1

        I = torch.eye(3, device=dev, dtype=x.dtype).view(1, *([1] * len(extra)), 3, 3)
        outer = pB.unsqueeze(-1) * pB.unsqueeze(-2)  # (B, ..., 3, 3)

        # H for radial feature
        if self.log_r:
            # H_logr = I / r^2 - 2 outer / r^4
            Hrad = I * r2.unsqueeze(-1) - 2.0 * outer * r4.unsqueeze(-1)
        else:
            # H_r = I / r - outer / r^3
            Hrad = I * r1.unsqueeze(-1) - outer * r3.unsqueeze(-1)

        # H contribution from u components (weighted sum)
        # Using the compact weighted formula:
        #   H_u_sum = -r^{-3}(w_u⊗p + p⊗w_u) - r^{-3}(w_u·p) I + 3 r^{-5}(w_u·p) (p⊗p)
        w_uB = w_u  # already broadcastable
        # ensure w_u has last dim 3
        if w_uB.shape[-1] != 3:
            raise ValueError("SafeUnitVectorMap.weighted_hessian: expected w_u last dim == 3")
        # dot = w_u·p
        dot = (w_uB * pB).sum(dim=-1, keepdim=True)  # (B,...,1)
        wu_outer_p = w_uB.unsqueeze(-1) * pB.unsqueeze(-2)  # (B,...,3,3) with rows indexed by u-component
        p_outer_wu = pB.unsqueeze(-1) * w_uB.unsqueeze(-2)
        Hu = -r3.unsqueeze(-1) * (wu_outer_p + p_outer_wu) - r3.unsqueeze(-1) * dot.unsqueeze(-1) * I + 3.0 * r5.unsqueeze(-1) * dot.unsqueeze(-1) * outer

        # Combine
        Hsub = w_rad.unsqueeze(-1).unsqueeze(-1) * Hrad + Hu  # (B,...,3,3)

        # Scatter into full H
        cols = [int(self.idxs_xyz[0]), int(self.idxs_xyz[1]), int(self.idxs_xyz[2])]
        for a in range(3):
            ia = cols[a]
            for b in range(3):
                ib = cols[b]
                H[..., ia, ib] = H[..., ia, ib] + Hsub[..., a, b]
        return H


class ConcatMap(CoordinateMap):
    """Concatenate multiple maps applied to the same input x."""

    def __init__(self, maps: Sequence[CoordinateMap], *, name: str | None = None):
        self.maps = list(maps)
        self.name = name or "concat(" + "+".join(getattr(m, "name", type(m).__name__) for m in self.maps) + ")"

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([m.forward(x) for m in self.maps], dim=-1)

    def jacobian(self, x: Tensor) -> Tensor:
        Js = [m.jacobian(x) for m in self.maps]
        return torch.cat(Js, dim=1)

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        # Split weights along Nz
        if w.ndim < 2:
            raise ValueError("ConcatMap.weighted_hessian expects w with shape (B,...,Nz)")
        # determine slice sizes
        z_sizes = [int(m.forward(x[:1]).shape[-1]) for m in self.maps]
        if sum(z_sizes) != w.shape[-1]:
            raise ValueError("ConcatMap.weighted_hessian: w last dim does not match concatenated Nz")
        parts = []
        off = 0
        for m, n in zip(self.maps, z_sizes):
            wi = w[..., off : off + n]
            parts.append(m.weighted_hessian(x, wi))
            off += n
        out = parts[0]
        for p in parts[1:]:
            out = out + p
        return out


class ChainMap(CoordinateMap):
    """Compose two maps: z = m2(m1(x))."""

    def __init__(self, m1: CoordinateMap, m2: CoordinateMap, *, name: str | None = None):
        self.m1 = m1
        self.m2 = m2
        self.name = name or f"chain({getattr(m1,'name',type(m1).__name__)}→{getattr(m2,'name',type(m2).__name__)})"

    def forward(self, x: Tensor) -> Tensor:
        return self.m2.forward(self.m1.forward(x))

    def jacobian(self, x: Tensor) -> Tensor:
        y = self.m1.forward(x)
        J1 = self.m1.jacobian(x)  # (B,N1,Nx)
        J2 = self.m2.jacobian(y)  # (B,N2,N1)
        return torch.bmm(J2, J1)

    def weighted_hessian(self, x: Tensor, w: Tensor) -> Tensor:
        y = self.m1.forward(x)
        J1 = self.m1.jacobian(x)  # (B,N1,Nx)
        J2 = self.m2.jacobian(y)  # (B,N2,N1)

        # First term: J1ᵀ (Σ_k w_k H_y(z_k)) J1
        H2w = self.m2.weighted_hessian(y, w)  # (B,...,N1,N1)
        # We only support w with shape (B,N2) or (B,O,N2) for now.
        if H2w.ndim == 3:
            # (B,N1,N1)
            term1 = torch.einsum("bni,bnm,bmj->bij", J1, H2w, J1)
        elif H2w.ndim == 4:
            # (B,O,N1,N1)
            term1 = torch.einsum("bni,bonm,bmj->boij", J1, H2w, J1)
        else:
            raise ValueError("ChainMap.weighted_hessian: unsupported weight shape")

        # Second term: Σ_i g_y[i] H_x(y_i) with g_y = J2ᵀ w
        if w.ndim == 2:
            gy = torch.bmm(w.unsqueeze(1), J2).squeeze(1)  # (B,N1)
        elif w.ndim == 3:
            # (B,O,N2) -> (B,O,N1)
            gy = torch.einsum("bon,bnm->bom", w, J2)
        else:
            raise ValueError("ChainMap.weighted_hessian: unsupported w shape")

        term2 = self.m1.weighted_hessian(x, gy)
        return term1 + term2


def autograd_coordinate_map_jacobian(coord_map: CoordinateMap, x: Tensor) -> Tensor:
    """Reference Jacobian for a per-sample coordinate map using torch autograd."""

    if x.ndim != 2:
        raise ValueError("autograd_coordinate_map_jacobian expects x with shape (B,Nx)")
    x_req = x.detach().clone().requires_grad_(True)
    z = coord_map.forward(x_req)
    if z.ndim != 2:
        raise ValueError("coord_map.forward must return shape (B,Nz)")
    rows = []
    for k in range(z.shape[1]):
        g = torch.autograd.grad(z[:, k].sum(), x_req, retain_graph=True, create_graph=False)[0]
        rows.append(g.unsqueeze(1))
    return torch.cat(rows, dim=1)


def autograd_coordinate_map_weighted_hessian(coord_map: CoordinateMap, x: Tensor, w: Tensor) -> Tensor:
    """Reference weighted Hessian contraction using torch autograd.

    Supports the same weight shape convention as ``CoordinateMap``:
    ``w`` has shape ``(B, ..., Nz)`` and the return value has shape
    ``(B, ..., Nx, Nx)``.
    """

    if x.ndim != 2:
        raise ValueError("autograd_coordinate_map_weighted_hessian expects x with shape (B,Nx)")
    if w.ndim < 2:
        raise ValueError("weighted Hessian reference expects w with shape (B,...,Nz)")
    if w.shape[0] != x.shape[0]:
        raise ValueError(f"w batch dim {w.shape[0]} != x batch dim {x.shape[0]}")
    x_req = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().to(device=x.device, dtype=x.dtype)
    z = coord_map.forward(x_req)
    if z.ndim != 2:
        raise ValueError("coord_map.forward must return shape (B,Nz)")
    if w_ref.shape[-1] != z.shape[-1]:
        raise ValueError(f"w last dim {w_ref.shape[-1]} != Nz={z.shape[-1]}")

    B, Nx = x.shape
    extra_shape = tuple(int(s) for s in w_ref.shape[1:-1])
    H = torch.zeros(B, *extra_shape, Nx, Nx, device=x.device, dtype=x.dtype)
    extra_indices = product(*[range(s) for s in extra_shape]) if extra_shape else [()]
    for idx in extra_indices:
        wi = w_ref[(slice(None),) + tuple(idx) + (slice(None),)]
        scalar = torch.sum(z * wi)
        g = torch.autograd.grad(scalar, x_req, retain_graph=True, create_graph=True)[0]
        out_idx = (slice(None),) + tuple(idx) + (slice(None), slice(None))
        if not g.requires_grad:
            H[out_idx] = 0.0
            continue
        rows = []
        for j in range(Nx):
            gj = g[:, j]
            if gj.requires_grad:
                row = torch.autograd.grad(gj.sum(), x_req, retain_graph=True, create_graph=False)[0]
            else:
                row = torch.zeros_like(x_req)
            rows.append(row.unsqueeze(-2))
        H[out_idx] = torch.cat(rows, dim=-2)
    return H


def check_coordinate_map_derivatives(
    coord_map: CoordinateMap,
    x: Tensor,
    w: Tensor | None = None,
    *,
    atol: float = 1.0e-8,
    rtol: float = 1.0e-6,
) -> dict[str, float]:
    """Compare analytic coordinate-map derivatives against autograd references.

    Raises ``AssertionError`` when the analytic Jacobian or weighted Hessian is
    outside tolerance. Returns maximum absolute errors for diagnostics.
    """

    J = coord_map.jacobian(x)
    J_ref = autograd_coordinate_map_jacobian(coord_map, x)
    jac_err = float((J - J_ref).abs().max().detach().cpu().item()) if J.numel() else 0.0
    if not torch.allclose(J, J_ref, atol=atol, rtol=rtol):
        raise AssertionError(f"{type(coord_map).__name__} jacobian mismatch: max_abs_err={jac_err:g}")

    hess_err = 0.0
    if w is not None:
        H = coord_map.weighted_hessian(x, w)
        H_ref = autograd_coordinate_map_weighted_hessian(coord_map, x, w)
        hess_err = float((H - H_ref).abs().max().detach().cpu().item()) if H.numel() else 0.0
        if not torch.allclose(H, H_ref, atol=atol, rtol=rtol):
            raise AssertionError(f"{type(coord_map).__name__} weighted_hessian mismatch: max_abs_err={hess_err:g}")
    return {"jacobian_max_abs": jac_err, "weighted_hessian_max_abs": hess_err}


def _as_vector_like(v: float | Tensor | None, x: Tensor, n: int, label: str) -> Tensor:
    if v is None:
        return torch.zeros(n, device=x.device, dtype=x.dtype)
    t = torch.as_tensor(v, device=x.device, dtype=x.dtype)
    if t.ndim == 0:
        return t
    if t.ndim != 1 or t.shape[0] != n:
        raise ValueError(f"{label} must be scalar or shape ({n},)")
    return t
