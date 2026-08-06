# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Differentiable, parameterized input charts (coordinate embeddings).

A chart is an embedding ``phi_theta: R^{n_in} -> R^{n_out}`` applied to the
raw inputs before a NestyNet model. Charts carry analytic first and second
derivatives with respect to the raw inputs (so a
:class:`~nestynet.charts.charted_model.ChartedModel` can chain-rule model
derivatives back to raw coordinates) and with respect to their own parameters
(so chart parameters can be refined by Gauss-Newton through a fitted model).

Shapes (torch tensors, float64):
  build(X)          (N, n_in) -> (N, n_out)
  d_dx(X)           (N, n_out, n_in)
  d2_dx2(X)         (N, n_out, n_in, n_in)
  d_dparam(X, name) (N, n_out)
"""

from __future__ import annotations

import torch


def _as_2d(X: torch.Tensor) -> torch.Tensor:
    if X.dim() == 1:
        return X.unsqueeze(1)
    return X


class Chart:
    """Base class. Subclasses must set n_in, n_out and implement the API."""

    n_in: int
    n_out: int
    param_names: tuple[str, ...] = ()

    def build(self, X: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def d_dx(self, X: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def d2_dx2(self, X: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def d_dparam(self, X: torch.Tensor, name: str) -> torch.Tensor:
        raise NotImplementedError

    def get_param(self, name: str) -> float:
        raise NotImplementedError

    def set_param(self, name: str, value: float) -> None:
        raise NotImplementedError

    def describe(self) -> str:
        return type(self).__name__


class IdentityChart(Chart):
    """Affine normalization u = (x - center) / scale, per raw axis."""

    def __init__(self, center, scale):
        center = torch.atleast_1d(torch.as_tensor(center, dtype=torch.float64))
        scale = torch.atleast_1d(torch.as_tensor(scale, dtype=torch.float64))
        if torch.any(scale == 0):
            raise ValueError("IdentityChart scale must be nonzero")
        self.center, self.scale = center, scale
        self.n_in = self.n_out = int(center.shape[0])

    @classmethod
    def from_data(cls, X: torch.Tensor) -> "IdentityChart":
        X = _as_2d(X)
        lo = X.min(dim=0).values
        hi = X.max(dim=0).values
        scale = torch.clamp(0.5 * (hi - lo), min=1e-300)
        return cls(0.5 * (hi + lo), scale)

    def build(self, X):
        return (_as_2d(X) - self.center) / self.scale

    def d_dx(self, X):
        X = _as_2d(X)
        J = torch.zeros(X.shape[0], self.n_out, self.n_in, dtype=X.dtype)
        idx = torch.arange(self.n_in)
        J[:, idx, idx] = 1.0 / self.scale
        return J

    def d2_dx2(self, X):
        X = _as_2d(X)
        return torch.zeros(X.shape[0], self.n_out, self.n_in, self.n_in, dtype=X.dtype)

    def describe(self) -> str:
        return f"identity({self.n_in}d)"


class CircleChart(Chart):
    """Periodic lift of one raw axis: (cos M, sin M), M = omega * (x - x0).

    The reference point x0 is fixed at construction (typically the data
    midpoint). Centering makes the omega-derivative basis well conditioned:
    the phase component of an omega error is absorbed by the fitted function,
    so only the centered secular part should enter Gauss-Newton refinement.
    """

    param_names = ("omega",)

    def __init__(self, omega: float, x0: float = 0.0, axis: int = 0, n_in: int = 1):
        if not (0 <= axis < n_in):
            raise ValueError("CircleChart axis out of range")
        self.omega = float(omega)
        self.x0 = float(x0)
        self.axis = int(axis)
        self.n_in = int(n_in)
        self.n_out = 2

    def _phase(self, X):
        X = _as_2d(X)
        return self.omega * (X[:, self.axis] - self.x0)

    def build(self, X):
        M = self._phase(X)
        return torch.stack([torch.cos(M), torch.sin(M)], dim=1)

    def d_dx(self, X):
        X = _as_2d(X)
        M = self._phase(X)
        J = torch.zeros(X.shape[0], 2, self.n_in, dtype=X.dtype)
        J[:, 0, self.axis] = -self.omega * torch.sin(M)
        J[:, 1, self.axis] = self.omega * torch.cos(M)
        return J

    def d2_dx2(self, X):
        X = _as_2d(X)
        M = self._phase(X)
        H = torch.zeros(X.shape[0], 2, self.n_in, self.n_in, dtype=X.dtype)
        H[:, 0, self.axis, self.axis] = -self.omega**2 * torch.cos(M)
        H[:, 1, self.axis, self.axis] = -self.omega**2 * torch.sin(M)
        return H

    def d_dparam(self, X, name):
        if name != "omega":
            raise KeyError(name)
        X = _as_2d(X)
        u = X[:, self.axis] - self.x0
        M = self.omega * u
        return torch.stack([-u * torch.sin(M), u * torch.cos(M)], dim=1)

    def get_param(self, name):
        if name != "omega":
            raise KeyError(name)
        return self.omega

    def set_param(self, name, value):
        if name != "omega":
            raise KeyError(name)
        self.omega = float(value)

    def describe(self) -> str:
        return f"circle(omega={self.omega:.6e}, axis={self.axis})"


class ProductChart(Chart):
    """Concatenation of subcharts sharing the same raw input.

    Parameter names are namespaced as ``"{i}.{name}"`` for subchart i.
    """

    def __init__(self, charts: list[Chart]):
        if not charts:
            raise ValueError("ProductChart needs at least one subchart")
        n_in = charts[0].n_in
        if any(c.n_in != n_in for c in charts):
            raise ValueError("all subcharts must share n_in")
        self.charts = list(charts)
        self.n_in = n_in
        self.n_out = sum(c.n_out for c in charts)
        self.param_names = tuple(
            f"{i}.{p}" for i, c in enumerate(charts) for p in c.param_names
        )

    def _route(self, name: str):
        i, _, sub = name.partition(".")
        return self.charts[int(i)], sub

    def build(self, X):
        return torch.cat([c.build(X) for c in self.charts], dim=1)

    def d_dx(self, X):
        return torch.cat([c.d_dx(X) for c in self.charts], dim=1)

    def d2_dx2(self, X):
        return torch.cat([c.d2_dx2(X) for c in self.charts], dim=1)

    def d_dparam(self, X, name):
        X = _as_2d(X)
        chart, sub = self._route(name)
        out = torch.zeros(X.shape[0], self.n_out, dtype=X.dtype)
        off = 0
        for c in self.charts:
            if c is chart:
                out[:, off : off + c.n_out] = c.d_dparam(X, sub)
                break
            off += c.n_out
        return out

    def get_param(self, name):
        chart, sub = self._route(name)
        return chart.get_param(sub)

    def set_param(self, name, value):
        chart, sub = self._route(name)
        chart.set_param(sub, value)

    def describe(self) -> str:
        return " x ".join(c.describe() for c in self.charts)


class WarpChart(Chart):
    """Shifted-log rectifier of one raw axis: u = log(x - t0), for x > t0.

    Rectifies a scaling symmetry about x = t0 into a translation: a
    certified graph generator (x - t0) d_x becomes d_u in the warped
    coordinate. This is the chart compiled from scaling-type generators
    found by the GS graph-symmetry scan.
    """

    param_names = ("t0",)

    def __init__(self, t0: float, axis: int = 0, n_in: int = 1):
        if not (0 <= axis < n_in):
            raise ValueError("WarpChart axis out of range")
        self.t0 = float(t0)
        self.axis = int(axis)
        self.n_in = int(n_in)
        self.n_out = 1

    def _arg(self, X):
        X = _as_2d(X)
        arg = X[:, self.axis] - self.t0
        if bool((arg <= 0).any()):
            raise ValueError("WarpChart domain violated: need x > t0 for all samples")
        return arg

    def build(self, X):
        return torch.log(self._arg(X)).unsqueeze(1)

    def d_dx(self, X):
        X = _as_2d(X)
        J = torch.zeros(X.shape[0], 1, self.n_in, dtype=X.dtype)
        J[:, 0, self.axis] = 1.0 / self._arg(X)
        return J

    def d2_dx2(self, X):
        X = _as_2d(X)
        H = torch.zeros(X.shape[0], 1, self.n_in, self.n_in, dtype=X.dtype)
        H[:, 0, self.axis, self.axis] = -1.0 / self._arg(X) ** 2
        return H

    def d_dparam(self, X, name):
        if name != "t0":
            raise KeyError(name)
        return (-1.0 / self._arg(X)).unsqueeze(1)

    def get_param(self, name):
        if name != "t0":
            raise KeyError(name)
        return self.t0

    def set_param(self, name, value):
        if name != "t0":
            raise KeyError(name)
        self.t0 = float(value)

    def describe(self) -> str:
        return f"warp(log(x - {self.t0:.6e}), axis={self.axis})"


class ChainChart(Chart):
    """Composition outer(inner(x)) -- e.g. a circle on a warped coordinate.

    Parameter names are namespaced as ``"inner.{name}"`` / ``"outer.{name}"``.
    """

    def __init__(self, outer: Chart, inner: Chart):
        if outer.n_in != inner.n_out:
            raise ValueError("outer.n_in must equal inner.n_out")
        self.outer, self.inner = outer, inner
        self.n_in = inner.n_in
        self.n_out = outer.n_out
        self.param_names = tuple(
            [f"inner.{p}" for p in inner.param_names]
            + [f"outer.{p}" for p in outer.param_names]
        )

    def build(self, X):
        return self.outer.build(self.inner.build(X))

    def d_dx(self, X):
        u = self.inner.build(X)
        return torch.einsum("npm,nmi->npi", self.outer.d_dx(u), self.inner.d_dx(X))

    def d2_dx2(self, X):
        u = self.inner.build(X)
        J_in = self.inner.d_dx(X)
        term1 = torch.einsum(
            "npmq,nmi,nqj->npij", self.outer.d2_dx2(u), J_in, J_in
        )
        term2 = torch.einsum("npm,nmij->npij", self.outer.d_dx(u), self.inner.d2_dx2(X))
        return term1 + term2

    def d_dparam(self, X, name):
        scope, _, sub = name.partition(".")
        u = self.inner.build(X)
        if scope == "outer":
            return self.outer.d_dparam(u, sub)
        if scope == "inner":
            return torch.einsum(
                "npm,nm->np", self.outer.d_dx(u), self.inner.d_dparam(X, sub)
            )
        raise KeyError(name)

    def get_param(self, name):
        scope, _, sub = name.partition(".")
        return (self.outer if scope == "outer" else self.inner).get_param(sub)

    def set_param(self, name, value):
        scope, _, sub = name.partition(".")
        (self.outer if scope == "outer" else self.inner).set_param(sub, value)

    def describe(self) -> str:
        return f"{self.outer.describe()} o {self.inner.describe()}"
