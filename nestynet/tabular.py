# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Mixed-type tabular inputs for NestyNet.

The segmented models themselves consume floating-point tensors.  This module
provides a deterministic bridge from pandas-style tables containing continuous,
binary, nominal categorical, and ordered discrete columns to those tensors.

The encoding deliberately keeps the semantics of discrete variables separate
from calculus:

* continuous columns are affine-standardized and therefore retain meaningful
  analytic derivatives;
* binary/categorical/thermometer columns are finite states, so their effects are
  queried by counterfactual contrasts rather than by derivatives.

The contrast bases also expose discrete main effects to NestyNet's affine
canonical initialization; the segmented hinges are then free to learn nonlinear
interactions between those states and the continuous coordinates.  No
scikit-learn dependency is required.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch
from torch import Tensor

ColumnKey = Hashable


_KIND_ALIASES = {
    "continuous": "continuous",
    "numeric": "continuous",
    "real": "continuous",
    "float": "continuous",
    "binary": "binary",
    "bool": "binary",
    "boolean": "binary",
    "categorical": "categorical",
    "category": "categorical",
    "nominal": "categorical",
    "discrete": "thermometer",
    "thermometer": "thermometer",
    "cumulative": "thermometer",
    "ordinal": "ordinal",
    "ordered": "ordinal",
}


@dataclass(frozen=True)
class _FeatureState:
    column: ColumnKey
    kind: str
    levels: tuple[Any, ...]
    center: float
    scale: float
    output_names: tuple[str, ...]
    output_start: int
    output_stop: int

    @property
    def output_slice(self) -> slice:
        return slice(self.output_start, self.output_stop)


class MixedFeatureEncoder:
    """Encode mixed continuous/discrete tables into a deterministic float basis.

    Parameters
    ----------
    feature_types : mapping, optional
        Mapping from source column to one of ``continuous``, ``binary``,
        ``categorical``, ``ordinal``, or ``thermometer``.  ``discrete`` is an
        alias for ``thermometer``.
    continuous, binary, categorical : sequence, optional
        Convenience alternatives to ``feature_types``.
    discrete : sequence or mapping, optional
        Ordered discrete columns.  A sequence uses ``discrete_encoding``;
        a mapping may specify ``ordinal`` or ``thermometer`` per column.
    categories : mapping, optional
        Explicit level order for binary/categorical/ordinal/thermometer columns.
        This is especially useful when a training split may omit a valid level.
    continuous_scaling : {"standard", "none"}
        Standardize continuous columns to zero mean and unit population standard
        deviation, or leave them unchanged.
    binary_encoding : {"centered", "zero_one"}
        ``centered`` maps the first/second level to -1/+1.
    categorical_encoding : {"treatment", "effect", "one_hot"}
        ``treatment`` uses K-1 indicators with the first level as reference;
        ``effect`` uses K-1 sum-to-zero-style contrasts; ``one_hot`` retains all
        K indicators.
    discrete_encoding : {"ordinal", "thermometer"}
        Default for columns supplied through ``discrete`` without a per-column
        override.  Ordinal maps ranks to [-1,1]; thermometer emits K-1 centered
        cumulative indicators.
    handle_unknown : {"error", "ignore"}
        Unknown levels either raise or map to the neutral all-zero code.
    infer_unlisted : bool
        Infer unspecified columns conservatively: bool and two-level integer
        columns become binary, string/category columns categorical, and all
        other numeric columns continuous.
    dtype : NumPy dtype
        Output dtype used by :meth:`transform`.

    Notes
    -----
    The encoder is fitted only on input columns and never inspects the target.
    For strict train/validation hygiene, call ``fit`` on the training frame and
    reuse the fitted instance for validation/test frames.
    """

    def __init__(
        self,
        feature_types: Optional[Mapping[ColumnKey, str]] = None,
        *,
        continuous: Optional[Sequence[ColumnKey]] = None,
        binary: Optional[Sequence[ColumnKey]] = None,
        categorical: Optional[Sequence[ColumnKey]] = None,
        discrete: Optional[Sequence[ColumnKey] | Mapping[ColumnKey, str]] = None,
        categories: Optional[Mapping[ColumnKey, Sequence[Any]]] = None,
        continuous_scaling: str = "standard",
        binary_encoding: str = "centered",
        categorical_encoding: str = "treatment",
        discrete_encoding: str = "thermometer",
        handle_unknown: str = "error",
        infer_unlisted: bool = True,
        dtype: Any = np.float64,
    ):
        if feature_types is not None and any(v is not None for v in (continuous, binary, categorical, discrete)):
            raise ValueError("Use feature_types or the convenience column lists, not both.")
        self._feature_types_input = None if feature_types is None else dict(feature_types)
        self._continuous_input = tuple(continuous or ())
        self._binary_input = tuple(binary or ())
        self._categorical_input = tuple(categorical or ())
        self._discrete_input = discrete
        self._categories_input = {} if categories is None else {k: tuple(v) for k, v in categories.items()}

        self.continuous_scaling = str(continuous_scaling).strip().lower()
        self.binary_encoding = str(binary_encoding).strip().lower()
        self.categorical_encoding = str(categorical_encoding).strip().lower()
        self.discrete_encoding = str(discrete_encoding).strip().lower()
        self.handle_unknown = str(handle_unknown).strip().lower()
        self.infer_unlisted = bool(infer_unlisted)
        self.dtype = np.dtype(dtype)

        if self.continuous_scaling not in {"standard", "none"}:
            raise ValueError("continuous_scaling must be 'standard' or 'none'.")
        if self.binary_encoding not in {"centered", "zero_one"}:
            raise ValueError("binary_encoding must be 'centered' or 'zero_one'.")
        if self.categorical_encoding not in {"treatment", "effect", "one_hot"}:
            raise ValueError("categorical_encoding must be 'treatment', 'effect', or 'one_hot'.")
        if self.discrete_encoding not in {"ordinal", "thermometer"}:
            raise ValueError("discrete_encoding must be 'ordinal' or 'thermometer'.")
        if self.handle_unknown not in {"error", "ignore"}:
            raise ValueError("handle_unknown must be 'error' or 'ignore'.")
        if not np.issubdtype(self.dtype, np.floating):
            raise TypeError("MixedFeatureEncoder output dtype must be floating-point.")

        self.input_columns_: tuple[ColumnKey, ...] | None = None
        self.feature_types_: dict[ColumnKey, str] | None = None
        self.feature_names_out_: tuple[str, ...] | None = None
        self._states: tuple[_FeatureState, ...] | None = None
        self.n_features_in_: int | None = None
        self.n_features_out_: int | None = None

    @property
    def is_fitted(self) -> bool:
        return self._states is not None

    @staticmethod
    def _as_frame(X: Any) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X.copy(deep=False)
        if isinstance(X, Mapping):
            return pd.DataFrame(X)
        if torch.is_tensor(X):
            X = X.detach().cpu().numpy()
        arr = np.asarray(X)
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2-D table, got shape {arr.shape}.")
        return pd.DataFrame(arr, columns=list(range(arr.shape[1])))

    @staticmethod
    def _normalize_kind(kind: str) -> str:
        key = str(kind).strip().lower().replace("-", "_")
        try:
            return _KIND_ALIASES[key]
        except KeyError as exc:
            valid = sorted(set(_KIND_ALIASES.values()))
            raise ValueError(f"Unknown feature type {kind!r}; expected one of {valid}.") from exc

    def _explicit_feature_types(self) -> dict[ColumnKey, str]:
        if self._feature_types_input is not None:
            return {k: self._normalize_kind(v) for k, v in self._feature_types_input.items()}

        out: dict[ColumnKey, str] = {}
        groups = (
            (self._continuous_input, "continuous"),
            (self._binary_input, "binary"),
            (self._categorical_input, "categorical"),
        )
        for cols, kind in groups:
            for col in cols:
                if col in out:
                    raise ValueError(f"Column {col!r} was assigned more than once.")
                out[col] = kind

        if self._discrete_input is not None:
            if isinstance(self._discrete_input, Mapping):
                items = self._discrete_input.items()
            else:
                items = ((col, self.discrete_encoding) for col in self._discrete_input)
            for col, enc in items:
                if col in out:
                    raise ValueError(f"Column {col!r} was assigned more than once.")
                kind = self._normalize_kind(enc)
                if kind not in {"ordinal", "thermometer"}:
                    raise ValueError(f"Discrete column {col!r} must use 'ordinal' or 'thermometer', got {enc!r}.")
                out[col] = kind
        return out

    @staticmethod
    def _infer_kind(series: pd.Series) -> str:
        dtype = series.dtype
        if pd.api.types.is_bool_dtype(dtype):
            return "binary"
        if isinstance(dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype):
            return "categorical"
        if pd.api.types.is_integer_dtype(dtype):
            vals = pd.unique(series.dropna())
            if len(vals) == 2:
                return "binary"
            return "continuous"
        if pd.api.types.is_numeric_dtype(dtype):
            return "continuous"
        return "categorical"

    @staticmethod
    def _first_seen_levels(series: pd.Series) -> tuple[Any, ...]:
        return tuple(pd.unique(series.dropna()).tolist())

    def _levels_for(self, frame: pd.DataFrame, col: ColumnKey, kind: str) -> tuple[Any, ...]:
        if col in self._categories_input:
            levels = tuple(self._categories_input[col])
        else:
            series = frame[col]
            if isinstance(series.dtype, pd.CategoricalDtype):
                levels = tuple(series.dtype.categories.tolist())
            elif kind in {"ordinal", "thermometer"}:
                raw = self._first_seen_levels(series)
                try:
                    levels = tuple(sorted(raw))
                except TypeError as exc:
                    raise ValueError(
                        f"Ordered column {col!r} has non-sortable levels; provide categories={{...}} explicitly."
                    ) from exc
            elif kind == "binary" and pd.api.types.is_bool_dtype(series.dtype):
                levels = (False, True)
            elif kind == "binary" and pd.api.types.is_numeric_dtype(series.dtype):
                levels = tuple(sorted(self._first_seen_levels(series)))
            else:
                levels = self._first_seen_levels(series)

        if len(levels) != len(set(levels)):
            raise ValueError(f"Column {col!r} has duplicate declared levels: {levels!r}.")
        if kind == "binary" and len(levels) != 2:
            raise ValueError(
                f"Binary column {col!r} requires exactly two levels; observed/declared {levels!r}. "
                "Pass categories={column: (level0, level1)} when one level is absent from the training split."
            )
        if kind in {"categorical", "ordinal", "thermometer"} and len(levels) == 0:
            raise ValueError(f"Column {col!r} has no observed or declared levels.")
        return levels

    @staticmethod
    def _format_level(value: Any) -> str:
        text = str(value)
        return text if len(text) <= 40 else text[:37] + "..."

    def _output_names(self, col: ColumnKey, kind: str, levels: tuple[Any, ...]) -> tuple[str, ...]:
        base = str(col)
        if kind == "continuous":
            return (base,)
        if kind == "binary":
            return (base,)
        if kind == "ordinal":
            return (base + "[ordinal]",)
        if kind == "thermometer":
            return tuple(f"{base}>{self._format_level(v)}" for v in levels[:-1])
        if self.categorical_encoding == "one_hot":
            used = levels
        else:
            used = levels[1:]
        return tuple(f"{base}={self._format_level(v)}" for v in used)

    def fit(self, X: Any) -> "MixedFeatureEncoder":
        frame = self._as_frame(X)
        if frame.columns.has_duplicates:
            raise ValueError("Input columns must be unique.")
        if frame.isna().any().any():
            bad = frame.columns[frame.isna().any()].tolist()
            raise ValueError(f"Missing values are not supported by MixedFeatureEncoder; columns with missing data: {bad!r}.")

        explicit = self._explicit_feature_types()
        unknown_explicit = [c for c in explicit if c not in frame.columns]
        if unknown_explicit:
            raise KeyError(f"Feature schema refers to absent columns: {unknown_explicit!r}.")
        unknown_categories = [c for c in self._categories_input if c not in frame.columns]
        if unknown_categories:
            raise KeyError(f"categories refers to absent columns: {unknown_categories!r}.")

        kinds: dict[ColumnKey, str] = {}
        for col in frame.columns:
            if col in explicit:
                kinds[col] = explicit[col]
            elif self.infer_unlisted:
                kinds[col] = self._infer_kind(frame[col])
            else:
                raise ValueError(f"No feature type was supplied for column {col!r} and infer_unlisted=False.")

        states: list[_FeatureState] = []
        output_names: list[str] = []
        offset = 0
        for col in frame.columns:
            kind = kinds[col]
            levels: tuple[Any, ...] = ()
            center = 0.0
            scale = 1.0

            if kind == "continuous":
                vals = pd.to_numeric(frame[col], errors="raise").to_numpy(dtype=np.float64, copy=False)
                if not np.isfinite(vals).all():
                    raise ValueError(f"Continuous column {col!r} contains non-finite values.")
                if self.continuous_scaling == "standard":
                    center = float(vals.mean())
                    scale = float(vals.std(ddof=0))
                    floor = max(np.finfo(np.float64).eps, 1.0e-12 * max(1.0, abs(center)))
                    if not np.isfinite(scale) or scale <= floor:
                        scale = 1.0
            else:
                levels = self._levels_for(frame, col, kind)
                observed = frame[col]
                unknown = ~observed.isin(levels)
                if bool(unknown.any()):
                    vals = pd.unique(observed[unknown]).tolist()
                    raise ValueError(f"Column {col!r} contains values outside its declared levels: {vals!r}.")

            names = self._output_names(col, kind, levels)
            stop = offset + len(names)
            states.append(_FeatureState(col, kind, levels, center, scale, names, offset, stop))
            output_names.extend(names)
            offset = stop

        if offset <= 0:
            raise ValueError("The feature schema produced zero encoded columns.")

        self.input_columns_ = tuple(frame.columns.tolist())
        self.feature_types_ = kinds
        self.feature_names_out_ = tuple(output_names)
        self._states = tuple(states)
        self.n_features_in_ = len(self.input_columns_)
        self.n_features_out_ = offset
        return self

    def _require_fitted(self) -> tuple[_FeatureState, ...]:
        if self._states is None or self.input_columns_ is None or self.n_features_out_ is None:
            raise RuntimeError("MixedFeatureEncoder is not fitted. Call fit(X_train) first.")
        return self._states

    def _validate_transform_frame(self, X: Any) -> pd.DataFrame:
        self._require_fitted()
        frame = self._as_frame(X)
        missing = [c for c in self.input_columns_ if c not in frame.columns]
        if missing:
            raise KeyError(f"Input is missing fitted columns: {missing!r}.")
        frame = frame.loc[:, list(self.input_columns_)]
        if frame.isna().any().any():
            bad = frame.columns[frame.isna().any()].tolist()
            raise ValueError(f"Missing values are not supported; columns with missing data: {bad!r}.")
        return frame

    def _unknown_mask(self, series: pd.Series, state: _FeatureState) -> np.ndarray:
        mask = ~series.isin(state.levels)
        if bool(mask.any()) and self.handle_unknown == "error":
            vals = pd.unique(series[mask]).tolist()
            raise ValueError(f"Column {state.column!r} contains unknown levels: {vals!r}.")
        return mask.to_numpy(dtype=bool, copy=False)

    def _encode_state(self, frame: pd.DataFrame, state: _FeatureState) -> np.ndarray:
        series = frame[state.column]
        n = len(frame)
        kind = state.kind

        if kind == "continuous":
            vals = pd.to_numeric(series, errors="raise").to_numpy(dtype=np.float64, copy=False)
            if not np.isfinite(vals).all():
                raise ValueError(f"Continuous column {state.column!r} contains non-finite values.")
            return ((vals - state.center) / state.scale).reshape(n, 1)

        unknown = self._unknown_mask(series, state)
        vals = series.to_numpy(copy=False)
        levels = state.levels

        if kind == "binary":
            out = np.zeros((n, 1), dtype=np.float64)
            eq0 = np.asarray(series.eq(levels[0]), dtype=bool)
            eq1 = np.asarray(series.eq(levels[1]), dtype=bool)
            if self.binary_encoding == "centered":
                out[eq0, 0] = -1.0
                out[eq1, 0] = 1.0
            else:
                out[eq1, 0] = 1.0
            if self.handle_unknown == "ignore":
                out[unknown, 0] = 0.0
            return out

        level_to_rank = {level: i for i, level in enumerate(levels)}
        ranks = np.full(n, -1, dtype=np.int64)
        for level, rank in level_to_rank.items():
            ranks[np.asarray(series.eq(level), dtype=bool)] = rank

        if kind == "ordinal":
            out = np.zeros((n, 1), dtype=np.float64)
            if len(levels) > 1:
                known = ranks >= 0
                out[known, 0] = 2.0 * ranks[known] / float(len(levels) - 1) - 1.0
            return out

        if kind == "thermometer":
            k = max(0, len(levels) - 1)
            if k == 0:
                return np.empty((n, 0), dtype=np.float64)
            thresholds = np.arange(k, dtype=np.int64).reshape(1, k)
            out = np.where(ranks.reshape(n, 1) > thresholds, 1.0, -1.0).astype(np.float64, copy=False)
            if self.handle_unknown == "ignore":
                out[unknown, :] = 0.0
            return out

        if self.categorical_encoding == "one_hot":
            used_ranks = np.arange(len(levels), dtype=np.int64)
            out = (ranks.reshape(n, 1) == used_ranks.reshape(1, -1)).astype(np.float64)
        else:
            k = max(0, len(levels) - 1)
            out = np.zeros((n, k), dtype=np.float64)
            if k:
                nonref = ranks > 0
                rows = np.nonzero(nonref)[0]
                out[rows, ranks[rows] - 1] = 1.0
                if self.categorical_encoding == "effect":
                    ref = ranks == 0
                    out[ref, :] = -1.0
        if self.handle_unknown == "ignore" and out.shape[1]:
            out[unknown, :] = 0.0
        return out

    def transform(self, X: Any) -> np.ndarray:
        states = self._require_fitted()
        frame = self._validate_transform_frame(X)
        parts = [self._encode_state(frame, state) for state in states]
        out = np.concatenate(parts, axis=1) if parts else np.empty((len(frame), 0), dtype=np.float64)
        if out.shape[1] != self.n_features_out_:
            raise RuntimeError(
                f"Internal encoding-size mismatch: got {out.shape[1]}, expected {self.n_features_out_}."
            )
        return out.astype(self.dtype, copy=False)

    def fit_transform(self, X: Any) -> np.ndarray:
        return self.fit(X).transform(X)

    def transform_frame(self, X: Any) -> pd.DataFrame:
        frame = self._validate_transform_frame(X)
        return pd.DataFrame(
            self.transform(frame), index=frame.index, columns=self.get_feature_names_out()
        )

    def transform_tensor(
        self,
        X: Any,
        *,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Tensor:
        arr = self.transform(X)
        if dtype is None:
            dtype = torch.float64 if arr.dtype == np.float64 else torch.float32
        return torch.as_tensor(arr, device=device, dtype=dtype)

    def get_feature_names_out(self) -> tuple[str, ...]:
        self._require_fitted()
        return tuple(self.feature_names_out_)

    def encoded_slice(self, column: ColumnKey) -> slice:
        states = self._require_fitted()
        for state in states:
            if state.column == column:
                return state.output_slice
        raise KeyError(f"Unknown fitted column {column!r}.")

    @property
    def continuous_columns_(self) -> tuple[ColumnKey, ...]:
        states = self._require_fitted()
        return tuple(state.column for state in states if state.kind == "continuous")

    @property
    def differentiable_encoded_indices_(self) -> tuple[int, ...]:
        states = self._require_fitted()
        return tuple(state.output_start for state in states if state.kind == "continuous")

    def summary(self) -> pd.DataFrame:
        states = self._require_fitted()
        rows = []
        for state in states:
            rows.append(
                {
                    "column": state.column,
                    "kind": state.kind,
                    "levels": list(state.levels) if state.levels else None,
                    "center": state.center if state.kind == "continuous" else None,
                    "scale": state.scale if state.kind == "continuous" else None,
                    "encoded_slice": f"[{state.output_start}:{state.output_stop}]",
                    "encoded_columns": list(state.output_names),
                }
            )
        return pd.DataFrame(rows)

    def pullback_continuous_gradient(self, encoded_gradient: Tensor | np.ndarray) -> Tensor | np.ndarray:
        """Map gradients in encoded coordinates back to original continuous units.

        The last axis of ``encoded_gradient`` must be the encoded feature axis.
        Discrete columns are omitted because a derivative across a category jump
        is not defined; use :meth:`TabularSurrogate.contrast` for those effects.
        """
        states = [s for s in self._require_fitted() if s.kind == "continuous"]
        if torch.is_tensor(encoded_gradient):
            if encoded_gradient.shape[-1] != self.n_features_out_:
                raise ValueError("encoded_gradient last dimension does not match the fitted encoding.")
            idx = torch.as_tensor([s.output_start for s in states], device=encoded_gradient.device, dtype=torch.long)
            scale = torch.as_tensor([s.scale for s in states], device=encoded_gradient.device, dtype=encoded_gradient.dtype)
            return encoded_gradient.index_select(-1, idx) / scale
        arr = np.asarray(encoded_gradient)
        if arr.shape[-1] != self.n_features_out_:
            raise ValueError("encoded_gradient last dimension does not match the fitted encoding.")
        idx = np.asarray([s.output_start for s in states], dtype=np.int64)
        scale = np.asarray([s.scale for s in states], dtype=arr.dtype)
        return np.take(arr, idx, axis=-1) / scale

    def pullback_continuous_hessian(self, encoded_hessian: Tensor | np.ndarray) -> Tensor | np.ndarray:
        """Extract and rescale the continuous/continuous Hessian block."""
        states = [s for s in self._require_fitted() if s.kind == "continuous"]
        if torch.is_tensor(encoded_hessian):
            if encoded_hessian.shape[-2:] != (self.n_features_out_, self.n_features_out_):
                raise ValueError("encoded_hessian trailing dimensions do not match the fitted encoding.")
            idx = torch.as_tensor([s.output_start for s in states], device=encoded_hessian.device, dtype=torch.long)
            scale = torch.as_tensor([s.scale for s in states], device=encoded_hessian.device, dtype=encoded_hessian.dtype)
            block = encoded_hessian.index_select(-2, idx).index_select(-1, idx)
            return block / (scale.view(-1, 1) * scale.view(1, -1))
        arr = np.asarray(encoded_hessian)
        if arr.shape[-2:] != (self.n_features_out_, self.n_features_out_):
            raise ValueError("encoded_hessian trailing dimensions do not match the fitted encoding.")
        idx = np.asarray([s.output_start for s in states], dtype=np.int64)
        scale = np.asarray([s.scale for s in states], dtype=arr.dtype)
        block = np.take(np.take(arr, idx, axis=-2), idx, axis=-1)
        return block / (scale.reshape(-1, 1) * scale.reshape(1, -1))


class TabularSurrogate:
    """Inference façade joining a fitted encoder to a NestyNet model/adaptor.

    ``model`` may be a :class:`SegmentedAdaptor`, a base segmented model, or any
    callable exposing compatible ``grad``/``grad_grad`` methods.  Optimisation
    still happens on encoded tensors; this façade is for raw-table prediction,
    continuous derivatives in source units, and categorical/discrete contrasts.
    """

    def __init__(
        self,
        model: Any,
        encoder: MixedFeatureEncoder,
        *,
        device: Optional[torch.device | str] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        if not encoder.is_fitted:
            raise ValueError("TabularSurrogate requires a fitted MixedFeatureEncoder.")
        self.model = model
        self.encoder = encoder
        inferred_device, inferred_dtype = self._infer_model_device_dtype(model)
        self.device = torch.device(device) if device is not None else inferred_device
        self.dtype = dtype if dtype is not None else inferred_dtype

    @staticmethod
    def _infer_model_device_dtype(model: Any) -> tuple[torch.device, torch.dtype]:
        try:
            p = next(iter(model.parameters()))
            return p.device, p.dtype
        except Exception:
            return torch.device("cpu"), torch.float64

    def encode(self, X: Any) -> Tensor:
        return self.encoder.transform_tensor(X, device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def predict_tensor(self, X: Any) -> Tensor:
        z = self.encode(X)
        y = self.model(z)
        return y if y.ndim > 1 else y.unsqueeze(-1)

    @torch.no_grad()
    def predict(self, X: Any) -> np.ndarray:
        return self.predict_tensor(X).detach().cpu().numpy()

    @torch.no_grad()
    def continuous_gradient_tensor(self, X: Any, out_dim: Optional[int] = None) -> Tensor:
        if not hasattr(self.model, "grad") or not callable(getattr(self.model, "grad")):
            raise TypeError(f"{type(self.model).__name__} does not expose an analytic grad method.")
        z = self.encode(X)
        try:
            grad_z = self.model.grad(z, out_dim=out_dim)
        except TypeError:
            grad_z = self.model.grad(z)
            if out_dim is not None:
                grad_z = grad_z[:, int(out_dim)]
        return self.encoder.pullback_continuous_gradient(grad_z)

    @torch.no_grad()
    def continuous_gradient(self, X: Any, out_dim: Optional[int] = None) -> np.ndarray:
        return self.continuous_gradient_tensor(X, out_dim=out_dim).detach().cpu().numpy()

    @torch.no_grad()
    def continuous_hessian_tensor(self, X: Any, out_dim: Optional[int] = None) -> Tensor:
        if not hasattr(self.model, "grad_grad") or not callable(getattr(self.model, "grad_grad")):
            raise TypeError(f"{type(self.model).__name__} does not expose an analytic grad_grad method.")
        z = self.encode(X)
        try:
            hess_z = self.model.grad_grad(z, out_dim=out_dim)
        except TypeError:
            hess_z = self.model.grad_grad(z)
            if out_dim is not None:
                hess_z = hess_z[:, int(out_dim)]
        return self.encoder.pullback_continuous_hessian(hess_z)

    @torch.no_grad()
    def continuous_hessian(self, X: Any, out_dim: Optional[int] = None) -> np.ndarray:
        return self.continuous_hessian_tensor(X, out_dim=out_dim).detach().cpu().numpy()

    @staticmethod
    def _replace_column(frame: pd.DataFrame, column: ColumnKey, value: Any) -> pd.DataFrame:
        if column not in frame.columns:
            raise KeyError(f"Input has no column {column!r}.")
        out = frame.copy()
        # pandas Categoricals reject assignment of a level not already present;
        # the encoder, not the pandas dtype, owns the fitted level vocabulary.
        if isinstance(out[column].dtype, pd.CategoricalDtype):
            out[column] = out[column].astype(object)
        if np.ndim(value) == 0 or isinstance(value, (str, bytes)):
            out[column] = value
        else:
            vals = np.asarray(value)
            if vals.shape[0] != len(out):
                raise ValueError(f"Replacement for {column!r} has length {vals.shape[0]}, expected {len(out)}.")
            out[column] = vals
        return out

    @torch.no_grad()
    def contrast_tensor(self, X: Any, column: ColumnKey, reference: Any, alternative: Any) -> Tensor:
        """Return ``f(X[column=alternative]) - f(X[column=reference])``."""
        frame = self.encoder._validate_transform_frame(X)
        left = self._replace_column(frame, column, reference)
        right = self._replace_column(frame, column, alternative)
        return self.predict_tensor(right) - self.predict_tensor(left)

    @torch.no_grad()
    def contrast(self, X: Any, column: ColumnKey, reference: Any, alternative: Any) -> np.ndarray:
        return self.contrast_tensor(X, column, reference, alternative).detach().cpu().numpy()


__all__ = ["MixedFeatureEncoder", "TabularSurrogate"]
