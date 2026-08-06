# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import numpy as np
import pandas as pd
import pytest
import torch

from nestynet.tabular import MixedFeatureEncoder, TabularSurrogate


def _frame():
    return pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0],
            "flag": [False, True, False, True],
            "material": ["A", "B", "C", "A"],
            "layers": [1, 2, 3, 2],
        }
    )


def test_mixed_feature_encoder_expected_basis_and_names():
    frame = _frame()
    enc = MixedFeatureEncoder(
        feature_types={
            "x": "continuous",
            "flag": "binary",
            "material": "categorical",
            "layers": "thermometer",
        },
        categories={"material": ["A", "B", "C"], "layers": [1, 2, 3]},
        categorical_encoding="treatment",
    ).fit(frame)

    z = enc.transform(frame)
    assert z.shape == (4, 6)
    assert enc.get_feature_names_out() == (
        "x",
        "flag",
        "material=B",
        "material=C",
        "layers>1",
        "layers>2",
    )

    x_expected = (frame["x"].to_numpy() - 1.5) / np.std(frame["x"].to_numpy())
    assert np.allclose(z[:, 0], x_expected)
    assert np.array_equal(z[:, 1], np.array([-1.0, 1.0, -1.0, 1.0]))
    assert np.array_equal(z[:, 2:4], np.array([[0, 0], [1, 0], [0, 1], [0, 0]], dtype=float))
    assert np.array_equal(z[:, 4:6], np.array([[-1, -1], [1, -1], [1, 1], [1, -1]], dtype=float))
    assert enc.encoded_slice("material") == slice(2, 4)
    assert enc.continuous_columns_ == ("x",)
    assert enc.differentiable_encoded_indices_ == (0,)


def test_effect_and_one_hot_categorical_encodings():
    frame = pd.DataFrame({"c": ["A", "B", "C"]})
    effect = MixedFeatureEncoder(
        feature_types={"c": "categorical"},
        categories={"c": ["A", "B", "C"]},
        categorical_encoding="effect",
    ).fit_transform(frame)
    assert np.array_equal(effect, np.array([[-1, -1], [1, 0], [0, 1]], dtype=float))

    one_hot = MixedFeatureEncoder(
        feature_types={"c": "categorical"},
        categories={"c": ["A", "B", "C"]},
        categorical_encoding="one_hot",
    ).fit_transform(frame)
    assert np.array_equal(one_hot, np.eye(3))


def test_ordinal_encoding_and_conservative_inference():
    frame = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0],
            "b": [0, 1, 0],
            "c": ["x", "y", "x"],
            "d": [10, 20, 30],
        }
    )
    enc = MixedFeatureEncoder(
        feature_types={"d": "ordinal"},
        categories={"d": [10, 20, 30]},
        infer_unlisted=True,
    ).fit(frame)
    assert enc.feature_types_ == {"a": "continuous", "b": "binary", "c": "categorical", "d": "ordinal"}
    z = enc.transform(frame)
    d = z[:, enc.encoded_slice("d")].reshape(-1)
    assert np.array_equal(d, np.array([-1.0, 0.0, 1.0]))


def test_unknown_levels_error_or_neutral_code():
    train = pd.DataFrame({"c": ["A", "B"]})
    test = pd.DataFrame({"c": ["C"]})
    err = MixedFeatureEncoder(
        feature_types={"c": "categorical"},
        categories={"c": ["A", "B"]},
        handle_unknown="error",
    ).fit(train)
    with pytest.raises(ValueError, match="unknown levels"):
        err.transform(test)

    ignore = MixedFeatureEncoder(
        feature_types={"c": "categorical"},
        categories={"c": ["A", "B"]},
        handle_unknown="ignore",
    ).fit(train)
    assert np.array_equal(ignore.transform(test), np.zeros((1, 1)))


def test_explicit_levels_allow_a_training_split_to_omit_a_valid_level():
    train = pd.DataFrame({"flag": [False, False], "kind": ["A", "A"]})
    enc = MixedFeatureEncoder(
        feature_types={"flag": "binary", "kind": "categorical"},
        categories={"flag": [False, True], "kind": ["A", "B"]},
    ).fit(train)
    z = enc.transform(pd.DataFrame({"flag": [True], "kind": ["B"]}))
    assert np.array_equal(z, np.array([[1.0, 1.0]]))


def test_continuous_gradient_and_hessian_pullback_for_numpy_and_torch():
    frame = pd.DataFrame({"x": [0.0, 2.0], "c": ["A", "B"]})
    enc = MixedFeatureEncoder(
        feature_types={"x": "continuous", "c": "categorical"},
        categories={"c": ["A", "B"]},
    ).fit(frame)
    scale = float(enc.summary().loc[0, "scale"])

    g_np = np.array([[[2.0, 7.0]], [[4.0, 8.0]]])
    assert np.allclose(enc.pullback_continuous_gradient(g_np), g_np[..., :1] / scale)

    H_np = np.zeros((2, 1, 2, 2))
    H_np[..., 0, 0] = 6.0
    assert np.allclose(enc.pullback_continuous_hessian(H_np)[..., 0, 0], 6.0 / scale**2)

    g_t = torch.as_tensor(g_np, dtype=torch.float64)
    H_t = torch.as_tensor(H_np, dtype=torch.float64)
    assert torch.allclose(enc.pullback_continuous_gradient(g_t), g_t[..., :1] / scale)
    assert torch.allclose(enc.pullback_continuous_hessian(H_t)[..., 0, 0], H_t[..., 0, 0] / scale**2)


class _AnalyticToy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64), requires_grad=False)

    def forward(self, z):
        return (z[:, 0:1] ** 2 + 3.0 * z[:, 1:2])

    def grad(self, z, out_dim=None):
        g = torch.zeros(z.shape[0], 1, z.shape[1], device=z.device, dtype=z.dtype)
        g[:, 0, 0] = 2.0 * z[:, 0]
        g[:, 0, 1] = 3.0
        return g[:, out_dim] if out_dim is not None else g

    def grad_grad(self, z, out_dim=None):
        H = torch.zeros(z.shape[0], 1, z.shape[1], z.shape[1], device=z.device, dtype=z.dtype)
        H[:, 0, 0, 0] = 2.0
        return H[:, out_dim] if out_dim is not None else H


def test_tabular_surrogate_prediction_derivatives_and_contrast():
    frame = pd.DataFrame({"x": [0.0, 1.0, 2.0], "kind": ["A", "B", "A"]})
    enc = MixedFeatureEncoder(
        feature_types={"x": "continuous", "kind": "categorical"},
        categories={"kind": ["A", "B"]},
        continuous_scaling="none",
    ).fit(frame)
    s = TabularSurrogate(_AnalyticToy(), enc)

    pred = s.predict(frame).reshape(-1)
    expected = frame["x"].to_numpy() ** 2 + 3.0 * (frame["kind"].to_numpy() == "B")
    assert np.allclose(pred, expected)

    grad = s.continuous_gradient(frame)
    assert grad.shape == (3, 1, 1)
    assert np.allclose(grad[:, 0, 0], 2.0 * frame["x"].to_numpy())

    hess = s.continuous_hessian(frame)
    assert hess.shape == (3, 1, 1, 1)
    assert np.allclose(hess[:, 0, 0, 0], 2.0)

    contrast = s.contrast(frame, "kind", "A", "B")
    assert np.allclose(contrast, 3.0)


def test_missing_values_and_overlapping_schema_are_rejected():
    with pytest.raises(ValueError, match="assigned more than once"):
        MixedFeatureEncoder(continuous=["x"], binary=["x"]).fit(pd.DataFrame({"x": [0, 1]}))
    with pytest.raises(ValueError, match="Missing values"):
        MixedFeatureEncoder().fit(pd.DataFrame({"x": [0.0, np.nan]}))


def test_transform_frame_preserves_source_index():
    frame = pd.DataFrame({"x": [1.0, 2.0], "kind": ["A", "B"]}, index=[10, 20])
    enc = MixedFeatureEncoder(
        feature_types={"x": "continuous", "kind": "categorical"},
        categories={"kind": ["A", "B"]},
    ).fit(frame)
    encoded = enc.transform_frame(frame)
    assert encoded.index.tolist() == [10, 20]
    assert encoded.columns.tolist() == list(enc.get_feature_names_out())
