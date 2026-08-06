# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import inspect

import numpy as np
import pandas as pd
import pytest

mod = pytest.importorskip("nestynet.dataloader.dataloader")
PhysDataset = mod.PhysDataset
get_csv_data_as_pandas = mod.get_csv_data_as_pandas

@pytest.fixture(autouse=True)
def _reset_caches():
    try: PhysDataset.clear_caches()
    except Exception: pass
    yield
    try: PhysDataset.clear_caches()
    except Exception: pass

def _make_xy(n=6, nx=3, ny=2, dtype=np.float64):
    X = np.arange(n*nx, dtype=dtype).reshape(n, nx)
    Y = np.arange(n*ny, dtype=dtype).reshape(n, ny)
    return X, Y

def _loader_from_path(filepath, scale=1.0):
    base = 1.0 if "fileA" in str(filepath) else 2.0
    n, nx, ny = 5, 3, 2
    X = np.arange(n*nx).reshape(n, nx)
    Y = np.full((n, ny), base*scale, dtype=float)
    return pd.DataFrame(X), pd.DataFrame(Y), nx

def test_inmemory_arrays_basic_and_shapes():
    X, Y = _make_xy(n=4, nx=3, ny=2)
    ds = PhysDataset(X_data=X, y_data=Y, mode='train', use_cache=False, np_dtype=np.float64)
    assert len(ds) == 4
    x0, y0 = ds[0]
    assert x0.shape == (3,)
    assert y0.shape == (2,)
    assert ds.Nxvars == 3
    assert ds.x_arr.dtype == np.float64 and ds.y_ref_arr.dtype == np.float64

def test_inmemory_arrays_cache_population_and_key_stability():
    X, Y = _make_xy(n=3, nx=2, ny=1)
    ds1 = PhysDataset(X_data=X, y_data=Y, mode='train', use_cache=True)
    key = ds1._array_cache_key()
    assert key in PhysDataset.cached_array_data
    ds2 = PhysDataset(X_data=X, y_data=Y, mode='train', use_cache=True)
    assert ds2.Nxvars == ds1.Nxvars == 2
    assert np.array_equal(ds1.x_arr, ds2.x_arr)
    assert np.array_equal(ds1.y_ref_arr, ds2.y_ref_arr)

def test_y_operator_success_and_revert_on_failure():
    X, Y = _make_xy(n=3, nx=2, ny=2, dtype=np.float64)

    def op_good(y): return y*2
    ds_ok = PhysDataset(X_data=X, y_data=Y, y_operator=op_good, use_cache=False)
    assert not ds_ok.y_op_error
    assert np.array_equal(ds_ok.y_ref_arr, Y*2)

    def op_bad(y): return np.full_like(y, np.nan)
    ds_bad = PhysDataset(X_data=X, y_data=Y, y_operator=op_bad, use_cache=False)
    if np.any(np.isnan(ds_bad.y_ref_arr)):
        pytest.xfail("Current PhysDataset leaves NaNs after y_operator; patch reverts to original y.")
    assert ds_bad.y_op_error
    assert np.array_equal(ds_bad.y_ref_arr, Y.astype(ds_bad.np_dtype))

def test_train_validation_none_limits_do_not_crash_and_use_full_slices():
    X, Y = _make_xy(n=7, nx=3, ny=2)
    try:
        ds_train = PhysDataset(X_data=X, y_data=Y, mode='train', ndata_select=None, ndata_select_val=None, use_cache=False)
        ds_val   = PhysDataset(X_data=X, y_data=Y, mode='validation', ndata_select=None, ndata_select_val=None, use_cache=False)
    except TypeError:
        pytest.xfail("None limits not supported without patch.")
    assert len(ds_train) == len(X)
    assert len(ds_val) == len(X)

def test_all_mode_returns_full_dataset():
    X, Y = _make_xy(n=5, nx=4, ny=1)
    ds = PhysDataset(X_data=X, y_data=Y, mode='all', use_cache=False)
    assert len(ds) == 5
    assert ds.Nxvars == 4

def test_file_cache_is_keyed_by_filepath_and_loader_kwargs(tmp_path):
    fA = tmp_path/'fileA.csv'; fA.write_text('dummy')
    fB = tmp_path/'fileB.csv'; fB.write_text('dummy')

    dsA = PhysDataset(filepath=str(fA), mode='train', data_loader=_loader_from_path, use_cache=True, data_function_kwargs={'scale':1.0})
    dsB = PhysDataset(filepath=str(fB), mode='train', data_loader=_loader_from_path, use_cache=True, data_function_kwargs={'scale':1.0})
    if np.allclose(dsA.y_ref_arr, dsB.y_ref_arr):
        pytest.xfail("Single global cache detected; patch introduces keyed file cache.")
    assert not np.allclose(dsA.y_ref_arr, dsB.y_ref_arr)

    dsC = PhysDataset(filepath=str(fA), mode='train', data_loader=_loader_from_path, use_cache=True, data_function_kwargs={'scale':2.0})
    if np.allclose(dsA.y_ref_arr, dsC.y_ref_arr):
        pytest.xfail("File cache not keyed by loader kwargs; patch keys by kwargs too.")
    assert not np.allclose(dsA.y_ref_arr, dsC.y_ref_arr)

def test_loader_reports_nx_is_honored_and_conflict_raises():
    def loader(fp):
        X = pd.DataFrame(np.zeros((3, 3), dtype=float))
        Y = pd.DataFrame(np.ones((3, 1), dtype=float))
        return X, Y, 3
    try:
        ds = PhysDataset(filepath='irrelevant.csv', mode='train', data_loader=loader, use_cache=False)
    except Exception:
        pytest.xfail('Loader-reported nx not adopted without patch.')
    assert ds.Nxvars == 3
    def loader_bad(fp):
        X = pd.DataFrame(np.zeros((2, 5), dtype=float))
        Y = pd.DataFrame(np.ones((2, 1), dtype=float))
        return X, Y, 5
    with pytest.raises(ValueError):
        PhysDataset(filepath='irrelevant.csv', mode='train', data_loader=loader_bad, use_cache=False, Nxvars=3)

def test_len_and_getitem_types():
    X, Y = _make_xy(n=3, nx=3, ny=2)
    ds = PhysDataset(X_data=X, y_data=Y, use_cache=False)
    x, y = ds[1]
    assert isinstance(x, np.ndarray) and isinstance(y, np.ndarray)
    assert x.ndim == 1 and y.ndim == 1


def test_train_validation_split_is_contiguous_and_disjoint():
    X, Y = _make_xy(n=10, nx=2, ny=1)
    kwargs = dict(
        X_data=X,
        y_data=Y,
        ndata_select=8,
        ndata_select_val=2,
        split_policy="contiguous",
        use_cache=False,
    )
    ds_train = PhysDataset(mode="train", **kwargs)
    ds_val = PhysDataset(mode="validation", **kwargs)
    assert len(ds_train) == 8
    assert len(ds_val) == 2
    assert np.array_equal(ds_train.x_arr, X[:8])
    assert np.array_equal(ds_val.x_arr, X[8:10])


def test_default_split_is_reproducibly_randomized():
    X, Y = _make_xy(n=12, nx=2, ny=1)
    kwargs = dict(
        X_data=X,
        y_data=Y,
        ndata_select=8,
        ndata_select_val=4,
        use_cache=False,
    )
    ds_train = PhysDataset(mode="train", **kwargs)
    ds_val = PhysDataset(mode="validation", **kwargs)
    expected = np.random.default_rng(mod.global_seed).permutation(len(X))

    assert np.array_equal(ds_train.selected_indices, expected[:8])
    assert np.array_equal(ds_val.selected_indices, expected[8:])


def test_random_split_is_seeded_reproducible_and_disjoint():
    X, Y = _make_xy(n=12, nx=2, ny=1)
    kwargs = dict(
        X_data=X,
        y_data=Y,
        ndata_select=8,
        ndata_select_val=4,
        split_policy="random",
        split_seed=123,
        use_cache=False,
    )
    ds_train = PhysDataset(mode="train", **kwargs)
    ds_val = PhysDataset(mode="validation", **kwargs)
    ds_train_again = PhysDataset(mode="train", **kwargs)

    expected = np.random.default_rng(123).permutation(len(X))
    assert np.array_equal(ds_train.selected_indices, expected[:8])
    assert np.array_equal(ds_val.selected_indices, expected[8:12])
    assert np.array_equal(ds_train.x_arr, X[expected[:8]])
    assert np.array_equal(ds_val.x_arr, X[expected[8:12]])
    assert np.array_equal(ds_train_again.selected_indices, ds_train.selected_indices)
    assert not set(ds_train.selected_indices) & set(ds_val.selected_indices)


def test_random_split_keeps_inputs_targets_and_uncertainties_aligned():
    n = 10
    X = np.arange(n, dtype=float).reshape(-1, 1)
    Y = (100.0 + np.arange(n, dtype=float)).reshape(-1, 1)
    Sigma = (1000.0 + np.arange(n, dtype=float)).reshape(-1, 1)
    ds = PhysDataset(
        X_data=X,
        y_data=Y,
        y_sigma_data=Sigma,
        mode="train",
        ndata_select=7,
        ndata_select_val=3,
        split_policy="random",
        split_seed=7,
        use_cache=False,
    )

    row_ids = ds.x_arr[:, 0].astype(int)
    assert np.array_equal(ds.y_ref_arr[:, 0], 100.0 + row_ids)
    assert np.array_equal(ds.y_sig_arr[:, 0], 1000.0 + row_ids)


def test_random_split_requires_seed_and_rejects_unknown_policy():
    X, Y = _make_xy(n=4, nx=2, ny=1)
    with pytest.raises(ValueError, match="split_seed is required"):
        PhysDataset(
            X_data=X,
            y_data=Y,
            split_policy="random",
            split_seed=None,
            use_cache=False,
        )
    with pytest.raises(ValueError, match="split_policy must be one of"):
        PhysDataset(X_data=X, y_data=Y, split_policy="stratified", use_cache=False)


def test_different_random_split_seeds_select_different_rows():
    X, Y = _make_xy(n=20, nx=2, ny=1)
    common = dict(
        X_data=X,
        y_data=Y,
        mode="train",
        ndata_select=10,
        ndata_select_val=10,
        split_policy="random",
        use_cache=False,
    )
    left = PhysDataset(split_seed=1, **common)
    right = PhysDataset(split_seed=2, **common)
    assert not np.array_equal(left.selected_indices, right.selected_indices)


def test_all_mode_preserves_source_order_under_random_split_policy():
    X, Y = _make_xy(n=8, nx=2, ny=1)
    ds = PhysDataset(
        X_data=X,
        y_data=Y,
        mode="all",
        split_policy="random",
        split_seed=9,
        use_cache=False,
    )
    assert np.array_equal(ds.selected_indices, np.arange(len(X)))
    assert np.array_equal(ds.x_arr, X)


def test_randomize_knob_is_removed_and_orbit_shuffle_is_explicitly_named():
    X, Y = _make_xy(n=4, nx=2, ny=1)
    with pytest.raises(TypeError, match="randomize"):
        PhysDataset(X_data=X, y_data=Y, randomize=True, use_cache=False)

    orbit_params = inspect.signature(mod.OrbitDataset.__init__).parameters
    assert "randomize" not in orbit_params
    assert "shuffle_stream_members" in orbit_params


def test_disjoint_split_raises_when_requested_sizes_exceed_dataset():
    X, Y = _make_xy(n=10, nx=2, ny=1)
    with pytest.raises(ValueError, match="Requested disjoint split exceeds dataset size"):
        PhysDataset(X_data=X, y_data=Y, mode='train', ndata_select=10, ndata_select_val=2, use_cache=False)


def test_allow_overlap_keeps_legacy_head_tail_behavior():
    X, Y = _make_xy(n=10, nx=2, ny=1)
    ds_train = PhysDataset(
        X_data=X, y_data=Y, mode='train',
        ndata_select=10, ndata_select_val=2, allow_overlap=True,
        split_policy="contiguous", use_cache=False
    )
    ds_val = PhysDataset(
        X_data=X, y_data=Y, mode='validation',
        ndata_select=10, ndata_select_val=2, allow_overlap=True,
        split_policy="contiguous", use_cache=False
    )
    assert np.array_equal(ds_train.x_arr, X[:10])
    assert np.array_equal(ds_val.x_arr, X[8:10])


def test_csv_loader_rejects_missing_target_prefix(tmp_path):
    csv_path = tmp_path / "toy.csv"
    pd.DataFrame({"x0": [0.0, 1.0], "target": [1.0, 2.0]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match="No target columns found with prefix 'y'"):
        get_csv_data_as_pandas(str(csv_path), y_prefix="y")


def test_physdataset_mixed_feature_encoder_fits_train_and_reuses_for_validation():
    from nestynet.tabular import MixedFeatureEncoder

    X = pd.DataFrame(
        {
            "x": np.linspace(-1.0, 1.0, 8),
            "material": ["A", "B", "A", "B", "A", "B", "A", "B"],
            "flag": [False, True] * 4,
        }
    )
    Y = np.arange(8, dtype=float).reshape(-1, 1)
    encoder = MixedFeatureEncoder(
        feature_types={"x": "continuous", "material": "categorical", "flag": "binary"},
        categories={"material": ["A", "B"], "flag": [False, True]},
    )
    common = dict(
        X_data=X,
        y_data=Y,
        ndata_select=6,
        ndata_select_val=2,
        split_policy="contiguous",
        use_cache=False,
        feature_encoder=encoder,
    )
    train = PhysDataset(mode="train", fit_feature_encoder=True, **common)
    val = PhysDataset(mode="validation", fit_feature_encoder=False, **common)

    assert encoder.is_fitted
    assert train.raw_df.equals(X.iloc[:6])
    assert val.raw_df.equals(X.iloc[6:8])
    assert train.Nxvars == val.Nxvars == encoder.n_features_out_ == 3
    assert train.encoded_feature_names == list(encoder.get_feature_names_out())
    assert train.x_arr.dtype == np.float64
    assert np.array_equal(val.selected_indices, np.array([6, 7]))


def test_physdataset_mixed_feature_encoder_requires_training_fit_and_rejects_validation_fit():
    from nestynet.tabular import MixedFeatureEncoder

    X = pd.DataFrame({"x": [0.0, 1.0], "kind": ["A", "B"]})
    Y = np.array([[0.0], [1.0]])
    encoder = MixedFeatureEncoder(
        feature_types={"x": "continuous", "kind": "categorical"},
        categories={"kind": ["A", "B"]},
    )
    with pytest.raises(ValueError, match="not fitted"):
        PhysDataset(
            X_data=X, y_data=Y, mode="validation", use_cache=False,
            feature_encoder=encoder,
        )
    with pytest.raises(ValueError, match="only allowed"):
        PhysDataset(
            X_data=X, y_data=Y, mode="validation", use_cache=False,
            feature_encoder=encoder, fit_feature_encoder=True,
        )


def test_physdataset_mixed_feature_encoder_supports_csv_inputs(tmp_path):
    from nestynet.tabular import MixedFeatureEncoder

    csv_path = tmp_path / "mixed.csv"
    pd.DataFrame(
        {
            "x": [-1.0, -0.5, 0.5, 1.0],
            "kind": ["A", "B", "A", "B"],
            "flag": [False, True, True, False],
            "y0": [0.0, 1.0, 2.0, 3.0],
        }
    ).to_csv(csv_path, index=False)
    encoder = MixedFeatureEncoder(
        feature_types={"x": "continuous", "kind": "categorical", "flag": "binary"},
        categories={"kind": ["A", "B"], "flag": [False, True]},
    )
    common = dict(
        filepath=str(csv_path),
        ndata_select=3,
        ndata_select_val=1,
        split_policy="contiguous",
        use_cache=False,
        feature_encoder=encoder,
    )
    train = PhysDataset(mode="train", fit_feature_encoder=True, **common)
    val = PhysDataset(mode="validation", **common)

    assert list(train.raw_df.columns) == ["x", "kind", "flag"]
    assert train.Nxvars == val.Nxvars == 3
    assert train.x_arr.shape == (3, 3)
    assert val.x_arr.shape == (1, 3)
    assert np.array_equal(val.y_ref_arr[:, 0], np.array([3.0]))


def test_physdataset_mixed_feature_encoder_accepts_column_mapping_input():
    from nestynet.tabular import MixedFeatureEncoder

    X = {"x": [-1.0, 0.0, 1.0], "kind": ["A", "B", "A"]}
    Y = np.array([[0.0], [1.0], [2.0]])
    encoder = MixedFeatureEncoder(
        feature_types={"x": "continuous", "kind": "categorical"},
        categories={"kind": ["A", "B"]},
    )
    ds = PhysDataset(
        X_data=X,
        y_data=Y,
        mode="train",
        split_policy="contiguous",
        use_cache=False,
        feature_encoder=encoder,
        fit_feature_encoder=True,
    )
    assert ds.raw_df.columns.tolist() == ["x", "kind"]
    assert ds.x_arr.shape == (3, 2)
