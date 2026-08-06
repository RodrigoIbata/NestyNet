# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
"""Held-out official-table reachability diagnostics for non-analytic cases.

This is supervised fitting to a predeclared subset of a supplied numerical
reference.  It is neither a PINN solve nor an independent-oracle experiment.
Spatial nodes and time slices are normally partitioned before sampling; the
strict test block contains every entry involving a test spatial node or test
time slice.  Any case-specific weaker partition is recorded explicitly in the
result metadata and must be reported as such.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=(
            "Heat2d-VC",
            "KS",
            "Poisson2d-CG",
            "Poisson2d-MS",
            "Heat2d-CG",
            "Burgers2d",
            "Poisson3d-CG",
            "Wave2d-CG",
            "NS2d-C",
            "NS2d-CG",
            "Heat2d-LT",
            "NS2d-LT",
            "GS",
        ),
        required=True,
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--segments", type=int, default=24)
    parser.add_argument("--segment-width", type=int, default=3)
    parser.add_argument(
        "--architecture", choices=("single", "dual"), default="single"
    )
    parser.add_argument("--hidden-dim", type=int, default=8)
    parser.add_argument("--stage0-segment-width", type=int, default=1)
    parser.add_argument("--model-scale", type=float, default=0.1)
    parser.add_argument(
        "--coordinate-map",
        choices=(
            "raw",
            "heat2d-vc-fourier",
            "ks-fourier",
            "poisson2d-cg-fourier",
            "poisson2d-ms-fourier",
            "heat2d-cg-fourier",
            "burgers2d-fourier",
            "burgers2d-fourier4",
            "burgers2d-dual-fourier2",
            "poisson3d-cg-fourier",
            "wave2d-cg-fourier",
            "ns2d-c-fourier",
            "heat2d-lt-fourier",
            "ns2d-lt-fourier",
            "gs-fourier",
        ),
        default="raw",
    )
    parser.add_argument("--train-points", type=int, default=8192)
    parser.add_argument("--validation-points", type=int, default=4096)
    parser.add_argument("--test-points", type=int, default=8192)
    parser.add_argument("--lm-epochs", type=int, default=800)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def l2re(prediction: torch.Tensor, target: torch.Tensor) -> float:
    return float(
        torch.linalg.vector_norm((prediction - target).reshape(-1))
        / torch.linalg.vector_norm(target.reshape(-1)).clamp_min(1.0e-30)
    )


def metrics(prediction: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    error = prediction - target
    result = {
        "l2re": l2re(prediction, target),
        "rmse": float(error.square().mean().sqrt()),
        "max_abs": float(error.abs().max()),
    }
    if target.shape[1] > 1:
        result["channels"] = {
            str(index): metrics(
                prediction[:, index : index + 1], target[:, index : index + 1]
            )
            for index in range(target.shape[1])
        }
    return result


def tensor_hash(*values: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for value in values:
        array = np.ascontiguousarray(value.detach().cpu().numpy())
        digest.update(array.tobytes())
    return digest.hexdigest()[:16]


def choose(points: torch.Tensor, values: torch.Tensor, n: int, seed: int):
    if n >= len(points):
        return points, values
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    indices = torch.randperm(len(points), generator=generator)[: int(n)]
    return points[indices], values[indices]


def load_heat2d_vc(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import load_official_comsol_grid_table

    xy_np, times_np, table_np = load_official_comsol_grid_table(
        "heat_darcy.dat", spatial_dim=2
    )
    xy = torch.as_tensor(xy_np, dtype=dtype)
    times = torch.as_tensor(times_np, dtype=dtype)
    table = torch.as_tensor(table_np, dtype=dtype)
    ns, nt = len(xy), len(times)
    spatial_role = torch.arange(ns) % 10
    temporal_role = torch.arange(nt) % 10
    s_grid = spatial_role[:, None].expand(ns, nt)
    t_grid = temporal_role[None, :].expand(ns, nt)
    test_mask = (s_grid == 0) | (t_grid == 0)
    validation_mask = (~test_mask) & ((s_grid == 1) | (t_grid == 1))
    train_mask = ~(test_mask | validation_mask)
    points = torch.cat(
        [
            xy[:, None, :].expand(ns, nt, 2),
            times[None, :, None].expand(ns, nt, 1),
        ],
        dim=2,
    )
    target = table[:, :, None]

    def extract(mask):
        return points[mask].to(device=device), target[mask].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "node_index mod 10: test=0, validation=1, train=2..9",
        "temporal_rule": "time_index mod 10: test=0, validation=1, train=2..9",
        "combination_rule": "test if either axis is test; else validation if either axis is validation; else train",
        "full_point_count": int(ns * nt),
        "spatial_nodes": int(ns),
        "time_slices": int(nt),
    }


def load_ks(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import load_official_ref_array

    raw = load_official_ref_array("Kuramoto_Sivashinsky.dat")
    order = np.lexsort((raw[:, 1], raw[:, 0]))
    raw = raw[order]
    x_values = np.unique(raw[:, 0])
    time_values = np.unique(raw[:, 1])
    ns, nt = len(x_values), len(time_values)
    if len(raw) != ns * nt:
        raise ValueError("KS reference is not a dense space-time grid")
    points = torch.as_tensor(raw[:, :2].reshape(ns, nt, 2), dtype=dtype)
    target = torch.as_tensor(raw[:, 2].reshape(ns, nt, 1), dtype=dtype)
    spatial_role = torch.arange(ns) % 10
    temporal_role = torch.arange(nt) % 10
    s_grid = spatial_role[:, None].expand(ns, nt)
    t_grid = temporal_role[None, :].expand(ns, nt)
    test_mask = (s_grid == 0) | (t_grid == 0)
    validation_mask = (~test_mask) & ((s_grid == 1) | (t_grid == 1))
    train_mask = ~(test_mask | validation_mask)

    def extract(mask):
        return points[mask].to(device=device), target[mask].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "node_index mod 10: test=0, validation=1, train=2..9",
        "temporal_rule": "time_index mod 10: test=0, validation=1, train=2..9",
        "combination_rule": "test if either axis is test; else validation if either axis is validation; else train",
        "full_point_count": int(ns * nt),
        "spatial_nodes": int(ns),
        "time_slices": int(nt),
    }


def load_poisson2d_cg(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import load_official_ref_array

    raw = torch.as_tensor(
        load_official_ref_array("poisson_boltzmann2d.dat"), dtype=dtype
    )
    role = torch.arange(len(raw)) % 10
    train_mask = role >= 2
    validation_mask = role == 1
    test_mask = role == 0

    def extract(mask):
        return raw[mask, :2].to(device=device), raw[mask, 2:3].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "official node index mod 10: test=0, validation=1, train=2..9",
        "combination_rule": "static irregular-node partition",
        "full_point_count": int(len(raw)),
        "spatial_nodes": int(len(raw)),
        "time_slices": 0,
    }


def load_poisson2d_ms(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import load_official_ref_array

    raw = torch.as_tensor(load_official_ref_array("poisson_manyarea.dat"), dtype=dtype)
    role = torch.arange(len(raw)) % 10
    train_mask = role >= 2
    validation_mask = role == 1
    test_mask = role == 0

    def extract(mask):
        return raw[mask, :2].to(device=device), raw[mask, 2:3].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "official node index mod 10: test=0, validation=1, train=2..9",
        "combination_rule": "static irregular-node partition",
        "full_point_count": int(len(raw)),
        "spatial_nodes": int(len(raw)),
        "time_slices": 0,
    }


def load_heat2d_cg(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import load_official_comsol_grid_table

    xy_np, times_np, table_np = load_official_comsol_grid_table(
        "heat_complex.dat", spatial_dim=2
    )
    xy = torch.as_tensor(xy_np, dtype=dtype)
    times = torch.as_tensor(times_np, dtype=dtype)
    table = torch.as_tensor(table_np, dtype=dtype)
    ns, nt = len(xy), len(times)
    spatial_role = torch.arange(ns) % 10
    temporal_role = torch.arange(nt) % 10
    s_grid = spatial_role[:, None].expand(ns, nt)
    t_grid = temporal_role[None, :].expand(ns, nt)
    test_mask = (s_grid == 0) | (t_grid == 5)
    validation_mask = (~test_mask) & ((s_grid == 1) | (t_grid == 6))
    train_mask = ~(test_mask | validation_mask)
    points = torch.cat(
        [
            xy[:, None, :].expand(ns, nt, 2),
            times[None, :, None].expand(ns, nt, 1),
        ],
        dim=2,
    )
    target = table[:, :, None]

    def extract(mask):
        return points[mask].to(device=device), target[mask].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "node_index mod 10: test=0, validation=1, train=2..9",
        "temporal_rule": "interior interpolation: time_index mod 10 test=5, validation=6; endpoints remain train-eligible",
        "combination_rule": "test if either axis is test; else validation if either axis is validation; else train",
        "full_point_count": int(ns * nt),
        "spatial_nodes": int(ns),
        "time_slices": int(nt),
    }


def load_burgers2d(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import (
        load_official_ref_array,
        official_ref_path,
        parse_comsol_time_header,
    )

    filename = "burgers2d_0.dat"
    raw = load_official_ref_array(filename)
    header_times = parse_comsol_time_header(official_ref_path(filename))
    if len(header_times) % 2:
        raise ValueError("Burgers2d time header is not paired by output")
    times = torch.as_tensor(header_times.reshape(-1, 2)[:, 0], dtype=dtype)
    if not np.allclose(header_times.reshape(-1, 2)[:, 0], header_times.reshape(-1, 2)[:, 1]):
        raise ValueError("Burgers2d output time headers differ")
    xy = torch.as_tensor(raw[:, :2], dtype=dtype)
    ns, nt = len(xy), len(times)
    table = torch.as_tensor(raw[:, 2:].reshape(ns, nt, 2), dtype=dtype)
    point_role = torch.arange(ns * nt).reshape(ns, nt) % 10
    test_mask = point_role == 0
    validation_mask = point_role == 1
    train_mask = ~(test_mask | validation_mask)
    points = torch.cat(
        [
            xy[:, None, :].expand(ns, nt, 2),
            times[None, :, None].expand(ns, nt, 1),
        ],
        dim=2,
    )

    def extract(mask):
        return points[mask].to(device=device), table[mask].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "deterministic pointwise space-time partition; spatial nodes may occur at different times across splits",
        "temporal_rule": "flattened space-time index mod 10",
        "combination_rule": "test=0, validation=1, train=2..9",
        "full_point_count": int(ns * nt),
        "spatial_nodes": int(ns),
        "time_slices": int(nt),
    }


def load_poisson3d_cg(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import load_official_ref_array

    raw = torch.as_tensor(load_official_ref_array("poisson_3d.dat"), dtype=dtype)
    role = torch.arange(len(raw)) % 10
    train_mask = role >= 2
    validation_mask = role == 1
    test_mask = role == 0

    def extract(mask):
        return raw[mask, :3].to(device=device), raw[mask, 3:4].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "official 3-D node index mod 10: test=0, validation=1, train=2..9",
        "combination_rule": "static irregular-node partition",
        "full_point_count": int(len(raw)),
        "spatial_nodes": int(len(raw)),
        "time_slices": 0,
    }


def load_wave2d_cg(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import load_official_comsol_grid_table

    xy_np, times_np, table_np = load_official_comsol_grid_table(
        "wave_darcy.dat", spatial_dim=2
    )
    xy = torch.as_tensor(xy_np, dtype=dtype)
    times = torch.as_tensor(times_np, dtype=dtype)
    table = torch.as_tensor(table_np, dtype=dtype)
    ns, nt = len(xy), len(times)
    spatial_role = torch.arange(ns) % 10
    temporal_role = torch.arange(nt) % 10
    s_grid = spatial_role[:, None].expand(ns, nt)
    t_grid = temporal_role[None, :].expand(ns, nt)
    test_mask = (s_grid == 0) | (t_grid == 0)
    validation_mask = (~test_mask) & ((s_grid == 1) | (t_grid == 1))
    train_mask = ~(test_mask | validation_mask)
    points = torch.cat(
        [
            xy[:, None, :].expand(ns, nt, 2),
            times[None, :, None].expand(ns, nt, 1),
        ],
        dim=2,
    )
    target = table[:, :, None]

    def extract(mask):
        return points[mask].to(device=device), target[mask].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "node_index mod 10: test=0, validation=1, train=2..9",
        "temporal_rule": "time_index mod 10: test=0, validation=1, train=2..9",
        "combination_rule": "test if either axis is test; else validation if either axis is validation; else train",
        "full_point_count": int(ns * nt),
        "spatial_nodes": int(ns),
        "time_slices": int(nt),
    }


def load_ns2d_c(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import load_official_ref_array

    raw = torch.as_tensor(load_official_ref_array("lid_driven_a4.dat"), dtype=dtype)
    role = torch.arange(len(raw)) % 10
    train_mask = role >= 2
    validation_mask = role == 1
    test_mask = role == 0

    def extract(mask):
        return raw[mask, :2].to(device=device), raw[mask, 2:5].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "official node index mod 10: test=0, validation=1, train=2..9",
        "combination_rule": "static irregular-node partition; pressure gauge retained from official table",
        "full_point_count": int(len(raw)),
        "spatial_nodes": int(len(raw)),
        "time_slices": 0,
    }


def load_ns2d_cg(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import load_official_ref_array

    raw = torch.as_tensor(load_official_ref_array("ns_0_obstacle.dat"), dtype=dtype)
    role = torch.arange(len(raw)) % 10
    train_mask = role >= 2
    validation_mask = role == 1
    test_mask = role == 0

    def extract(mask):
        return raw[mask, :2].to(device=device), raw[mask, 2:5].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "official node index mod 10: test=0, validation=1, train=2..9",
        "combination_rule": "static irregular-node partition; official outlet pressure gauge retained",
        "full_point_count": int(len(raw)),
        "spatial_nodes": int(len(raw)),
        "time_slices": 0,
    }


def load_heat2d_lt(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import load_official_comsol_grid_table

    xy_np, times_np, table_np = load_official_comsol_grid_table(
        "heat_longtime.dat", spatial_dim=2
    )
    xy = torch.as_tensor(xy_np, dtype=dtype)
    times = torch.as_tensor(times_np, dtype=dtype)
    table = torch.as_tensor(table_np, dtype=dtype)
    ns, nt = len(xy), len(times)
    spatial_role = torch.arange(ns) % 10
    temporal_role = torch.arange(nt) % 10
    s_grid = spatial_role[:, None].expand(ns, nt)
    t_grid = temporal_role[None, :].expand(ns, nt)
    test_mask = (s_grid == 0) | (t_grid == 0)
    validation_mask = (~test_mask) & ((s_grid == 1) | (t_grid == 1))
    train_mask = ~(test_mask | validation_mask)
    points = torch.cat(
        [
            xy[:, None, :].expand(ns, nt, 2),
            times[None, :, None].expand(ns, nt, 1),
        ],
        dim=2,
    )
    target = table[:, :, None]

    def extract(mask):
        return points[mask].to(device=device), target[mask].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "node_index mod 10: test=0, validation=1, train=2..9",
        "temporal_rule": "time_index mod 10: test=0, validation=1, train=2..9",
        "combination_rule": "test if either axis is test; else validation if either axis is validation; else train",
        "full_point_count": int(ns * nt),
        "spatial_nodes": int(ns),
        "time_slices": int(nt),
    }


def load_ns2d_lt(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import (
        load_official_ref_array,
        official_ref_path,
        parse_comsol_time_header,
    )

    filename = "ns_long.dat"
    raw = load_official_ref_array(filename)
    header_times = parse_comsol_time_header(official_ref_path(filename))
    if len(header_times) % 3:
        raise ValueError("NS2d-LT time header is not grouped by three outputs")
    grouped = header_times.reshape(-1, 3)
    if not np.allclose(grouped, grouped[:, :1]):
        raise ValueError("NS2d-LT output time headers differ")
    times = torch.as_tensor(grouped[:, 0], dtype=dtype)
    xy = torch.as_tensor(raw[:, :2], dtype=dtype)
    ns, nt = len(xy), len(times)
    table = torch.as_tensor(raw[:, 2:].reshape(ns, nt, 3), dtype=dtype)
    point_role = torch.arange(ns * nt).reshape(ns, nt) % 10
    test_mask = point_role == 0
    validation_mask = point_role == 1
    train_mask = ~(test_mask | validation_mask)
    points = torch.cat(
        [
            xy[:, None, :].expand(ns, nt, 2),
            times[None, :, None].expand(ns, nt, 1),
        ],
        dim=2,
    )

    def extract(mask):
        return points[mask].to(device=device), table[mask].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "deterministic pointwise space-time partition; spatial nodes may occur at different times across splits",
        "temporal_rule": "flattened space-time index mod 10",
        "combination_rule": "test=0, validation=1, train=2..9",
        "full_point_count": int(ns * nt),
        "spatial_nodes": int(ns),
        "time_slices": int(nt),
    }


def load_gs(example_dir: Path, *, device, dtype):
    sys.path.insert(0, str(example_dir))
    from official_assets import load_official_ref_array

    raw = load_official_ref_array("grayscott.dat")
    points = torch.as_tensor(raw[:, :3], dtype=dtype)
    target = torch.as_tensor(raw[:, 3:5], dtype=dtype)
    _, spatial_index = np.unique(raw[:, :2], axis=0, return_inverse=True)
    times, time_index = np.unique(raw[:, 2], return_inverse=True)
    spatial_role = torch.as_tensor(spatial_index % 10)
    temporal_role = torch.as_tensor(time_index % 10)
    test_mask = (spatial_role == 0) | (temporal_role == 0)
    validation_mask = (~test_mask) & (
        (spatial_role == 1) | (temporal_role == 1)
    )
    train_mask = ~(test_mask | validation_mask)

    def extract(mask):
        return points[mask].to(device=device), target[mask].to(device=device)

    return extract(train_mask), extract(validation_mask), extract(test_mask), {
        "spatial_rule": "node_index mod 10: test=0, validation=1, train=2..9",
        "temporal_rule": "time_index mod 10: test=0, validation=1, train=2..9",
        "combination_rule": "test if either axis is test; else validation if either axis is validation; else train",
        "full_point_count": int(len(raw)),
        "spatial_nodes": int(np.max(spatial_index) + 1),
        "time_slices": int(len(times)),
    }


def main() -> int:
    args = parse_args()
    example_dir = Path(__file__).resolve().parent
    repo_root = example_dir.parents[1]
    sys.path.insert(0, str(repo_root))
    import nestynet
    from nestynet.default_setup import dtype, initialize_environment

    initialize_environment(seed=args.seed)
    torch.set_default_dtype(dtype)
    device = torch.device(args.device)
    loader_fn = {
        "Heat2d-VC": load_heat2d_vc,
        "KS": load_ks,
        "Poisson2d-CG": load_poisson2d_cg,
        "Poisson2d-MS": load_poisson2d_ms,
        "Heat2d-CG": load_heat2d_cg,
        "Burgers2d": load_burgers2d,
        "Poisson3d-CG": load_poisson3d_cg,
        "Wave2d-CG": load_wave2d_cg,
        "NS2d-C": load_ns2d_c,
        "NS2d-CG": load_ns2d_cg,
        "Heat2d-LT": load_heat2d_lt,
        "NS2d-LT": load_ns2d_lt,
        "GS": load_gs,
    }[args.case]
    train_all, validation_all, test_all, partition = loader_fn(
        example_dir, device=device, dtype=dtype
    )
    train = choose(*train_all, args.train_points, args.seed * 101 + 1)
    validation = choose(
        *validation_all, args.validation_points, args.seed * 101 + 2
    )
    test = choose(*test_all, args.test_points, 314159)

    coordinate_map = None
    input_dim = int(train[0].shape[1])
    model_input_dim = input_dim
    if args.coordinate_map == "heat2d-vc-fourier":
        if args.case != "Heat2d-VC":
            raise ValueError("heat2d-vc-fourier is only defined for Heat2d-VC")
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=2, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=6, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [2], K=3, period=2.0, keep_other=False
                ),
                nestynet.adaptors.SelectMap([2]),
            ],
            name="heat2d_vc_fourier_x2_y6_t3_plus_time",
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    elif args.coordinate_map == "ks-fourier":
        if args.case != "KS":
            raise ValueError("ks-fourier is only defined for KS")
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=8, period=2.0 * np.pi, keep_other=False
                ),
                nestynet.adaptors.SelectMap([1]),
            ],
            name="ks_fourier_x8_plus_time",
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    elif args.coordinate_map == "poisson2d-cg-fourier":
        if args.case != "Poisson2d-CG":
            raise ValueError(
                "poisson2d-cg-fourier is only defined for Poisson2d-CG"
            )
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=6, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=6, period=2.0, keep_other=False
                ),
                nestynet.adaptors.SelectMap([0, 1]),
            ],
            name="poisson2d_cg_fourier_xy6_plus_xy",
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    elif args.coordinate_map == "poisson2d-ms-fourier":
        if args.case != "Poisson2d-MS":
            raise ValueError(
                "poisson2d-ms-fourier is only defined for Poisson2d-MS"
            )
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=8, period=20.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=8, period=20.0, keep_other=False
                ),
                nestynet.adaptors.SelectMap([0, 1]),
            ],
            name="poisson2d_ms_fourier_xy8_plus_xy",
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    elif args.coordinate_map == "heat2d-cg-fourier":
        if args.case != "Heat2d-CG":
            raise ValueError("heat2d-cg-fourier is only defined for Heat2d-CG")
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=4, period=16.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=6, period=24.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [2], K=3, period=6.0, keep_other=False
                ),
                nestynet.adaptors.SelectMap([2]),
            ],
            name="heat2d_cg_fourier_x4_y6_t3_plus_time",
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    elif args.coordinate_map in {
        "burgers2d-fourier",
        "burgers2d-fourier4",
        "burgers2d-dual-fourier2",
    }:
        if args.case != "Burgers2d":
            raise ValueError("Burgers2d Fourier maps are only defined for Burgers2d")
        if args.coordinate_map == "burgers2d-dual-fourier2":
            spatial_k = 2
            temporal_k = 0
        else:
            spatial_k = 4 if args.coordinate_map == "burgers2d-fourier4" else 6
            temporal_k = 2 if args.coordinate_map == "burgers2d-fourier4" else 3
        maps = [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=spatial_k, period=4.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=spatial_k, period=4.0, keep_other=False
                ),
            ]
        if temporal_k:
            maps.append(
                nestynet.adaptors.AngleFourierMap(
                    [2], K=temporal_k, period=2.0, keep_other=False
                )
            )
        maps.append(nestynet.adaptors.SelectMap([2]))
        coordinate_map = nestynet.adaptors.ConcatMap(
            maps,
            name=(
                f"burgers2d_fourier_xy{spatial_k}_t{temporal_k}_plus_time"
            ),
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    elif args.coordinate_map == "poisson3d-cg-fourier":
        if args.case != "Poisson3d-CG":
            raise ValueError(
                "poisson3d-cg-fourier is only defined for Poisson3d-CG"
            )
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=3, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=3, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [2], K=3, period=2.0, keep_other=False
                ),
                nestynet.adaptors.SelectMap([0, 1, 2]),
            ],
            name="poisson3d_cg_fourier_xyz3_plus_xyz",
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    elif args.coordinate_map == "wave2d-cg-fourier":
        if args.case != "Wave2d-CG":
            raise ValueError("wave2d-cg-fourier is only defined for Wave2d-CG")
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=4, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=4, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [2], K=8, period=5.0, keep_other=False
                ),
                nestynet.adaptors.SelectMap([2]),
            ],
            name="wave2d_cg_fourier_xy4_t8_plus_time",
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    elif args.coordinate_map == "ns2d-c-fourier":
        if args.case != "NS2d-C":
            raise ValueError("ns2d-c-fourier is only defined for NS2d-C")
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=6, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=6, period=2.0, keep_other=False
                ),
                nestynet.adaptors.SelectMap([0, 1]),
            ],
            name="ns2d_c_fourier_xy6_plus_xy",
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    elif args.coordinate_map == "heat2d-lt-fourier":
        if args.case != "Heat2d-LT":
            raise ValueError("heat2d-lt-fourier is only defined for Heat2d-LT")
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=4, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=3, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [2], K=4, period=8.0, keep_other=False
                ),
                nestynet.adaptors.SelectMap([2]),
            ],
            name="heat2d_lt_fourier_x4_y3_t4_plus_time",
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    elif args.coordinate_map == "ns2d-lt-fourier":
        if args.case != "NS2d-LT":
            raise ValueError("ns2d-lt-fourier is only defined for NS2d-LT")
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=4, period=4.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=3, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [2], K=5, period=2.0, keep_other=False
                ),
                nestynet.adaptors.SelectMap([2]),
            ],
            name="ns2d_lt_fourier_x4_y3_t5_plus_time",
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    elif args.coordinate_map == "gs-fourier":
        if args.case != "GS":
            raise ValueError("gs-fourier is only defined for GS")
        coordinate_map = nestynet.adaptors.ConcatMap(
            [
                nestynet.adaptors.AngleFourierMap(
                    [0], K=8, period=2.0, keep_other=False
                ),
                nestynet.adaptors.AngleFourierMap(
                    [1], K=8, period=2.0, keep_other=False
                ),
                nestynet.adaptors.LinearAffineMap(
                    torch.tensor([[0.0, 0.0, 0.01]]),
                    center=torch.tensor([0.0, 0.0, 100.0]),
                    name="centered_time_over_100",
                ),
            ],
            name="gs_fourier_x8_y8_plus_scaled_time",
        )
        model_input_dim = int(coordinate_map.forward(train[0][:1]).shape[1])
    output_dim = int(train[1].shape[1])
    if args.architecture == "dual" and args.hidden_dim < model_input_dim:
        raise ValueError(
            "dual canonical initialization requires --hidden-dim to be at "
            f"least the mapped input dimension ({model_input_dim})"
        )
    if args.architecture == "single":
        model = nestynet.nets.NestyNet_Model(
            "G_Model",
            output_dim,
            model_input_dim,
            args.segments,
            args.model_scale,
            dtype,
            device,
            seg_width=args.segment_width,
        ).to(device=device, dtype=dtype)
        models = [model]
        base_provider = nestynet.adaptors.SegmentedAdaptor(
            model, segments=torch.arange(args.segments, device=device)
        )
    else:
        stage0_model = nestynet.nets.NestyNet_Model(
            "G_Model",
            args.hidden_dim,
            model_input_dim,
            args.segments,
            args.model_scale,
            dtype,
            device,
            seg_width=args.stage0_segment_width,
        ).to(device=device, dtype=dtype)
        stage1_model = nestynet.nets.NestyNet_Model(
            "G_Model",
            output_dim,
            args.hidden_dim,
            args.segments,
            args.model_scale,
            dtype,
            device,
            seg_width=args.segment_width,
        ).to(device=device, dtype=dtype)
        models = [stage0_model, stage1_model]
        stage0_provider = nestynet.adaptors.SegmentedAdaptor(
            stage0_model, segments=torch.arange(args.segments, device=device)
        )
        stage1_provider = nestynet.adaptors.SegmentedAdaptor(
            stage1_model, segments=torch.arange(args.segments, device=device)
        )
        base_provider = nestynet.adaptors.DualSegmentedAdaptor(
            stage0_provider, stage1_provider
        )
    provider = (
        base_provider
        if coordinate_map is None
        else nestynet.adaptors.CoordinateMapAdaptor(base_provider, coordinate_map)
    )
    provider.skip_jac_sanity = True
    loader = DataLoader(TensorDataset(*train), batch_size=len(train[0]), shuffle=False)

    def factory(_optimizer):
        return nestynet.optimizer.ResidualsModule(
            [provider], loader, device, normalization="mean"
        )

    cfg = nestynet.optimizer.LMConfig(
        LM_strategy="direct_solve",
        force_simultaneous_solution=False,
        max_iter=args.lm_epochs,
        chisq_tol=0.0,
        iter_info=0,
        verbose=False,
        log_to_console=False,
        use_quadratic_extrapolation=True,
        linear_refinement=True,
        auto_enable_linear_refinement=True,
        spla_enable=False,
        use_geodesic_acceleration=False,
        use_dogleg_hybrid=False,
        lbfgs_escape_enable=False,
        enable_reseeding=False,
    )
    optimizer = nestynet.optimizer.Predictive_LM_Optimizer(
        list(base_provider.parameters()), [factory], cfg=cfg
    )

    started = time.perf_counter()
    mapped_train = (
        train[0] if coordinate_map is None else coordinate_map.forward(train[0])
    )
    if args.architecture == "single":
        canonical = model.base_model.canonical_init_greedy(
            mapped_train,
            train[1],
            segments=list(range(args.segments)),
            affine_first=True,
            ridge=1.0e-6,
            bias_mode="quantile",
            orthogonalize=True,
            update_seed=True,
            collect_metrics=True,
        )
        initialization_label = "supervised greedy canonical, orthogonalize=True"
    else:
        canonical = nestynet.training_utils.canonical_initialize_model(
            base_provider,
            optimizer,
            data=(mapped_train, train[1], None),
            device=device,
            segments=list(range(args.segments)),
            config={
                "canonical_init_affine_first": True,
                "canonical_init_ridge": 1.0e-6,
                "canonical_init_bias_mode": "quantile",
                "canonical_dual_stage0_prior_alpha_scale": 0.1,
                "canonical_dual_stage0_prior_enable_after_accepted": 25,
            },
        )
        initialization_label = "supervised dual canonical"
    canonical_wall_s = time.perf_counter() - started

    def predict(x):
        return torch.cat([provider.forward(chunk) for chunk in x.split(8192)])

    best_score = l2re(predict(validation[0]), validation[1])
    best_vector = optimizer.parameter_vector()
    best_iteration = 0
    history = []
    fit_started = time.perf_counter()
    for iteration in range(1, args.lm_epochs + 1):
        loss, _ = optimizer.step()
        if iteration % args.checkpoint_every == 0 or iteration == args.lm_epochs:
            score = l2re(predict(validation[0]), validation[1])
            selected = score < best_score
            if selected:
                best_score = score
                best_vector = optimizer.parameter_vector()
                best_iteration = iteration
            history.append(
                {
                    "iteration": iteration,
                    "training_mse": float(loss),
                    "validation_value_l2re": score,
                    "selected": selected,
                }
            )
            print(
                f"[reference reachability] {args.case} iter={iteration:4d} value={score:.7g}"
            )
        if optimizer.state["halt"]:
            break
    optimizer.load_parameter_vector(best_vector)
    selected = {
        "train": {"value": metrics(predict(train[0]), train[1])},
        "validation": {"value": metrics(predict(validation[0]), validation[1])},
        "test": {"value": metrics(predict(test[0]), test[1])},
        "full_table": {
            "value": metrics(
                predict(torch.cat([train_all[0], validation_all[0], test_all[0]])),
                torch.cat([train_all[1], validation_all[1], test_all[1]]),
            )
        },
    }
    target, target_source = {
        "Heat2d-VC": (2.12e-1, "Hao et al., NeurIPS 2024, Table 3 (LRA)"),
        "KS": (9.57e-1, "Hao et al., NeurIPS 2024, Table 3 (LRA)"),
        "Poisson2d-CG": (
            1.43e-2,
            "Hao et al., NeurIPS 2024, Table 3 (NTK)",
        ),
        "Poisson2d-MS": (
            5.90e-1,
            "Hao et al., NeurIPS 2024, Table 3 (MultiAdam)",
        ),
        "Heat2d-CG": (
            2.39e-2,
            "Hao et al., NeurIPS 2024, Table 3 (LAAF)",
        ),
        "Burgers2d": (
            2.60e-1,
            "Hao et al., NeurIPS 2024, Table 3 (LRA)",
        ),
        "Poisson3d-CG": (
            1.02e-1,
            "Hao et al., NeurIPS 2024, Table 3 (LRA)",
        ),
        "Wave2d-CG": (
            7.94e-1,
            "Hao et al., NeurIPS 2024, Table 3 (GAAF)",
        ),
        "NS2d-C": (
            3.60e-2,
            "Hao et al., NeurIPS 2024, Table 3 (LAAF)",
        ),
        "NS2d-CG": (
            8.24e-2,
            "Hao et al., NeurIPS 2024, Table 3 (LAAF)",
        ),
        "Heat2d-LT": (
            9.99e-1,
            "Hao et al., NeurIPS 2024, Table 3 (rounded best cluster)",
        ),
        "NS2d-LT": (
            9.70e-1,
            "Hao et al., NeurIPS 2024, Table 3 (L-BFGS; all methods near unit error)",
        ),
        "GS": (
            7.99e-2,
            "Hao et al., NeurIPS 2024, Table 3 (FBPINN)",
        ),
    }[args.case]
    payload = {
        "case_name": args.case,
        "experiment": "held-out official-reference-table supervised reachability",
        "not_a_pinn_result": True,
        "not_an_independent_oracle": True,
        "mode": "value",
        "passed_value_target": selected["test"]["value"]["l2re"] < target,
        "comparison": {
            "target_l2re": target,
            "target_label": "best result reported in original PINNacle Table 3",
            "target_source": target_source,
            "r_cap": selected["test"]["value"]["l2re"] / target,
        },
        "config": {
            "seed": args.seed,
            "segments": args.segments,
            "segment_width": args.segment_width,
            "architecture": args.architecture,
            "hidden_dim": args.hidden_dim if args.architecture == "dual" else None,
            "stage0_segment_width": (
                args.stage0_segment_width if args.architecture == "dual" else None
            ),
            "parameter_count": sum(
                p.numel() for stage_model in models for p in stage_model.parameters()
            ),
            "input_dim": input_dim,
            "output_dim": output_dim,
            "model_input_dim": model_input_dim,
            "model_scale": args.model_scale,
            "coordinate_map": args.coordinate_map,
            "train_points": len(train[0]),
            "validation_points": len(validation[0]),
            "test_points": len(test[0]),
            "boundary_points": 0,
            "lm_epochs": args.lm_epochs,
            "checkpoint_every": args.checkpoint_every,
            "initialization": initialization_label,
            "selection_metric": "validation value L2RE",
            "partition": partition,
        },
        "clouds": {
            "train_hash": tensor_hash(*train),
            "validation_hash": tensor_hash(*validation),
            "test_hash": tensor_hash(*test),
        },
        "canonical": {
            "wall_seconds": canonical_wall_s,
            "metrics": canonical.get("_canonical_metrics", {}),
        },
        "optimization": {
            "best_iteration": best_iteration,
            "wall_seconds": time.perf_counter() - fit_started,
            "history": history,
        },
        "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        f"[{args.case}] test={selected['test']['value']['l2re']:.9g} "
        f"target={target:.6g} pass={payload['passed_value_target']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
