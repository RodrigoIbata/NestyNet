# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_REPO = (WORKSPACE_ROOT / "_external" / "PINNacle_official").resolve()
os.environ.setdefault("DDEBACKEND", "pytorch")
_cache_root = Path(tempfile.gettempdir()) / "pinnacle_official_cache"
(_cache_root / "mpl").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if str(OFFICIAL_REPO) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_REPO))

import deepxde as dde
from src.optimizer import Adam_LBFGS, LR_Adaptor, LR_Adaptor_NTK, MultiAdam
from src.pde.heat import Heat2D_VaryingCoef
from src.utils.callbacks import TesterCallback

import nestynet


@contextlib.contextmanager
def pushd(path: Path):
    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


def parse_hidden_layers(spec: str) -> list[int]:
    out: list[int] = []
    for chunk in spec.replace(",", "_").replace("-", "_").split("_"):
        if not chunk:
            continue
        if "*" in chunk:
            width, depth = chunk.split("*", 1)
            out.extend([int(width)] * int(depth))
        else:
            out.append(int(chunk))
    return out


def build_optimizer(method: str, net: torch.nn.Module, pde, lr: float, loss_weights: np.ndarray):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    if method == "multiadam":
        return MultiAdam(net.parameters(), lr=1e-3, betas=(0.99, 0.99), loss_group_idx=[pde.num_pde])
    if method == "lra":
        return LR_Adaptor(opt, loss_weights, pde.num_pde)
    if method == "ntk":
        return LR_Adaptor_NTK(opt, loss_weights, pde)
    if method == "lbfgs":
        return Adam_LBFGS(net.parameters(), switch_epoch=5000, adam_param={"lr": lr})
    return opt


def build_network(args: argparse.Namespace, pde, *, device: torch.device, dtype: torch.dtype) -> torch.nn.Module:
    model_type = args.model_type.lower()
    if model_type == "tanh":
        hidden_layers = parse_hidden_layers(args.hidden_layers)
        net = dde.nn.FNN(
            [pde.input_dim] + hidden_layers + [pde.output_dim],
            "tanh",
            "Glorot normal",
        ).float()
        return ensure_dde_net_compat(net)

    if model_type == "nestynet-single":
        base_model = nestynet.nets.NestyNet_Model(
            "G_Model",
            pde.output_dim,
            pde.input_dim,
            args.num_segments,
            args.model_scale,
            dtype,
            device,
        ).to(device).to(dtype)
        net = nestynet.adaptors.SegmentedAdaptor(
            base_model,
            segments=torch.arange(args.num_segments, device=device),
        ).to(device).to(dtype)
        return ensure_dde_net_compat(net)

    if model_type == "nestynet-dual":
        stage0_segments = args.stage0_num_segments if args.stage0_num_segments > 0 else args.num_segments
        stage1_segments = args.stage1_num_segments if args.stage1_num_segments > 0 else args.num_segments
        stage0_model = nestynet.nets.NestyNet_Model(
            "G_Model",
            args.dual_mid_dim,
            pde.input_dim,
            stage0_segments,
            args.model_scale,
            dtype,
            device,
        ).to(device).to(dtype)
        stage1_model = nestynet.nets.NestyNet_Model(
            "G_Model",
            pde.output_dim,
            args.dual_mid_dim,
            stage1_segments,
            args.model_scale,
            dtype,
            device,
        ).to(device).to(dtype)
        stage0_adapt = nestynet.adaptors.SegmentedAdaptor(
            stage0_model,
            segments=torch.arange(stage0_segments, device=device),
        )
        stage1_adapt = nestynet.adaptors.SegmentedAdaptor(
            stage1_model,
            segments=torch.arange(stage1_segments, device=device),
        )
        net = nestynet.adaptors.DualSegmentedAdaptor(stage0_adapt, stage1_adapt).to(device).to(dtype)
        return ensure_dde_net_compat(net)

    raise ValueError(f"Unsupported model type: {args.model_type!r}")


def ensure_dde_net_compat(net: torch.nn.Module) -> torch.nn.Module:
    if not hasattr(net, "regularizer"):
        net.regularizer = None
    return net


def load_errors(output_dir: Path) -> tuple[float | None, float | None]:
    errors_path = output_dir / "errors.txt"
    if not errors_path.exists():
        return None, None
    errors = np.loadtxt(errors_path, ndmin=2)
    if errors.size == 0:
        return None, None
    l2res = errors[:, 5]
    return float(np.min(l2res)), float(l2res[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description="Run official PINNacle Heat2D-VaryingCoef on CPU.")
    parser.add_argument("--method", type=str, default="lra")
    parser.add_argument(
        "--model-type",
        type=str,
        default="tanh",
        choices=["tanh", "nestynet-single", "nestynet-dual"],
    )
    parser.add_argument("--hidden-layers", type=str, default="100*5")
    parser.add_argument("--num-segments", type=int, default=24)
    parser.add_argument("--model-scale", type=float, default=0.1)
    parser.add_argument("--dual-mid-dim", type=int, default=5)
    parser.add_argument("--stage0-num-segments", type=int, default=0)
    parser.add_argument("--stage1-num-segments", type=int, default=0)
    parser.add_argument("--iter", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="/tmp/official_heat2d_vc_repro")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.set_default_tensor_type(torch.FloatTensor)
    dde.config.set_default_float("float32")
    dde.config.set_random_seed(args.seed)
    device = torch.device("cpu")
    dtype = torch.float32
    hidden_layers = parse_hidden_layers(args.hidden_layers) if args.model_type == "tanh" else None

    with pushd(OFFICIAL_REPO):
        pde = Heat2D_VaryingCoef()
        net = build_network(args, pde, device=device, dtype=dtype)
        loss_weights = np.ones(pde.num_loss)
        opt = build_optimizer(args.method.lower(), net, pde, args.lr, loss_weights)
        model = pde.create_model(net)
        model.compile(opt, loss_weights=loss_weights)

        tester = TesterCallback(log_every=args.log_every, verbose=True)
        t0 = time.perf_counter()
        model.train(
            iterations=args.iter,
            display_every=args.log_every,
            callbacks=[tester],
            model_save_path=str(output_dir),
        )
        wall_s = time.perf_counter() - t0

    best_l2re, last_l2re = load_errors(output_dir)
    payload = {
        "case_name": "Heat2d-VC",
        "source": "official_pinnacle_cpu",
        "method": args.method,
        "model_type": args.model_type,
        "hidden_layers": hidden_layers,
        "num_segments": int(args.num_segments),
        "model_scale": float(args.model_scale),
        "dual_mid_dim": int(args.dual_mid_dim),
        "stage0_num_segments": int(args.stage0_num_segments),
        "stage1_num_segments": int(args.stage1_num_segments),
        "iterations": int(args.iter),
        "lr": float(args.lr),
        "seed": int(args.seed),
        "parameter_count": int(sum(p.numel() for p in net.parameters())),
        "best_l2re": best_l2re,
        "last_l2re": last_l2re,
        "wall_s": wall_s,
        "official_repo": str(OFFICIAL_REPO),
        "output_dir": str(output_dir),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
