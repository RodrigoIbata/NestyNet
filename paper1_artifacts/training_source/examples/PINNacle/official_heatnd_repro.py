# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_REPO = Path(
    os.environ.get("PINNACLE_OFFICIAL_REPO", WORKSPACE_ROOT / "_external" / "PINNacle_official")
).expanduser().resolve()
os.environ.setdefault("DDEBACKEND", "pytorch")
_cache_root = Path(tempfile.gettempdir()) / "pinnacle_official_cache"
(_cache_root / "mpl").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "mpl"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))
if not OFFICIAL_REPO.exists():
    raise FileNotFoundError(
        f"Official PINNacle repo not found at {OFFICIAL_REPO}. "
        "Set PINNACLE_OFFICIAL_REPO to override."
    )
if str(OFFICIAL_REPO) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_REPO))

import deepxde as dde
from src.optimizer import Adam_LBFGS, LR_Adaptor, LR_Adaptor_NTK, MultiAdam
from src.pde.heat import HeatND
from src.utils.callbacks import TesterCallback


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


def build_optimizer(
    method: str,
    net: torch.nn.Module,
    pde,
    lr: float,
    loss_weights: np.ndarray,
    *,
    switch_epoch: int,
    lbfgs_max_iter: int,
):
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    if method == "multiadam":
        return MultiAdam(net.parameters(), lr=1e-3, betas=(0.99, 0.99), loss_group_idx=[pde.num_pde])
    if method == "lra":
        return LR_Adaptor(opt, loss_weights, pde.num_pde)
    if method == "ntk":
        return LR_Adaptor_NTK(opt, loss_weights, pde)
    if method == "lbfgs":
        return Adam_LBFGS(
            net.parameters(),
            switch_epoch=int(switch_epoch),
            adam_param={"lr": lr},
            lbfgs_param={"lr": 1, "max_iter": int(lbfgs_max_iter)},
        )
    return opt


def load_l2re(errors_path: Path) -> tuple[float | None, float | None]:
    if not errors_path.exists():
        return None, None
    errors = np.loadtxt(errors_path, ndmin=2)
    if errors.size == 0:
        return None, None
    l2res = errors[:, 5]
    return float(np.min(l2res)), float(l2res[-1])


def main() -> int:
    parser = argparse.ArgumentParser(description="Run official PINNacle HeatND on CPU.")
    parser.add_argument("--method", type=str, default="multiadam")
    parser.add_argument("--hidden-layers", type=str, default="100*5")
    parser.add_argument("--iter", type=int, default=20000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dim", type=int, default=5)
    parser.add_argument("--switch-epoch", type=int, default=5000)
    parser.add_argument("--lbfgs-max-iter", type=int, default=20)
    parser.add_argument("--output-dir", type=str, default="/tmp/official_heatnd_repro")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.set_default_tensor_type(torch.FloatTensor)
    dde.config.set_default_float("float32")
    dde.config.set_random_seed(args.seed)

    pde = HeatND(dim=int(args.dim))
    hidden_layers = parse_hidden_layers(args.hidden_layers)
    net = dde.nn.FNN([pde.input_dim] + hidden_layers + [pde.output_dim], "tanh", "Glorot normal").float()
    loss_weights = np.ones(pde.num_loss)
    opt = build_optimizer(
        args.method.lower(),
        net,
        pde,
        args.lr,
        loss_weights,
        switch_epoch=args.switch_epoch,
        lbfgs_max_iter=args.lbfgs_max_iter,
    )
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

    best_l2re, last_l2re = load_l2re(output_dir / "errors.txt")
    payload = {
        "case_name": "HNd",
        "source": "official_pinnacle_cpu",
        "method": args.method,
        "hidden_layers": hidden_layers,
        "iterations": int(args.iter),
        "lr": float(args.lr),
        "seed": int(args.seed),
        "dim": int(args.dim),
        "switch_epoch": int(args.switch_epoch),
        "lbfgs_max_iter": int(args.lbfgs_max_iter),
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
