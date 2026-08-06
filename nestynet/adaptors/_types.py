# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


@dataclass(slots=True)
class Batch: x: torch.Tensor; y: torch.Tensor|None=None; w: torch.Tensor|None=None; extra: dict[str,Any]|None=None

@dataclass(slots=True)
class Cache: x: torch.Tensor; y: torch.Tensor|None; w: torch.Tensor|None; extra: dict[str,Any]|None; B: int

@dataclass(slots=True, eq=False)  # eq=False so we don't accidentally hash tensors
class ParamBlock:
    segments: torch.Tensor|None = None
    analytic_map: torch.Tensor|None = None
    global_map: torch.Tensor|None = None
    dimension_map: torch.Tensor|None = None
    param_mask: torch.Tensor|None = None
    a_fit_indices: torch.Tensor|None = None
    b_fit_indices: torch.Tensor|None = None
    c_fit_indices: torch.Tensor|None = None
    K_fit_indices: torch.Tensor|None = None
    weight: float = 1.0
    name: str|None = None  # optional metadata
    owner: int|None = None  # provider identity (id(provider))

def _to_tensor(v, *, device, name):
    if isinstance(v, slice):
        if v.step not in (None, 1): raise ValueError(f"{name}: slice step must be 1")
        return torch.arange(v.start, v.stop, device=device, dtype=torch.long)
    return v

def as_block(blk: Mapping[str,Any] | ParamBlock, *, device) -> ParamBlock:
    if isinstance(blk, ParamBlock): return blk
    get = blk.get
    return ParamBlock(
        segments      = _to_tensor(get("segments"), device=device, name="segments"),
        analytic_map  = _to_tensor(get("analytic_map"), device=device, name="analytic_map"),
        global_map    = _to_tensor(get("global_map"), device=device, name="global_map"),
        dimension_map = _to_tensor(get("dimension_map"), device=device, name="dimension_map"),
        param_mask    = _to_tensor(get("param_mask"), device=device, name="param_mask"),
        a_fit_indices = _to_tensor(get("a_fit_indices"), device=device, name="a_fit_indices"),
        b_fit_indices = _to_tensor(get("b_fit_indices"), device=device, name="b_fit_indices"),
        c_fit_indices = _to_tensor(get("c_fit_indices"), device=device, name="c_fit_indices"),
        K_fit_indices = _to_tensor(get("K_fit_indices"), device=device, name="K_fit_indices"),
        weight        = float(get("weight", 1.0)),
        name          = get("name", None),
        owner         = get("owner", None),
    )

def block_get(blk: Mapping[str,Any] | ParamBlock, field: str, default=None):
    return getattr(blk, field) if isinstance(blk, ParamBlock) else blk.get(field, default)

BatchLike = Batch | tuple | Mapping[str,torch.Tensor]

def normalize_batch(b: BatchLike) -> Batch:
    if isinstance(b,Batch): return b
    if isinstance(b,tuple):
        if len(b)==2: x,y=b; return Batch(x,y,None,None)
        if len(b)==3: x,y,w=b; return Batch(x,y,w,None)
    if isinstance(b,Mapping):
        x=b.get('x'); y=b.get('y'); w=b.get('w') or b.get('weight')
        e={k:v for k,v in b.items() if k not in ('x','y','w','weight')}
        return Batch(x,y,w,e)
    raise TypeError(f'Unsupported batch type: {type(b)}')
