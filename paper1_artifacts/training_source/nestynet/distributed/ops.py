# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch
import torch.distributed as dist

from nestynet.optimizer._protocols import JTJOperator, materialize_dense


def _matmat_via_matvec(op: JTJOperator, V: torch.Tensor) -> torch.Tensor:
    if V.dim() == 1:
        return op.matvec(V)
    cols = [op.matvec(V[:, j]) for j in range(int(V.shape[1]))]
    return torch.stack(cols, dim=1) if cols else V.new_zeros(op.shape[0], 0)


class DistributedJTJ:
    def __init__(self, inner: JTJOperator, group=None):
        self.inner, self.group = inner, group
    @property
    def shape(self): return self.inner.shape
    @property
    def has_dense(self): return self.inner.has_dense
    def matvec(self, v):
        y = self.inner.matvec(v)
        if dist.is_initialized(): dist.all_reduce(y, op=dist.ReduceOp.SUM, group=self.group)
        return y
    def matmat(self, V):
        mm = getattr(self.inner, "matmat", None)
        Y = mm(V) if callable(mm) else _matmat_via_matvec(self.inner, V)
        if dist.is_initialized(): dist.all_reduce(Y, op=dist.ReduceOp.SUM, group=self.group)
        return Y
    def diag(self):
        d = self.inner.diag()
        if dist.is_initialized(): dist.all_reduce(d, op=dist.ReduceOp.SUM, group=self.group)
        return d
    def dense(self):
        H = materialize_dense(self.inner)
        if H is None: return None
        if dist.is_initialized(): dist.all_reduce(H, op=dist.ReduceOp.SUM, group=self.group)
        return H
