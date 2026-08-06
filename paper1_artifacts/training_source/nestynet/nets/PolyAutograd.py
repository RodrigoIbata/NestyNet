# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch
import torch.nn as nn


class PolyAutograd(nn.Module):
    def __init__(self, Nx, degree, Nout=1,
                 dtype=torch.float64, device='cpu',
                 include_constant=True):
        super().__init__()
        self.Nx     = int(Nx)
        self.degree = int(degree)
        self.Nout   = int(Nout)
        self.dtype  = dtype
        self.device = torch.device(device)

        exps_list = self._enumerate_monomials(self.Nx, self.degree)
        if not include_constant:
            exps_list = [e for e in exps_list if sum(e) > 0]

        exps = torch.tensor(exps_list, dtype=torch.int64, device=self.device)  # [M, Nx]
        self.register_buffer('exponents', exps)
        self.num_monomials = exps.shape[0]

        W = torch.empty(self.Nout, self.num_monomials,
                        dtype=self.dtype, device=self.device)
        nn.init.normal_(W, mean=0.0, std=0.1)
        self.W = nn.Parameter(W)

    @staticmethod
    def _enumerate_monomials(Nx, degree):
        """
        Return list of exponent tuples e in N^Nx with sum(e) <= degree,
        ordered by:
          - descending total degree
          - within each degree, lexicographically with x0 exponent largest first.
        """
        exps = []

        def rec(prefix, remaining, i):
            if i == Nx - 1:
                exps.append(tuple(prefix + [remaining]))
                return
            for d in range(remaining, -1, -1):   # big exponent in x0 first
                rec(prefix + [d], remaining - d, i + 1)

        for total in range(degree, -1, -1):      # degree, degree-1, ..., 0
            rec([], total, 0)
        return exps

    def forward(self, x):
        x = x.to(self.dtype).to(self.device)        # [B, Nx]
        exps = self.exponents                       # [M, Nx]
        x_exp = x.unsqueeze(1)                      # [B, 1, Nx]
        e_exp = exps.unsqueeze(0)                   # [1, M, Nx]
        Phi   = (x_exp ** e_exp).prod(dim=-1)       # [B, M]
        y     = Phi @ self.W.t()                    # [B, Nout]
        return y

    def num_parameters(self):
        return self.W.numel()
