# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch

import nestynet
from nestynet.adaptors import SegmentedAdaptor, SymplecticShearAdaptor


def symplectic_error(J):
    n2 = J.shape[-1]
    n = n2 // 2
    I = torch.eye(n, dtype=J.dtype, device=J.device)
    Z = torch.zeros_like(I)
    Omega = torch.cat((torch.cat((Z, I), dim=1), torch.cat((-I, Z), dim=1)), dim=0)
    defect = torch.einsum("bji,jk,bkl->bil", J, Omega, J) - Omega
    return defect.abs().amax()


def main():
    torch.manual_seed(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64
    n = 2
    num_segments = 8
    scale = 0.05

    wrapper = nestynet.nets.NestyNet_Model("G_Model", 1, n, num_segments, 0.1, dtype, device)
    scalar_potential = SegmentedAdaptor(wrapper)
    kick = SymplecticShearAdaptor(scalar_potential, mode="kick", scale=scale)

    x = torch.randn(32, 2 * n, dtype=dtype, device=device)
    y = kick(x).detach()
    cache = kick.build_cache((x, y))

    Jx = kick.grad(cache)
    print(f"max |J^T Omega J - Omega| = {symplectic_error(Jx):.3e}")

    P = cache["S"] * cache["Pseg"]
    v = torch.randn(P, dtype=dtype, device=device)
    w = torch.randn_like(y)
    Jv = kick.jvp(cache, v)
    JTw = kick.vjp(cache, w).squeeze(0)
    print(f"<Jv,w> - <v,J^T w> = {((Jv * w).sum() - (v * JTw).sum()).abs():.3e}")

    drift_wrapper = nestynet.nets.NestyNet_Model("G_Model", 1, n, num_segments, 0.1, dtype, device)
    drift = SymplecticShearAdaptor(SegmentedAdaptor(drift_wrapper), mode="drift", scale=scale)
    x_kdk = kick(drift(kick(x)))
    print(f"one small K-D-K composition shape: {tuple(x_kdk.shape)}")


if __name__ == "__main__":
    main()
