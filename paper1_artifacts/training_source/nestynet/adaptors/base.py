# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

from __future__ import annotations

from ._types import BatchLike, Cache, normalize_batch


class AdaptorBase:
    def pre_block(self, block, *, theta=None)->None: return None
    def build_cache(self,batch:BatchLike,*,device=None,dtype=None,requires_grad:bool=False)->Cache:
        b=normalize_batch(batch)
        if device is not None: b.x=b.x.to(device); b.y=b.y.to(device) if b.y is not None else None; b.w=b.w.to(device) if b.w is not None else None
        if dtype is not None: b.x=b.x.to(dtype); b.y=b.y.to(dtype) if b.y is not None else None; b.w=b.w.to(dtype) if b.w is not None else None
        return Cache(b.x.requires_grad_(requires_grad),b.y,b.w,b.extra,b.x.shape[0])
