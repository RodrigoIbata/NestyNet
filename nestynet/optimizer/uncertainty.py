# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""Lightweight uncertainty-quantification helpers.

This module intentionally stays generic: it provides utilities to

- construct bootstrap DataLoaders (sampling WITH replacement), and
- run a user-supplied `fit_fn` over bootstrap replicates to build an
  empirical parameter distribution.

The core covariance/std-error/CI functionality lives on
`Predictive_LM_Optimizer.estimate_parameter_uncertainty()`.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch

try:
    from torch.utils.data import DataLoader, RandomSampler
except Exception:  # pragma: no cover
    DataLoader = Any
    RandomSampler = Any


def make_bootstrap_dataloader(dl: DataLoader, *, seed: int | None = None, n_samples: int | None = None) -> DataLoader:
    """Return a DataLoader that samples `dl.dataset` WITH replacement.

    Parameters
    ----------
    dl : torch.utils.data.DataLoader
        The reference dataloader.
    seed : int | None
        Random seed for the bootstrap sampler.
    n_samples : int | None
        Number of samples drawn (with replacement). Defaults to len(dataset).

    Notes
    -----
    - Works for map-style datasets with `__len__`.
    - Preserves batch_size, num_workers, collate_fn, pin_memory, drop_last, etc.
    """
    if dl is None:
        raise ValueError("make_bootstrap_dataloader: dl must not be None")

    ds = getattr(dl, "dataset", None)
    if ds is None:
        raise ValueError("make_bootstrap_dataloader: dl.dataset is None")
    if not hasattr(ds, "__len__"):
        raise TypeError("make_bootstrap_dataloader: dataset must implement __len__")

    n = int(len(ds))
    if n <= 0:
        raise ValueError("make_bootstrap_dataloader: empty dataset")

    if n_samples is None:
        n_samples = n

    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(int(seed))

    sampler = RandomSampler(ds, replacement=True, num_samples=int(n_samples), generator=gen)

    # Best-effort clone of construction kwargs.
    kwargs = dict(
        batch_size=getattr(dl, "batch_size", 1),
        sampler=sampler,
        num_workers=int(getattr(dl, "num_workers", 0)),
        collate_fn=getattr(dl, "collate_fn", None),
        pin_memory=bool(getattr(dl, "pin_memory", False)),
        drop_last=bool(getattr(dl, "drop_last", False)),
        timeout=float(getattr(dl, "timeout", 0.0)),
        worker_init_fn=getattr(dl, "worker_init_fn", None),
    )

    # Optional, version-dependent args:
    for k in ("prefetch_factor", "persistent_workers", "multiprocessing_context"):
        if hasattr(dl, k):
            kwargs[k] = getattr(dl, k)

    return DataLoader(ds, shuffle=False, **kwargs)


def bootstrap_fit(
    fit_fn: Callable[[Sequence[Any], int], torch.Tensor],
    dataloaders: Sequence[Any],
    *,
    n_boot: int = 100,
    seed: int = 0,
    n_samples: int | None = None,
) -> torch.Tensor:
    """Run an arbitrary fitting routine over bootstrap replicates.

    Parameters
    ----------
    fit_fn:
        Callable `(boot_dataloaders, seed_i) -> p_vec` returning a **flat** parameter vector.
        You control model/optimizer construction and the actual fit.

    dataloaders:
        One or more DataLoaders used by your residual modules.

    n_boot:
        Number of bootstrap replicates.

    seed:
        Base seed. Replicate `b` uses seed `seed + b`.

    n_samples:
        Optional number of samples per replicate (with replacement). Defaults to len(dataset).

    Returns
    -------
    torch.Tensor with shape (n_boot, P)
        Stacked bootstrap parameter vectors.
    """
    if int(n_boot) <= 0:
        raise ValueError("bootstrap_fit: n_boot must be > 0")

    out = []
    for b in range(int(n_boot)):
        boot_dls = []
        for i, dl in enumerate(dataloaders):
            if dl is None:
                boot_dls.append(None)
            else:
                boot_dls.append(make_bootstrap_dataloader(dl, seed=int(seed) + 7919 * b + i, n_samples=n_samples))
        p = fit_fn(boot_dls, int(seed) + b)
        if not torch.is_tensor(p):
            p = torch.as_tensor(p)
        out.append(p.detach().cpu())

    return torch.stack(out, dim=0)
