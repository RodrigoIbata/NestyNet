# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# Copyright ...
# Utilities to support annealing/IncrementalTrainer probing operations,
# factored out of Predictive_LM_Optimizer to keep its public API lean.

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch.func import functional_call

try:
    from torch.func import functional_call  # torch>=2.0
except Exception:  # pragma: no cover
    from torch.nn.utils.stateless import functional_call  # fallback


class AnnealOps:
    def __init__(self, optimizer):
        self._opt = optimizer
        self._last_jvp_inputs = None
        self._last_jvp_slices = None
        self._provider_model = None
        self._provider_cache_miss_warned = False

    def set_provider_model(self, m):
        self._provider_model = m

    def _discover_provider_model(self):
        if self._provider_model is not None:
            return self._provider_model
        roots = []
        # 1) residual modules (if optimizer exposes them)
        rms = getattr(self._opt, "residual_modules", None)
        if rms:
            for rm in rms:
                mods = getattr(rm, "modules", None)
                if mods: roots.extend(list(mods))
                prov = getattr(rm, "providers", None)
                if prov: roots.extend(list(prov))
        # 2) top-level model (if the optimizer exposes it)
        m = getattr(self._opt, "model", None)
        if m is not None: roots.append(m)
        # BFS through common wrapper attributes
        from torch.nn import ModuleList, Sequential
        seen, q = set(), list(roots)
        while q:
            obj = q.pop(0)
            if obj is None or id(obj) in seen: continue
            seen.add(id(obj))
            # A "provider" is anything exposing potential-style API
            if hasattr(obj, "grad") and hasattr(obj, "grad_grad"):
                self._provider_model = obj
                return obj
            for name in ("provider","pot","model","module","_model","base_model"):
                if hasattr(obj, name): q.append(getattr(obj, name))
            for name in ("stages","_stages"):
                v = getattr(obj, name, None)
                if isinstance(v, (list, tuple, ModuleList, Sequential)):
                    q.extend(list(v))
        return None

    def _discover_root_module(self):
        """
        Return a concrete nn.Module that we can 'functional_call' even when
        the optimizer hasn't created a stateless '_functional_model' yet.
        Preference order: first residual module's first module; else optimizer.model.
        """
        rms = getattr(self._opt, "residual_modules", None)
        if rms:
            for rm in rms:
                mods = getattr(rm, "modules", None)
                if mods and len(mods) > 0:
                    return mods[0]
                prov = getattr(rm, "providers", None)
                if prov and len(prov) > 0:
                    return prov[0]
        m = getattr(self._opt, "model", None)
        if m is not None:
            return m
        return None

    def set_external_rhs_callback(self, fn: Optional[Callable[[dict], Optional[torch.Tensor]]]) -> None:
        self._opt._ext_rhs_callback = fn

    def set_observation_temperature(self, T: float) -> None:
        self._opt.state["obs_temperature"] = float(T)

    @torch.no_grad()
    def normal_eq_solve(self, b: torch.Tensor, lam: float | None = None) -> torch.Tensor:
        if b is None: raise ValueError("normal_eq_solve: rhs b must be provided")
        n = sum(p.numel() for p in self._opt.params)
        if b.numel() != n: raise ValueError(f"normal_eq_solve: rhs has {b.numel()} elements, expected {n}")
        if not self._opt._A_ops_global:
            p = torch.cat([p.view(-1) for p in self._opt.params])
            tmp = p.clone()
            _ = self._opt._blockwise_lm_update(tmp, tmp.clone(), self._opt.state['lam'])
        lam_eff = float(self._opt.state['lam'] if lam is None else lam)
        h, _, _, _ = self._opt._lm_linear_step(
            operators_nested=[self._opt._A_ops_global],
            g_total=-b, n=n, lam=lam_eff, x_prev=None, tiny=self._opt.tiny,
            verbose=False, verbose_chosen=False)
        return h

    def jvp_params(self, v_flat: torch.Tensor, x: torch.Tensor, y: torch.Tensor, *, create_graph: bool=False) -> torch.Tensor:
        """
        Compute Jv wrt the LM flat parameter vector. Prefer the optimiser's
        functional model and its monolithic 'stage_0_managed_params' when present.
        """
        with torch.enable_grad():
            # Try to use optimiser's stateless functional model
            fmod = getattr(self._opt, "_functional_model", None)
            if fmod is None:
                # Warm‑up: building JTJ often materialises _functional_model
                try:
                    if not getattr(self._opt, "_A_ops_global", None):
                        p = torch.cat([p.view(-1) for p in self._opt.params])
                        tmp = p.clone()
                        _ = self._opt._blockwise_lm_update(tmp, tmp.clone(), self._opt.state['lam'])
                    fmod = getattr(self._opt, "_functional_model", None)
                except Exception:
                    pass

            module = fmod if fmod is not None else self._discover_root_module()
            if module is None:
                raise RuntimeError("jvp_params: neither _functional_model nor a root module is available.")

            # Reset recorded inputs/slices for outer backprop in cond_grad
            self._opt._last_jvp_inputs = None
            self._opt._last_jvp_slices = None

            P = sum(p.numel() for p in self._opt.params)
            pdict = dict(module.named_parameters())

            names, base_vals, dirs, jvp_slices = [], [], [], []

            # ---- Preferred path: the monolithic LM vector in the functional model ----
            s0 = "stage_0_managed_params"
            if s0 in pdict and pdict[s0].numel() == P:
                mp = pdict[s0]
                p_leaf = mp.detach().clone().requires_grad_(True)
                names = [s0]
                base_vals = [p_leaf]
                dirs = [v_flat.view_as(mp).to(device=mp.device, dtype=mp.dtype)]
                jvp_slices = [(0, P)]
            else:
                # ---- Fallback: match by object id against optimiser params ----
                flat_slices, ptr = {}, 0
                for p in self._opt.params:
                    flat_slices[id(p)] = (ptr, p.numel()); ptr += p.numel()

                for name, mp in list(module.named_parameters()):
                    sl = flat_slices.get(id(mp), None)
                    if sl is None:
                        continue
                    start, _n_full = sl
                    n_curr = mp.numel()
                    if n_curr == 0:
                        continue

                    vi = v_flat[start:start+n_curr]
                    if vi.numel() != n_curr:
                        vi = vi[:n_curr]
                        if vi.numel() < n_curr:
                            vi = torch.cat([vi, torch.zeros(n_curr-vi.numel(), device=vi.device, dtype=vi.dtype)], dim=0)
                    vi = vi.view_as(mp).to(device=mp.device, dtype=mp.dtype)

                    p_leaf = mp.detach().clone().requires_grad_(True)
                    names.append(name)
                    base_vals.append(p_leaf)
                    dirs.append(vi)
                    jvp_slices.append((start, n_curr))

            if not names:
                # No overlap ➜ residual doesn't depend on LM params in this view
                with torch.no_grad():
                    r = (y - module(x)).reshape(-1)
                    return torch.zeros_like(r)

            def fn(*params_tuple: torch.Tensor) -> torch.Tensor:
                named = {nm: pv for nm, pv in zip(names, params_tuple)}
                y_pred = functional_call(module, named, (x,))
                return (y - y_pred).reshape(-1)

            _, j = torch.autograd.functional.jvp(
                fn, inputs=tuple(base_vals), v=tuple(dirs),
                create_graph=create_graph, strict=False
            )

            if create_graph:
                self._opt._last_jvp_inputs = base_vals
                self._opt._last_jvp_slices = jvp_slices

            return j.reshape(-1)
