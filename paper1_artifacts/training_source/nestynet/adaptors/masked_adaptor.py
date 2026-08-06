# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
MaskedProviderAdaptor: Parameter-subspace wrapper using coordinate transformation.

The mask is implemented as a coordinate transformation:
    θ(φ) = θ_fixed + P·φ

where P is a scatter operator that inserts φ into the free indices.
This avoids threading boolean masks through the entire codebase.

Mathematical transformations:
    - Residuals: r(φ) = r(θ(φ))
    - JVP: J_φ·v = J_θ·(P·v)
    - VJP: J_φ^T·w = P^T·(J_θ^T·w)
    - Normal operator: (J_φ^T·J_φ)·v = P^T·(J_θ^T·J_θ·(P·v))
    - Explicit Jacobian: J_φ = J_θ[:, free_idx]
"""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from typing import Iterator

import torch

from nestynet.adaptors._protocols import LAProvider
from nestynet.optimizer.registry import provider_offset


class MaskedProviderAdaptor(torch.nn.Module, LAProvider):
    """
    Parameter-subspace wrapper that freezes a subset of parameters.

    The mask is implemented as a coordinate transformation:
        θ(φ) = θ_fixed + P·φ

    where P is a scatter operator (column-subset of identity) that inserts
    the free parameters φ into their positions within the full parameter
    vector θ. The adjoint P^T is the gather operator.

    This wrapper presents a reduced parameter interface to the optimizer,
    keeping the LM optimizer completely untouched while allowing any subset
    of parameters to be frozen.

    Parameters
    ----------
    base : LAProvider
        The wrapped provider (e.g., SegmentedAdaptor, VarProAdaptor, etc.)
    free_idx : torch.Tensor
        LongTensor of indices for parameters to optimize (the "free" params).
        All other parameters will be frozen at their current values.
    theta_fixed : torch.Tensor, optional
        Full parameter vector with fixed values. If None, extracted from
        base.parameters() at initialization time.

    Notes
    -----
    - Sign conventions are preserved: this adaptor does not introduce extra
      sign flips. The base provider's JVP/VJP already use residual semantics.
    - The adaptor auto-syncs theta_fixed in pre_block() to capture any
      external changes to frozen parameters.
    """

    def __init__(
        self,
        base: LAProvider,
        free_idx: torch.Tensor,
        theta_fixed: torch.Tensor | None = None,
    ):
        torch.nn.Module.__init__(self)
        self.base = base

        # Store device/dtype from base
        self._device = getattr(base, 'device', None) or getattr(base, '_device', None)
        if self._device is None:
            # Try to infer from parameters
            for p in base.parameters():
                self._device = p.device
                self._dtype = p.dtype
                break
            else:
                self._device = torch.device('cpu')
                self._dtype = torch.float64
        else:
            self._dtype = getattr(base, 'dtype', torch.float64)

        # Ensure free_idx is a LongTensor on the right device
        self.register_buffer(
            'free_idx',
            free_idx.long().to(self._device) if torch.is_tensor(free_idx)
            else torch.as_tensor(free_idx, dtype=torch.long, device=self._device)
        )

        # Get the full parameter count from base
        self._n_full = int(base.num_parameters()) if hasattr(base, 'num_parameters') else int(base.n_params)

        # Validate free_idx
        if self.free_idx.numel() > 0:
            if self.free_idx.min() < 0 or self.free_idx.max() >= self._n_full:
                raise ValueError(
                    f"free_idx must be in [0, {self._n_full}), got range "
                    f"[{self.free_idx.min()}, {self.free_idx.max()}]"
                )

        # Build fixed_idx (complement of free_idx)
        all_idx = torch.arange(self._n_full, device=self._device, dtype=torch.long)
        mask = torch.ones(self._n_full, dtype=torch.bool, device=self._device)
        mask[self.free_idx] = False
        self.register_buffer('fixed_idx', all_idx[mask])

        # Build the inverse map: full_idx -> reduced_idx (for block remapping)
        # -1 means "not in free set"
        self.register_buffer(
            '_full_to_reduced',
            torch.full((self._n_full,), -1, dtype=torch.long, device=self._device)
        )
        self._full_to_reduced[self.free_idx] = torch.arange(
            self.free_idx.numel(), device=self._device, dtype=torch.long
        )

        # Initialize or extract theta_fixed
        if theta_fixed is not None:
            if theta_fixed.numel() != self._n_full:
                raise ValueError(
                    f"theta_fixed must have {self._n_full} elements, got {theta_fixed.numel()}"
                )
            self.register_buffer('theta_fixed', theta_fixed.to(self._device, self._dtype).clone())
        else:
            # Extract current parameters from base
            self.register_buffer(
                'theta_fixed',
                torch.zeros(self._n_full, dtype=self._dtype, device=self._device)
            )
            self.sync_theta_fixed()

        # Track whether we need to sync (for auto-sync in pre_block)
        self._needs_sync = True

    # ----------------------------------------------------------------
    # Attribute delegation to base (like LossAdaptor pattern)
    # ----------------------------------------------------------------
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base, name)

    # ----------------------------------------------------------------
    # Core property: FULL parameter count (optimizer needs consistent view)
    # The masking is handled via param_mask in blocks(), not via num_parameters()
    # ----------------------------------------------------------------
    @property
    def n_params(self) -> int:
        return self._n_full

    def num_parameters(self) -> int:
        return self._n_full

    def num_parameters_active(self) -> int:
        """Returns the number of FREE (optimizable) parameters."""
        return int(self.free_idx.numel())

    @property
    def n_free(self) -> int:
        """Number of free (non-frozen) parameters."""
        return int(self.free_idx.numel())

    @property
    def n_outputs(self) -> int:
        return getattr(self.base, 'n_outputs', 1)

    # ----------------------------------------------------------------
    # Parameter synchronization
    # ----------------------------------------------------------------
    def sync_theta_fixed(self) -> None:
        """Update `theta_fixed` from the current base provider parameters.

        `theta_fixed` is stored in TSOP (PyTorch parameter vector) order.
        """
        with torch.no_grad():
            theta_current = self._extract_base_params()
            if theta_current.numel() != self.theta_fixed.numel():
                raise ValueError(
                    f"theta_fixed size mismatch: theta_fixed={self.theta_fixed.numel()} "
                    f"current={theta_current.numel()}"
                )
            self.theta_fixed.copy_(theta_current)
        self._needs_sync = False

    def _extract_base_params(self) -> torch.Tensor:
        """Extract flattened parameters from the base provider in TSOP order."""
        params = list(self.base.parameters())
        if not params:
            return torch.zeros(self._n_full, dtype=self._dtype, device=self._device)
        return torch.nn.utils.parameters_to_vector(params).detach().clone()

    # ----------------------------------------------------------------
    # Scatter/Gather operations
    # ----------------------------------------------------------------
    def _scatter(self, v_phi: torch.Tensor) -> torch.Tensor:
        """Scatter: P·v (insert v into full-space at free_idx).

        Always operates on FLAT vectors. free_idx is relative to the
        flattened parameter vector of size n_full.

        Parameters
        ----------
        v_phi : torch.Tensor
            Vector in reduced space. Will be flattened if not already 1D.

        Returns
        -------
        torch.Tensor
            Flat vector in full space, shape (n_full,)
        """
        v_flat = v_phi.flatten()
        if v_flat.numel() != self.free_idx.numel():
            raise ValueError(
                f"v_phi has {v_flat.numel()} elements but free_idx has {self.free_idx.numel()}"
            )
        v_full = self.theta_fixed.new_zeros(self._n_full)
        v_full[self.free_idx] = v_flat
        return v_full

    def _gather(self, g_full: torch.Tensor) -> torch.Tensor:
        """Gather: P^T·g (extract from full-space at free_idx).

        Always operates on FLAT vectors. free_idx is relative to the
        flattened parameter vector of size n_full.

        Parameters
        ----------
        g_full : torch.Tensor
            Vector in full space. Will be flattened if not already 1D.

        Returns
        -------
        torch.Tensor
            Flat vector in reduced space, shape (m,) where m = len(free_idx)
        """
        g_flat = g_full.flatten()
        if g_flat.numel() != self._n_full:
            raise ValueError(
                f"g_full has {g_flat.numel()} elements but expected {self._n_full}"
            )
        return g_flat[self.free_idx]

    def theta(self, phi: torch.Tensor) -> torch.Tensor:
        """Reconstruct full parameter vector from free parameters.

        θ(φ) = θ_fixed + P·φ

        Since theta_fixed already has zeros at free positions after sync,
        we just need to insert phi at the free indices.
        """
        theta_full = self.theta_fixed.clone()
        theta_full[self.free_idx] = phi
        return theta_full

    # ----------------------------------------------------------------
    # Module interface proxies
    # ----------------------------------------------------------------
    def named_parameters(self, *args, **kwargs):
        for name, p in self.base.named_parameters(*args, **kwargs):
            yield name, p

    def named_buffers(self, *args, **kwargs):
        # Include our own buffers first
        for name, b in super().named_buffers(*args, **kwargs):
            yield name, b
        # Then delegate to base
        for name, b in self.base.named_buffers(*args, **kwargs):
            yield "base." + name, b

    def forward(self, x, *args, **kwargs):
        """Forward pass - delegate to base."""
        if hasattr(self.base, 'forward'):
            return self.base.forward(x, *args, **kwargs)
        if hasattr(self.base, 'model'):
            return self.base.model(x, *args, **kwargs)
        raise NotImplementedError("Base provider has no forward method")

    # ----------------------------------------------------------------
    # Pre-block hook: auto-sync theta_fixed
    # ----------------------------------------------------------------
    def pre_block(self, block, *, theta: torch.Tensor | None = None) -> None:
        """Called before processing a block. Auto-syncs theta_fixed."""
        # Auto-sync to capture any external parameter changes
        if self._needs_sync:
            self.sync_theta_fixed()

        # Delegate to base (but don't pass theta - we handle that separately)
        if hasattr(self.base, 'pre_block'):
            self.base.pre_block(block, theta=theta)

    # ----------------------------------------------------------------
    # Cache and residuals: delegate directly (no transformation needed)
    # ----------------------------------------------------------------
    def build_cache(self, data, **kw):
        return self.base.build_cache(data, **kw)

    def residuals(self, cache, data=None, track_grad=False):
        # Residuals don't depend on parameter vector directly
        if hasattr(self.base, 'residuals'):
            return self.base.residuals(cache, data, track_grad)
        # Fallback for providers that compute residuals differently
        return cache.get('r', cache.get('y') - cache.get('f'))

    # ----------------------------------------------------------------
    # JVP/VJP: delegate to base (param_mask handles selection in accumulate)
    # ----------------------------------------------------------------
    def jvp(self, cache, v, out_dim=None):
        """Delegate JVP to base. Masking is handled by param_mask in accumulate()."""
        return self.base.jvp(cache, v, out_dim)

    def vjp(self, cache, w, out_dim=None, **kwargs):
        """Delegate VJP to base. Masking is handled by param_mask in accumulate()."""
        return self.base.vjp(cache, w, out_dim, **kwargs)

    # ----------------------------------------------------------------
    # Dense operators: delegate to base (SelectJTJ handles masking)
    # ----------------------------------------------------------------
    def dense(self, cache, out_dim=None):
        """Delegate dense JTJ to base. Masking handled by SelectJTJ."""
        return self.base.dense(cache, out_dim)

    def diag(self, cache, out_dim=None):
        """Delegate diagonal JTJ to base. Masking handled by SelectJTJ."""
        return self.base.diag(cache, out_dim)

    def jacobian(self, cache, out_dim=None):
        """Delegate Jacobian to base. Masking handled by SelectJTJ."""
        return self.base.jacobian(cache, out_dim)

    def dense_jacobian(self, cache=None, out_dim=None, **kwargs):
        """Delegate dense Jacobian to base. Masking handled by SelectJTJ."""
        if hasattr(self.base, 'dense_jacobian'):
            return self.base.dense_jacobian(cache, out_dim=out_dim, **kwargs)
        return None

    def _spla_full_to_free_positions(self, indices: torch.Tensor) -> torch.Tensor | None:
        idx = torch.as_tensor(indices, device=self.free_idx.device, dtype=torch.long).reshape(-1)
        if idx.numel() == 0:
            return idx
        eq = idx.reshape(-1, 1) == self.free_idx.reshape(1, -1)
        found = eq.any(dim=1)
        if not bool(found.all().item()):
            return None
        return torch.argmax(eq.to(torch.int64), dim=1).to(dtype=torch.long)

    @torch.no_grad()
    def spla_parameter_blocks(self, cache=None, solved_context=None):
        hook = getattr(self.base, "spla_parameter_blocks", None)
        if not callable(hook):
            return []
        ctx = solved_context if isinstance(solved_context, dict) else {}
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        raw_blocks = hook(cache, {**ctx, "provider_offset": provider_offset}) or []
        blocks = []
        for raw in raw_blocks:
            if isinstance(raw, dict):
                indices = raw.get("indices", None)
                identity = raw.get("identity", None)
                metadata = dict(raw.get("metadata", {}) or {})
            else:
                indices = getattr(raw, "indices", raw)
                identity = getattr(raw, "identity", None)
                metadata = dict(getattr(raw, "metadata", {}) or {})
            global_idx = torch.as_tensor(indices, device=self.free_idx.device, dtype=torch.long).reshape(-1)
            base_idx = global_idx - provider_offset
            pos = self._spla_full_to_free_positions(base_idx)
            if pos is None or int(pos.numel()) == 0:
                continue
            blocks.append(
                {
                    "indices": global_idx,
                    "identity": ("masked", repr(identity)),
                    "metadata": {
                        **metadata,
                        "source": "masked_provider_hook",
                        "masked_provider_id": id(self),
                        "base_provider_id": id(self.base),
                        "base_identity": repr(identity),
                        "masked_free_positions": tuple(int(i) for i in pos.detach().cpu().tolist()),
                    },
                }
            )
        return blocks

    @torch.no_grad()
    def spla_solver_blocks(self, cache=None, solved_context=None):
        return self.spla_parameter_blocks(cache, solved_context)

    @torch.no_grad()
    def spla_atomic_hinges(self, cache, solved_context=None):
        hook = getattr(self.base, "spla_atomic_hinges", None)
        if not callable(hook):
            return [], {}
        ctx = solved_context if isinstance(solved_context, dict) else {}
        provider_offset = int(ctx.get("provider_offset", 0) or 0)
        descs, geoms = hook(cache, {**ctx, "provider_offset": provider_offset})
        out = []
        for desc in list(descs or []):
            base_idx = desc.parameter_indices.to(device=self.free_idx.device, dtype=torch.long) - provider_offset
            pos = self._spla_full_to_free_positions(base_idx)
            if pos is None or int(pos.numel()) != int(desc.parameter_indices.numel()):
                continue
            try:
                out.append(
                    replace(
                        desc,
                        metadata={
                            **dict(desc.metadata),
                            "masked_provider_id": id(self),
                            "base_provider_id": id(self.base),
                            "masked_from_full_indices": tuple(int(i) for i in desc.parameter_indices.detach().cpu().tolist()),
                            "masked_free_positions": tuple(int(i) for i in pos.detach().cpu().tolist()),
                        },
                    )
                )
            except Exception:
                continue
        return out, dict(geoms or {})

    def spla_normal_matmat(self, cache, V, *, out_dim=None, row_weight=None, row_weight_scalar=None):
        hook = getattr(self.base, "spla_normal_matmat", None)
        if not callable(hook):
            hook = getattr(self.base, "normal_matmat", None)
        if not callable(hook):
            raise AttributeError("base provider has no SPLA normal-matmat hook")
        return hook(cache, V, out_dim=out_dim, row_weight=row_weight, row_weight_scalar=row_weight_scalar)

    @torch.no_grad()
    def spla_selected_normal(
        self,
        cache,
        selected,
        *,
        out_dim=None,
        row_weight=None,
        row_weight_scalar=None,
        normalize: bool = False,
    ):
        hook = getattr(self.base, "spla_selected_normal", None)
        if not callable(hook):
            hook = getattr(self.base, "selected_normal", None)
        if not callable(hook):
            return None
        return hook(
            cache,
            selected,
            out_dim=out_dim,
            row_weight=row_weight,
            row_weight_scalar=row_weight_scalar,
            normalize=normalize,
        )

    def spla_cache_semantics(self, cache=None):
        hook = getattr(self.base, "spla_cache_semantics", None)
        base_sem = dict(hook(cache) if callable(hook) else {})
        hooks = dict(base_sem.get("hooks", {}) or {})
        hooks.update(
            {
                "spla_atomic_hinges": callable(getattr(self, "spla_atomic_hinges", None)),
                "spla_solver_blocks": callable(getattr(self, "spla_solver_blocks", None)),
                "spla_selected_normal": callable(getattr(self, "spla_selected_normal", None)),
                "spla_normal_matmat": callable(getattr(self, "spla_normal_matmat", None)),
            }
        )
        return {
            **base_sem,
            "provider": type(self).__name__,
            "base_provider": type(self.base).__name__,
            "index_space": "base_provider_indices_with_mask_metadata",
            "mask_free_indices": tuple(int(i) for i in self.free_idx.detach().cpu().tolist()),
            "num_parameters": int(self.num_parameters()),
            "num_free": int(self.free_idx.numel()),
            "hooks": hooks,
        }

    # ----------------------------------------------------------------
    # Blocks: attach param_mask but KEEP the base block maps intact
    # ----------------------------------------------------------------
    def blocks(self, block_size: int | None = None, shuffle: bool = False) -> Iterator[dict]:
        """Yield base blocks augmented with a param_mask.

        IMPORTANT: Do **not** slice global_map / analytic_map / dimension_map here.
        Those maps describe the *full* local block layout (P = S*Pseg). The optimizer
        (via ResidualsModule.accumulate) will use param_mask to:
          • mask the local gradient columns
          • wrap the local JTJ operators with SelectJTJ
          • return a masked analytic_map that matches the reduced (free-only) system

        If you slice the maps here, you silently violate internal assumptions in the
        JTJ operator stack (especially fallback paths, Schur logic, and diagnostics).
        """
        # Ensure base provider is registered with the same offset as us (harmless for
        # single-provider setups; important when other code paths reference id(self.base)).
        if id(self.base) not in provider_offset and id(self) in provider_offset:
            provider_offset[id(self.base)] = provider_offset[id(self)]

        for blk in self.base.blocks(block_size, shuffle):
            new_blk = dict(blk)
            new_blk['owner'] = id(self)

            gm = blk.get('global_map')
            if gm is None or not torch.is_tensor(gm):
                # Can't build a mask without a mapping vector.
                yield new_blk
                continue

            free_idx = self.free_idx.to(device=gm.device)
            param_mask = torch.isin(gm, free_idx)

            # Debug output: trace param_mask computation
            if os.environ.get("NESTYNET_DEBUG_MASK"):
                print(f"[MASK] global_map: min={gm.min().item()}, max={gm.max().item()}, numel={gm.numel()}", file=sys.stderr)
                print(f"[MASK] free_idx: min={free_idx.min().item()}, max={free_idx.max().item()}, numel={free_idx.numel()}", file=sys.stderr)
                print(f"[MASK] param_mask: {param_mask.sum().item()}/{param_mask.numel()} True", file=sys.stderr)

            if not param_mask.any():
                # This block has no free parameters - skip it entirely.
                continue

            new_blk['param_mask'] = param_mask
            yield new_blk

    def prepare_epoch(self, epoch: int, *, device: torch.device) -> None:
        """Prepare for new epoch. Delegate to base."""
        self._needs_sync = True  # Mark for sync at next pre_block
        if hasattr(self.base, 'prepare_epoch'):
            self.base.prepare_epoch(epoch, device=device)

    # ----------------------------------------------------------------
    # Selective parameter refresh (respects mask)
    # ----------------------------------------------------------------
    def _refresh_params_masked(self, p_vec: torch.Tensor, off: int, n: int) -> None:
        """Refresh underlying base model while forcing frozen TSOP coordinates to `theta_fixed`.

        This is primarily useful if some external code path mutates the full parameter vector.
        The canonical parameter order for `update_model_parameters` is TSOP.
        """
        bm = getattr(self.base, 'base_model', None) or getattr(self.base, 'model', None)
        if bm is None or not hasattr(bm, 'update_model_parameters'):
            return

        with torch.no_grad():
            slc = p_vec[off:off + n]
            # If the wrapped provider relocated params to output-major (OSTP) order, convert first.
            if bool(getattr(self.base, '_params_relocated_to_owner', False)):
                from .param_order import ostp_to_tsop
                slc = ostp_to_tsop(slc, bm)

            new_params_tsop = self.theta_fixed.clone()
            new_params_tsop[self.free_idx] = slc[self.free_idx]

            load_full = getattr(bm, "load_full_parameters_tsop_", None)
            if callable(load_full):
                load_full(new_params_tsop)
            else:
                bm.update_model_parameters(new_params_tsop)
                commit_fixed = getattr(bm, "commit_fixed_parameters_to_fit_", None)
                if callable(commit_fixed):
                    commit_fixed()
                elif hasattr(bm, '_refresh_parameters_from_fixed'):
                    bm._refresh_parameters_from_fixed()
        return


# ============================================================================
# Factory functions
# ============================================================================

def freeze_parameters(
    provider: LAProvider,
    freeze_idx: torch.Tensor
) -> MaskedProviderAdaptor:
    """Create a MaskedProviderAdaptor that freezes specific parameter indices.

    Parameters
    ----------
    provider : LAProvider
        The provider to wrap
    freeze_idx : torch.Tensor
        Indices of parameters to freeze

    Returns
    -------
    MaskedProviderAdaptor
        Wrapped provider with specified parameters frozen
    """
    n_params = provider.num_parameters() if hasattr(provider, 'num_parameters') else provider.n_params
    device = getattr(provider, 'device', None) or getattr(provider, '_device', torch.device('cpu'))

    freeze_idx = torch.as_tensor(freeze_idx, dtype=torch.long, device=device)
    all_idx = torch.arange(n_params, device=device, dtype=torch.long)
    mask = torch.ones(n_params, dtype=torch.bool, device=device)
    mask[freeze_idx] = False
    free_idx = all_idx[mask]

    return MaskedProviderAdaptor(provider, free_idx)


def freeze_segments(provider, segment_ids):
    """Freeze all parameters for the given *global* segment id(s).

    Notes:
      - The optimizer / PyTorch parameter vector uses TSOP order.
      - Segmented base models expose `all_global_map`, which maps OSTP positions -> TSOP indices.
      - We build OSTP positions for the selected segments and map them to TSOP indices.
    """
    base_model = getattr(provider, 'base_model', None)
    if base_model is None:
        raise ValueError("freeze_segments requires a provider with a .base_model")

    device = next(base_model.parameters()).device
    seg_ids = torch.as_tensor(list(segment_ids), device=device, dtype=torch.long)
    if seg_ids.numel() == 0:
        return provider

    seg_ids = torch.unique(seg_ids)

    Ns = int(base_model.num_segments)
    Nout = int(base_model.Nout_size)
    Psm = int(base_model.Psm)

    # Build OSTP positions (output-major, then segment, then type/param)
    p_in_seg = torch.arange(Psm, device=device, dtype=torch.long)
    pos = []
    for d in range(Nout):
        base = (d * Ns + seg_ids[:, None]) * Psm + p_in_seg[None, :]
        pos.append(base.reshape(-1))
    pos = torch.cat(pos, dim=0)

    # Map OSTP positions -> TSOP indices via all_global_map
    freeze_idx = base_model.all_global_map[pos]
    return freeze_parameters(provider, freeze_idx)


def freeze_outputs(provider, output_ids):
    """Freeze all parameters associated with the specified output id(s).

    Notes
    -----
    Uses `base_model.all_global_map` (OSTP -> TSOP) directly to avoid relying on the
    return-value ordering of `block_indices_for_segments(...)`.
    """
    base_model = getattr(provider, 'base_model', None)
    if base_model is None:
        raise ValueError("freeze_outputs requires a provider with a .base_model")

    device = next(base_model.parameters()).device
    output_ids = torch.as_tensor(list(output_ids), device=device, dtype=torch.long)
    if output_ids.numel() == 0:
        return provider

    # Validate and de-duplicate
    output_ids = torch.unique(output_ids)
    Nout = int(base_model.Nout_size)
    if int(output_ids.min()) < 0 or int(output_ids.max()) >= Nout:
        raise ValueError(f"Output id(s) must be in [0, {Nout}), got {output_ids.tolist()}")

    Ns = int(base_model.num_segments)
    Psm = int(base_model.Psm)
    per_out = Ns * Psm

    # OSTP positions for the requested output(s): contiguous blocks in output-major order
    p_in_out = torch.arange(per_out, device=device, dtype=torch.long)
    pos = (output_ids[:, None] * per_out + p_in_out[None, :]).reshape(-1)

    # Map OSTP positions -> TSOP indices
    freeze_idx = base_model.all_global_map[pos]
    return freeze_parameters(provider, freeze_idx)


def freeze_types(provider, type_names):
    """Freeze all parameters of the specified type(s): 'a', 'b', 'c', 'K'."""
    type_names = set(type_names)
    valid = {'a', 'b', 'c', 'K'}
    bad = type_names - valid
    if bad:
        raise ValueError(f"Invalid type names {sorted(bad)}; valid types are {sorted(valid)}")

    base_model = getattr(provider, 'base_model', None)
    if base_model is None:
        raise ValueError("freeze_types requires a provider with a .base_model")

    device = next(base_model.parameters()).device
    num_segments = int(base_model.num_segments)
    Nout_size = int(base_model.Nout_size)
    Psm = int(base_model.Psm)
    Na = int(base_model.Na)
    Nb = int(base_model.Nb)
    Nc = int(base_model.Nc)
    NK = int(base_model.NK)

    # Build OSTP positions for requested types
    freeze_pos = []
    for out_id in range(Nout_size):
        for seg_id in range(num_segments):
            base_idx = out_id * num_segments * Psm + seg_id * Psm
            if 'a' in type_names:
                freeze_pos.extend(range(base_idx, base_idx + Na))
            if 'b' in type_names:
                freeze_pos.extend(range(base_idx + Na, base_idx + Na + Nb))
            if 'c' in type_names:
                freeze_pos.extend(range(base_idx + Na + Nb, base_idx + Na + Nb + Nc))
            if 'K' in type_names:
                freeze_pos.extend(range(base_idx + Na + Nb + Nc, base_idx + Na + Nb + Nc + NK))

    if not freeze_pos:
        return provider

    freeze_pos = torch.as_tensor(freeze_pos, device=device, dtype=torch.long)
    # all_global_map maps OSTP positions -> TSOP indices (consistent with freeze_segments)
    freeze_idx = base_model.all_global_map[freeze_pos]
    return freeze_parameters(provider, freeze_idx)
