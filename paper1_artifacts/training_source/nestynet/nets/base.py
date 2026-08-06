# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math
from typing import Dict, Optional

import torch

from nestynet.utils.dtype_utils import get_real_dtype, safe_finfo


class Segmented_Base_Model(torch.nn.Module):
    """
    This is the base class for the NestyNet model. It contains the model parameter initialization and various utilities.
    The model is divided into segments, each with its own set of parameters.
    The model parameters are divided into four groups: a, b, c, and K.
    For instance, one possible structure for the model can be:
        G(x) = a_i * Softplus( sum_{j=1}^{Nx_size} K_{ij} * x_j + b_i )
    """
    # ------------------------------------------------------------------
    # Model-wide default switches (the base values everybody inherits)
    # ------------------------------------------------------------------
    _flag_defaults = dict(
        K_Hermitian = False,
        use_WN      = False, # Models with Weight Normalization -like behaviour.
        use_WNs     = False,
        uses_SoftPlus_activation = False,   # activation implies σ/σ″ cache available
        # put future switches here once and forget about them elsewhere
    )

    # Read the flag from the standard flag mechanism so models can set `_flag_overrides = dict(uses_SoftPlus_activation=True)` without touching __init__ plumbing.
    @property
    def uses_SoftPlus_activation(self) -> bool:
        cls = self.__class__
        return getattr(cls, '_flag_overrides', {}).get(
            'uses_SoftPlus_activation',
            self._flag_defaults['uses_SoftPlus_activation']
        )

    def __init__(self, Nout_size, Nx_size, num_segments, model_scale, dtype, device, seg_width=None, a_piece_decay_factor=0.01):
        super(Segmented_Base_Model, self).__init__()

        flags = dict(self._flag_defaults)                             # priority 2
        flags.update(getattr(self.__class__, '_flag_overrides', {}))  # priority 1

        # expose these as plain attributes that the rest of Segmented_Base_Model expects
        self.K_Hermitian = flags['K_Hermitian']
        self.use_WN      = flags['use_WN']
        self.use_WNs     = flags['use_WNs']

        self.Nx_size = Nx_size  # Input feature size
        self.Nout_size = Nout_size  # Output feature size
        self.seg_width = Nx_size if seg_width is None else seg_width

        self.num_segments = num_segments  # Number of model segments
        self.model_scale = model_scale

        self.dtype = dtype
        self.device = device

        # store whether a segment has ever been active:
        self.register_buffer("_ever_active", torch.zeros(self.num_segments, dtype=torch.bool, device=self.device))

        # Opt-in staged/introduce-segments behaviour (legacy by default)
        self._segment_introduction_enabled = False

        # per-segment helpers:
        def _orthonormal_directions(n_dir, dim, dtype, device):
            """Return n_dir unit vectors in R^dim with QR-based orthogonalisation."""
            Q = torch.empty(dim, n_dir, dtype=dtype, device=device).normal_()
            Q, _ = torch.linalg.qr(Q)               # (dim , n_dir), orthonormal cols
            return Q.T.contiguous()                 # (n_dir , dim)

        def _bias_grid(width, nout, dtype, device):
            """Place W biases on an equi-spaced 1-D grid and repeat per output."""
            grid = torch.linspace(-2.0, 2.0, width, dtype=dtype, device=device)
            return grid.repeat_interleave(nout)     # shape (nout*width,)

        custom_sizes = None
        if hasattr(self, "_custom_segment_parameter_sizes"):
            custom_sizes = self._custom_segment_parameter_sizes(Nout_size, Nx_size, self.seg_width)

        # Define the sizes of the model parameters per segment, and initialize them
        if custom_sizes is not None:
            self.a_size = int(custom_sizes.get("a_size", 0))
            self.b_size = int(custom_sizes.get("b_size", 0))
            self.c_size = int(custom_sizes.get("c_size", 0))
            self.K_size = int(custom_sizes.get("K_size", 0))

            self.a_pieces_fixed = [
                torch.zeros(self.a_size, dtype=self.dtype, device=self.device)
                for _ in range(self.num_segments)
            ]
            self.b_pieces_fixed = [
                torch.zeros(self.b_size, dtype=self.dtype, device=self.device)
                for _ in range(self.num_segments)
            ]
            self.c_pieces_fixed = [
                torch.zeros(self.c_size, dtype=self.dtype, device=self.device)
                for _ in range(self.num_segments)
            ]
            self.K_pieces_fixed = [
                torch.zeros(self.K_size, dtype=self.dtype, device=self.device)
                for _ in range(self.num_segments)
            ]
        elif self.K_Hermitian:
            self.a_size = Nout_size * 1
            self.b_size = Nout_size * Nx_size
            self.c_size = Nout_size * 1 if self.use_WN else 0   # allow t-distribution's nu via c
            self.K_size = Nout_size * Nx_size * (Nx_size + 1) // 2  # Number of independent elements in the Hermitian K matrix

            # Initialize in a way that's appropriate for a GMM
            self.a_pieces_fixed = [
                torch.ones(self.a_size, dtype=self.dtype) + torch.randn(self.Nout_size, self.a_size, dtype=self.dtype) * self.model_scale
                for _ in range(self.num_segments)
            ]

            # Choose a conventional initial gauge: first segment’s logit = 0
            self.a_pieces_fixed[0].zero_()

            self.b_pieces_fixed = [
                torch.randn(self.b_size, dtype=self.dtype)
                for _ in range(self.num_segments)
            ]

            # self.c_pieces_fixed = ([torch.full((self.c_size,), math.log(10.0), dtype=self.dtype, device=self.device)
            #                          for _ in range(self.num_segments)] if self.c_size else [])
            self.c_pieces_fixed = [torch.full((self.c_size,), math.log(10.0), dtype=self.dtype, device=self.device)
                                   for _ in range(self.num_segments)]

            self.K_pieces_fixed = [
                self.init_K_params_Hermitian()
                for _ in range(self.num_segments)
            ]
        elif self.use_WNs:
            self.a_size = 0                               # a is unused under WN-s
            self.b_size = self.Nout_size * self.seg_width
            self.c_size = self.Nout_size * self.seg_width
            self.K_size = self.Nout_size * self.seg_width * self.Nx_size

            self.a_pieces_fixed, self.b_pieces_fixed, self.c_pieces_fixed, self.K_pieces_fixed = [], [], [], []

            # geometric drift for the mean of log-gains (“c”)
            log_g0   = math.log(self.model_scale)
            drift    = 0.3                                # ↔ one e-fold across ~3 segments
            mean_seq = torch.linspace(-drift, +drift, self.num_segments)

            for s in range(self.num_segments):
                self.a_pieces_fixed.append(torch.randn(self.a_size, dtype=self.dtype))

                # bias b : grid + small noise ------------------------------
                b_seg = _bias_grid(self.seg_width, self.Nout_size,
                                self.dtype, self.device)
                b_seg.add_(0.01 * torch.randn_like(b_seg))                       # jitter
                self.b_pieces_fixed.append(b_seg)

                # gain parameter c : log-normal with segment-dependent mean --
                c_mean = log_g0 + mean_seq[s].item()
                c_seg  = torch.empty(self.c_size, dtype=self.dtype,
                                    device=self.device).normal_(c_mean, self.model_scale)
                self.c_pieces_fixed.append(c_seg)

                # K directions : orthonormal inside each (W) block -------------
                # produce (W , Nx) then repeat for each output dim
                dirs = _orthonormal_directions(self.seg_width, self.Nx_size,
                                            self.dtype, self.device)          # (W , Nx)
                dirs = dirs.repeat(self.Nout_size, 1)                            # (O*W , Nx)
                # random radial part (pre-WN) * model_scale
                K_seg = (dirs * torch.randn_like(dirs)[:, :1])                   # (O*W , Nx)
                K_seg = (K_seg * self.model_scale).reshape(-1)                   # flat
                self.K_pieces_fixed.append(K_seg)
        else:
            self.a_size = Nout_size * self.seg_width
            self.b_size = Nout_size * self.seg_width
            if self.use_WN:
                self.c_size = Nout_size * self.seg_width
            else:
                self.c_size = 0
            self.K_size = Nout_size * self.seg_width * Nx_size             # Number of elements in the K matrix

            # Initialize a_pieces_fixed with decreasing scales

            decay_rate = 1.0 if self.num_segments == 1 else a_piece_decay_factor ** (1/(self.num_segments-1))   # geometric decay rate for segments
            segment_scales = torch.tensor(
                [decay_rate**i for i in range(self.num_segments)],
                device=self.device,
                dtype=self.dtype,
            )  # scaling factors for each segment
            normalization_factor = torch.sum(segment_scales) / self.num_segments
            segment_scales = segment_scales / normalization_factor

            self.a_pieces_fixed = [
                torch.randn(self.a_size, dtype=self.dtype, device=self.device) * segment_scales[i] / self.model_scale
                for i in range(self.num_segments)
            ]

            self.b_pieces_fixed = [
                torch.randn(self.b_size, dtype=self.dtype, device=self.device) * (self.model_scale**2)
                for _ in range(self.num_segments)
            ]

            log_g0 = math.log(model_scale)
            self.c_pieces_fixed = [
                torch.empty(self.c_size, dtype=self.dtype, device=self.device).normal_(log_g0, model_scale)
                for _ in range(self.num_segments)
            ]

            self.K_pieces_fixed = [
                torch.randn(self.K_size, dtype=self.dtype, device=self.device) * self.model_scale
                for _ in range(self.num_segments)
            ]

        if Nout_size == 0:
            self.Na, self.Nb, self.Nc, self.NK = 0, 0, 0, 0
        else:
            self.Na, self.Nb, self.Nc, self.NK = self.a_size//Nout_size, self.b_size//Nout_size, self.c_size//Nout_size, self.K_size//Nout_size
        self.Psm = self.Na + self.Nb + self.Nc + self.NK  # Parameters per segment per output dimension
        self.size_per_segment = self.Nout_size * self.Psm  # total parameters per segment

        # Fitting parameters registered as torch.nn.Parameter
        self.a_fit = None
        self.b_fit = None
        self.c_fit = None
        self.K_fit = None

        # Indices of the fitting parameters
        self.a_fit_indices = None
        self.b_fit_indices = None
        self.c_fit_indices = None
        self.K_fit_indices = None

        # Compute parameter offsets for fixed parameters
        self.offsets = {}
        pointer = 0
        num_a_fixed = sum(tensor.numel() for tensor in self.a_pieces_fixed)
        self.offsets['a_fit'] = (pointer, pointer + num_a_fixed)
        pointer += num_a_fixed

        num_b_fixed = sum(tensor.numel() for tensor in self.b_pieces_fixed)
        self.offsets['b_fit'] = (pointer, pointer + num_b_fixed)
        pointer += num_b_fixed

        num_c_fixed = sum(tensor.numel() for tensor in self.c_pieces_fixed)
        self.offsets['c_fit'] = (pointer, pointer + num_c_fixed)
        pointer += num_c_fixed

        num_K_fixed = sum(tensor.numel() for tensor in self.K_pieces_fixed)
        self.offsets['K_fit'] = (pointer, pointer + num_K_fixed)

        self.act = torch.nn.Softplus()
        self.dact = torch.nn.Sigmoid()  # Softplus derivative

        a_size = self.a_size
        b_size = self.b_size
        c_size = self.c_size
        K_size = self.K_size
        a_start = 0
        b_start = a_size
        c_start = a_size + b_size
        K_start = a_size + b_size + c_size

        self.seg_size = a_size + b_size + c_size + K_size
        self.seg_sub_types = ['a', 'b', 'c', 'K']
        self.seg_sub_starts = {'a': a_start, 'b': b_start, 'c': c_start, 'K': K_start}
        self.seg_sub_sizes = {'a': a_size, 'b': b_size, 'c': c_size, 'K': K_size}

        # State for active segments:
        self._active_segment_indices = torch.arange(self.num_segments, device=self.device, dtype=torch.long)

        self._register_all_segments_as_parameters()

        all_segments = torch.arange(self.num_segments, device=self.device)
        segment_block_size = all_segments.numel()
        self.build_global_map_for_all_segments(all_segments, segment_block_size)

        self._reseed_log: dict[int, list[int]] = {}

        # keep a pristine copy of the initial random weights
        self._seed_a = [p.clone() for p in self.a_pieces_fixed]
        self._seed_b = [p.clone() for p in self.b_pieces_fixed]
        self._seed_c = [p.clone() for p in self.c_pieces_fixed]
        self._seed_K = [p.clone() for p in self.K_pieces_fixed]

        # Legacy behaviour: all segments active by default.
        # (Canonical / staged segment-introduction is opt-in via enable_segment_introduction().)
        self.set_active_segments(None)  # all segments active by default

    _perm_cache: Dict[int, torch.Tensor] = {}          # keyed by block_size

    def _build_a_mask(self, seg_indices: torch.Tensor) -> torch.Tensor:
        """
        Boolean mask of shape ``(a_fit.numel(),)`` that is **True** exactly
        for the a-coefficients belonging to ``seg_indices``.
        Safe to call even when *nothing* is trainable.
        """
        if self.a_fit is None or seg_indices.numel() == 0:
            return torch.zeros(0, dtype=torch.bool, device=self.device)

        seg_indices = seg_indices.to(torch.long)

        per_seg = self.a_size                                  # = Nout * seg_width
        global_idx = (seg_indices[:, None] * per_seg +
                      torch.arange(per_seg, device=self.device)[None, :]).flatten()

        # map *global* indices to positions inside a_fit
        mask = torch.isin(self.a_fit_indices, global_idx)
        return mask

    def _ensure_perm(self, block_size: int) -> torch.Tensor:
        """
        Return the permutation that converts a flat parameter slice stored
        in OSTP order (Output-Segment-Type-Parameter) into the TSOP order
        expected by `update_model_parameters`.

        It is built *once* per `block_size` and reused thereafter.
        """
        if block_size not in self._perm_cache:
            seg_all = torch.arange(self.num_segments, device=self.device)
            self.build_global_map_for_all_segments(seg_all, block_size)

            # invert the global map once; keep it for fast indexing
            inv = torch.argsort(self.all_global_map, stable=True)
            self._perm_cache[block_size] = inv.to(self.device)

        return self._perm_cache[block_size]

    def _register_all_segments_as_parameters(self):
        # full index ranges
        a_idx = torch.arange(sum(t.numel() for t in self.a_pieces_fixed), dtype=torch.long, device=self.device)
        b_idx = torch.arange(sum(t.numel() for t in self.b_pieces_fixed), dtype=torch.long, device=self.device)
        c_idx = torch.arange(sum(t.numel() for t in self.c_pieces_fixed), dtype=torch.long, device=self.device)
        K_idx = torch.arange(sum(t.numel() for t in self.K_pieces_fixed), dtype=torch.long, device=self.device)

        self.set_fitting_parameters(a_idx, b_idx, c_idx, K_idx)

    def init_K_params_Hermitian(self):
        num_params = (self.Nx_size * (self.Nx_size + 1)) // 2  # Number of unique parameters in a lower triangular matrix
        K_params_init = torch.randn(self.Nout_size, num_params, dtype=self.dtype, device=self.device) * 0.01 + 0.1
        row_start_indices = torch.cumsum(torch.arange(1, self.Nx_size + 1, device=self.device), dim=0) - 1
        K_params_init[:, row_start_indices] += 1.0
        # print(f"TODO: CHECK****************************************: Initial K_params_init: {K_params_init.shape}")
        return K_params_init.flatten()

    _parameter_group_names = ("a", "b", "c", "K")

    def _normalize_parameter_groups(self, groups=None):
        if groups is None:
            return self._parameter_group_names
        if isinstance(groups, str):
            groups = (groups,)
        groups = tuple(groups)
        unknown = set(groups).difference(self._parameter_group_names)
        if unknown:
            raise ValueError(f"Unknown parameter group(s): {sorted(unknown)}")
        return groups

    def _fixed_group_flat(self, group: str) -> torch.Tensor:
        pieces = getattr(self, f"{group}_pieces_fixed")
        if pieces:
            return torch.cat([piece.reshape(-1) for piece in pieces])
        return torch.empty(0, dtype=self.dtype, device=self.device)

    @torch.no_grad()
    def _copy_flat_to_fixed_group_(self, group: str, values: torch.Tensor) -> None:
        pieces = getattr(self, f"{group}_pieces_fixed")
        values = values.reshape(-1)
        expected = sum(piece.numel() for piece in pieces)
        if values.numel() != expected:
            raise ValueError(
                f"{group} parameter vector has {values.numel()} values; expected {expected}"
            )
        cursor = 0
        for piece in pieces:
            count = piece.numel()
            piece.copy_(values[cursor : cursor + count].reshape_as(piece))
            cursor += count

    @torch.no_grad()
    def commit_fit_parameters_to_fixed_(self, groups=None) -> None:
        """Materialize the effective fitted values into per-segment storage.

        ``get_parameters()`` treats ``*_fit`` as authoritative at its fit indices.
        Call this direction before changing fit-index selections or whenever the
        complete per-segment representation must retain the current fitted state.
        """
        for group in self._normalize_parameter_groups(groups):
            fit = getattr(self, f"{group}_fit")
            indices = getattr(self, f"{group}_fit_indices")
            if fit is None:
                continue
            if indices is None:
                raise RuntimeError(f"{group}_fit is registered without {group}_fit_indices")
            fixed = self._fixed_group_flat(group)
            fixed[indices] = fit.detach()
            self._copy_flat_to_fixed_group_(group, fixed)

    @torch.no_grad()
    def commit_fixed_parameters_to_fit_(self, groups=None, *, materialize_missing: bool = True) -> None:
        """Commit deliberate per-segment edits into the live fit Parameters.

        This is the fixed-to-fit direction used by canonical initialization,
        evidence overrides, segment growth, and other explicit fixed-piece
        editors. Missing non-empty groups are materialized independently so an
        unrelated live fit Parameter is never rebuilt or overwritten merely
        because another group is absent.
        """
        for group in self._normalize_parameter_groups(groups):
            fixed = self._fixed_group_flat(group)
            fit_name = f"{group}_fit"
            indices_name = f"{group}_fit_indices"
            fit = getattr(self, fit_name)
            indices = getattr(self, indices_name)

            if fit is None:
                if not materialize_missing or fixed.numel() == 0:
                    continue
                indices = torch.arange(fixed.numel(), dtype=torch.long, device=fixed.device)
                setattr(self, indices_name, indices)
                setattr(self, fit_name, torch.nn.Parameter(fixed.detach().clone()))
                continue

            if indices is None:
                raise RuntimeError(f"{fit_name} is registered without {indices_name}")
            fit.copy_(fixed[indices])

    @torch.no_grad()
    def load_full_parameters_tsop_(self, values: torch.Tensor) -> None:
        """Atomically load an authoritative full TSOP vector into both stores.

        Optimizer refresh paths already pay to import the full vector. Updating
        live fit Parameters from the same slices avoids a second concatenation
        pass and prevents either representation from being left stale.
        """
        values = torch.as_tensor(values, device=self.device, dtype=self.dtype).reshape(-1)
        expected = sum(
            piece.numel()
            for group in self._parameter_group_names
            for piece in getattr(self, f"{group}_pieces_fixed")
        )
        if values.numel() != expected:
            raise ValueError(f"Full TSOP vector has {values.numel()} values; expected {expected}")

        self.update_model_parameters(values)
        cursor = 0
        for group in self._parameter_group_names:
            count = sum(piece.numel() for piece in getattr(self, f"{group}_pieces_fixed"))
            group_values = values[cursor : cursor + count]
            cursor += count
            fit = getattr(self, f"{group}_fit")
            indices = getattr(self, f"{group}_fit_indices")
            if fit is not None:
                if indices is None:
                    raise RuntimeError(f"{group}_fit is registered without {group}_fit_indices")
                fit.copy_(group_values[indices])

    def set_fitting_parameters(
        self,
        a_fit_indices,
        b_fit_indices,
        c_fit_indices,
        K_fit_indices,
        *,
        preserve_current: bool = False,
    ):
        # Preserve the legacy default: callers choose the direction explicitly.
        # Re-indexing workflows that need the current fitted values retained in
        # fixed storage may opt in here or call commit_fit_parameters_to_fixed_()
        # at their mutation boundary before changing the selection.
        if preserve_current:
            self.commit_fit_parameters_to_fixed_()

        # Set index tensors
        self.a_fit_indices = a_fit_indices
        self.b_fit_indices = b_fit_indices
        self.c_fit_indices = c_fit_indices
        self.K_fit_indices = K_fit_indices

        # Initialize fitting parameters as torch.nn.Parameter
        # Flatten a_pieces_fixed
        a_fixed_flat = torch.cat([a_piece.flatten() for a_piece in self.a_pieces_fixed])
        if a_fit_indices is not None:
            a_fit_values = a_fixed_flat[a_fit_indices].clone().detach()
            self.a_fit = torch.nn.Parameter(a_fit_values)
        else:
            self.a_fit = None

        # Flatten b_pieces_fixed
        b_fixed_flat = torch.cat([b_piece.flatten() for b_piece in self.b_pieces_fixed])
        if b_fit_indices is not None:
            b_fit_values = b_fixed_flat[b_fit_indices].clone().detach()
            self.b_fit = torch.nn.Parameter(b_fit_values)
        else:
            self.b_fit = None

        # Flatten c_pieces_fixed
        c_fixed_flat = torch.cat([c_piece.flatten() for c_piece in self.c_pieces_fixed])
        if c_fit_indices is not None:
            c_fit_values = c_fixed_flat[c_fit_indices].clone().detach()
            self.c_fit = torch.nn.Parameter(c_fit_values)
        else:
            self.c_fit = None

        # Flatten K_pieces_fixed
        K_fixed_flat = torch.cat([K_piece.flatten() for K_piece in self.K_pieces_fixed])
        if K_fit_indices is not None:
            K_fit_values = K_fixed_flat[K_fit_indices].clone().detach()
            self.K_fit = torch.nn.Parameter(K_fit_values)
        else:
            self.K_fit = None

    @staticmethod
    def _tensor_state_token(t):
        try:
            ptr = t.data_ptr()
        except RuntimeError as exc:
            if "doesn't have storage" not in str(exc):
                raise
            ptr = None
        return (id(t), ptr, t._version)

    def _param_state_key(self):
        """Cheap fingerprint of the current parameter state.

        Built from tensor identities, storage pointers and in-place version
        counters of the fit parameters and the fixed pieces, so any mutation
        path changes the key: in-place ops (optimizer copies,
        `update_model_parameters`, reseeding, masked refreshes) bump the
        version counter, while ``param.data = ...`` swaps (e.g.
        ``torch.nn.utils.vector_to_parameters``) replace the storage pointer.
        Functorch dual tensors have no addressable storage, so their pointer
        token is recorded as ``None`` and callers must avoid memoizing them.
        Used to memoize parameter-derived quantities safely.
        """
        key = []
        for t in (self.a_fit, self.b_fit, self.c_fit, self.K_fit):
            key.append(self._tensor_state_token(t) if t is not None else None)
        for lst in (self.a_pieces_fixed, self.b_pieces_fixed,
                    self.c_pieces_fixed, self.K_pieces_fixed):
            for t in lst:
                key.append(self._tensor_state_token(t))
        return tuple(key)

    def update_model_parameters(self, p):
        pieces = [
            *self.a_pieces_fixed,
            *self.b_pieces_fixed,
            *self.c_pieces_fixed,
            *self.K_pieces_fixed,
        ]
        with torch.no_grad():
            if (
                p.is_contiguous()
                and all(t.dtype == p.dtype and t.device == p.device for t in pieces)
            ):
                # Single fused dispatch instead of one .copy_ per piece.
                chunks = torch.split(p, [t.numel() for t in pieces])
                torch._foreach_copy_(
                    pieces, [c.view(t.shape) for c, t in zip(chunks, pieces)]
                )
            else:
                pointer = 0
                for piece in pieces:
                    n = piece.numel()
                    piece.copy_(p[pointer:pointer + n].reshape_as(piece))
                    pointer += n

    def _ostp_index_maps(self, segments_t: torch.Tensor, Ns_global: int):
        """Vectorized OSTP (O-major) ``analytic -> global`` map for a segment block.

        For type-group *t* (a, b, c, K) with per-segment size ``n_t`` and global
        base offset ``B_t = Ns_global*Nout*(sum of preceding group sizes)``:

            k(d, s_global, t, j) = B_t + s_global*(Nout*n_t) + d*n_t + j

        laid out d-major, then segments in the given order, then (a|b|c|K) within
        each (d, s) tile.  Returns ``(analytic_to_global_map, dimension_map)``.
        """
        Nout, Psm = self.Nout_size, self.Psm
        device = segments_t.device
        Ns_local = int(segments_t.numel())
        d = torch.arange(Nout, dtype=torch.long, device=device).view(Nout, 1, 1)
        s = segments_t.view(1, Ns_local, 1)
        # Tiles are Psm wide; the (a|b|c|K) groups fill them from offset 0.
        analytic_to_global_map = torch.zeros(
            Nout, Ns_local, Psm, dtype=torch.long, device=device
        )
        base = 0
        col = 0
        for n_t in (self.Na, self.Nb, self.Nc, self.NK):
            if n_t > 0:
                j = torch.arange(n_t, dtype=torch.long, device=device).view(1, 1, n_t)
                analytic_to_global_map[:, :, col:col + n_t] = (
                    base + s * (Nout * n_t) + d * n_t + j
                )
            base += Ns_global * Nout * n_t
            col += n_t
        analytic_to_global_map = analytic_to_global_map.reshape(-1)
        dimension_map = (
            torch.arange(Nout, dtype=torch.long, device=device)
            .view(Nout, 1)
            .expand(Nout, Ns_local * Psm)
            .reshape(-1)
        )
        return analytic_to_global_map, dimension_map

    def _ostp_structure_key(self):
        """Structural attributes the OSTP index maps depend on.

        Some models (e.g. P_Time_Model) adjust their group sizes after the
        base-class __init__ has already built a global map, so memoized maps
        must be keyed on these values, not just on the segment list.
        """
        return (
            int(self.Nout_size), int(self.Na), int(self.Nb), int(self.Nc),
            int(self.NK), int(self.Psm), int(self.size_per_segment),
            int(self.num_segments),
        )

    def build_global_map_for_all_segments(self, all_segments, segment_block_size):
        Ns_global = len(all_segments)         # number of “shuffled” segments in total
        segs_t = torch.as_tensor(
            [int(s) for s in all_segments], dtype=torch.long, device=self.device
        )

        # Pure function of (segments, block size, static model dims) -> memoize.
        cache = getattr(self, "_global_map_build_cache", None)
        if cache is None:
            cache = {}
            self._global_map_build_cache = cache
        key = (tuple(segs_t.tolist()), int(segment_block_size), self._ostp_structure_key())
        hit = cache.get(key)
        if hit is not None:
            self.all_global_map, self.all_dimension_map = hit
            self._global_map_key = key
            return

        gm_parts, dm_parts = [], []
        for block_start in range(0, Ns_global, segment_block_size):
            block_end = min(block_start + segment_block_size, Ns_global)
            amap, dmap = self._ostp_index_maps(segs_t[block_start:block_end], Ns_global)
            gm_parts.append(amap)
            dm_parts.append(dmap)

        if gm_parts:
            self.all_global_map = torch.cat(gm_parts)
            self.all_dimension_map = torch.cat(dm_parts)
        else:
            self.all_global_map = torch.empty(0, dtype=torch.long, device=self.device)
            self.all_dimension_map = torch.empty(0, dtype=torch.long, device=self.device)
        self._global_map_key = key
        if len(cache) >= 64:
            cache.clear()
        cache[key] = (self.all_global_map, self.all_dimension_map)

    def block_indices_for_segments(self, seg, end, segments):
        """
        Build  analytic_to_global_map  directly in O-S-T-P (OSTP) order
        for an arbitrary *subset* (and permutation) of segments.

        Returns
        -------
        a_fit_indices, b_fit_indices, c_fit_indices, K_fit_indices
        analytic_to_global_map : torch.LongTensor   # OSTP enumeration, TSOP values
        dimension_map     : torch.LongTensor (N_local,)

        Until 2026-07 this returned a 7-tuple with a separate ``global_map``
        slot before ``analytic_to_global_map``.  The two slots carried the
        same map (the pre-git design in which they were distinct global and
        active-subset maps is long gone), so the duplicate was retired.
        """
        seg_list = [int(s) for s in segments]

        # Pure function of (segments, static dims, current all_global_map) -> memoize.
        cache = getattr(self, "_block_indices_cache", None)
        if cache is None:
            cache = {}
            self._block_indices_cache = cache
        key = (
            tuple(seg_list),
            getattr(self, "_global_map_key", None),
            self._ostp_structure_key(),
        )
        hit = cache.get(key)
        if hit is None:
            segs_t = torch.tensor(seg_list, dtype=torch.long)

            def _fit_indices(group_size: int):
                if len(seg_list) == 0 or group_size == 0:
                    return None  # match the historical behaviour: empty index list -> None
                j = torch.arange(group_size, dtype=torch.long)
                return (segs_t.view(-1, 1) * group_size + j).reshape(-1)

            a_fit_indices = _fit_indices(self.a_size)
            b_fit_indices = _fit_indices(self.b_size)
            c_fit_indices = _fit_indices(self.c_size)
            K_fit_indices = _fit_indices(self.K_size)

            # ------------------------------------------------------------------
            # OSTP analytic -> global map for exactly these segments: OSTP
            # enumeration over the requested order, TSOP index values
            # ------------------------------------------------------------------
            segs_dev = segs_t.to(self.all_global_map.device)
            analytic_to_global_map, dimension_map = self._ostp_index_maps(
                segs_dev, self.num_segments
            )

            hit = (
                a_fit_indices, b_fit_indices, c_fit_indices, K_fit_indices,
                analytic_to_global_map, dimension_map,
            )
            if len(cache) >= 64:
                cache.clear()
            cache[key] = hit

        # Hand out fresh tensors so callers may mutate them safely.
        return tuple(t.clone() if isinstance(t, torch.Tensor) else t for t in hit)

    def get_parameters(self):

        # Reconstruct a_pieces
        a_fixed_flat = torch.cat([a_piece.flatten() for a_piece in self.a_pieces_fixed])
        a_flat = a_fixed_flat.clone()
        if self.a_fit is not None:
            a_flat[self.a_fit_indices] = self.a_fit

        a_pieces = []
        start = 0
        for a_piece_fixed in self.a_pieces_fixed:
            end = start + a_piece_fixed.numel()
            a_piece = a_flat[start:end].reshape_as(a_piece_fixed)
            a_pieces.append(a_piece)
            start = end

        # Reconstruct b_pieces
        b_fixed_flat = torch.cat([b_piece.flatten() for b_piece in self.b_pieces_fixed])
        b_flat = b_fixed_flat.clone()
        if self.b_fit is not None:
            b_flat[self.b_fit_indices] = self.b_fit

        b_pieces = []
        start = 0
        for b_piece_fixed in self.b_pieces_fixed:
            end = start + b_piece_fixed.numel()
            b_piece = b_flat[start:end].reshape_as(b_piece_fixed)
            b_pieces.append(b_piece)
            start = end

        # Reconstruct c_pieces
        c_fixed_flat = torch.cat([c_piece.flatten() for c_piece in self.c_pieces_fixed])
        c_flat = c_fixed_flat.clone()
        if self.c_fit is not None:
            c_flat[self.c_fit_indices] = self.c_fit

        c_pieces = []
        start = 0
        for c_piece_fixed in self.c_pieces_fixed:
            end = start + c_piece_fixed.numel()
            c_piece = c_flat[start:end].reshape_as(c_piece_fixed)
            c_pieces.append(c_piece)
            start = end

        # Reconstruct K_pieces
        K_fixed_flat = torch.cat([K_piece.flatten() for K_piece in self.K_pieces_fixed])
        K_flat = K_fixed_flat.clone()
        if self.K_fit is not None:
            K_flat[self.K_fit_indices] = self.K_fit

        K_pieces = []
        start = 0
        for K_piece_fixed in self.K_pieces_fixed:
            end = start + K_piece_fixed.numel()
            K_piece = K_flat[start:end].reshape_as(K_piece_fixed)
            K_pieces.append(K_piece)
            start = end

        return a_pieces, b_pieces, c_pieces, K_pieces

    def block_shuffle_segments(self, device, shuffle_parameters):

        # Shuffle the order of segments
        if shuffle_parameters:
            shuffled_segments = torch.randperm(self.num_segments, device=self.device)
        else:
            shuffled_segments = torch.arange(self.num_segments, device=self.device)

        return shuffled_segments

    def enable_segment_introduction(self, enabled: bool = True, *, reset_state: bool = True, zero_all: bool = True):
        """Opt-in staged/introduce-segments mode.

        When enabled, `set_active_segments(...)` will:
          - treat segments as "introduced" the first time they are activated
          - restore pristine seed weights only for truly first-time segments
          - hard-zero segments that have never been introduced

        When disabled (default), behaviour matches the legacy code-path.
        """
        self._segment_introduction_enabled = bool(enabled)
        if not enabled:
            return
        if reset_state:
            # Forget which segments have ever been activated
            self._ever_active.zero_()
            # Clear the active set (optional but helps avoid surprises)
            self._active_segment_indices = torch.empty(0, dtype=torch.long, device=self.device)
            if zero_all:
                # Make forward() contribute nothing until segments are explicitly introduced
                self._zero_segments(torch.arange(self.num_segments, device=self.device))
                self.commit_fixed_parameters_to_fit_()

    def set_active_segments(self, active_indices):
        # Set the indices of the segments considered active for fitting.
        """
        Args:
            active_indices (torch.Tensor or list/tuple/set of ints or None):
                A tensor or collection containing the integer indices of the segments
                to activate. If None, all segments are activated.

        Notes:
            - Legacy mode (default): matches historical behaviour.
            - Segment-introduction mode (opt-in): only restores seed weights for segments
              that have never been active; never-introduced segments are hard-zeroed.
        """
        prev_active = getattr(
            self, "_active_segment_indices",
            torch.empty(0, dtype=torch.long, device=self.device)
        )

        # ‑‑ normalise ---------------------------------------------------------
        if active_indices is None:
            active_indices = torch.arange(self.num_segments, device=self.device)

        if not isinstance(active_indices, torch.Tensor):
            active_indices = torch.as_tensor(list(active_indices), dtype=torch.long, device=self.device)

        active_indices = torch.unique(active_indices.clamp(0, self.num_segments - 1))
        self._active_segment_indices = active_indices

        newly_active = active_indices

        # ------------------------------------------------------------------
        # Legacy semantics (default): restore segments newly active since the
        # last call (prev_active). This matches the original implementation.
        # ------------------------------------------------------------------
        if not getattr(self, "_segment_introduction_enabled", False):
            first_time = torch.isin(newly_active, prev_active, invert=True)

            self._ever_active[newly_active] = True
            never_active = torch.nonzero(~self._ever_active).flatten()

            self._zero_segments(never_active)                    # wipe only *never* used
            self._restore_segments(newly_active[first_time])     # seed first‑timers (since prev_active)
            return

        # ------------------------------------------------------------------
        # Segment-introduction semantics (opt-in): restore only truly first-
        # time segments, and hard-zero those never introduced.
        # ------------------------------------------------------------------
        first_time_ever = ~self._ever_active[newly_active]
        self._ever_active[newly_active] = True

        never_active = torch.nonzero(~self._ever_active).flatten()

        self._zero_segments(never_active)                         # wipe only *never* used
        self._restore_segments(newly_active[first_time_ever])     # seed true first-timers

    def _normalize_segments(self, segments, *, device=None):
        dev = device or getattr(self, 'device', torch.device('cpu'))
        if segments is None:
            return torch.arange(self.num_segments, device=dev, dtype=torch.long)
        if isinstance(segments, torch.Tensor):
            return segments.to(device=dev, dtype=torch.long)
        return torch.as_tensor(segments, device=dev, dtype=torch.long)

    @torch.no_grad()
    def _refresh_parameters_from_fixed(self):
        """Compatibility alias for the historical fixed-to-fit operation.

        New code should call :meth:`commit_fixed_parameters_to_fit_` so the
        direction of authority is explicit at the call site.
        """
        self.commit_fixed_parameters_to_fit_()

    # ------------------------------------------------------------------
    # Canonical / deterministic initialisation helpers
    # ------------------------------------------------------------------

    def _infer_param_device_dtype(self):
        for p in self.parameters():
            return p.device, p.dtype
        return getattr(self, 'device', torch.device('cpu')), getattr(self, 'dtype', torch.float32)

    def _canonical_softplus_supported(self) -> bool:
        if getattr(self, 'use_WN', False) or getattr(self, 'use_WNs', False):
            return False
        if getattr(self, 'K_Hermitian', False):
            return False
        if not getattr(self, 'uses_SoftPlus_activation', False):
            return False
        # Standard G_Model-style layout: K has (O * Nx * W) params per segment.
        return self.K_size == (self.Nout_size * self.Nx_size * self.seg_width)

    def _canonical_activation(self, z: torch.Tensor) -> torch.Tensor:
        """Model-native SoftPlus used by deterministic initialisation."""
        if z.is_complex():
            fn = getattr(self, "complex_softplus", None)
            if callable(fn):
                return fn(z)
        return self.act(z)

    def _canonical_activation_derivative(self, z: torch.Tensor) -> torch.Tensor:
        """Model-native SoftPlus derivative used by canonical diagnostics."""
        if z.is_complex():
            fn = getattr(self, "complex_sigmoid", None)
            if callable(fn):
                return fn(z)
        return self.dact(z)

    def _canonical_normalize_sigma(self, y_sigma, B: int, O: int, *, device, dtype):
        if y_sigma is None:
            return None
        sig = torch.as_tensor(y_sigma, device=device)
        if sig.is_complex():
            sig = sig.abs()
        sig = sig.to(dtype=get_real_dtype(dtype))
        if sig.ndim == 0:
            sig = sig.expand(B, O)
        elif sig.ndim == 1:
            sig = sig.unsqueeze(-1).expand(B, O)
        elif sig.ndim >= 3:
            sig = torch.sqrt(sig.square().mean(dim=tuple(range(2, sig.ndim))))
        eps = safe_finfo(sig.dtype).eps
        return sig.clamp_min(eps)

    def _canonical_normalize_input_mask(self, input_mask, Nx: int, *, device):
        if input_mask is None:
            return None
        mask = torch.as_tensor(input_mask, device=device)
        if mask.ndim != 1 or int(mask.numel()) != int(Nx):
            raise ValueError(f"canonical input mask must have shape ({int(Nx)},), got {tuple(mask.shape)}")
        return mask.to(dtype=torch.bool)

    def _canonical_residual_objective(self, residual: torch.Tensor, sigma: Optional[torch.Tensor]) -> float:
        """Weighted residual objective used for canonical Δ_s logging."""
        if sigma is None:
            val = residual.abs().square().sum()
        else:
            val = (residual / sigma).abs().square().sum()
        return float(torch.nan_to_num(val, nan=0.0, posinf=0.0, neginf=0.0).item())

    @torch.no_grad()
    def _canonical_segment_energy_proxy(self, seg_idx: int, x) -> dict:
        """Compute a deterministic segment-energy proxy aligned with u_(o,s)=(a g)k."""
        if not (0 <= int(seg_idx) < self.num_segments):
            raise IndexError(f"seg_idx out of range: {seg_idx}")
        dev, dt = self._infer_param_device_dtype()
        X = torch.as_tensor(x, device=dev, dtype=dt).reshape(-1, self.Nx_size)
        O, Nx, W = self.Nout_size, self.Nx_size, self.seg_width

        s = int(seg_idx)
        a_seg = self.a_pieces_fixed[s].view(O, W)
        b_seg = self.b_pieces_fixed[s].view(O, W)
        K_seg = self.K_pieces_fixed[s].view(O, Nx, W)

        z = torch.einsum("bm,omw->bow", X, K_seg) + b_seg.unsqueeze(0)  # (B,O,W)
        g = self._canonical_activation_derivative(z)                    # (B,O,W)
        g_rms = torch.sqrt(g.abs().square().mean(dim=0).clamp_min(0.0)) # (O,W)

        k_norm = torch.linalg.vector_norm(K_seg, dim=1)                 # (O,W)
        u_sq = (a_seg.abs() * g_rms * k_norm).square()                  # (O,W)
        e_o = u_sq.sum(dim=1)                                           # (O,)

        return {
            "segment": s,
            "E_s": float(torch.nan_to_num(e_o.sum(), nan=0.0, posinf=0.0, neginf=0.0).item()),
            "E_s_per_output": torch.nan_to_num(e_o, nan=0.0, posinf=0.0, neginf=0.0).detach().cpu().tolist(),
            "gate_rms_mean": float(torch.nan_to_num(g_rms.mean(), nan=0.0, posinf=0.0, neginf=0.0).item()),
            "k_norm_mean": float(torch.nan_to_num(k_norm.mean(), nan=0.0, posinf=0.0, neginf=0.0).item()),
        }

    @torch.no_grad()
    def set_segment_parameters(self, seg_idx: int, *, a=None, b=None, c=None, K=None,
                               refresh: bool = True, update_seed: bool = False):
        """In-place edit of a single segment's fixed parameters (a,b,c,K)."""
        if not (0 <= int(seg_idx) < self.num_segments):
            raise IndexError(f"seg_idx out of range: {seg_idx}")
        dev, dt = self._infer_param_device_dtype()
        s = int(seg_idx)

        if a is not None and self.a_size:
            a_flat = torch.as_tensor(a, device=dev, dtype=dt).reshape(-1)
            if a_flat.numel() != self.a_pieces_fixed[s].numel():
                raise ValueError("Bad a shape for segment")
            self.a_pieces_fixed[s].copy_(a_flat.view_as(self.a_pieces_fixed[s]))

        if b is not None and self.b_size:
            b_flat = torch.as_tensor(b, device=dev, dtype=dt).reshape(-1)
            if b_flat.numel() != self.b_pieces_fixed[s].numel():
                raise ValueError("Bad b shape for segment")
            self.b_pieces_fixed[s].copy_(b_flat.view_as(self.b_pieces_fixed[s]))

        if c is not None and self.c_size:
            c_flat = torch.as_tensor(c, device=dev, dtype=dt).reshape(-1)
            if c_flat.numel() != self.c_pieces_fixed[s].numel():
                raise ValueError("Bad c shape for segment")
            self.c_pieces_fixed[s].copy_(c_flat.view_as(self.c_pieces_fixed[s]))

        if K is not None and self.K_size:
            K_flat = torch.as_tensor(K, device=dev, dtype=dt).reshape(-1)
            if K_flat.numel() != self.K_pieces_fixed[s].numel():
                raise ValueError("Bad K shape for segment")
            self.K_pieces_fixed[s].copy_(K_flat.view_as(self.K_pieces_fixed[s]))

        if update_seed:
            if self.a_size: self._seed_a[s] = self.a_pieces_fixed[s].clone()
            if self.b_size: self._seed_b[s] = self.b_pieces_fixed[s].clone()
            if self.c_size: self._seed_c[s] = self.c_pieces_fixed[s].clone()
            if self.K_size: self._seed_K[s] = self.K_pieces_fixed[s].clone()

        if refresh:
            self.commit_fixed_parameters_to_fit_()

    @torch.no_grad()
    def canonical_init_affine_ls(self, x, y, y_sigma=None, *, segments=None,
                                ridge: float = 1e-8, include_intercept: bool = True,
                                scale_floor: float = 1e-6,
                                complex_branch_fraction: float = 0.5,
                                update_seed: bool = False):
        """Deterministic affine initialisation using the exact SoftPlus identity.

        Uses: Softplus(z) - Softplus(-z) = z.
        Requires (at least) two units for the slope, plus one constant unit for
        an intercept term.
        """
        if not self._canonical_softplus_supported():
            raise NotImplementedError("canonical_init_affine_ls is only implemented for standard SoftPlus-segment models")

        dev, dt = self._infer_param_device_dtype()
        X = torch.as_tensor(x, device=dev, dtype=dt).reshape(-1, self.Nx_size)
        Y = torch.as_tensor(y, device=dev, dtype=dt)
        if Y.ndim == 1:
            Y = Y.unsqueeze(1)
        Y = Y.reshape(-1, self.Nout_size)
        B, Nx, O, W = X.shape[0], self.Nx_size, self.Nout_size, self.seg_width

        sig = self._canonical_normalize_sigma(y_sigma, B, O, device=dev, dtype=dt)
        wts = None if sig is None else (1.0 / (sig * sig))

        # Weighted affine LS: y ≈ X beta + c
        ones = torch.ones(B, 1, device=dev, dtype=dt)
        X1 = torch.cat([X, ones], dim=1)  # (B, Nx+1)
        I = torch.eye(Nx + 1, device=dev, dtype=dt)

        if wts is None:
            A = X1.mH @ X1
            Bmat = X1.mH @ Y
            lam = ridge
            theta = torch.linalg.solve(A + lam * I, Bmat)  # (Nx+1, O)
        else:
            theta = torch.empty(Nx + 1, O, device=dev, dtype=dt)
            for o in range(O):
                w = wts[:, o:o+1]  # (B,1)
                A = X1.mH @ (w * X1)
                b = X1.mH @ (w * Y[:, o:o+1])
                theta[:, o:o+1] = torch.linalg.solve(A + ridge * I, b)

        beta = theta[:Nx, :]            # (Nx, O)
        intercept = theta[Nx, :]        # (O,)

        # Choose segment slots to place the (pos, neg, const) units.
        seg_list = self._normalize_segments(segments, device=dev)
        seg_list = torch.unique(seg_list.clamp(0, self.num_segments - 1)).tolist()
        if len(seg_list) == 0:
            raise ValueError("segments must be non-empty")
        seg_list = sorted(int(s) for s in seg_list)
        slots = [(s, w) for s in seg_list for w in range(W)]

        used = {}
        if len(slots) >= 1: used['pos'] = slots[0]
        if len(slots) >= 2: used['neg'] = slots[1]
        if include_intercept and len(slots) >= 3: used['const'] = slots[2]

        # Prepare per-segment views
        a_views = {s: self.a_pieces_fixed[s].view(O, W) for s in seg_list}
        b_views = {s: self.b_pieces_fixed[s].view(O, W) for s in seg_list}
        K_views = {s: self.K_pieces_fixed[s].view(O, Nx, W) for s in seg_list}

        # Start by clearing the slots we will touch.
        for name, (s, w) in used.items():
            a_views[s][:, w].zero_(); b_views[s][:, w].zero_(); K_views[s][:, :, w].zero_()

        # Per-output slope scaling for numerical sanity (exact identity).
        real_dtype = get_real_dtype(dt)
        scale = torch.ones(O, device=dev, dtype=real_dtype)
        if 'pos' in used and 'neg' in used:
            proj = X @ beta  # (B, O)
            scale = proj.std(dim=0).clamp_min(scale_floor)
            if proj.is_complex():
                frac = float(complex_branch_fraction)
                if not (0.0 < frac < 1.0):
                    raise ValueError("complex_branch_fraction must lie strictly between 0 and 1")
                # Keep the opposed SoftPlus pair on a single principal-log sheet,
                # where softplus(z)-softplus(-z)=z holds without a 2πi jump.
                branch_scale = proj.imag.abs().amax(dim=0) / (frac * math.pi)
                scale = torch.maximum(scale, branch_scale).clamp_min(scale_floor)

        log2 = math.log(2.0)
        for o in range(O):
            if 'pos' in used:
                s_pos, w_pos = used['pos']
                K_views[s_pos][o, :, w_pos].copy_(beta[:, o] / scale[o])
                a_views[s_pos][o, w_pos].copy_(scale[o])
            if 'neg' in used:
                s_neg, w_neg = used['neg']
                K_views[s_neg][o, :, w_neg].copy_(-beta[:, o] / scale[o])
                a_views[s_neg][o, w_neg].copy_(-scale[o])
            if 'const' in used:
                s_c, w_c = used['const']
                # K=0, b=0 => Softplus(0)=log(2)
                a_views[s_c][o, w_c].copy_(intercept[o] / log2)

        if update_seed:
            for s in set(ss for ss, _ in used.values()):
                self._seed_a[s] = self.a_pieces_fixed[s].clone()
                self._seed_b[s] = self.b_pieces_fixed[s].clone()
                self._seed_K[s] = self.K_pieces_fixed[s].clone()

        self.commit_fixed_parameters_to_fit_()
        return {"beta": beta, "intercept": intercept, "used_slots": used}

    @torch.no_grad()
    def canonical_init_segment_from_residual(self, seg_idx: int, x, r, y_sigma=None, *,
                                             ridge: float = 1e-6, bias_mode: str = "quantile",
                                             q_eps: float = 0.02, orthogonalize: bool = True,
                                             live_input_mask=None,
                                             complex_branch_fraction: float = 0.5,
                                             update_seed: bool = False):
        """Initialise one segment to fit the current residual (greedy / boosting-style)."""
        if not self._canonical_softplus_supported():
            raise NotImplementedError("canonical_init_segment_from_residual is only implemented for standard SoftPlus-segment models")
        if not (0 <= int(seg_idx) < self.num_segments):
            raise IndexError(f"seg_idx out of range: {seg_idx}")

        dev, dt = self._infer_param_device_dtype()
        X = torch.as_tensor(x, device=dev, dtype=dt).reshape(-1, self.Nx_size)
        R = torch.as_tensor(r, device=dev, dtype=dt)
        if R.ndim == 1:
            R = R.unsqueeze(1)
        R = R.reshape(-1, self.Nout_size)
        B, Nx, O, W = X.shape[0], self.Nx_size, self.Nout_size, self.seg_width

        sig = self._canonical_normalize_sigma(y_sigma, B, O, device=dev, dtype=dt)
        wts = None if sig is None else (1.0 / (sig * sig))
        live_mask = self._canonical_normalize_input_mask(live_input_mask, Nx, device=dev)
        if live_mask is None:
            solve_idx = torch.arange(Nx, device=dev, dtype=torch.long)
        else:
            solve_idx = torch.nonzero(live_mask, as_tuple=False).flatten().to(device=dev, dtype=torch.long)
            if int(solve_idx.numel()) == 0:
                solve_idx = torch.arange(Nx, device=dev, dtype=torch.long)
        X_solve = X.index_select(1, solve_idx)

        # Linear direction per output: solve X k ≈ r (no intercept) in the live subspace.
        I = torch.eye(int(solve_idx.numel()), device=dev, dtype=dt)
        K_dir = torch.zeros(Nx, O, device=dev, dtype=dt)
        if wts is None:
            A = X_solve.mH @ X_solve
            Bmat = X_solve.mH @ R
            K_dir.index_copy_(0, solve_idx, torch.linalg.solve(A + ridge * I, Bmat))
        else:
            for o in range(O):
                w = wts[:, o:o+1]
                A = X_solve.mH @ (w * X_solve)
                b = X_solve.mH @ (w * R[:, o:o+1])
                K_dir[solve_idx, o:o+1] = torch.linalg.solve(A + ridge * I, b)

        # Views into the target segment
        s = int(seg_idx)
        a_seg = self.a_pieces_fixed[s].view(O, W)
        b_seg = self.b_pieces_fixed[s].view(O, W)
        K_seg = self.K_pieces_fixed[s].view(O, Nx, W)

        a_seg.zero_(); b_seg.zero_(); K_seg.zero_()

        eps = safe_finfo(dt).eps
        fallback_idx = solve_idx if int(solve_idx.numel()) else torch.arange(Nx, device=dev, dtype=torch.long)
        for o in range(O):
            k = K_dir[:, o].clone()
            if live_mask is not None:
                k = torch.where(live_mask, k, torch.zeros_like(k))
            if orthogonalize and s > 0:
                # Gram-Schmidt against a weighted average direction of earlier segments.
                for j in range(s):
                    Kj = self.K_pieces_fixed[j].view(O, Nx, W)[o]
                    aj = self.a_pieces_fixed[j].view(O, W)[o].abs()
                    if aj.sum().item() > 0:
                        d = (Kj * aj.unsqueeze(0)).sum(dim=1) / (aj.sum() + eps)
                    else:
                        d = Kj[:, 0]
                    if live_mask is not None:
                        d = torch.where(live_mask, d, torch.zeros_like(d))
                    dd = torch.vdot(d, d).real.clamp_min(eps)
                    k = k - (torch.vdot(d, k) / dd) * d
                if live_mask is not None:
                    k = torch.where(live_mask, k, torch.zeros_like(k))
            nrm = torch.linalg.vector_norm(k)
            if not torch.isfinite(nrm) or nrm.item() < 1e-12:
                # Deterministic fallback constrained to the live subspace when provided.
                k = torch.zeros(Nx, device=dev, dtype=dt)
                idx = int(fallback_idx[(s + o) % max(1, int(fallback_idx.numel()))].item())
                k[idx] = 1.0
                nrm = torch.tensor(1.0, device=dev, dtype=get_real_dtype(dt))
            k = k / nrm.clamp_min(eps)

            t = X @ k  # (B,)
            if t.is_complex():
                frac = float(complex_branch_fraction)
                if not (0.0 < frac < 1.0):
                    raise ValueError("complex_branch_fraction must lie strictly between 0 and 1")
                imag_center = t.imag.mean()
                imag_radius = (t.imag - imag_center).abs().amax()
                branch_target = frac * math.pi
                if float(imag_radius.item()) > branch_target:
                    shrink = branch_target / imag_radius
                    k = k * shrink.to(dtype=k.dtype)
                    t = X @ k
                    imag_center = t.imag.mean()
                t_bias_source = t.real
                imag_bias = -imag_center
            else:
                t_bias_source = t
                imag_bias = None

            if W == 1:
                b_real = -t_bias_source.median()
                b_vec = b_real.view(1)
            elif bias_mode == "uniform":
                tmin, tmax = t_bias_source.min(), t_bias_source.max()
                if (tmax - tmin).abs().item() < 1e-12:
                    b_vec = (-t_bias_source.mean()).expand(W)
                else:
                    b_vec = -torch.linspace(tmin, tmax, W, device=dev, dtype=t_bias_source.dtype)
            else:  # quantile
                q = torch.linspace(q_eps, 1.0 - q_eps, W, device=dev, dtype=t_bias_source.dtype)
                b_vec = -torch.quantile(t_bias_source, q)
            if imag_bias is not None:
                b_vec = b_vec.to(dtype=dt) + 1j * imag_bias.to(dtype=get_real_dtype(dt))

            # Basis for this output in this segment
            K_seg[o, :, :] = k.view(Nx, 1).expand(Nx, W)
            b_seg[o, :] = b_vec

            Phi = self._canonical_activation(t.view(B, 1) + b_vec.view(1, W))  # (B,W)
            if wts is None:
                At = Phi.mH @ Phi
                bt = Phi.mH @ R[:, o:o+1]
                a = torch.linalg.solve(At + ridge * torch.eye(W, device=dev, dtype=dt), bt).view(-1)
            else:
                w = wts[:, o:o+1]
                At = Phi.mH @ (w * Phi)
                bt = Phi.mH @ (w * R[:, o:o+1])
                a = torch.linalg.solve(At + ridge * torch.eye(W, device=dev, dtype=dt), bt).view(-1)
            a_seg[o, :] = a

        if update_seed:
            self._seed_a[s] = self.a_pieces_fixed[s].clone()
            self._seed_b[s] = self.b_pieces_fixed[s].clone()
            self._seed_K[s] = self.K_pieces_fixed[s].clone()

        self.commit_fixed_parameters_to_fit_()
        return {"seg": s, "K_dir": K_dir}

    @torch.no_grad()
    def canonical_init_greedy(self, x, y, y_sigma=None, *, segments=None,
                              affine_first: bool = True, ridge: float = 1e-6,
                              bias_mode: str = "quantile", orthogonalize: bool = True,
                              live_input_mask=None,
                              complex_branch_fraction: float = 0.5,
                              update_seed: bool = False,
                              collect_metrics: bool = False):
        """Greedy segment-by-segment deterministic initialisation.

        For each segment in 'segments' (sorted), fit the current residual and
        write parameters into that segment. If affine_first=True and segment 0
        is in the list, it is initialised with an affine LS embedding.
        """
        dev, dt = self._infer_param_device_dtype()
        X = torch.as_tensor(x, device=dev, dtype=dt).reshape(-1, self.Nx_size)
        Y = torch.as_tensor(y, device=dev, dtype=dt)
        if Y.ndim == 1:
            Y = Y.unsqueeze(1)
        Y = Y.reshape(-1, self.Nout_size)
        sigma = self._canonical_normalize_sigma(y_sigma, Y.shape[0], self.Nout_size, device=dev, dtype=dt)

        seg_list = self._normalize_segments(segments, device=dev)
        seg_list = torch.unique(seg_list.clamp(0, self.num_segments - 1)).tolist()
        seg_list = sorted(int(s) for s in seg_list)

        # Clear segments we are about to initialise (so residuals are measured
        # against the already-trained part of the model only).
        if len(seg_list):
            self._zero_segments(torch.as_tensor(seg_list, device=dev, dtype=torch.long))
            self.commit_fixed_parameters_to_fit_()

        info = {}
        metrics_rows = []

        def _objective_now() -> float:
            pred = self.forward(X)
            return self._canonical_residual_objective(Y - pred, sigma)

        objective_pre = _objective_now() if collect_metrics else None
        if affine_first and 0 in seg_list:
            before = _objective_now() if collect_metrics else None
            info["affine"] = self.canonical_init_affine_ls(
                X, Y, y_sigma=y_sigma, segments=[0], ridge=ridge,
                include_intercept=True,
                complex_branch_fraction=complex_branch_fraction,
                update_seed=update_seed)
            if collect_metrics:
                after = _objective_now()
                e_row = self._canonical_segment_energy_proxy(0, X)
                metrics_rows.append(
                    {
                        "segment": 0,
                        "kind": "affine",
                        "objective_before": before,
                        "objective_after": after,
                        "delta_s": float(before - after),
                        "E_s": e_row["E_s"],
                        "E_s_per_output": e_row["E_s_per_output"],
                        "gate_rms_mean": e_row["gate_rms_mean"],
                        "k_norm_mean": e_row["k_norm_mean"],
                    }
                )

        for s in seg_list:
            if affine_first and s == 0:
                continue
            before = _objective_now() if collect_metrics else None
            with torch.no_grad():
                r = Y - self.forward(X)
            info[s] = self.canonical_init_segment_from_residual(
                s, X, r, y_sigma=y_sigma, ridge=ridge, bias_mode=bias_mode,
                orthogonalize=orthogonalize, live_input_mask=live_input_mask,
                complex_branch_fraction=complex_branch_fraction,
                update_seed=update_seed)
            if collect_metrics:
                after = _objective_now()
                e_row = self._canonical_segment_energy_proxy(s, X)
                metrics_rows.append(
                    {
                        "segment": int(s),
                        "kind": "residual",
                        "objective_before": before,
                        "objective_after": after,
                        "delta_s": float(before - after),
                        "E_s": e_row["E_s"],
                        "E_s_per_output": e_row["E_s_per_output"],
                        "gate_rms_mean": e_row["gate_rms_mean"],
                        "k_norm_mean": e_row["k_norm_mean"],
                    }
                )

        if collect_metrics:
            objective_post = _objective_now()
            info["_canonical_metrics"] = {
                "weighted": bool(sigma is not None),
                "segments_requested": [int(s) for s in seg_list],
                "affine_first": bool(affine_first),
                "objective_pre": objective_pre,
                "objective_post": objective_post,
                "delta_total": float(objective_pre - objective_post),
                "segment_count": int(len(metrics_rows)),
                "segments": metrics_rows,
            }
        return info

    def report_K_colinearity(
            self,
            tau: float = 0.90,           # warn if |cos θ| > τ
            top_k: Optional[int] = 10,   # print at most this many pairs
            silent: bool = False,        # set True to suppress prints
        ):
        """
        Check pair-wise cosine similarity of *all* K-vectors.

        A **K-vector** here means the flattened weight vector that connects
        the input features of *one output channel in one segment*.

        Parameters
        ----------
        tau        : float
            Threshold for |cos θ|.  Pairs with larger absolute cosine trigger
            a warning.
        top_k      : int or None
            Print at most ``top_k`` offending pairs (sorted by |cos θ|).
            Pass ``None`` to print them all (could be many!).
        silent     : bool
            If ``True`` the function only returns the offending list.

        Returns
        -------
        offenders : list[dict]
            Each dict has
                { "seg_i": int, "out_i": int,
                "seg_j": int, "out_j": int,
                "cos": float }
        """
        # 1) get the *current* K-pieces in (O, Nx, W) shape  ----------------
        _, _, _, K_pieces = self.get_parameters()      # list[Tensor]

        offenders = []
        eps  = 1.0e-12
        for s_i, K_seg_i in enumerate(K_pieces):       # K_seg_i shape (O, Nx, W) OR flat
            # Bring to (O, Nx*W)  ---------------------------------------------------
            if K_seg_i.ndim == 1:                      # already flat – reshape guess
                O = self.Nout_size
                vecs_i = K_seg_i.view(O, -1)           # (O, Nk)
            elif K_seg_i.ndim == 3:                    # (O, Nx, W)
                vecs_i = K_seg_i.reshape(self.Nout_size, -1)
            else:
                raise RuntimeError("Unexpected K_piece shape")

            norms_i = vecs_i.norm(dim=1) + eps

            # ---------- compare against all later segments to avoid repeats -------
            for s_j in range(s_i, len(K_pieces)):
                K_seg_j = K_pieces[s_j]
                if K_seg_j.ndim == 1:
                    vecs_j = K_seg_j.view(self.Nout_size, -1)
                else:
                    vecs_j = K_seg_j.reshape(self.Nout_size, -1)
                norms_j = vecs_j.norm(dim=1) + eps

                # For complex weights, use the magnitude of the normalized
                # Hermitian inner product as the colinearity score.
                if torch.is_complex(vecs_i) or torch.is_complex(vecs_j):
                    inner_block = vecs_i.conj() @ vecs_j.T
                    cos_block = inner_block.abs() / (norms_i[:, None] * norms_j[None, :])
                else:
                    cos_block = (vecs_i @ vecs_j.T) / (norms_i[:, None] * norms_j[None, :])

                for o_i in range(self.Nout_size):
                    for o_j in range(self.Nout_size):
                        if s_i == s_j and o_j <= o_i:
                            continue                    # avoid self + duplicates
                        cos_ij = float(cos_block[o_i, o_j].item())
                        if abs(cos_ij) > tau:
                            offenders.append(dict(
                                seg_i=s_i, out_i=o_i,
                                seg_j=s_j, out_j=o_j,
                                cos   =cos_ij,))

        # 2) print summary  ---------------------------------------------------------
        if not silent:
            n_bad = len(offenders)
            if n_bad == 0:
                # print(f"[colin] No |cos|>{tau:.2f} similarities found "
                #     f"among {len(K_pieces)} segments x {self.Nout_size} outputs.")
                pass
            else:
                print(f"[colin] {n_bad} pair(s) with |cos|>{tau:.2f}")
                offenders_sorted = sorted(offenders, key=lambda d: -abs(d["cos"]))
                if top_k is not None:
                    offenders_sorted = offenders_sorted[:top_k]
                for d in offenders_sorted:
                    sign = "+" if d["cos"] >= 0 else "-"
                    print(f"  seg {d['seg_i']:>2}, out {d['out_i']}  ↔ "
                        f"seg {d['seg_j']:>2}, out {d['out_j']}  "
                        f"|cos|={abs(d['cos']):.4f}  "
                        f"{sign}")

        return offenders

    def report_segment_group_colinearity(
            self,
            tau: float = 0.90,           # warn if |cos θ| > τ
            top_k: Optional[int] = 10,   # print at most this many pairs
            silent: bool = False,        # set True to suppress prints
        ):
        """
        Check pair-wise cosine similarity of whole-segment K blocks.

        A **segment group** here means the fully flattened K tensor for one
        segment across *all* outputs and segment-width channels. This is a
        coarser diagnostic than :meth:`report_K_colinearity`, which works on
        individual per-output K-vectors.

        Returns
        -------
        offenders : list[dict]
            Each dict has
                { "seg_i": int, "seg_j": int, "cos": float }
        """
        _, _, _, K_pieces = self.get_parameters()

        offenders = []
        eps = 1.0e-12
        seg_vecs = [K_seg.reshape(-1) for K_seg in K_pieces]

        for s_i, vec_i in enumerate(seg_vecs):
            norm_i = vec_i.norm().item() + eps
            for s_j in range(s_i + 1, len(seg_vecs)):
                vec_j = seg_vecs[s_j]
                norm_j = vec_j.norm().item() + eps
                if torch.is_complex(vec_i) or torch.is_complex(vec_j):
                    inner = torch.vdot(vec_i, vec_j)
                    cos_ij = float((inner.abs() / (norm_i * norm_j)).item())
                else:
                    cos_ij = float(torch.dot(vec_i, vec_j).item() / (norm_i * norm_j))
                if abs(cos_ij) > tau:
                    offenders.append(dict(seg_i=s_i, seg_j=s_j, cos=cos_ij))

        if not silent:
            n_bad = len(offenders)
            if n_bad != 0:
                print(f"[colin-group] {n_bad} pair(s) with |cos|>{tau:.2f}")
                offenders_sorted = sorted(offenders, key=lambda d: -abs(d["cos"]))
                if top_k is not None:
                    offenders_sorted = offenders_sorted[:top_k]
                for d in offenders_sorted:
                    print(f"  seg {d['seg_i']:>2}  ↔ seg {d['seg_j']:>2}  "
                          f"|cos|={abs(d['cos']):.4f}  "
                          f"{'+' if d['cos'] >= 0 else '-'}")

        return offenders

    @torch.no_grad()
    def reseed_segment(
        self,
        seg_idx: int,
        x_batch: torch.Tensor,
        residual_batch: torch.Tensor,
        residual_modules,
        *,
        ridge_val: float = 1e-5,
        iter_now: int,
        cooldown: int = 20,
        max_tries: int = 5,
        eps: float = 1e-6,
        scale: float | None = None,
        perform_reseed_LS: bool = False,  # use least-squares fit for a’s
    ) -> tuple[torch.Tensor, torch.Tensor] | None:

        tries = self._reseed_log.get(seg_idx, [])

        if len(tries) >= max_tries:               # soft cap
            return None
        if tries and iter_now - tries[-1] < cooldown:  # cool-down
            return None

        scale = self.model_scale if scale is None else scale
        O, W, Nx = self.Nout_size, self.seg_width, self.Nx_size
        device, dtype = x_batch.device, x_batch.dtype

        #  target direction v_o := mean(x)
        v_base = x_batch.mean(0)                                         # (Nx,)
        v = v_base.repeat(O, 1)                                          # (O,Nx)

        # Gram–Schmidt against current K’s
        _, _, _, K_pieces = self.get_parameters()
        K_seg = K_pieces[seg_idx].view(O, Nx, W)    # flat K layout is (O, Nx, W)

        for o in range(O):
            v_o = v[o]
            for w in range(W):
                k = K_seg[o, :, w]
                v_o -= (v_o @ k) / (k @ k + eps) * k
            if v_o.norm() < eps:
                v_o.normal_(0, 1)
            K_seg[o, :, 0] = v_o / v_o.norm() * scale   # replace first channel

        # fresh a / b guesses
        a_new = torch.zeros(O * W, dtype=dtype, device=device)
        a_new.normal_(0, 0.01)
        a_new[:O] += 0.1 * residual_batch.std(0).to(dtype)
        proj = x_batch @ K_seg[:, :, 0].T                # (B,O)
        b_new = -proj.median(0).values.repeat_interleave(W)

        # copy *c* from the current segment (only if we actually have one)
        if self.c_size:
            c_new = self.c_pieces_fixed[seg_idx].clone().detach()
        else:                                           # Hermitian / WN-s case
            c_new = torch.tensor([], device=self.device, dtype=dtype)

        if perform_reseed_LS:
            # ==================================================================
            #  Least–squares fit for *all* a’s of this segment
            #  (logic follows SegmentedAdaptor.linear_refinement)
            # ==================================================================
            if self.a_size:                                               # skip if no a-layer
                O  = self.Nout_size
                W  = self.seg_width
                S  = self.num_segments
                P_full = W * S                                            # = total columns

                # ---- accumulate normal equations over the *full* data set -------------
                STS = torch.zeros(O, P_full, P_full, device=device, dtype=dtype)
                STy = torch.zeros(O, P_full,      1, device=device, dtype=dtype)

                # we reuse the helper already present in Segmented_Base_Model
                for rm in residual_modules:
                    if rm.dataloader is None:
                        continue
                    for batch in rm.dataloader:
                        x, y = rm.get_data_batch(batch, device)
                        if not hasattr(self, "add_to_NormEqAccum_a"):
                            raise RuntimeError("add_to_NormEqAccum_a missing in base model")
                        self.add_to_NormEqAccum_a(x, y, STS, STy)

                # ---- solve (STS + λ I) a = STy ----------------------------------
                lam_ridge  = max(ridge_val, 0.05 * STS.diagonal(dim1=-2, dim2=-1).mean())
                I          = torch.eye(P_full, device=device, dtype=dtype)
                STS_reg    = STS + lam_ridge * I

                a_all = torch.linalg.solve(STS_reg, STy).squeeze(-1)   # (O, P_full)

                # ---- pick out this *segment’s* slice -------------------------------
                col0, col1 = seg_idx * W, (seg_idx + 1) * W
                a_new = a_all[:, col0:col1].contiguous().view(-1)         # (O·W,)

            else:
                a_new = torch.tensor([], device=device, dtype=dtype)

        # write back
        self.K_pieces_fixed[seg_idx].copy_(K_seg.reshape(-1))
        if self.a_size: self.a_pieces_fixed[seg_idx].copy_(a_new)
        if self.b_size: self.b_pieces_fixed[seg_idx].copy_(b_new)
        if self.c_size: self.c_pieces_fixed[seg_idx].copy_(c_new)

        # analytic_to_global_map holds this segment's TSOP positions for any
        # Nout and any request order
        _, _, _, _, idx, _ = self.block_indices_for_segments(
            seg_idx, seg_idx + 1, segments=torch.tensor([seg_idx], device=self.device))

        # gather the poked values from the updated TSOP flat vector so they
        # match idx by construction
        theta_tsop = torch.cat([
            piece.reshape(-1)
            for group in (self.a_pieces_fixed, self.b_pieces_fixed,
                          self.c_pieces_fixed, self.K_pieces_fixed)
            for piece in group
        ])
        val = theta_tsop[idx]

        # record attempt
        tries.append(iter_now)
        self._reseed_log[seg_idx] = tries

        return idx, val                          # tell caller what to poke

    def get_internal_weights(self):
        """
        Returns the three lists that *live inside the module*.
        They are the tensors forward() reads and writes.
        """
        return self.a_pieces_fixed, self.b_pieces_fixed, self.K_pieces_fixed

    @torch.no_grad()
    def _zero_segments(self, seg_idx_tensor: torch.Tensor):
        """Hard-zero *all* parameters of the listed segments."""
        for s in seg_idx_tensor.tolist():
            if self.a_size: self.a_pieces_fixed[s].zero_()
            if self.b_size: self.b_pieces_fixed[s].zero_()
            if self.c_size: self.c_pieces_fixed[s].zero_()
            if self.K_size: self.K_pieces_fixed[s].zero_()

    @torch.no_grad()
    def _restore_segments(self, seg_idx_tensor: torch.Tensor):
        """Copy the pristine random weights back into these segments."""
        for s in seg_idx_tensor.tolist():
            if self.a_size: self.a_pieces_fixed[s].copy_(self._seed_a[s])
            if self.b_size: self.b_pieces_fixed[s].copy_(self._seed_b[s])
            if self.c_size: self.c_pieces_fixed[s].copy_(self._seed_c[s])
            if self.K_size: self.K_pieces_fixed[s].copy_(self._seed_K[s])

    def all_segments_ever_active(self) -> bool:
        """Return True once *every* segment has been active at least once."""
        return bool(torch.all(self._ever_active))

    def enable_time_basis(self, T: int, *, slope_scale: float = 0.0, expand_c: bool = False):
        assert T >= 1
        if T == 1: return
        if not self.K_Hermitian:
            raise NotImplementedError("time basis currently implemented for K_Hermitian models")

        Nx, O, S = self.Nx_size, self.Nout_size, self.num_segments
        Lt = (Nx*(Nx+1))//2

        a_old, b_old, c_old, K_old = self.get_parameters()
        a_new, b_new, c_new, K_new = [], [], [], []

        for s in range(S):
            a0 = a_old[s].view(O, 1)                  # (O,1)
            A  = torch.zeros(O, 1, T, dtype=self.dtype, device=self.device); A[:,:,0] = a0
            if slope_scale and T > 1: A[:,:,1:] = slope_scale * torch.randn(O, 1, T-1, dtype=self.dtype, device=self.device)
            a_new.append(A.reshape(-1))

            b0 = b_old[s].view(O, Nx)                 # (O,Nx)
            B  = torch.zeros(O, Nx, T, dtype=self.dtype, device=self.device); B[:,:,0] = b0
            if slope_scale and T > 1: B[:,:,1:] = slope_scale * torch.randn(O, Nx, T-1, dtype=self.dtype, device=self.device)
            b_new.append(B.reshape(-1))

            K0 = K_old[s].view(O, Lt)                 # (O,Lt)
            Kt = torch.zeros(O, Lt, T, dtype=self.dtype, device=self.device); Kt[:,:,0] = K0
            if slope_scale and T > 1: Kt[:,:,1:] = slope_scale * torch.randn(O, Lt, T-1, dtype=self.dtype, device=self.device)
            K_new.append(Kt.reshape(-1))

            if self.c_size and expand_c:
                c0 = c_old[s].view(O, -1)
                Ct = torch.zeros(O, c0.size(1), T, dtype=self.dtype, device=self.device); Ct[:,:,0] = c0
                c_new.append(Ct.reshape(-1))
            else:
                c_new.append(c_old[s])

        self.a_pieces_fixed, self.b_pieces_fixed, self.c_pieces_fixed, self.K_pieces_fixed = a_new, b_new, c_new, K_new

        self.a_size *= T; self.b_size *= T; self.K_size *= T
        if expand_c and self.c_size: self.c_size *= T

        O = self.Nout_size
        self.Na, self.Nb, self.Nc, self.NK = self.a_size//O, self.b_size//O, self.c_size//O, self.K_size//O
        self.Psm = self.Na + self.Nb + self.Nc + self.NK
        self.size_per_segment = O * self.Psm

        # --- keep offsets and parameters in sync (you already do this) ---
        self.offsets = {}
        p = 0
        na = sum(t.numel() for t in self.a_pieces_fixed); self.offsets['a_fit'] = (p, p+na); p += na
        nb = sum(t.numel() for t in self.b_pieces_fixed); self.offsets['b_fit'] = (p, p+nb); p += nb
        nc = sum(t.numel() for t in self.c_pieces_fixed); self.offsets['c_fit'] = (p, p+nc); p += nc
        nk = sum(t.numel() for t in self.K_pieces_fixed); self.offsets['K_fit'] = (p, p+nk)

        # --- recompute per-segment packing meta-data -------------
        a_size = self.a_size
        b_size = self.b_size
        c_size = self.c_size
        K_size = self.K_size
        a_start = 0
        b_start = a_start + a_size
        c_start = b_start + b_size
        K_start = c_start + c_size

        self.seg_sub_starts = {'a': a_start, 'b': b_start, 'c': c_start, 'K': K_start}
        self.seg_sub_sizes  = {'a': a_size,  'b': b_size,  'c': c_size,  'K': K_size}
        self.seg_size       = a_size + b_size + c_size + K_size   # <- critical

        # re-expose nn.Parameters and rebuild global maps
        self._register_all_segments_as_parameters()
        all_segments = torch.arange(self.num_segments, device=self.device)
        self.build_global_map_for_all_segments(all_segments, all_segments.numel())

        # refresh pristine seeds
        self._seed_a = [p.clone() for p in self.a_pieces_fixed]
        self._seed_b = [p.clone() for p in self.b_pieces_fixed]
        self._seed_c = [p.clone() for p in self.c_pieces_fixed]
        self._seed_K = [p.clone() for p in self.K_pieces_fixed]
