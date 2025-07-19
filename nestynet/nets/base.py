import torch, math
from typing import Dict, Optional
import nestynet
from itertools import chain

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
        use_WN      = False,
        use_WNs     = False,
        # put future switches here once and forget about them elsewhere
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

        # Define the sizes of the model parameters per segment, and initialize them
        if self.K_Hermitian:
            self.a_size = Nout_size * 1
            self.b_size = Nout_size * Nx_size
            self.c_size = 0
            self.K_size = Nout_size * Nx_size * (Nx_size + 1) // 2  # Number of independent elements in the Hermitian K matrix
            
            # Initialize in a way that's appropriate for a GMM
            self.a_pieces_fixed = [
                torch.ones(self.a_size, dtype=self.dtype) + torch.randn(self.Nout_size, self.a_size, dtype=self.dtype) * self.model_scale
                for _ in range(self.num_segments)
            ]

            self.b_pieces_fixed = [
                torch.randn(self.b_size, dtype=self.dtype)
                for _ in range(self.num_segments)
            ]

            self.c_pieces_fixed = [
                torch.randn(self.c_size, dtype=self.dtype)
                for _ in range(self.num_segments)
            ]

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
            segment_scales = torch.tensor([decay_rate**i for i in range(self.num_segments)])                    # scaling factors for each segment
            normalization_factor = torch.sum(segment_scales) / self.num_segments
            segment_scales = segment_scales / normalization_factor

            self.a_pieces_fixed = [
                torch.randn(self.a_size, dtype=self.dtype) * segment_scales[i] / self.model_scale
                for i in range(self.num_segments)
            ]

            self.b_pieces_fixed = [
                torch.randn(self.b_size, dtype=self.dtype) * (self.model_scale**2)
                for _ in range(self.num_segments)
            ]

            log_g0 = math.log(model_scale)
            self.c_pieces_fixed = [
                torch.empty(self.c_size, dtype=self.dtype).normal_(log_g0, model_scale)
                for _ in range(self.num_segments)
            ]

            self.K_pieces_fixed = [
                torch.randn(self.K_size, dtype=self.dtype) * self.model_scale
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

    def set_fitting_parameters(self, a_fit_indices, b_fit_indices, c_fit_indices, K_fit_indices):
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

    def update_model_parameters(self, p):
        pointer = 0
        with torch.no_grad():
            # Update a_pieces_fixed
            for a_piece_fixed in self.a_pieces_fixed:
                num_a_fixed = a_piece_fixed.numel()
                a_fixed_slice = p[pointer:pointer + num_a_fixed].reshape_as(a_piece_fixed)
                a_piece_fixed.copy_(a_fixed_slice)
                pointer += num_a_fixed

            # Update b_pieces_fixed
            for b_piece_fixed in self.b_pieces_fixed:
                num_b_fixed = b_piece_fixed.numel()
                b_fixed_slice = p[pointer:pointer + num_b_fixed].reshape_as(b_piece_fixed)
                b_piece_fixed.copy_(b_fixed_slice)
                pointer += num_b_fixed

            # Update c_pieces_fixed
            for c_piece_fixed in self.c_pieces_fixed:
                num_c_fixed = c_piece_fixed.numel()
                c_fixed_slice = p[pointer:pointer + num_c_fixed].reshape_as(c_piece_fixed)
                c_piece_fixed.copy_(c_fixed_slice)
                pointer += num_c_fixed

            # Update K_pieces_fixed
            for K_piece_fixed in self.K_pieces_fixed:
                num_K_fixed = K_piece_fixed.numel()
                K_fixed_slice = p[pointer:pointer + num_K_fixed].reshape_as(K_piece_fixed)
                K_piece_fixed.copy_(K_fixed_slice)
                pointer += num_K_fixed

    def build_global_map_for_all_segments(self, all_segments, segment_block_size):
        Nx, Nout, Psm, size_per_segment = self.Nx_size, self.Nout_size, self.Psm, self.size_per_segment
        Ns_global = len(all_segments)         # number of “shuffled” segments in total
        Na, Nb, Nc, NK = self.Na, self.Nb, self.Nc, self.NK
        total_size       = Ns_global * size_per_segment

        # allocate the two lookup tables
        self.all_global_map      = torch.empty(total_size, dtype=torch.long, device=self.device)
        self.all_global_map_SOTP = torch.empty_like(self.all_global_map)
        self.all_dimension_map   = torch.empty_like(self.all_global_map)

        # ------------------------------------------------------------------
        # fill both permutations in one pass over the segments
        # ------------------------------------------------------------------
        offset_i = 0                                 # where this block starts
        for block_start in range(0, Ns_global, segment_block_size):

            block_end      = min(block_start + segment_block_size, Ns_global)
            block_segments = all_segments[block_start:block_end]
            block_size     = len(block_segments)

            # ----------------------------------------------------------------
            # OSTP **O-major** layout (what SegmentedAdaptor and SequentialAdaptor need)
            # ----------------------------------------------------------------
            for d in range(Nout):                               # O
                d_offset = offset_i + d * block_size * Psm      # O-tile start
                for s_local, s_global in enumerate(block_segments):  # S

                    base_i = d_offset + s_local * Psm           # start of (d,s)

                    # ---- a-block ------------------------------------------
                    for j in range(Na):
                        i = base_i + j
                        k = s_global*(Nout*Na) + d*Na + j
                        self.all_global_map[i] = k
                        self.all_dimension_map[i] = d

                    # ---- b-block ------------------------------------------
                    for j in range(Nb):
                        i = base_i + Na + j
                        k = s_global*(Nout*Nb) + d*Nb + j + Ns_global*Nout*Na
                        self.all_global_map[i] = k
                        self.all_dimension_map[i] = d

                    # ---- c-block ------------------------------------------
                    for j in range(Nc):
                        i = base_i + Na + Nb + j
                        k = s_global*(Nout*Nc) + d*Nc + j + Ns_global*Nout*(Na+Nb)
                        self.all_global_map[i] = k
                        self.all_dimension_map[i] = d

                    # ---- K-block ------------------------------------------
                    for j in range(NK):
                        i = base_i + Na + Nb + Nc + j
                        k = s_global*(Nout*NK) + d*NK + j + Ns_global*Nout*(Na+Nb+Nc)
                        self.all_global_map[i] = k
                        self.all_dimension_map[i] = d

            # advance to the next group of segments
            offset_i += block_size * size_per_segment

    def block_indices_for_segments(self, seg, end, segments):
        """
        Build  analytic_to_global_map  directly in O-S-T-P (OSTP) order
        for an arbitrary *subset* (and permutation) of segments.

        Returns
        -------
        a_fit_indices, b_fit_indices, K_fit_indices
        global_map        : torch.LongTensor (N_local,)
        analytic_to_global_map : torch.LongTensor          # OSTP
        dimension_map     : torch.LongTensor (N_local,)
        """
        # local_start = seg * self.size_per_segment
        # local_end   = end * self.size_per_segment
        # global_map  = self.all_global_map[local_start:local_end]
        # ------------------------------------------------------------------
        # global_map that follows the *exact same OSTP order* as `segments`
        # ------------------------------------------------------------------
        gm_parts = []
        for s in segments:                                   # keep order!
            start = s * self.size_per_segment
            stop  = start + self.size_per_segment
            gm_parts.append(self.all_global_map[start:stop]) # OSTP chunk
        global_map = torch.cat(gm_parts)                     # (Ns·O·Psm,)

        a_fit_indices_list, b_fit_indices_list, c_fit_indices_list, K_fit_indices_list = [], [], [], []
        # Build global indices and fitting indices for each group.
        for s in segments:
            a_fit_indices_list.extend(list(range(s*self.a_size, (s+1)*self.a_size)))
            b_fit_indices_list.extend(list(range(s*self.b_size, (s+1)*self.b_size)))
            c_fit_indices_list.extend(list(range(s*self.c_size, (s+1)*self.c_size)))
            K_fit_indices_list.extend(list(range(s*self.K_size, (s+1)*self.K_size)))

        a_fit_indices = torch.tensor(a_fit_indices_list, dtype=torch.long) if a_fit_indices_list else None
        b_fit_indices = torch.tensor(b_fit_indices_list, dtype=torch.long) if b_fit_indices_list else None
        c_fit_indices = torch.tensor(c_fit_indices_list, dtype=torch.long) if c_fit_indices_list else None
        K_fit_indices = torch.tensor(K_fit_indices_list, dtype=torch.long) if K_fit_indices_list else None


        # Calculate the inverse map for the block of segments

        Nx, Psm = self.Nx_size,  self.Psm
        Nout = self.Nout_size
        Ns_local = len(segments)
        Ns_global = self.num_segments
        Na, Nb, Nc, NK = self.Na, self.Nb, self.Nc, self.NK

        N_local = Ns_local * Nout * Psm           # total parameters we touch

        # ------------------------------------------------------------------
        # build the *OSTP* analytic -> global map
        # ------------------------------------------------------------------
        analytic_to_global_map = torch.empty(N_local, dtype=torch.long, device=global_map.device)
        dimension_map          = torch.empty(N_local, dtype=torch.long, device=global_map.device)

        for d in range(Nout):                                 # O-loop outermost
            for s_local, s_global in enumerate(segments):     # S in *given* order

                base_i = (d * Ns_local + s_local) * Psm       # start of (O,S) tile

                # ---- a-block -------------------------------------------
                for j in range(Na):
                    i = base_i + j
                    k =  s_global*(Nout*Na) + d*Na + j
                    analytic_to_global_map[i] = k
                    dimension_map[i]     = d

                # ---- b-block -------------------------------------------
                for j in range(Nb):
                    i = base_i + Na + j
                    k = s_global*(Nout*Nb) + d*Nb + j + Ns_global*Nout*Na
                    analytic_to_global_map[i] = k
                    dimension_map[i]     = d

                # ---- c-block -------------------------------------------
                for j in range(Nc):
                    i = base_i + Na + Nb + j
                    k = s_global*(Nout*Nc) + d*Nc + j + Ns_global*Nout*(Na+Nb)
                    analytic_to_global_map[i] = k
                    dimension_map[i]     = d

                # ---- K-block -------------------------------------------
                for j in range(NK):
                    i = base_i + Na + Nb + Nc + j
                    k = s_global*(Nout*NK) + d*NK + j + Ns_global*Nout*(Na+Nb+Nc)
                    analytic_to_global_map[i] = k
                    dimension_map[i]     = d

        return a_fit_indices, b_fit_indices, c_fit_indices, K_fit_indices, global_map, analytic_to_global_map, dimension_map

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

    def set_active_segments(self, active_indices):
        # Set the indices of the segments considered active for fitting.
        """
        Args:
            active_indices (torch.Tensor or list/tuple/set of ints or None):
                A tensor or collection containing the integer indices of the segments
                to activate. If None, all segments are activated.
        """
        prev_active = getattr(self, "_active_segment_indices",
                            torch.empty(0, dtype=torch.long,
                                        device=self.device))

        # ‑‑ normalise ---------------------------------------------------------
        if active_indices is None:
            active_indices = torch.arange(self.num_segments,
                                        device=self.device)

        if not isinstance(active_indices, torch.Tensor):
            active_indices = torch.as_tensor(list(active_indices),
                                            dtype=torch.long,
                                            device=self.device)

        active_indices = torch.unique(
            active_indices.clamp(0, self.num_segments - 1))

        self._active_segment_indices = active_indices

        # ‑‑ bookkeeping ------------------------------------------------------
        newly_active  = active_indices
        first_time    = torch.isin(newly_active, prev_active, invert=True)

        self._ever_active[newly_active] = True

        never_active  = torch.nonzero(~self._ever_active).flatten()

        # ‑‑ touch the parameters --------------------------------------------
        self._zero_segments(never_active)                    # wipe only *never* used
        self._restore_segments(newly_active[first_time])     # seed first‑timers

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

                # cosine between every output pair in this (seg_i , seg_j) block
                cos_block = (vecs_i @ vecs_j.T) / (norms_i[:, None] * norms_j[None, :])

                for o_i in range(self.Nout_size):
                    for o_j in range(self.Nout_size):
                        if s_i == s_j and o_j <= o_i:
                            continue                    # avoid self + duplicates
                        cos_ij = cos_block[o_i, o_j].item()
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
                    print(f"  seg {d['seg_i']:>2}, out {d['out_i']}  ↔ "
                        f"seg {d['seg_j']:>2}, out {d['out_j']}  "
                        f"|cos|={abs(d['cos']):.4f}  "
                        f"{'+' if d['cos']>=0 else '-'}")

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
        K_seg = K_pieces[seg_idx].view(O, W, Nx)

        for o in range(O):
            v_o = v[o]
            for w in range(W):
                k = K_seg[o, w]
                v_o -= (v_o @ k) / (k @ k + eps) * k
            if v_o.norm() < eps:
                v_o.normal_(0, 1)
            K_seg[o, 0] = v_o / v_o.norm() * scale      # replace first basis

        # fresh a / b guesses
        a_new = torch.zeros(O * W, dtype=dtype, device=device)
        a_new.normal_(0, 0.01)
        a_new[:O] += 0.1 * residual_batch.std(0).to(dtype)
        proj = x_batch @ K_seg[:, 0].T                   # (B,O)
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

        # get global_map indices for this segment
        _, _, _, _, idx, *_ = self.block_indices_for_segments(
            seg_idx, seg_idx + 1, segments=torch.tensor([seg_idx], device=self.device))

        # concatenate in OSTP order (a, b, c, K)
        val = torch.cat([a_new.flatten(), b_new.flatten(), c_new.flatten(), K_seg.reshape(-1)])

        # record attempt
        tries.append(iter_now)
        self._reseed_log[seg_idx] = tries

        return idx, val                          # tell caller what to poke

    def get_internal_weights(self):
        """
        Returns the three lists that *live inside the module*.
        They are the tensors your forward() reads and writes.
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
