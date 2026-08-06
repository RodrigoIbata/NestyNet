# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

"""
Learnable outer function adaptor for handling singularities in neural network derivatives.

This module provides OuterFunctionAdaptor, which wraps any LAProvider with a learnable
outer transformation g(·) expressed as a weighted combination of basis functions.
This helps neural networks handle functions with singular derivatives by learning
appropriate output reparameterizations.

Example:
    For f(x) = √r where r has singular 2nd derivatives ∝ r⁻³, the wrapper can learn:
    - Inner network: h(x) = r² (smooth derivatives)
    - Outer function: g(y) ≈ √y
    - Result: f(x) = g(h(x)) with better-conditioned derivatives
"""


import torch

from nestynet.adaptors._protocols import LAProvider


class OuterFunctionAdaptor(torch.nn.Module, LAProvider):
    """
    Wraps an LAProvider with a learnable outer function.

    The composite model is: f(x; θ) = g(h(x; θ_inner); θ_outer)

    where:
    - h = inner_adaptor(x) is any LAProvider
    - g(y) = Σᵢ wᵢ·φᵢ(y) is a weighted sum of basis functions
    - θ = [θ_inner | θ_outer] in OSTP order

    The outer function automatically discovers helpful transformations (e.g., √y, y², atan(y))
    that improve derivative conditioning.

    Parameters are exposed in OSTP order: inner parameters first, then outer weights.
    All analytic derivatives (jvp, vjp, jacobian) use the chain rule with residual semantics.

    Attributes:
        inner: Inner LAProvider adaptor
        weights: nn.Parameter of shape (n_basis,) - learnable basis coefficients
        basis_functions: List of (name, φ, φ') tuples for basis functions
        P_inner: Number of inner parameters
        P_outer: Number of outer parameters (= n_basis)
        P: Total parameters (P_inner + P_outer)
    """

    def __init__(
        self,
        inner: LAProvider,
        basis_set: str = 'standard',
        init_identity: bool = True,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ):
        """
        Initialize OuterFunctionAdaptor.

        Args:
            inner: Inner adaptor (SegmentedAdaptor, DualSegmentedAdaptor, etc.)
            basis_set: Which basis functions to include:
                - 'minimal': {identity, square, sqrt} (3 functions)
                - 'standard': Full set of 12 interpretable functions (default)
                - 'full': Extended set (currently same as standard)
            init_identity: If True, initialize weights to produce identity transform
                          (weights[identity] = 1.0, others = 0). Otherwise small random.
            dtype: Data type for weights (default: torch.float64)
            device: Device for weights (default: inherit from inner)
        """
        super().__init__()

        # Keep raw reference to inner adaptor (for _Composite.parameters())
        object.__setattr__(self, '_inner_raw', inner)

        # Wrap inner adaptor to prevent its base models from being discovered
        # The wrapper blocks base_models() and doesn't expose any LAProvider attributes
        class _HiddenAdaptor(torch.nn.Module):
            """Wrapper that hides inner adaptor's base models from discovery."""
            def __init__(self, inner_adaptor):
                super().__init__()
                # Store without registration to prevent discovery
                object.__setattr__(self, '_inner', inner_adaptor)

            def forward(self, *args, **kwargs):
                """Forward pass delegates to inner adaptor."""
                return self._inner(*args, **kwargs)

            def base_models(self):
                """Return empty list to prevent discovery of inner base models."""
                return []

            def requests_primary(self, bm):
                """Never request primary ownership."""
                return False

            # Explicitly delegate ONLY the methods we need, not all attributes
            # This prevents walker from finding inner adaptors through attribute access

            def parameters(self, recurse=True):
                return self._inner.parameters(recurse=recurse)

            def num_parameters(self):
                return self._inner.num_parameters() if hasattr(self._inner, 'num_parameters') else sum(p.numel() for p in self._inner.parameters())

            def build_cache(self, *args, **kwargs):
                return self._inner.build_cache(*args, **kwargs)

            def residuals(self, *args, **kwargs):
                return self._inner.residuals(*args, **kwargs)

            def jvp(self, *args, **kwargs):
                return self._inner.jvp(*args, **kwargs)

            def vjp(self, *args, **kwargs):
                return self._inner.vjp(*args, **kwargs)

            def jacobian(self, *args, **kwargs):
                return self._inner.jacobian(*args, **kwargs)

            def diag(self, *args, **kwargs):
                return self._inner.diag(*args, **kwargs)

            def dense(self, *args, **kwargs):
                return self._inner.dense(*args, **kwargs)

            def blocks(self, *args, **kwargs):
                return self._inner.blocks(*args, **kwargs)

            def pre_block(self, *args, **kwargs):
                if hasattr(self._inner, 'pre_block'):
                    return self._inner.pre_block(*args, **kwargs)

            @property
            def O(self):
                return getattr(self._inner, 'O', 1)

            @property
            def device(self):
                try:
                    return next(self._inner.parameters()).device
                except StopIteration:
                    return torch.device('cpu')

        # Use the hidden wrapper
        object.__setattr__(self, '_inner_adaptor', _HiddenAdaptor(inner))

        # Set device and dtype
        if device is None:
            device = next(inner.parameters()).device if hasattr(inner, 'parameters') else torch.device('cpu')
        if dtype is None:
            dtype = torch.float64

        self._device = device
        self._dtype = dtype

        # Build basis function library
        self.basis_functions = self._build_basis_functions(basis_set)
        n_basis = len(self.basis_functions)

        # Learnable weights for basis functions
        self.weights = torch.nn.Parameter(torch.zeros(n_basis, dtype=dtype, device=device))

        # Initialize weights
        self._initialize_weights(init_identity)

        # Parameter counts
        self.P_inner = inner.num_parameters() if hasattr(inner, 'num_parameters') else sum(p.numel() for p in inner.parameters())
        self.P_outer = n_basis
        self.P = self.P_inner + self.P_outer

        # Output dimension (must be 1 for outer function to make sense)
        self.O = getattr(inner, 'O', 1)
        if self.O != 1:
            raise ValueError(f"OuterFunctionAdaptor requires scalar output adaptor (O=1), got O={self.O}")

        # Create composite base model that represents combined parameter structure
        # (similar to DualSegmentedAdaptor's _Composite)
        # Store as _base_model since base_model is a property
        self._base_model = self._create_composite_base_model()

        # Block state for next cache build
        self._next_cache_kind = 'inner'  # 'inner' | 'outer' | 'mixed'

    def parameters(self, recurse: bool = True):
        """
        Yield all parameters: inner adaptor parameters + outer weights.

        Since _inner_adaptor is not registered as a submodule (object.__setattr__),
        we need to explicitly yield its parameters here.
        """
        # Yield inner adaptor parameters
        if hasattr(self._inner_adaptor, 'parameters'):
            yield from self._inner_adaptor.parameters(recurse=recurse)

        # Yield outer weights (automatically registered as nn.Parameter)
        yield self.weights

    def _create_composite_base_model(self):
        """
        Create a virtual base model representing the combined parameter structure.

        This is similar to DualSegmentedAdaptor's _Composite class.
        The composite reports combined parameters from inner + outer weights.
        """
        class _Composite:
            """Virtual base model for registry purposes."""

            def __init__(self, outer_adaptor):
                self._outer = outer_adaptor

                # Get parameter counts WITHOUT storing reference to inner base model
                # (storing the reference would allow provider walker to discover it)
                # The hidden wrapper intentionally does not expose base_model; use the raw inner.
                inner_bm = getattr(outer_adaptor._inner_raw, 'base_model', None)

                if inner_bm is not None:
                    self.Na = int(getattr(inner_bm, 'Na', 0))
                    self.Nb = int(getattr(inner_bm, 'Nb', 0))
                    self.Nc = int(getattr(inner_bm, 'Nc', 0))
                    self.NK = int(getattr(inner_bm, 'NK', 0))
                    # Add outer weights as "extra" parameters (like NK)
                    self.NK += outer_adaptor.P_outer
                else:
                    # Inner doesn't have a base model - just report total as NK
                    self.Na = 0
                    self.Nb = 0
                    self.Nc = 0
                    self.NK = outer_adaptor.P_inner + outer_adaptor.P_outer

                # Don't keep reference to inner_bm - just extract counts
                del inner_bm  # Explicitly delete to avoid accidental discovery

                self.Psm = self.Na + self.Nb + self.Nc + self.NK
                self.Nout_size = outer_adaptor.O

            @property
            def device(self):
                """Return device without exposing parameters."""
                return self._outer._device

            def parameters(self):
                """
                Yield parameters in TSOP order for param_packs.

                Yields inner base_model parameters (TSOP ordering) + outer weights.
                This avoids iterator exhaustion issues and provides correct TSOP ordering.
                """
                # Get raw inner adaptor (not the wrapper)
                inner = self._outer._inner_raw

                # Yield inner base model parameters (TSOP ordering)
                if hasattr(inner, "base_model") and hasattr(inner.base_model, "parameters"):
                    yield from inner.base_model.parameters()
                else:
                    # Fallback if no base_model
                    yield from inner.parameters()

                # Yield outer weights (our new parameters)
                yield self._outer.weights

            def get_parameters(self):
                outer = self._outer
                inner = outer._inner_raw
                bm_inner = getattr(inner, "base_model", None)
                if bm_inner is not None and hasattr(bm_inner, "get_parameters"):
                    a, b, c, K = bm_inner.get_parameters()
                elif hasattr(inner, "get_parameters"):
                    a, b, c, K = inner.get_parameters()
                else:
                    return [], [], [], [
                        torch.nn.utils.parameters_to_vector(inner.parameters()).detach(),
                        outer.weights.detach(),
                    ]
                K = list(K) if K is not None else []
                K.append(outer.weights)
                return a, b, c, K

            def build_global_map_for_all_segments(self, seg_all, block_size):
                # Composite OSTP->TSOP mapping = (inner mapping) + identity for outer weights.
                outer = self._outer
                inner = outer._inner_raw
                bm_inner = getattr(inner, "base_model", None)
                inner_map = None
                if bm_inner is not None and hasattr(bm_inner, "build_global_map_for_all_segments"):
                    bm_inner.build_global_map_for_all_segments(seg_all, block_size)
                    inner_map = getattr(bm_inner, "all_global_map", None)
                if inner_map is None:
                    inner_map = torch.arange(outer.P_inner, device=outer._device, dtype=torch.long)
                else:
                    inner_map = inner_map.to(device=outer._device, dtype=torch.long)
                outer_map = torch.arange(
                    outer.P_inner,
                    outer.P_inner + outer.P_outer,
                    device=outer._device,
                    dtype=torch.long,
                )
                self.all_global_map = torch.cat([inner_map, outer_map], dim=0)

            def update_model_parameters(self, p_tsop: torch.Tensor) -> None:
                # This makes OuterFunctionAdaptor a param_refresh leaf and keeps inner fixed pieces synced.
                outer = self._outer
                if p_tsop.dim() != 1:
                    p_tsop = p_tsop.reshape(-1)
                P_out = int(outer.P_outer)
                P_in = int(p_tsop.numel() - P_out)
                if P_in < 0:
                    raise ValueError(f"update_model_parameters: bad sizes (got {p_tsop.numel()} total, P_out={P_out})")
                p_in = p_tsop[:P_in]
                p_out = p_tsop[P_in:P_in + P_out]

                inner = outer._inner_raw
                bm_inner = getattr(inner, "base_model", None)
                if bm_inner is not None and hasattr(bm_inner, "update_model_parameters"):
                    bm_inner.update_model_parameters(p_in)
                elif hasattr(inner, "update_model_parameters"):
                    inner.update_model_parameters(p_in)
                else:
                    torch.nn.utils.vector_to_parameters(p_in, list(inner.parameters()))

                with torch.no_grad():
                    outer.weights.copy_(p_out.to(dtype=outer.weights.dtype, device=outer.weights.device))

            def load_full_parameters_tsop_(self, p_tsop: torch.Tensor) -> None:
                outer = self._outer
                p_tsop = p_tsop.reshape(-1)
                P_out = int(outer.P_outer)
                if p_tsop.numel() < P_out:
                    raise ValueError(
                        f"load_full_parameters_tsop_: bad sizes "
                        f"(got {p_tsop.numel()} total, P_out={P_out})"
                    )
                p_in = p_tsop[:-P_out] if P_out else p_tsop
                p_out = p_tsop[-P_out:] if P_out else p_tsop[:0]

                inner = self._outer._inner_raw
                bm_inner = getattr(inner, "base_model", None)
                owner = bm_inner if bm_inner is not None else inner
                load_full = getattr(owner, "load_full_parameters_tsop_", None)
                if callable(load_full):
                    load_full(p_in)
                elif hasattr(owner, "update_model_parameters"):
                    owner.update_model_parameters(p_in)
                    commit_fixed = getattr(owner, "commit_fixed_parameters_to_fit_", None)
                    if callable(commit_fixed):
                        commit_fixed()
                else:
                    torch.nn.utils.vector_to_parameters(p_in, list(inner.parameters()))

                with torch.no_grad():
                    outer.weights.copy_(p_out.to(dtype=outer.weights.dtype, device=outer.weights.device))

            def commit_fixed_parameters_to_fit_(self) -> None:
                inner = self._outer._inner_raw
                bm_inner = getattr(inner, "base_model", None)
                owner = bm_inner if bm_inner is not None else inner
                commit_fixed = getattr(owner, "commit_fixed_parameters_to_fit_", None)
                if callable(commit_fixed):
                    commit_fixed()

            def commit_fit_parameters_to_fixed_(self) -> None:
                inner = self._outer._inner_raw
                bm_inner = getattr(inner, "base_model", None)
                owner = bm_inner if bm_inner is not None else inner
                commit_fit = getattr(owner, "commit_fit_parameters_to_fixed_", None)
                if callable(commit_fit):
                    commit_fit()

            def _refresh_parameters_from_fixed(self) -> None:
                """Compatibility alias for fixed-to-fit synchronization."""
                self.commit_fixed_parameters_to_fit_()

            @property
            def num_segments(self) -> int:
                inner = self._outer._inner_raw
                bm = getattr(inner, "base_model", None)
                if bm is not None and hasattr(bm, "num_segments"):
                    return int(bm.num_segments)
                return 1

            @property
            def size_per_segment(self) -> int:
                inner = self._outer._inner_raw
                bm = getattr(inner, "base_model", None)
                if bm is not None and hasattr(bm, "size_per_segment"):
                    return int(bm.size_per_segment)
                # Fallback: treat as one “segment”
                return int(sum(p.numel() for p in self.parameters()))

            def named_parameters(self, prefix: str = "", recurse: bool = True):
                inner = self._outer._inner_raw
                bm = getattr(inner, "base_model", None)

                # Inner parameters (TSOP ordering as exposed by inner base_model)
                if bm is not None and hasattr(bm, "named_parameters"):
                    try:
                        yield from bm.named_parameters(prefix=prefix + "inner.", recurse=recurse)
                    except TypeError:
                        for n, p in bm.named_parameters():
                            yield prefix + "inner." + n, p
                else:
                    try:
                        yield from inner.named_parameters(prefix=prefix + "inner.", recurse=recurse)
                    except TypeError:
                        for n, p in inner.named_parameters():
                            yield prefix + "inner." + n, p

                # Outer weights
                yield prefix + "outer.weights", self._outer.weights

        return _Composite(self)

    def _build_basis_functions(self, basis_set: str) -> list:
        """
        Build basis function library.

        Each basis function is a tuple: (name, φ, φ')
        where φ is the forward function and φ' is its derivative.

        Args:
            basis_set: 'minimal', 'standard', or 'full'

        Returns:
            List of (name, forward_fn, derivative_fn) tuples
        """
        eps_div = 1e-6   # epsilon for division safety (log, inv)
        eps_sqrt = 1e-10  # epsilon for sqrt safety

        # Define all available basis functions
        all_bases = [
            ('identity',
             lambda y: y,
             lambda y: torch.ones_like(y)),

            ('square',
             lambda y: y**2,
             lambda y: 2*y),

            ('cube',
             lambda y: y**3,
             lambda y: 3*y**2),

            ('sqrt',
             lambda y: torch.sqrt(torch.abs(y) + eps_sqrt),
             lambda y: torch.sign(y) / (2 * torch.sqrt(torch.abs(y) + eps_sqrt) + eps_sqrt)),

            ('exp',
             lambda y: torch.exp(torch.clamp(y, -10, 10)),
             lambda y: torch.exp(torch.clamp(y, -10, 10)) * ((y > -10) & (y < 10)).to(y.dtype)),

            ('log',
             lambda y: torch.log(torch.abs(y) + eps_div),
             lambda y: torch.sign(y) / (torch.abs(y) + eps_div)),

            ('inv',
             lambda y: 1.0 / (torch.abs(y) + eps_div),
             lambda y: -torch.sign(y) / ((torch.abs(y) + eps_div)**2)),

            ('tanh',
             lambda y: torch.tanh(y),
             lambda y: 1.0 - torch.tanh(y)**2),

            ('sigmoid',
             lambda y: torch.sigmoid(y),
             lambda y: torch.sigmoid(y) * (1 - torch.sigmoid(y))),

            ('sin',
             lambda y: torch.sin(y),
             lambda y: torch.cos(y)),

            ('cos',
             lambda y: torch.cos(y),
             lambda y: -torch.sin(y)),

            ('atan',
             lambda y: torch.atan(y),
             lambda y: 1.0 / (1 + y**2)),
        ]

        # Select subset based on basis_set
        if basis_set == 'minimal':
            selected = [b for b in all_bases if b[0] in ['identity', 'square', 'sqrt']]
        elif basis_set in ['standard', 'full']:
            selected = all_bases
        else:
            raise ValueError(f"Unknown basis_set: {basis_set}. Use 'minimal', 'standard', or 'full'.")

        return selected

    def _initialize_weights(self, init_identity: bool):
        """
        Initialize weights to produce identity or small random transformation.

        Args:
            init_identity: If True, set weights[identity]=1.0, others=0 (identity transform)
        """
        with torch.no_grad():
            if init_identity:
                # Find 'identity' basis function index
                identity_idx = next((i for i, (name, _, _) in enumerate(self.basis_functions)
                                    if name == 'identity'), 0)

                self.weights.zero_()
                self.weights[identity_idx] = 1.0
            else:
                # Small random initialization
                self.weights.normal_(0, 0.01)

    def _row_weights_from_cache(self, cache, *, B: int, O: int, device, dtype):
        """Return row weights shaped as (B, O), or None when unweighted."""
        w = cache.get('sample_weights', None) if isinstance(cache, dict) else None
        if not torch.is_tensor(w):
            if isinstance(cache, dict) and ('row_weight_scalar' in cache):
                return None
            sig = cache.get('y_sigma', None) if isinstance(cache, dict) else None
            if torch.is_tensor(sig):
                s = sig
                if s.ndim >= 3:
                    s = torch.sqrt((s * s).mean(dim=tuple(range(2, s.ndim))))
                eps = torch.finfo(s.dtype).eps
                w = 1.0 / (s.clamp_min(eps) ** 2)
        if not torch.is_tensor(w):
            return None

        w = w.to(device=device, dtype=dtype)
        if w.ndim == 0:
            return w.reshape(1, 1).expand(B, O)
        if w.ndim == 1:
            if w.numel() == B:
                return w.reshape(B, 1).expand(B, O)
            if w.numel() == O:
                return w.reshape(1, O).expand(B, O)
            if w.numel() == B * O:
                return w.reshape(B, O)
        if w.ndim > 2:
            w = w.reshape(B, -1)
        if w.shape == (B, O):
            return w
        if w.ndim >= 2 and w.shape[0] == B and w.shape[1] == 1:
            return w.expand(B, O)
        if w.numel() == B * O:
            return w.reshape(B, O)
        raise RuntimeError(
            f"Unexpected sample_weights shape {tuple(w.shape)} for OuterFunctionAdaptor rows {(B, O)}"
        )

    @staticmethod
    def _as_bop_jacobian(J: torch.Tensor) -> torch.Tensor:
        if J.ndim == 2:
            return J.unsqueeze(1)
        if J.ndim == 3:
            return J
        raise RuntimeError(f"Unexpected Jacobian shape {tuple(J.shape)}")

    @staticmethod
    def _weighted_gram_and_diag(J: torch.Tensor, row_weight: torch.Tensor | None):
        J_flat = J.reshape(-1, J.shape[-1])
        if row_weight is not None:
            w_flat = row_weight.reshape(-1)
            H = torch.einsum('r,rp,rq->pq', w_flat, J_flat, J_flat)
            D = torch.einsum('r,rp->p', w_flat, J_flat * J_flat)
        else:
            H = J_flat.T @ J_flat
            D = (J_flat * J_flat).sum(dim=0)
        return H.contiguous(), D.contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: g(h(x)) where h = inner(x), g = weighted basis sum.

        Args:
            x: Input tensor (B, Nx)

        Returns:
            Output tensor (B, 1)
        """
        # Get inner network output
        h = self._inner_adaptor(x)  # (B, 1)

        # Apply weighted combination of basis functions
        result = torch.zeros_like(h)
        for i, (name, phi, _) in enumerate(self.basis_functions):
            result = result + self.weights[i] * phi(h)

        return result

    def build_cache(self, data, **kw) -> dict:
        """
        Build cache with inner cache plus precomputed basis function values.

        Args:
            data: Tuple (x, y) or (x, y, y_sigma)
            **kw: Additional keyword arguments for inner.build_cache()

        Returns:
            Nested cache dict with:
                - 'inner': Inner adaptor's cache
                - 'x', 'y': Input and target data
                - 'h': Intermediate result h = inner(x)
                - 'g': Final output g(h)
                - 'phi_values': List of φᵢ(h) for each basis function
                - 'dphi_values': List of φ'ᵢ(h) for each basis function
        """
        # Unpack data
        if isinstance(data, (tuple, list)):
            if len(data) == 2:
                x, y = data
                y_sigma = None
            elif len(data) == 3:
                x, y, y_sigma = data
            else:
                raise ValueError("data must be (x, y) or (x, y, y_sigma)")
        else:
            raise TypeError("data must be tuple or list")

        # Build inner cache
        inner_cache = self._inner_adaptor.build_cache(data, **kw)

        # Get intermediate value h from inner cache (it was computed during build_cache)
        # Most adaptors store the forward result in cache, but we can also recompute
        # to ensure consistency with current parameters
        h = self._inner_adaptor(x)  # (B, 1)

        # Evaluate all basis functions and their derivatives at h
        phi_values = []
        dphi_values = []
        for name, phi, dphi in self.basis_functions:
            phi_values.append(phi(h))
            dphi_values.append(dphi(h))

        # Compute final output g(h)
        g = sum(self.weights[i] * phi_values[i] for i in range(len(self.basis_functions)))

        # Build composite cache - START with inner cache and add our keys
        # This avoids nesting issues where cache gets replaced
        cache = dict(inner_cache)  # Copy inner cache keys

        # Stamp the cache with block kind (for block-aware jvp/vjp/jacobian)
        kind = getattr(self, '_next_cache_kind', 'inner')
        cache['_ofa_kind'] = kind

        # Add outer function specific keys (use prefixes to avoid conflicts)
        cache.update({
            'outer_h': h,
            'outer_g': g,
            'phi_values': phi_values,
            'dphi_values': dphi_values,
            'y_hat': g,      # eval_batch will use this if present
            'f_outer': g,    # keep inner 'f' intact
        })

        # For outer block: report correct local parameter count
        if kind == 'outer':
            cache['SegmentedModel'] = True
            cache['S'] = 1
            cache['Pseg'] = self.P_outer
            cache['O'] = 1

        return cache

    def residuals(self, cache, data=None, *, track_grad=False):
        """
        Compute residuals r = y - g(h).

        Args:
            cache: Cache from build_cache()
            data: Optional data override (x, y) or (x, y, y_sigma)
            track_grad: Whether to track gradients

        Returns:
            Residuals tensor (B, 1)
        """
        x, y = (cache['x'], cache['y']) if data is None else data[:2]

        with torch.set_grad_enabled(track_grad):
            g = cache.get('outer_g', None)
            if g is None:
                g = cache.get('y_hat', None)
            if g is None:
                g = self.forward(x)
            r = y - g

        return r if track_grad else r.detach()

    def residuals_lm(self, _p, model_fn, data, *, track_grad=False):
        """
        Residuals for LM optimizer trial steps.

        Args:
            _p: Unused (parameters handled by model_fn)
            model_fn: Candidate forward function
            data: Data tuple (x, y) or (x, y, y_sigma)
            track_grad: Whether to track gradients

        Returns:
            Residuals tensor (B, 1)
        """
        x, y = data[:2]

        with torch.set_grad_enabled(track_grad):
            f = model_fn(x)
            r = y - f

        return r if track_grad else r.detach()

    def jvp(self, cache, v: torch.Tensor, out_dim=None) -> torch.Tensor:
        """
        Block-aware Jacobian-vector product: J_r · v where J_r = -J_g (residual convention).

        Returns derivatives only for the block indicated by cache['_ofa_kind'].

        Args:
            cache: Cache from build_cache() (contains '_ofa_kind' stamp)
            v: Parameter tangent vector (local to current block)
            out_dim: Optional output dimension selector (unused for scalar output)

        Returns:
            JVP result (B, 1) in residual space
        """
        kind = cache.get('_ofa_kind', 'inner')

        if v.dim() == 2 and v.shape[0] == 1:
            v = v.squeeze(0)

        # Assertion: v size must match cache's declared parameter count
        P = int(cache.get('S', 1) * cache.get('Pseg', self.P_inner))
        assert v.numel() == P, f"jvp got v={v.numel()} but cache says P={P} (kind={kind})"

        dg_dh = sum(self.weights[i] * cache['dphi_values'][i]
                    for i in range(len(self.basis_functions)))  # (B,1)

        if kind == 'inner':
            # v is only inner-block params (local OSTP for the inner block)
            inner_jvp = self._inner_adaptor.jvp(cache, v, out_dim)
            # Ensure inner_jvp has shape (B, 1) to match dg_dh
            if inner_jvp.dim() == 1:
                inner_jvp = inner_jvp.unsqueeze(1)
            result = dg_dh * inner_jvp
            return result

        if kind == 'outer':
            # v is only outer weights
            df = sum(v[i] * cache['phi_values'][i] for i in range(len(self.basis_functions)))  # (B,1)
            return -df

        # full/mixed fallback (not used by your current blocks layout)
        v_inner = v[:self.P_inner]
        v_outer = v[self.P_inner:]

        out = torch.zeros_like(cache['outer_h'])
        if v_inner.numel():
            out = out + dg_dh * self._inner_adaptor.jvp(cache, v_inner, out_dim)
        if v_outer.numel():
            out = out - sum(v_outer[i] * cache['phi_values'][i] for i in range(len(self.basis_functions)))
        return out

    def vjp(self, cache, w: torch.Tensor, out_dim=None) -> torch.Tensor:
        """
        Block-aware Vector-Jacobian product: J_r^T · w where J_r = -J_g (residual convention).

        Returns derivatives only for the block indicated by cache['_ofa_kind'].

        Args:
            cache: Cache from build_cache() (contains '_ofa_kind' stamp)
            w: Cotangent vector (B, 1) or (B,) in residual space
            out_dim: Optional output dimension selector (unused for scalar output)

        Returns:
            VJP result (1, P_block) for the active block
        """
        kind = cache.get('_ofa_kind', 'inner')

        if w.dim() == 1:
            w = w.unsqueeze(1)

        # Handle matrix case (B, K) - process each column separately
        if w.dim() == 2 and w.shape[1] > 1:
            results = []
            for k in range(w.shape[1]):
                col_result = self.vjp(cache, w[:, k:k+1], out_dim)  # (1, P)
                results.append(col_result)
            return torch.cat(results, dim=0)  # (K, P)

        dg_dh = sum(self.weights[i] * cache['dphi_values'][i]
                    for i in range(len(self.basis_functions)))  # (B,1)

        # Expected parameter count for this cache
        P = int(cache.get('S', 1) * cache.get('Pseg', self.P_inner))

        if kind == 'inner':
            upstream = dg_dh * w
            g = self._inner_adaptor.vjp(cache, upstream, out_dim)  # (1,P_inner_block)
            assert g.shape[-1] == P, f"vjp returns {g.shape[-1]} but cache says P={P} (kind={kind})"
            return g

        # outer-only
        g_outer = torch.stack([-(cache['phi_values'][i] * w).sum()
                               for i in range(len(self.basis_functions))]).unsqueeze(0)  # (1,n_basis)

        if kind == 'outer':
            assert g_outer.shape[-1] == P, f"vjp returns {g_outer.shape[-1]} but cache says P={P} (kind={kind})"
            return g_outer

        # full/mixed
        upstream = dg_dh * w
        g_inner = self._inner_adaptor.vjp(cache, upstream, out_dim)  # (1,P_inner_block or 1,P_inner_full)
        g = torch.cat([g_inner, g_outer], dim=-1)
        assert g.shape[-1] == P, f"vjp returns {g.shape[-1]} but cache says P={P} (kind={kind})"
        return g

    def jacobian(self, cache, out_dim=None) -> torch.Tensor:
        """
        Block-aware Jacobian J_r = -J_g in residual convention.

        Returns derivatives only for the block indicated by cache['_ofa_kind'].

        Args:
            cache: Cache from build_cache() (contains '_ofa_kind' stamp)
            out_dim: Optional output dimension selector (unused for scalar output)

        Returns:
            Jacobian tensor (B, 1, P_block) for the active block
        """
        kind = cache.get('_ofa_kind', 'inner')

        dg_dh = sum(self.weights[i] * cache['dphi_values'][i]
                    for i in range(len(self.basis_functions)))  # (B,1)

        if kind == 'inner':
            J_inner = self._as_bop_jacobian(self._inner_adaptor.jacobian(cache, out_dim))  # already -dh/dθ
            return dg_dh.unsqueeze(-1) * J_inner                           # (B,1,P_inner_block)

        J_outer = -torch.stack(cache['phi_values'], dim=-1)               # (B,1,n_basis)

        if kind == 'outer':
            return J_outer

        # full/mixed
        J_inner = self._as_bop_jacobian(self._inner_adaptor.jacobian(cache, out_dim))
        return torch.cat([dg_dh.unsqueeze(-1) * J_inner, J_outer], dim=-1)

    def diag(self, cache, out_dim=None) -> torch.Tensor:
        """
        Block-aware diagonal of J^T J (Gauss-Newton Hessian diagonal).

        Returns diagonal only for the block indicated by cache['_ofa_kind'].

        Args:
            cache: Cache from build_cache() (contains '_ofa_kind' stamp)
            out_dim: Optional output dimension selector (unused for scalar output)

        Returns:
            Diagonal tensor (P_block,) or (1, P_block) for the active block
        """
        kind = cache.get('_ofa_kind', 'inner')

        dg_dh = sum(self.weights[i] * cache['dphi_values'][i]
                    for i in range(len(self.basis_functions)))  # (B,1)

        if kind == 'inner':
            J_inner = self._as_bop_jacobian(self._inner_adaptor.jacobian(cache, out_dim))
            B, O = J_inner.shape[:2]
            row_weight = self._row_weights_from_cache(cache, B=B, O=O, device=J_inner.device, dtype=J_inner.dtype)
            chain_weight = dg_dh.to(device=J_inner.device, dtype=J_inner.dtype).pow(2)
            row_weight = chain_weight if row_weight is None else row_weight * chain_weight
            _, diag_inner = self._weighted_gram_and_diag(J_inner, row_weight)
            return diag_inner.unsqueeze(0)

        if kind == 'outer':
            # diag(J_outer^T J_outer) where J_outer[b, i] = φᵢ(h[b])
            # Result[i] = sum_b φᵢ(h[b])^2
            J_outer = -torch.stack(cache['phi_values'], dim=-1)
            B, O = J_outer.shape[:2]
            row_weight = self._row_weights_from_cache(cache, B=B, O=O, device=J_outer.device, dtype=J_outer.dtype)
            _, diag_outer = self._weighted_gram_and_diag(J_outer, row_weight)
            return diag_outer.unsqueeze(0)

        # full/mixed
        J = self.jacobian(cache, out_dim)
        B, O = J.shape[:2]
        row_weight = self._row_weights_from_cache(cache, B=B, O=O, device=J.device, dtype=J.dtype)
        _, diag_full = self._weighted_gram_and_diag(J, row_weight)
        return diag_full.unsqueeze(0)

    def dense(self, cache, out_dim=None) -> torch.Tensor:
        """
        Block-aware dense J^T J matrix (Gauss-Newton Hessian).

        For inner blocks: J = (∂g/∂h)·(∂h/∂θ_inner), so J^T J = (∂h/∂θ)^T · (∂g/∂h)^2 · (∂h/∂θ)
        For outer blocks: J = φ(h), so J^T J = φ(h)^T · φ(h)

        Args:
            cache: Cache dict with '_ofa_kind' stamp
            out_dim: Output dimension to process (optional)

        Returns:
            Dense J^T J matrix for current block
        """
        kind = cache.get('_ofa_kind', 'inner')

        # Compute chain rule multiplier
        dg_dh = sum(self.weights[i] * cache['dphi_values'][i]
                    for i in range(len(self.basis_functions)))

        if kind == 'inner':
            # The chain multiplier is row-local. It must weight J_inner before
            # reducing over rows; scaling an already summed J^T J is wrong when
            # dg/dh varies across the batch.
            J_inner = self._as_bop_jacobian(self._inner_adaptor.jacobian(cache, out_dim))
            B, O = J_inner.shape[:2]
            row_weight = self._row_weights_from_cache(cache, B=B, O=O, device=J_inner.device, dtype=J_inner.dtype)
            chain_weight = dg_dh.to(device=J_inner.device, dtype=J_inner.dtype).pow(2)
            row_weight = chain_weight if row_weight is None else row_weight * chain_weight
            H_inner, _ = self._weighted_gram_and_diag(J_inner, row_weight)
            return H_inner

        if kind == 'outer':
            # Outer block: J[b, i] = φᵢ(h[b]), so J^T J[i,j] = Σ_b φᵢ(h[b]) φⱼ(h[b])
            J_outer = -torch.stack(cache['phi_values'], dim=-1)
            B, O = J_outer.shape[:2]
            row_weight = self._row_weights_from_cache(cache, B=B, O=O, device=J_outer.device, dtype=J_outer.dtype)
            H_outer, _ = self._weighted_gram_and_diag(J_outer, row_weight)
            return H_outer

        # Mixed/full case (should rarely happen with proper block processing)
        # Fallback: compute full Jacobian and form J^T J
        J = self.jacobian(cache, out_dim)  # (B, O, P)
        B, O = J.shape[:2]
        row_weight = self._row_weights_from_cache(cache, B=B, O=O, device=J.device, dtype=J.dtype)
        H_full, _ = self._weighted_gram_and_diag(J, row_weight)
        return H_full

    def blocks(self, block_size: int | None = None, shuffle: bool = False):
        """
        Yield parameter blocks for optimizer.

        First yields all inner blocks (with retagged owner), then outer weights as final block.
        All blocks use LOCAL maps; optimizer applies provider_offset globally.

        Args:
            block_size: Block size for inner adaptor
            shuffle: Whether to shuffle inner blocks

        Yields:
            Parameter block dicts with LOCAL maps
        """
        # Yield all inner blocks with retagged owner
        for blk in self._inner_adaptor.blocks(block_size, shuffle):
            if isinstance(blk, dict):
                b = dict(blk)
                b['owner'] = id(self)
                yield b
            else:
                # ParamBlock object
                try:
                    setattr(blk, 'owner', id(self))
                except Exception:
                    pass
                yield blk

        # Yield outer weights as final single block
        n_basis = len(self.basis_functions)

        # LOCAL maps for outer weights: identity in [P_inner, P_total)
        global_map = torch.arange(self.P_inner, self.P, device=self._device, dtype=torch.long)
        analytic_map = global_map.clone()  # For outer: OSTP == TSOP (no reordering)
        dimension_map = torch.zeros((n_basis,), device=self._device, dtype=torch.long)  # output 0 (since O==1)

        yield dict(
            segments=None,
            global_map=global_map,
            analytic_map=analytic_map,
            dimension_map=dimension_map,
            weight=1.0,
            owner=id(self),
        )

    def num_parameters(self) -> int:
        """Total number of parameters."""
        return self.P

    def named_parameters(self, *args, **kwargs):
        """
        Yield all parameters with proper prefixes.

        Yields inner parameters with "inner." prefix and outer weights directly.
        """
        # Yield inner parameters with prefix
        if hasattr(self._inner_raw, 'named_parameters'):
            for name, param in self._inner_raw.named_parameters(*args, **kwargs):
                yield f"inner.{name}", param

        # Yield outer function weights
        yield "weights", self.weights

    def pre_block(self, block, *, theta: torch.Tensor | None = None) -> None:
        """
        Prepare for block processing and determine block kind for next cache.

        Sets self._next_cache_kind based on the analytic_map. This will be
        stamped into the cache during the next build_cache() call.

        Args:
            block: Parameter block dict or object
            theta: Optional parameter vector
        """
        amap = block.get('analytic_map', None) if isinstance(block, dict) else getattr(block, 'analytic_map', None)

        kind = 'inner'
        if torch.is_tensor(amap) and amap.numel() > 0:
            amin = int(amap.min().item())
            amax = int(amap.max().item())
            if amin >= self.P_inner:
                kind = 'outer'
            elif amax < self.P_inner:
                kind = 'inner'
            else:
                kind = 'mixed'  # shouldn't happen in current design

        self._next_cache_kind = kind

        # Delegate to inner for any block that touches inner params
        if kind in ('inner', 'mixed') and hasattr(self._inner_adaptor, 'pre_block'):
            self._inner_adaptor.pre_block(block, theta=theta)

    def prepare_epoch(self, epoch: int, *, device):
        """Prepare for new epoch (delegate to inner if available)."""
        if hasattr(self._inner_adaptor, 'prepare_epoch'):
            self._inner_adaptor.prepare_epoch(epoch, device=device)

    # ─────────────────────────────────────────────────────────────
    # Attribute delegation and properties
    # ─────────────────────────────────────────────────────────────

    def __getattr__(self, name):
        """Delegate unknown attributes to inner adaptor."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._inner_adaptor, name)

    @property
    def device(self):
        """Device for parameters."""
        return self._device

    @property
    def base_model(self):
        """Return our composite base model representing combined parameter structure."""
        return self._base_model

    @property
    def model(self):
        """Model reference."""
        return self

    def base_models(self):
        """
        Tell registry which base models we manage.

        Returns our composite base model that represents the combined
        parameter structure (inner + outer weights).
        """
        return [self.base_model]

    def requests_primary(self, bm) -> bool:
        """
        Request to be primary for our composite base model.

        We claim primary ownership of our composite, which represents
        the combined parameter structure.
        """
        return bm is self.base_model

    def output_major(self, bm) -> bool:
        """
        Report parameter ordering convention.

        We expose OSTP to the optimizer (output-major is False).
        """
        return False

    # ─────────────────────────────────────────────────────────────
    # Optional higher-order methods (for PDE support)
    # ─────────────────────────────────────────────────────────────

    def grad(self, cache, out_dim=None):
        """
        Gradient w.r.t. inputs: ∇ₓf (forward semantics, not residual).

        Chain rule: ∇ₓg = (∂g/∂h) · ∇ₓh

        Args:
            cache: Cache from build_cache()
            out_dim: Optional output dimension selector

        Returns:
            Gradient tensor (B, 1, Nx)
        """
        if not hasattr(self._inner_adaptor, 'grad'):
            raise NotImplementedError("Inner adaptor does not support grad()")

        # Compute dg/dh
        dg_dh = sum(self.weights[i] * cache['dphi_values'][i]
                    for i in range(len(self.basis_functions)))  # (B, 1)

        # Get inner gradient
        dh_dx = self._inner_adaptor.grad(cache, out_dim)  # (B, 1, Nx)

        # Chain rule: multiply by outer derivative
        # dg_dx = dg_dh · dh_dx
        return dg_dh.unsqueeze(-1) * dh_dx  # (B, 1, Nx)

    def grad_grad(self, cache, out_dim=None):
        """
        Hessian w.r.t. inputs: ∇²ₓf (forward semantics).

        Product rule: (u·v)'' = u''·v + 2u'·v' + u·v''
        where u = dg/dh(h(x)), v = h(x)

        This is complex; consider using autograd if needed.

        Args:
            cache: Cache from build_cache()
            out_dim: Optional output dimension selector

        Returns:
            Hessian tensor (B, 1, Nx, Nx)
        """
        raise NotImplementedError("Hessian through outer function not yet implemented. Use autograd if needed.")
