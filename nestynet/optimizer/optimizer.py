# region TODO: 
#       check force_autograd=True/False for segmented models
#       use analytic_Hessian_diag_from_cache()
# endregion

# region Useful information
#
# =============================================================================
#  Cheat-sheet: parameter ORDERS, adaptor conventions, bookkeeping MAPS
# =============================================================================
#
# 1. AXIS CODES (read left->right, slow->fast)
# -----------------------------------------------------------------------------
#   O   output index                     (model output dimension)
#   S   segment index                    (physical segment, in canonical order)
#   T   parameter-type block             (a / b / c / K / ...)
#   P   scalar inside a T-block          (fastest axis)
#
#   Tag examples
#   ------------
#   TSOP   Type-Seg-Out-Par   : native PyTorch order inside our nets
#   OSTP   Out-Seg-Type-Par   : output-major “NestyNet order”
#
#
# 2. WHICH ADAPTOR USES WHICH ORDER?
# -----------------------------------------------------------------------------
#                       internal storage          exposed to optimiser (jvp/vjp)
#   --------------------------------------------------------------------------
#   SegmentedAdaptor    OSTP                      OSTP
#   SequentialAdaptor   OSTP (copied into SA)     OSTP
#
#   * SegmentedAdaptor keeps the real tensors in TSOP.  If
#       st._registered_output_major = True
#     then the helper _refresh_NestyNet_params() will convert OSTP->TSOP each
#     time it copies the optimiser vector back into the live network.
#
#   * SequentialAdaptor *relocates* every stage's parameters onto itself,
#     converts them once TSOP->OSTP, and registers them as new nn.Parameters.
#     Here the flag **must** be set so that the live network sees TSOP.
#
#
# 3. BOOKKEEPING MAPS
# -----------------------------------------------------------------------------
#   analytic_map   global indices that a provider's gradient rows refer to
#                  (one-to-one with that provider's parameter slice).
#
#   global_map     same indices, but carried unchanged through the optimiser
#                  (used for bucket formation and merges).
#
#   dimension_map  per-parameter tag:
#                      -1  -> parameter influences *all* outputs
#                       d  -> parameter influences output column d
#                  lets LM decide whether a block is separable.
# =============================================================================
# endregion

# region imports
import torch
import math
from IPython.display import display, clear_output
import timeit
from torch.optim import Optimizer
from typing import Protocol, Tuple, Any, Callable, Optional, Iterable, Sequence, Union
from enum import Enum
from collections import deque, defaultdict
from dataclasses import dataclass, asdict
from nestynet.optimizer.registry import provider_offset
from nestynet.optimizer import config as _cfg
from nestynet.utils.timer import _Timer
from nestynet.utils.notebook import in_notebook
from nestynet.adaptors.param_refresh import _refresh_NestyNet_params, _collect_NestyNet_params
from nestynet.optimizer.gauss_newton_ops import ShiftedJTJ, SumJTJ, ScaledJTJ
from nestynet.optimizer.gauss_newton_ops import compute_total_loss
from nestynet.optimizer.gauss_newton_ops import ResidualsModule
from nestynet.optimizer.gauss_newton_ops import JTJOperator
# endregion

# region Type aliases
NestedOps = Sequence[Union["JTJOperator", Sequence["JTJOperator"]]]
MatVecFn  = Callable[[torch.Tensor], torch.Tensor]
Precond   = Union[torch.Tensor, MatVecFn]
TrackedRT = Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
# endregion

def probe_jacobian_sparsity(
    residual_modules: Sequence[ResidualsModule],
    batches_per_rm: int,
    device: torch.device,
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 1e-12,
) -> torch.Tensor:
    """
    Returns a boolean sparsity pattern S (O_total, P_total).
    """
    # first count totals -------------------------------------------------
    P_total = sum(pr.num_parameters()
                  for rm in residual_modules for pr in rm.providers)

    def _safe_cache(pr, device, sample_xy=None):
        """Return a cache even when the provider insists on real (x,y)."""
        try:
            return pr.build_cache((None, None))
        except Exception:
            if sample_xy is not None:
                return pr.build_cache(sample_xy)
            bm     = getattr(pr, "base_model", None)
            n_in   = getattr(bm, "Nx_size", 1)
            n_out  = getattr(bm, "Nout_size", 1)
            dx     = torch.zeros(1, n_in,  device=device)
            dy     = torch.zeros(1, n_out, device=device)
            return pr.build_cache((dx, dy))

    O_total = 0
    for rm in residual_modules:
        # grab one real batch (if any) for providers that need data
        sample_xy = None
        if rm.dataloader is not None:
            try:
                first_batch = next(iter(rm.dataloader))
                sample_xy   = rm.get_data_batch(first_batch, device)
            except Exception:
                pass

        for pr in rm.providers:
            c = _safe_cache(pr, device, sample_xy)
            O_total += c['O']

    S = torch.zeros(O_total, P_total, dtype=torch.bool, device=device)
    p0, o0 = 0, 0

    for rm in residual_modules:
        batches = list(rm.dataloader or [None])[:batches_per_rm]
        # grab one sample batch for providers that insist on (x,y)
        sample_xy = None
        if rm.dataloader is not None:
            try:
                sample_xy = rm.get_data_batch(next(iter(rm.dataloader)), device)
            except Exception:
                pass

        for pr in rm.providers:
            n_p = pr.num_parameters()

            # --- build a dummy cache to know n_o --------------------------------
            try:
                cache0 = pr.build_cache((None, None))
            except Exception:
                cache0 = pr.build_cache(sample_xy or (torch.zeros(1,1,device=device),
                                                    torch.zeros(1,1,device=device)))
            n_o = cache0['O']

            # --------------------------------------------------------------------
            g_max_row = torch.full((n_o,), 0.0, device=device)
            rows      = [[] for _ in range(n_o)]      # keep every g_row

            # ---------- pass 1 : collect gradients & maxima ----------------------
            for batch in batches:
                x, y   = rm.get_data_batch(batch, device)
                cache  = pr.build_cache((x, y))

                B      = x.size(0) if x is not None else 1
                w_row  = torch.ones(B, device=device,
                                    dtype=x.dtype if x is not None else torch.get_default_dtype())

                for o_loc in range(n_o):
                    g_row  = pr.vjp(cache, w_row, out_dim=o_loc).abs().flatten()
                    g_max_row[o_loc] = torch.maximum(g_max_row[o_loc], g_row.max())
                    rows[o_loc].append(g_row)

            # ---------- pass 2 : threshold & mark sparsity -----------------------
            for o_loc in range(n_o):

                # start a fresh mask for this *output row*
                nz_union = torch.zeros(n_p, dtype=torch.bool, device=device)

                gmax = g_max_row[o_loc]
                if gmax == 0:
                    continue
                cutoff = max(abs_tol, rel_tol * gmax)

                for g_row in rows[o_loc]:
                    m = g_row > cutoff                         # mask for this batch

                    if m.numel() == n_p:                       # full-length row
                        nz_union |= m
                    else:                                      # SegmentedAdaptor slice
                        slice_len = m.numel()                  # = n_p // n_o
                        offset    = o_loc * slice_len          # contiguous window
                        nz_union[offset : offset + slice_len] |= m

                # write whole-row result into S
                S[o0 + o_loc, p0 : p0 + n_p] = nz_union

            p0 += n_p
            o0 += n_o
    # --------------------------------------------------------------------------
    print(f"[probe] S.shape = {S.shape}")
    for i in range(S.shape[0]):
        print(f"[probe] Output {i} has {S[i].sum().item()} parameters associated with it.")
    return S

def incidence_to_groups(S: torch.Tensor):
    """
    S : Bool (O, P)
    Returns
        groups : dict[frozenset[int], list[int]]
        dim_map: LongTensor(P,)   (k if unique output k, else -1)
    """
    O, P = S.shape
    groups = defaultdict(list)

    outs_per_p = [
        frozenset(S[:, p].nonzero(as_tuple=True)[0].tolist())
        for p in range(P)
    ]
    for p, outs in enumerate(outs_per_p):
        groups[outs].append(p)

    dim_map = torch.full((P,), -1, dtype=torch.long, device=S.device)
    for outs, idxs in groups.items():
        if len(outs) == 1:                # truly separable
            dim_map[idxs] = next(iter(outs))
    return groups, dim_map

@dataclass
class LMConfig:
    # damping
    lambda_scheme: str = "marquardt"  # "marquardt" | "dennis_more" The Marquardt scheme is *much* better in all the cases we tested.
    lam0: float = 1e2
    lam_decrease_factor: float = 3.0   # used with lambda_scheme="marquardt"
    lam_increase_factor: float = 5.0   # used with lambda_scheme="marquardt"
    lam_min: float = 1e-10
    lam_max: float = 1e12
    rho_hi: float = 0.75               # Dennis-Moré accept thresholds
    rho_lo: float = 0.25
    # iteration control
    max_iter: int = 1_000_000
    iter_check: int = 100
    iter_info: Optional[int] = None
    # tolerances
    tiny: float = 1e-6
    vtiny: float = 1e-16
    chisq_tol: float = 1e-8
    refine_tol: float = 1e-3
    # PCG / block options
    force_autograd: bool = False
    process_one_param_block_only: bool = False
    LM_strategy: Optional[str] = None          # None|"explicit"|"matfree"|"direct_solve"
    # quadratic extrapolation (generally recommended)
    use_quadratic_extrapolation: bool = True
    quadratic_buffer_size: int = 10
    initial_quadratic_jump: float = 5.0
    quad_window: int = 100
    quad_min: int = 1
    quad_max: Optional[int] = None
    # linear refinement solution for any linear parameters in the final model stage (highly recommended)
    linear_refinement: bool = True  # whether to do a final linear refinement step after the LM update
    # Separability parameters:
    # This is generally not needed for the "segmented" models, as they automatically have separated parameter blocks.
    # However, it may be useful in some cases. The additional probing is expensive, so it is off by default.
    enforce_separable: bool = False # whether to enforce separable parameter blocks in the model
    separability_rel_tol: float = 1e-8  # cutoff for |∂r/∂p| relative to max grad
    reprobe_separable_every: Optional[int] = 500      # epochs, None => never
    # Parameter scaling to improve convergence
    enable_parameter_scaling: bool = True  # whether to scale parameters by inverse square root of the JTJ diagonal
    parameter_scaling_iter_min: int = 1000  # minimum iteration count to enable parameter scaling
    # Cholesky whitening. More powerful (and more expensive) than parameter scaling. Can only be used if LM_strategy="direct_solve".
    whiten_cholesky: bool = True    # whether to run a Cholesky decomposition to find a map to whiten the solution space.
    # Collinear reseeding (for segmented models)
    enable_reseeding: bool = False  # whether to allow reseeding of segments that are colinear with others
    max_reseeds: int = 50  # maximum number of reseeds allowed in one run
    reseed_iter_cutoff: int = 1000  # reseed segments only if iteration count is below this threshold
    # Stochastic LM
    subsample_batches: int | None = None # Implement "Stochastic LM"? (solution on mini-batches, update check on full dataset). Disabled if None or <= 0
    # Geodesic acceleration (occasionally useful)
    use_geodesic_acceleration: bool = False  # Geodesic acceleration switch.
    ga_alpha: float = 0.1                    # coefficient in p + h + alpha a
    ga_max_ratio: float = 0.8                # ||a|| <= ga_max_ratio  ||h||
    ga_lam_min: float = 1e-6                 # minimum λ for geodesic acceleration to be used. Do not expect GA to be useful when lambda is small.

    # bookkeeping / misc
    Time_max: Optional[float] = None           # seconds
    verbose: bool = False
    val_dataset_check: bool = True
    verbose_action_angles: bool = False
    force_provider_sync: bool = False

class LMStrategy(str, Enum):
    EXPLICIT = "explicit"
    MATFREE  = "matfree"
    DIRECT   = "direct_solve"

class ResidualsFactory(Protocol):
    def __call__(self, opt: "Predictive_LM_Optimizer") -> "ResidualsModule": ...

class Predictive_LM_Optimizer(Optimizer):
    """
    Predictive Levenberg-Marquardt optimizer with configurable hyperparameters via LMConfig.

    This optimizer implements a variant of the Levenberg-Marquardt algorithm enhanced by:
      - Quadratic extrapolation for accelerated convergence.
      - Optional matrix-free or explicit preconditioned conjugate gradient (PCG) solves.
      - Automatic strategy selection among direct solve, explicit, and matrix-free PCG paths.

    This optimizer, though general, was designed to work best with models that have a specific structure, 
    composed of segments and possessing analytic Jacobians. With these "NestyNet" models, 
    the optimizer can be extremely efficient and handle hundreds of thousands of parameters. 
    Those segments are intended to be turned on and off during training, which is what the 
    IncrementalTrainer does automatically.

    Args:
        params (Iterable[Tensor]):
            Sequence or iterator of model parameter tensors to optimize.
        residual_module_factories (Sequence[Callable[[Predictive_LM_Optimizer], ResidualsModule]]):
            Factories that produce ResidualsModule instances for training-data residuals & Jacobians.
        residual_module_factories_val (Optional[Sequence[Callable[[Predictive_LM_Optimizer], ResidualsModule]]]):
            Optional validation factories.
        cfg (LMConfig):
            Dataclass grouping all LM hyperparameters:
              * Damping: lam0, lam_decrease_factor, lam_increase_factor, lam_min, lam_max  
              * Iteration control: max_iter, iter_check, iter_info  
              * Tolerances: tiny, chisq_tol, refine_tol  
              * PCG/block options: force_autograd, process_one_param_block_only, LM_strategy  
              * Quadratic extrapolation: use_quadratic_extrapolation, quadratic_buffer_size, initial_quadratic_jump, quad_window, quad_min, quad_max  
              * Bookkeeping/misc: Time_max, verbose, val_dataset_check, verbose_action_angles  
        **kw:
            Keyword overrides for any LMConfig fields (e.g., lr, lam0, max_iter);
            these take precedence over values in `cfg`.

    Methods:
        _copy_into_params(params_list, p):
            Copy the flattened vector `p` into the optimizer's parameter tensors in place.
        _update_param_groups(p):
            Write back into each param_group from the flat vector `p`.
        _compute_quadratic_coeffs():
            Fit a quadratic to recent parameter history for extrapolation.
        accum_f_sq(modules, p_vec):
            Compute total squared residuals for given residual-modules at `p_vec`.
        compute_cross_entropy_val_accuracy(residual_modules_val, *args):
            Compute validation accuracy via cross-entropy on provided modules.
        _pcg(...):
            Preconditioned conjugate-gradient solver for (JᵀJ + λD)h = g.
        _lm_linear_step(...):
            Solve one LM linear subproblem, choosing direct or PCG-based path.
        _blockwise_lm_update(...):
            Perform block-wise LM updates over parameter-provider buckets.
        step():
            Perform one full LM iteration; returns `(loss, loss_val)`.

    Notes:
      - If `LM_strategy` is `None`, an initial benchmark run selects the fastest solver.
      - Quadratic extrapolation maintains a rolling buffer of past steps and may
        apply an extrapolated update if it reduces the residual.
      - Any `**kw` overrides will shadow the corresponding `cfg` settings.
    """
    def __init__(
        self,
        params: Iterable[torch.Tensor],
        residual_module_factories: Sequence[ResidualsFactory],
        *,
        residual_module_factories_val: Sequence[ResidualsFactory] | None = None,
        cfg: LMConfig = LMConfig(),
        **kw: Any,
    ) -> None:
        # ------------------- unpack config -------------------------------
        opts = asdict(cfg)
        opts.update(kw)                      # user overrides

        # base Optimizer still needs a defaults dict (at least an lr)
        defaults = dict(lr=opts.get("lr", 1e-3))
        params   = list(params)              # consume iterator once
        super().__init__(params, defaults)

        # keep a reference to the residual-module factories
        self._factories     = residual_module_factories
        self._factories_val = residual_module_factories_val
        # lightweight copy of ctor kwargs so we can rebuild later
        self.init_kwargs    = dict(cfg=cfg)

        # ------------------- stash frequently used opts ------------------
        for name in (
            "lam_decrease_factor", "lam_increase_factor", "lam_min", "lam_max", "max_iter",
            "tiny", "vtiny", "chisq_tol", "refine_tol",
            "iter_check", "iter_info", "force_autograd",
            "use_quadratic_extrapolation", "linear_refinement",
            "Time_max", "verbose", "val_dataset_check", 
            "verbose_action_angles", "force_provider_sync",
            "rho_hi", "rho_lo", "enable_parameter_scaling", "parameter_scaling_iter_min",
            "enable_reseeding", "max_reseeds", "reseed_iter_cutoff",
            "whiten_cholesky", "use_geodesic_acceleration", "ga_alpha", "ga_max_ratio", "ga_lam_min",
            ):
            setattr(self, name, opts[name])

        # quadratic-fit controls
        self.quadratic_buffer_size = opts["quadratic_buffer_size"]
        self.quad_min              = opts["quad_min"]
        self.quad_max              = (
            self.quadratic_buffer_size - 1 if opts["quad_max"] is None
            else opts["quad_max"]
        )
        self.quad_window           = opts["quad_window"]

        # ------------------- data / residual modules ---------------------
        self.params = params
        self.device = params[0].device

        self.residual_modules = [fac(self) for fac in residual_module_factories]
        for rm in self.residual_modules:   
            rm._parent = self                         # give every module a back-pointer to this optimiser
        self.datagen_train = self.residual_modules[0].dataloader

        if residual_module_factories_val is not None:
            self.residual_modules_val = [fac(self) for fac in residual_module_factories_val]
            for rm in self.residual_modules_val:
                rm._parent = self                     # give every module a back-pointer to this optimiser
            self.datagen_val = self.residual_modules_val[0].dataloader
        else:
            self.residual_modules_val = None
            self.datagen_val = None

        self._warn_large_batch_sizes()      # one-off sanity-check on batch sizes
        if self.val_dataset_check: self._assert_train_val_disjoint()

        # ------------------- initial solver state ------------------------
        self.lam0 = opts["lam0"]
        self.state["init"]  = True
        self.state["halt"]  = False
        self.state["iter"]  = 0
        self.state['iter_old'] = 0
        self.state["lam"]   = self.lam0
        self.state['chisq'] = None
        self.state["chisq_old"] = 1e30
        self.state["f_sq"]      = torch.full((), 1e30, dtype=params[0].dtype, device=self.device)
        self.state["fval_sq"]   = self.state["chisq_old"]
        self.state['h_prev'] = None
        self.state['its_prev'] = 0
        self.state['iaccept'] = 0
        self.state['iaccept_Quad'] = 0
        self.state['naccept'] = 0
        self.state['naccept_Quad'] = 0
        self.state['naccept_lin'] = 0
        self.state['last_lin'] = 0
        self.state['start_time'] = None
        # quadratic extrapolation bookkeeping
        self.state['quad_jump']       = float(opts['initial_quadratic_jump'])
        self.state['quad_attempts']   = 0
        self.state['quad_skipped']    = 0
        self.state['quad_prev_metric']= 0.0
        self.state['total_skipped_Quad'] = 0
        self.state['lambda_scheme'] = opts["lambda_scheme"]
        self.state['n_reseeds'] = 0
        self.state['whiten_fail'] = 0
        self.state['whiten_success'] = 0

        # linear refinement parameters
        self.lin_ridge_floor = 1e-5     # start with this ridge floor
        self.lin_ridge_halflife = 100   # halve ridge every this number of iterations, if no linear refinement was accepted
        self.parameter_scaling = False

        self.subsample_batches = None if (opts.get("subsample_batches") is None or 
                opts["subsample_batches"] <= 0) else int(opts["subsample_batches"])

        # ------------------- auxiliary buffers ---------------------------
        self.quadratic_p_buffer = deque(maxlen=self.quadratic_buffer_size)
        self.last_shuffled_all_segments = None
        self.LM_strategy: LMStrategy | None = None if opts["LM_strategy"] is None else LMStrategy(opts["LM_strategy"])
        self.n_its_strategy_switch = None # iteration count at which we fall back to direct solve

        # ------------------- provider offset registry --------------------
        cursor = 0
        for rm in self.residual_modules:
            for pr in getattr(rm, "providers", [getattr(rm, "adaptor", None)]):
                if pr is None:
                    continue
                provider_offset[id(pr)] = cursor
                cursor += pr.num_parameters()
        self.total_parameters = cursor

        # keep interval for later
        self._reprobe_separable_every = opts["reprobe_separable_every"]

        if cfg.enforce_separable:
            Sep = probe_jacobian_sparsity(
                    self.residual_modules,
                    batches_per_rm=2,
                    device=self.device,
                    rel_tol=opts["separability_rel_tol"])
            self._separable_groups, self._dimension_map_full = incidence_to_groups(Sep)
            self._print_separability_summary(Sep)
        else:
            self._separable_groups, self._dimension_map_full = None, None
    
    def _find_base_model(self):
        """
        Depth-first search through all residual-modules/providers until an object
        with a .base_model attribute is found.  The result is cached so the walk
        happens only once.
        """
        if hasattr(self, "_cached_base_model"):          # reuse ( None means "not found" )
            return self._cached_base_model

        seen = set()

        def dfs(obj):
            if id(obj) in seen:
                return None
            seen.add(id(obj))

            if hasattr(obj, "base_model"):
                return obj.base_model                    # success

            # common container fields used by our adaptors
            for name in ("provider", "pot", "model", "module", "_model", "up", "down"):
                if hasattr(obj, name):
                    bm = dfs(getattr(obj, name))
                    if bm is not None:
                        return bm

            # pipelines (Sequential*, etc.)
            if hasattr(obj, "_stages"):
                for st in obj._stages:
                    bm = dfs(st)
                    if bm is not None:
                        return bm

            return None                                  # keep searching

        # walk every provider once
        for rm in getattr(self, "residual_modules", []):
            for pr in getattr(rm, "providers", []):
                bm = dfs(pr)
                if bm is not None:
                    self._cached_base_model = bm
                    return bm

        # nothing found -> remember that as well
        self._cached_base_model = None
        return None

    def _print_separability_summary(self, S: torch.Tensor) -> None:
        """
        Pretty-print the groups found by *incidence_to_groups*.

        Parameters
        ----------
        S : Bool (O, P) sparsity incidence that was just probed.
        """
        if self._separable_groups is None:
            return

        O, _ = S.shape
        header = (f"[separability] {len(self._separable_groups)} parameter-groups "
                f"found across {O} output dimensions:")
        print(header)

        # order: single-output groups first (by output index), then mixed
        singles, mixed = [], []
        for outs, idxs in self._separable_groups.items():
            (singles if len(outs) == 1 else mixed).append((outs, idxs))

        def _fmt(outs: frozenset[int]) -> str:
            return f"{next(iter(outs))}" if len(outs) == 1 else "mixed"

        for outs, idxs in sorted(singles, key=lambda t: next(iter(t[0]))):
            print(f"  * output { _fmt(outs):>4} : {len(idxs):7,d} parameters")
        if mixed:
            total_mixed = sum(len(idxs) for _, idxs in mixed)
            print(f"  * mixed-output : {total_mixed:7,d} parameters "
                f"({len(mixed)} distinct groups)")

    def _warn_large_batch_sizes(self) -> None:
        """
        Print a warning for every dataloader that produces >1 batch.
        Called once from __init__.
        """
        for rm in self.residual_modules:
            dl = rm.dataloader
            if dl is None:
                continue                              # analytic / PDE provider
            try:
                nb = len(dl)
            except TypeError:                         # iterable without __len__
                continue
            if nb > 1:
                print("*" * 110)
                print(f"Warning: dataloader for provider "
                    f"{type(rm.providers[0]).__name__} yields {nb} batches.")
                print("         LM is fastest with a single full-dataset batch; "
                    "runtime grows ~ linearly with nbatches.")
                print("*" * 110)

    def _assert_train_val_disjoint(self) -> None:
        """
        Ensure the validation set contains no sample that also appears in the
        training set.  Only checks providers that *have* dataloaders.
        Called once from __init__ when val_dataset_check=True.
        """
        if not self.val_dataset_check or self.residual_modules_val is None:
            return

        def _flatten(x):                             # collapse feature dims
            return x.reshape(x.size(0), -1)

        # grab *one* provider with data - enough to catch leaks
        dl_train = next((rm.dataloader for rm in self.residual_modules
                        if rm.dataloader is not None), None)
        dl_val   = next((rm.dataloader for rm in self.residual_modules_val
                        if rm.dataloader is not None), None)
        if dl_train is None or dl_val is None:
            return

        x_train = torch.cat([_flatten(b[0]) for b in dl_train])
        x_val   = torch.cat([_flatten(b[0]) for b in dl_val])
        common  = torch.isin(x_val, x_train).all(dim=1).sum().item()
        assert common == 0, f"train / val overlap: {common} duplicated rows"

    def _reset_lambda(self):
        """Set λ back to its initial value from cfg."""
        self.state['lam'] = self.lam0

    def _sample_residual_batch(self, p_vec: torch.Tensor
                            ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
            x_b : (B, Nx)
            r_b : (B, Nout)     with r = y - f(x) at parameters p_vec
        """
        # pick the first residual-module that actually has data
        rm = next(rm for rm in self.residual_modules if rm.dataloader is not None)
        batch = next(iter(rm.dataloader))                     # one batch
        x_b, y_b = rm.get_data_batch(batch, self.device)

        # make sure live tensors contain the supplied p_vec
        self._copy_into_params(self.params, p_vec)
        for pr in rm.providers:
            _refresh_NestyNet_params(pr, p_vec)

        # forward pass through the *same* provider’s model
        #    (all SegmentedAdaptor-s expose .model)
        f_b = rm.providers[0].model(x_b)                      # (B, Nout)
        r_b = (y_b - f_b).detach()

        return x_b.detach(), r_b

    def _reseed_segment(self, seg_idx: int,
                        batch: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Hard-reseed one segment, then soft-reset LM state."""
        x_b, r_b = batch

        # grab the underlying Segmented_Base_Model once
        base_model = self.residual_modules[0].providers[0].base_model
        base_model.reseed_segment(seg_idx, x_b, r_b)          # <— your routine

        # push the *modified* parameters back into every provider
        p_flat = torch.cat([p.view(-1) for p in self.params])
        for rm in self.residual_modules + (self.residual_modules_val or []):
            for pr in rm.providers:
                _refresh_NestyNet_params(pr, p_flat)

        # gentle state reset
        self._reset_lambda()
        self.quadratic_p_buffer.clear()
        self.state['h_prev'] = None
        self.state['its_prev'] = 0
        self.state['n_reseeds'] = self.state.get('n_reseeds', 0) + 1

    def _copy_into_params(self, params_list, p_flat):
        # simple scatter - no permutations, no tags
        pointer = 0
        with torch.no_grad():
            for param in params_list:
                n = param.numel()
                param.data.copy_(p_flat[pointer:pointer+n].view_as(param))
                pointer += n

        # now make every provider rebuild its analytic buffers
        for rm in self.residual_modules:            # training modules
            for pr in getattr(rm, "providers", []):
                _refresh_NestyNet_params(pr, p_flat)
        if self.residual_modules_val is not None:   # validation modules
            for rm in self.residual_modules_val:
                for pr in getattr(rm, "providers", []):
                    _refresh_NestyNet_params(pr, p_flat)

    def _update_param_groups(self, p: torch.Tensor) -> None:
        """
        Scatter values from a flat vector into each `param_group`.

        Parameters
        ----------
        p : torch.Tensor
            1D tensor of shape (P,) containing the flattened parameter values.

        Returns
        -------
        None
        """
        # Use an iterator for slicing the flattened tensor
        tensor_iter = iter(p)
        with torch.no_grad():
            for group in self.param_groups:
                for param in group['params']:
                    param.data.copy_(torch.tensor([next(tensor_iter) for _ in range(param.numel())]).view_as(param))

    def _accum_gradient(self, modules, p_vec):
        """Return g = Jᵀ r for p_vec without building JTJ."""
        g_full = torch.zeros_like(p_vec)
        # identical scatter pattern to _blockwise_lm_update
        for rm in modules:
            for blk in rm.blocks():
                amap = blk["analytic_map"]
                if amap.numel() == 0:
                    continue
                g_blk, *_ = rm.accumulate(
                    p_vec, self.device,
                    weight=blk["weight"],
                    analytic_map=amap,
                    global_map=blk["global_map"],
                    dimension_map=blk.get("dimension_map"),
                    force_autograd=self.force_autograd,
                    max_batches=self.subsample_batches,
                )
                if g_blk is None:
                    continue
                g_full.index_add_(0, amap, g_blk.sum(dim=0))  # collapse ny
        return g_full

    def _compute_quadratic_coeffs(self) -> torch.Tensor | None:
        """
        Returns a (3, P) tensor [a, b, c] of a + b*x + c*x**2 if we have at least buffer_size points, else None.
        """
        if len(self.quadratic_p_buffer) < self.quadratic_buffer_size:
            return None

        # Stack into (N, P)
        P_mat = torch.stack(list(self.quadratic_p_buffer), dim=0)  # N×P
        N, P = P_mat.shape
        dtype, device = P_mat.dtype, P_mat.device

        # Vandermonde: columns [1, i, i**2]
        i = torch.arange(N, device=device, dtype=dtype)
        V = torch.stack([torch.ones(N, device=device, dtype=dtype), i, i**2], dim=1)       # N×3

        # least-squares solve; solution shape (3, P)
        sol = torch.linalg.lstsq(V, P_mat).solution
        return sol

    def _maybe_split_block(self, blk):
        """
        If enforce_separable is on and the block mixes parameters from
        different separable groups, split it into several blocks that each
        contain parameters with the same output support.
        """
        if self._separable_groups is None:
            yield blk
            return

        amap = blk["analytic_map"]            # 1-D LongTensor
        if amap.numel() == 0:
            yield blk
            return

        # invert : param idx -> output support key
        key_of = {}
        for outs, idxs in self._separable_groups.items():
            for p in idxs:
                key_of[p] = outs

        # partition amap
        buckets = defaultdict(list)
        # Parameters not seen during probing are sent to the "unknown" bucket and not split.
        default_key = frozenset({"_unknown_"})
        for p in amap.tolist():
            buckets[key_of.get(p, default_key)].append(p)

        for outs, idxs in buckets.items():
            new_blk = blk.copy()
            sub_idx = torch.tensor(sorted(idxs), device=amap.device)
            mask = torch.isin(amap, sub_idx)
            new_blk["param_mask"]   = mask            # remember the subset
            # keep the full maps so gradient lengths still agree
            new_blk["analytic_map"] = amap
            new_blk["global_map"]   = blk["global_map"]
            new_blk["dimension_map"]= blk["dimension_map"]
            yield new_blk

    def _line_search(self, p0, g, f0, direction, c1=1e-4, t0=1.0, t_min=1e-6):
        """Back-tracking Armijo line search along `direction`."""
        t = t0
        gTd = (g * direction).sum()
        while t >= t_min:
            p_try = p0 + t * direction
            f_try = self.accum_f_sq(self.residual_modules, p_try)
            if f_try < f0 - c1 * t * gTd:
                return p_try, f_try, True   # success
            t *= 0.5
        return p0, f0, False               # failed to find a better point

    def accum_f_sq(self, modules: Sequence["ResidualsModule"], p_vec: torch.Tensor) -> torch.Tensor:
        """
        Evaluate and return the total sum of squared residuals for a set of modules,
        writing `p_vec` back into the model before evaluation.

        Parameters
        ----------
        modules : Sequence[ResidualsModule]
            Residual-module instances whose loss will be accumulated.
        p_vec : torch.Tensor
            Flattened parameter vector, shape (P,).

        Returns
        -------
        torch.Tensor
            Scalar tensor equal to ∑‖r‖² over all residuals.
        """
        # scatter the flat vector into ordinary PyTorch Parameters
        self._copy_into_params(self.params, p_vec)

        # refresh analytic NestyNet providers
        for rm in modules:
            for pr in getattr(rm, "providers", []):
                _refresh_NestyNet_params(pr, p_vec)

        return compute_total_loss(modules, p_vec.dtype, p_vec.device)

    def _pcg(
        self,
        b: torch.Tensor,
        *,
        A: torch.Tensor | None = None,
        matvec: MatVecFn | None = None,
        M_inv: Precond | None = None,
        n: int | None = None,
        x0: torch.Tensor | None = None,
        rtol: float = 1e-10,
        atol: float = 0.0,
        minit: int = 3,
        maxit: int | None = None,
        track: bool = False,
        verbose: bool = False,
    ) -> torch.Tensor | TrackedRT:
        """
        Preconditioned Conjugate-Gradient solver for (A or matvec) systems.

        Parameters
        ----------
        b : torch.Tensor
            Right-hand side vector of shape (..., n).
        A : torch.Tensor, optional
            Explicit SPD matrix (..., n, n). Mutually exclusive with `matvec`.
        matvec : callable, optional
            Function mapping vector to A @ vector.
        M_inv : torch.Tensor or callable, optional
            Diagonal preconditioner or function mapping residual -> preconditioned residual.
        n : int, optional
            System dimension; required if `matvec` is given.
        x0 : torch.Tensor, optional
            Initial guess vector.
        rtol : float, default=1e-10
            Relative residual tolerance.
        atol : float, default=0.
            Absolute residual tolerance.
        minit : int, optional
            Min iterations (defaults to 3).
        maxit : int, optional
            Max iterations (defaults to 4·n).
        track : bool, default=False
            If True, also return iteration count and final residual norm.
        verbose : bool, default=False
            If True, print per-iteration diagnostics.

        Returns
        -------
        torch.Tensor
            Solution vector x if `track=False`.
        tuple
            If `track=True`, returns (x, (n_iters, final_residual_norm)).

        Raises
        ------
        ValueError
            If neither or both of `A` and `matvec` are passed, or if matrix is not SPD.
        """
        with torch.no_grad():
            # Setup matrix-vector product
            if (A is None) == (matvec is None):
                raise ValueError("pass either A or matvec")
            
            if A is not None:
                matvec = lambda p: A.matmul(p[..., None]).squeeze(-1)
                n = A.shape[-1]
                # Compute diagonal preconditioner if none provided
                if M_inv is None:
                    M_inv = 1. / A.diagonal(dim1=-2, dim2=-1)
            elif n is None:
                raise ValueError("need n when using matvec")
            
            # Default preconditioner is identity
            if M_inv is None:
                M_inv = lambda x: x
            
            # Max iterations if not specified
            maxit = maxit or 4 * n
            
            # Initialize solution
            if x0 is None:
                x = torch.zeros_like(b)
                r = b.clone()  # Initial residual is just b
            else:
                x = x0.clone()
                r = b - matvec(x)
            
            # Compute tolerance parameters
            b_norm = torch.linalg.norm(b, dim=-1, keepdim=True)
            eps = torch.finfo(b.dtype).eps
            atol_eff = torch.where(rtol * b_norm > atol, rtol * b_norm, torch.full_like(b_norm, atol))
            eps_b = eps * torch.where(b_norm > 1, b_norm, torch.ones_like(b_norm))
            
            # Setup preconditioner application
            apply_prec = callable(M_inv)
            
            # Apply preconditioner to initial residual
            z = M_inv(r) if apply_prec else M_inv * r
            p = z.clone()
            
            # Initial inner products
            rz_old = (r * z).sum(dim=-1, keepdim=True)
            res_norm = torch.linalg.norm(r, dim=-1, keepdim=True)
            
            # Early termination check (honouring minit)
            if minit <= 0 and (
                (res_norm < atol_eff).all() or (rz_old.abs() < eps_b).any()):
                return (x, (torch.zeros_like(res_norm.squeeze(-1), dtype=torch.long),
                        res_norm.squeeze(-1))) if track else x
            
            # Main iteration loop
            for it in range(maxit):
                # Compute A*p
                Ap = matvec(p)
                
                # Compute inner product <p, Ap>
                pAp = (p * Ap).sum(dim=-1, keepdim=True)
                
                # Check for indefinite matrix (optional: can be removed if matrix is known to be SPD)
                if (pAp < 0).any():
                    if verbose:
                        bad = (pAp.squeeze(-1) < 0).nonzero(as_tuple=True)
                        print(f"CG breakdown in systems {bad}")
                    raise ValueError("indefinite")
                
                # Check for numerical issues
                p_norm = torch.linalg.norm(p, dim=-1, keepdim=True)
                Ap_norm = torch.linalg.norm(Ap, dim=-1, keepdim=True)
                tol_num = 10.0 * eps * p_norm * Ap_norm
                use_sd = pAp < tol_num
                
                if use_sd.any():
                    # Steepest descent step for numerically difficult directions
                    alpha_sd = torch.where(use_sd, rz_old / (pAp + 1e-30), torch.zeros_like(pAp))
                    # In-place operations to avoid allocations
                    x.addcmul_(p, alpha_sd)
                    r.addcmul_(Ap, -alpha_sd)
                    
                    # Apply preconditioner
                    z = M_inv(r) if apply_prec else M_inv * r
                    p = z.clone()
                    rz_old = (r * z).sum(dim=-1, keepdim=True)
                else:
                    # Standard conjugate gradient step
                    alpha = rz_old / pAp
                    
                    # In-place operations
                    x.addcmul_(p, alpha)
                    r.addcmul_(Ap, -alpha)
                    
                    # Apply preconditioner
                    z = M_inv(r) if apply_prec else M_inv * r
                    rz_new = (r * z).sum(dim=-1, keepdim=True)
                    
                    # Check for numerical issues requiring restart
                    safe_min = 10.0 * eps * rz_old.abs()
                    restart = rz_new.abs() < safe_min
                    
                    # Compute beta and update direction
                    beta = torch.where(restart, torch.zeros_like(rz_new), rz_new / rz_old)
                    
                    # Update search direction (p = z + beta * p)
                    p = torch.where(restart, z, z + beta * p)
                    rz_old = rz_new
                
                # Check convergence (only after it >= minit)
                res_norm = torch.linalg.norm(r, dim=-1, keepdim=True)
                if it + 1 >= minit and (res_norm < atol_eff).all():
                    break
            
            # Return results
            if track:
                return x, (torch.full_like(res_norm.squeeze(-1), it + 1, dtype=torch.long), 
                        res_norm.squeeze(-1))
            return x

    def _dense_whitened_solve(self, 
        JTJ: torch.Tensor,              # already S·(JᵀJ)·S if scaling is on
        g_total: torch.Tensor,
        lam: float,
        D_lm: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, int, torch.Tensor | None]:
        """
        Solve the LM linear system in whitened space using a dense Cholesky factorization.

        Parameters
        ----------
        Aop : SumJTJ
            Operator defining JᵀJ.
        g_total : torch.Tensor
            Gradient vector of shape (n,).
        lam : float
            Damping parameter λ.
        D_lm : torch.Tensor, optional
            Diagonal scaling matrix for LM; if None, use identity.

        Returns
        -------
        h : torch.Tensor
            Update vector of shape (n,).
        its : int
            Number of inner solver iterations used.
        pred_reduction : torch.Tensor | None
            Predicted reduction in residual norm, if applicable.
        """
        pred_reduction = None

        n        = JTJ.shape[0]
        # --------------------------------------------------------------------------
        # 1.  Robust Cholesky factor  - if necessary, retrying with an adaptive ridge
        I        = torch.eye(n, device=JTJ.device, dtype=JTJ.dtype)
        diag_J   = torch.diag(JTJ)
        ridge    = 0.0
        for k in range(4):                              # <= 4 attempts is enough
            try:
                L = torch.linalg.cholesky(JTJ + ridge * I)
                break                                   # success!
            except RuntimeError:
                if k == 0:                              # first failure → start ridge
                    ridge = self.vtiny * torch.median(diag_J)
                else:                                   # subsequent → enlarge ×10
                    ridge *= 100.0
        else:
            # Failure - delegate to torch.linalg.solve fallback
            raise RuntimeError("Cholesky failed even after successive ridge enlargements.")

        # Helpers for triangular solves -------------------------------------------
        def L_solve(v):      # solves  L y = v
            return torch.linalg.solve_triangular(L, v.unsqueeze(-1), upper=False).squeeze(-1)

        def LT_solve(v):     # solves  Lᵀ y = v
            return torch.linalg.solve_triangular(L.T, v.unsqueeze(-1), upper=True).squeeze(-1)

        # --------------------------------------------------------------------------
        # 2.  Build whitened rhs and matrix
        g_hat  = L_solve(g_total)                   # g_⟂  (n,)

        #   C = L⁻¹ D L⁻ᵀ     (build without forming the explicit inverse)
        if D_lm is None:
            D_lm = torch.ones_like(diag_J)          # identity if caller passed None

        D_sqrt = torch.diag(D_lm.sqrt())            # (n,n)
        # Solve  L · W = sqrt(D)   for W  (W = L⁻¹ sqrt(D))
        W      = torch.linalg.solve_triangular(L, D_sqrt, upper=False)
        C      = W @ W.T                            # = L⁻¹ D L⁻ᵀ

        A_hat       = torch.eye(n, device=JTJ.device, dtype=JTJ.dtype) + lam * C

        # --------------------------------------------------------------------------
        # 3.  Solve in whitened space and map back
        z           = torch.linalg.solve(A_hat, -g_hat.unsqueeze(-1)).squeeze(-1)
        h           = LT_solve(z)                   # back-transform

        # Optional Dennis-Moré prediction -----------------------------------------
        if self.lambda_scheme == "dennis_more":
            JTJ_h = JTJ @ h
            pred_reduction = -g_total.dot(h) - 0.5 * h.dot(JTJ_h)

        its = 0     # still a direct solve
        return h, its, pred_reduction

    def _lm_linear_step(
        self,
        operators_nested: NestedOps,
        g_total: torch.Tensor,
        n: int,
        lam: float,
        *,
        x_prev: torch.Tensor | None = None,
        tiny: float = 1e-8,
        verbose: bool = False,
        verbose_chosen: bool = True,
    ) -> Tuple[torch.Tensor, int, torch.Tensor | None]:
        """
        Solve one LM substep: (JᵀJ + λD) h = -g    where g=J^T.r

        with PCG (matrix-free), or with PCG with an explicit JᵀJ matrix, or via a direct solve.

        Parameters
        ----------
        operators_nested : nested sequence of JTJOperator,  list[list[JTJOperator]]
            Operators whose sum defines JᵀJ.
        g_total : torch.Tensor
            Gradient vector of length n.
        n : int
            Number of parameters.
        lam : float
            LM damping parameter λ.
        x_prev : torch.Tensor, optional
            Previous solution for warm-start.
        tiny : float, default=1e-8
            Minimum diagonal clamp for stability.
        verbose : bool, default=False
            Print per-iteration info.
        verbose_chosen : bool, default=True
            Print chosen strategy after auto-benchmark.

        Returns
        -------
        h : torch.Tensor
            Update vector of length n.
        its : int
            Number of inner solver iterations used.
        pred_reduction : torch.Tensor | None
            Predicted reduction in residual norm, if applicable.
        """
        pred_reduction = None
        if n == 0:
            return torch.zeros_like(g_total), 0, pred_reduction
        if x_prev is not None and x_prev.numel() != n:
            x_prev = None

        def _flatten_ops(nested):
            """Yield *only* JTJOperator instances from an arbitrarily nested list/tuple."""
            for item in nested:
                if isinstance(item, (list, tuple)):
                    yield from _flatten_ops(item)          # recurse
                else:
                    yield item                             # assume JTJOperator

        def _predicted_reduction(g, JTJ_h, h):
            """
            g        = Jᵀ r
            JTJ_h    = (JᵀJ) h
            returns  m(0) - m(h)
            """
            return -g.dot(h) - 0.5 * h.dot(JTJ_h)
        
        # Flatten and fuse the operators into a single SumJTJ
        ops_flat = list(_flatten_ops(operators_nested))
        Aop_unscaled = SumJTJ(ops_flat)             # Σ op_i   (Gauss-Newton)

        if self.LM_strategy in (None, "matfree"):
            _cfg.PREFER_DENSE_DIAG = False
        else:                                       # "explicit" or "direct_solve"
            _cfg.PREFER_DENSE_DIAG = True
            
        # Define the scaling matrix S and create the scaled operator  H' = S * H * S
        if self.parameter_scaling:
            diag_JTJ_unscaled = Aop_unscaled.diag()
            s_raw = 1.0 / diag_JTJ_unscaled.sqrt().clamp_min(1e-12)
            low, high = torch.quantile(s_raw, torch.tensor([0.05, 0.95],  # get robust scale factors
                         dtype=s_raw.dtype, device=s_raw.device))
            S_diag = s_raw.clamp(low, high)                               # avoiding extremes
            Aop = ScaledJTJ(Aop_unscaled, S=S_diag)
            g_total = S_diag * g_total              # scale the J^T.residuals vector
            if x_prev is not None:
                x_prev = x_prev / S_diag
        else:
            Aop = Aop_unscaled
            S_diag = None

        diag_JTJ = Aop.diag() # i.e. diag(H) or diag(H') = S²*diag(H)

        if self.parameter_scaling:
            D_lm = torch.ones_like(diag_JTJ)
        else:
            scale_D = diag_JTJ.clamp_min(tiny).median()
            D_lm    = diag_JTJ.clamp_min(scale_D)

        diag_A  = diag_JTJ + lam * D_lm

        have_dense = Aop.has_dense 

        if self.LM_strategy == "direct_solve":
            if have_dense:
                JTJ = Aop.dense()
                A = JTJ + lam*torch.diag(D_lm)

                if self.whiten_cholesky:
                    # Use the diagonal of the *matrix that will actually be factorised*:
                    #   - if column-scaling is active, that is diag(S H S)
                    #   - otherwise it is the raw diag(H)
                    diag_J = Aop.diag() if self.parameter_scaling else Aop_unscaled.diag()
                    s_min, s_med, s_max = diag_J.min(), diag_J.median(), diag_J.max()

                    # crude κ(JᵀJ)  (diagonal only)
                    kappa_diag = s_max / s_min.clamp_min(tiny)

                    # ρ = how dominant the damping will be in the whitened system
                    rho_whitened = lam * D_lm.median() / s_med           # dimension-free ratio

                    use_whiten = (kappa_diag < 1e13) and (rho_whitened < 50.0)
                else:
                    use_whiten = False

                if use_whiten:
                    # In the scaled system the damping matrix is *exactly* the one already chosen for the direct solve.
                    D_for_whiten = D_lm

                    try:
                        h, its, pred_reduction = self._dense_whitened_solve(JTJ, g_total, lam, D_lm=D_for_whiten)
                        self.state["whiten_success"] += 1
                    except RuntimeError:              # Cholesky failed => fall back
                        self.state["whiten_fail"] += 1
                        use_whiten = False

                if not use_whiten:
                    h = torch.linalg.solve(A, -g_total.unsqueeze(-1)).squeeze(-1)
                if self.lambda_scheme == "dennis_more":
                    pred_reduction = _predicted_reduction(g_total, JTJ@h, h)
                if S_diag is not None: h = S_diag * h
                return h, 0, pred_reduction
            else:
                assert False, "Direct solve requires the J^T.J matrix to be available."

        # Prepare pre-conditioner and solve
        M_inv = 1.0 / diag_A
        rtol  = max(1e-6, min(0.1, lam/(lam+1)))
        eps   = torch.finfo(g_total.dtype).eps
        atol  = eps*max(1.0, torch.linalg.norm(-g_total))
        maxit = 4*n

        # region pick LM strategy once on first call
        if self.LM_strategy is None:
            def _can_build_explicit(n, dtype, device, mem_frac_free=0.25, n_hard_max=15000):
                print(f"[auto-LM] Testing explicit matrix build for n={n}...")
                if n > n_hard_max:
                    return False                              # don't even bother to try.
                if not have_dense:
                    print(f"[auto-LM] No explicit matrix available.")
                    return False                              # no Hessian matrix available
                itemsize = torch.finfo(dtype).bits // 8
                bytes_needed = n * n * itemsize
                if device.type == 'cuda':
                    free, _ = torch.cuda.mem_get_info(device.index)
                else:                     # CPU
                    import psutil
                    free = psutil.virtual_memory().available
                return bytes_needed < mem_frac_free * free

            can_explicit = _can_build_explicit(n, g_total.dtype, g_total.device)
            print(f"[auto-LM] Explicit matrix build: {can_explicit} (n={n})")
            if not can_explicit:
                self.LM_strategy = "matfree"          # nothing to test
                print(f"[auto-LM] Explicit matrix too large, so using {self.LM_strategy.upper()} PCG")
                self.n_its_strategy_switch = None
            else:
                # -------- run a *single* benchmark CG solve each path -----
                atol = 0.0 ; rtol = 1e-6 # set small values for the test
                # direct solve
                with _Timer(g_total.device) as t_direct:
                    JTJ = Aop.dense()
                    A = JTJ + lam*torch.diag(D_lm)
                    h_direct = torch.linalg.solve(A, -g_total.unsqueeze(-1)).squeeze(-1)
                    pred_reduction_direct = None
                    if self.lambda_scheme == "dennis_more":
                        pred_reduction_direct = _predicted_reduction(g_total, JTJ@h_direct, h_direct)
                    its_direct = 0
                self._t_direct = t_direct.ms

                # explicit
                with _Timer(g_total.device) as t_build:
                    JTJ = Aop.dense()
                    A = JTJ + lam*torch.diag(D_lm)
                self._t_build_H = t_build.ms
                with _Timer(g_total.device) as t:
                    h_expl, (its_expl, _)   = self._pcg(-g_total, A=A,    matvec=None,   M_inv=M_inv, n=None, x0=x_prev, rtol=rtol, atol=atol, maxit=maxit, track=True, verbose=True)
                    pred_reduction_expl = None
                    if self.lambda_scheme == "dennis_more":
                        pred_reduction_expl = _predicted_reduction(g_total, JTJ@h_expl, h_expl)
                self._t_mv_explicit = t.ms/(its_expl+1e-9)

                # matrix-free
                with _Timer(g_total.device) as t:
                    matvec_noridge = lambda v: Aop.matvec(v)
                    matvec = lambda v: matvec_noridge(v) + lam*D_lm*v
                    h_mfree, (its_mfree, _) = self._pcg(-g_total, A=None, matvec=matvec, M_inv=M_inv, n=n,    x0=x_prev, rtol=rtol, atol=atol, maxit=maxit, track=True, verbose=True)
                    pred_reduction_mfree = None
                    if self.lambda_scheme == "dennis_more":
                        JTJ_h = matvec_noridge(h_mfree)
                        pred_reduction_mfree = _predicted_reduction(g_total, JTJ_h, h_mfree)
                self._t_mv_free = t.ms/(its_mfree+1e-9)

                n_its_typical = max(its_expl, its_mfree, 100) # assume 100 iterations to be typical

                # pick winner
                time_direct =                   self._t_direct
                time_mfree  =                   self._t_mv_free     * n_its_typical
                time_expl   = self._t_build_H + self._t_mv_explicit * n_its_typical
                times = {
                    "direct_solve": time_direct,
                    "explicit":     time_expl,
                    "matfree":      time_mfree
                }
                self.LM_strategy = min(times, key=times.get)

                if self.LM_strategy == "direct_solve":
                    h_chosen, its_chosen, pred_reduction = h_direct, its_direct, pred_reduction_direct
                elif self.LM_strategy == "explicit":
                    h_chosen, its_chosen, pred_reduction = h_expl, its_expl, pred_reduction_expl
                    self.n_its_strategy_switch = int((time_direct - self._t_build_H) / self._t_mv_explicit) + 1
                else:
                    h_chosen, its_chosen, pred_reduction = h_mfree, its_mfree, pred_reduction_mfree
                    self.n_its_strategy_switch = int(time_direct / self._t_mv_free) + 1

                if verbose_chosen:
                    print(f"[auto-LM] direct solve {time_direct:.1f} ms | explicit {time_expl:.1f} ms {its_expl} | mat-free {time_mfree:.1f} ms {its_mfree}, so using {self.LM_strategy.upper()}")
                    if self.n_its_strategy_switch is not None:
                        print(f"[auto-LM] At {self.n_its_strategy_switch} iterations direct solve will be faster.")

                if S_diag is not None: h_chosen = S_diag * h_chosen
                return h_chosen, its_chosen, pred_reduction         # first call done
        # endregion

        if self.LM_strategy == "explicit" and have_dense:
            JTJ = Aop.dense()
            A = JTJ + lam*torch.diag(D_lm)
            h, (its, res) = self._pcg(-g_total, A=A,    matvec=None,   M_inv=M_inv, n=None, x0=x_prev, rtol=rtol, atol=atol, maxit=maxit, track=True, verbose=True)
            if self.lambda_scheme == "dennis_more":
                pred_reduction = _predicted_reduction(g_total, JTJ@h, h)
            if verbose: print(f"[Info] Explicit Matrix PCG done: its={its}, final_res_norm={res:.2e}")
        else: # -------- matrix-free PCG -----------------------------------------
            matvec_noridge = lambda v: Aop.matvec(v)
            matvec = lambda v: matvec_noridge(v) + lam*D_lm*v
            h, (its, res) = self._pcg(-g_total, A=None, matvec=matvec, M_inv=M_inv, n=n,    x0=x_prev, rtol=rtol, atol=atol, maxit=maxit, track=True, verbose=True)
            if self.lambda_scheme == "dennis_more":
                JTJ_h = matvec_noridge(h)
                pred_reduction = _predicted_reduction(g_total, JTJ_h, h)
            if verbose: print(f"[Info] Matrix-Free     PCG done: its={its}, final_res_norm={res:.2e}")

        if self.n_its_strategy_switch is not None:
            if its > 2*self.n_its_strategy_switch:
                print(f"[auto-LM] Solution with {self.LM_strategy.upper()} used {its} > 2*{self.n_its_strategy_switch} iterations. We are switching to direct solve.")
                self.LM_strategy = "direct_solve"

        if S_diag is not None: h = S_diag * h
        return h, its, pred_reduction

    def _blockwise_lm_update(
        self,
        p_h: torch.Tensor,
        p_h_lin: torch.Tensor,
        lam: float,
        *,
        h_prev: torch.Tensor | None = None,
        allow_gauss_seidel: bool = True,
        iteration: int = 0,
        lam_LM: float = 0.0,
    ) -> Tuple[int, torch.Tensor]:
        """
        Assemble and solve per-bucket Levenberg-Marquardt sub-systems, then
        scatter the resulting parameter increments back into *p_h*.

        Parameters
        ----------
        p_h : torch.Tensor
            Flattened parameter vector *(P,)* that will be **updated in place**
            with the increments `h` computed for each bucket.
        lam : float
            Current LM damping coefficient λ.
        h_prev : torch.Tensor or None, optional
            Previously accepted update vector, used as a warm-start for PCG
            if available.  Defaults to ``None``.
        allow_gauss_seidel : bool, default ``True``
            If ``True``, buckets whose parameters influence multiple output
            dimensions are solved with a Gauss-Seidel sweep; otherwise such
            coupled buckets are skipped.

        Returns
        -------
        Tuple[int, torch.Tensor]
            Number of PCG iterations performed in the **last** bucket solved
            (useful for adaptive strategy switching).
            The second element is the sum of predicted reductions in residual
            norm across all buckets, or ``None`` if no prediction was made.

        Notes
        -----
        The routine proceeds in two passes:

        1. **Survey pass** - iterate over every residual-module block to collect
        gradient vectors *g* and ``JTJOperator`` objects, grouping them into
        “buckets” keyed by *(output dim, parameter set)*.

        2. **Solve pass** - for each bucket, build the unioned gradient and
        Hessian operators, call :py:meth:`_lm_linear_step`, then add the
        resulting increment back into *p_h*.

        A bucket is *separable* when its parameters affect exactly one output
        dimension, enabling a single scalar solve.  Otherwise, a coupled solve
        is attempted (Gauss-Seidel if allowed).  The integer returned lets the
        caller monitor inner-solver workload.
        """
        device, dtype = p_h.device, p_h.dtype
        its_last = 0
        pred_reduction_sum = None
        max_batches = self.subsample_batches

        if self.use_geodesic_acceleration:
            self._last_JTJ_ops = []            # start a fresh list

        # ---------- First pass : survey the providers we have, and what they contribute ------
        buckets: dict[tuple[int, tuple[int]], dict] = {}

        def _bucket(key):
            if key not in buckets:
                buckets[key] = dict(amap_parts=[], g_parts=[], ops_parts=[], separable=True)
            return buckets[key]

        # copy current parameter vector into the live tensors once
        self._copy_into_params(self.params, p_h)

        for rm in self.residual_modules:              # ResidualsModule
            for blk_orig in rm.blocks():              # provider blocks
                for blk in self._maybe_split_block(blk_orig):
                    gmap = blk["global_map"]
                    if gmap.numel() == 0:
                        continue

                    g_blk, ops_blk, sep_blk, amap_blk = rm.accumulate(
                        p_h, device,
                        global_map    = gmap,
                        analytic_map  = blk.get("analytic_map"),
                        segments      = blk.get("segments"),
                        dimension_map = blk.get("dimension_map"),
                        param_mask    = blk.get("param_mask"),
                        weight        = blk["weight"],
                        max_batches   = max_batches,
                        )

                    if g_blk is None:                    # provider has no params here
                        continue

                    ny = g_blk.shape[0]                  # number of output dims

                    # print(f"[LM] {amap_blk.shape=} {g_blk.shape=}") # TODO: remove
                    assert amap_blk.flatten().numel() == g_blk.flatten().numel(), "provider produced gradient length different to analytic_map length"
                    amap_blk_reshaped = amap_blk.reshape(g_blk.shape) # UPDATED

                    for d in range(ny):
                        g_d    = g_blk[d]
                        amap_d = amap_blk_reshaped[d]

                        assert amap_d.numel() == g_d.numel(), "provider produced gradient length different to analytic_map length"

                        # key = (d, tuple(torch.sort(amap_d).values.tolist())) # TODO - remove
                        key = (d, tuple(amap_d.tolist())) # We keep the original order so that per-epoch shuffling has an effect on the local linear system.
                        b   = _bucket(key)
                        b["amap_parts"].append(amap_d)
                        b["g_parts"].append(g_d)
                        b["ops_parts"].append(ops_blk[d])
                        b["separable"] &= sep_blk

        # ---------- Second pass : solve each bucket --------------------------------
        for (d, _), b in buckets.items():

            amap_union = torch.cat(b["amap_parts"])
            amap_union, rev = torch.unique_consecutive(amap_union, return_inverse=True)
            P = amap_union.numel()

            g = torch.zeros(P, device=device, dtype=dtype)
            ops = []
            ops_global = []

            ptr = 0
            for amap_p, g_p, ops_p in zip(b["amap_parts"], b["g_parts"], b["ops_parts"]):
                n = amap_p.numel()
                g.index_add_(0, rev[ptr:ptr+n], g_p)
                offset = rev[ptr].item()
                for op in ops_p:
                    shifted = ShiftedJTJ(op, offset, P)
                    ops.append(shifted)

                    if self.use_geodesic_acceleration and lam_LM > self.ga_lam_min:
                        shifted_global = ShiftedJTJ(op,
                            offset = amap_union[offset].item(),   # global index
                            P_total = self.total_parameters)
                        ops_global.append(shifted_global)

                ptr += n

            if not ops:
                continue

            if self.use_geodesic_acceleration and lam_LM > self.ga_lam_min:
                self._last_JTJ_ops.append(SumJTJ(ops_global))

            # build per-bucket warm-start
            x_prev_slice = None
            if h_prev is not None and h_prev.numel() == p_h.numel():
                # keep parameter order identical to amap_union
                x_prev_slice = h_prev[amap_union].clone()

            # choose separable or coupled path
            if b["separable"]:
                # here the bucket contains parameters that influence only
                # output-dimension d -> one solve
                h, its, pred_reduction = self._lm_linear_step([SumJTJ(ops)], g, P, lam,
                                            x_prev=x_prev_slice, tiny=self.tiny)
                p_h[amap_union] += h
                its_last = its
            else:
                if not allow_gauss_seidel:
                    continue
                h, its, pred_reduction = self._lm_linear_step([SumJTJ(ops)], g, P, lam,
                                            x_prev=x_prev_slice, tiny=self.tiny)
                p_h[amap_union] += h
                its_last = its

            if pred_reduction is not None:
                pred_reduction_sum = (
                    pred_reduction if pred_reduction_sum is None
                    else pred_reduction_sum + pred_reduction)
    
            # now p_h should contain the updated parameters

        # Build the full gradient vector for the fallback line-search
        g_full = torch.zeros_like(p_h)
        for (d, _), b in buckets.items():
            for g_p, amap_p in zip(b["g_parts"], b["amap_parts"]):
                g_full[amap_p] += g_p           # same scatter pattern you used for JTJ
        self.state["last_g"] = g_full           # keep for possible fallback

        p_h_lin[:] = p_h[:] # in-place copy for linear refinement

        # ----------------------------------------------------------------------
        # final linear LS refinement on the a-layer (across *all* residual-modules)
        # ----------------------------------------------------------------------
        if self.linear_refinement and iteration > 0:       # important: skip first iteration
            self._copy_into_params(self.params, p_h)    # push p_h into live tensors

            for rm in self.residual_modules:
                for pr in getattr(rm, "providers", []):
                    if not hasattr(pr, "linear_refinement"):
                        continue

                    idx, new_vals = pr.linear_refinement([rm], device=p_h.device, lam_LM=lam_LM, ridge_val=self.lin_ridge_floor)
                    if idx is None: continue                                # singular so skip

                    # p_h_lin[:new_vals.shape[-1]] = new_vals[idx.argsort()]  # in-place update
                    p_h_lin[idx] = new_vals
        # ----------------------------------------------------------------------

        return its_last, pred_reduction_sum

    def step(self):
        """
        Perform a single Predictive LM iteration: block-wise solves, quadratic extrapolation,
        damping update, and convergence checks.

        Returns
        -------
        loss : float
            Current training sum-of-squares, or other loss function.
        loss_val : float or None
            Validation loss if `datagen_val` is active, otherwise None.
        """
        state = self.state

        p = torch.cat([p.view(-1) for p in self.params])

        num_params = p.size(0)

        if state['init']:
            print(f"Number of parameters: num_params: {num_params}")
            state['start_time'] = timeit.default_timer()

        # region Get state variables
        lam = state['lam']
        iter = state['iter']
        iter_old = state['iter_old']
        chisq = state['chisq']
        chisq_old = state['chisq_old']
        iaccept = state['iaccept']
        iaccept_Quad = state['iaccept_Quad']
        naccept = state['naccept']
        naccept_Quad = state['naccept_Quad']
        naccept_lin = state['naccept_lin']
        last_lin = state['last_lin']
        f_sq = state['f_sq']
        fval_sq = state['fval_sq']
        h_prev = state['h_prev']
        its_prev = state['its_prev']
        quad_jump = state['quad_jump']
        quad_attempts = state['quad_attempts']
        quad_skipped = state['quad_skipped']
        quad_prev_metric = state['quad_prev_metric']
        total_skipped_Quad = state['total_skipped_Quad']
        self.lambda_scheme = state['lambda_scheme']
        accepted_linear = False
        # endregion

        # Now for the Levenberg-Marquardt part
        with torch.no_grad():

            # The convention we're adopting throughout is that residuals are 
            #   r = y - f(x, p)
            # also, that Jacobians are
            #   J = dr/dp = -df/dp

            p_h = p.clone()
            p_h_lin = p.clone()

            if self.enable_parameter_scaling:
                bm = self._find_base_model()          # may return None
                if bm is not None and hasattr(bm, "all_segments_ever_active"):
                    ready_for_scaling = bm.all_segments_ever_active() # proceed only after *all* segments are active
                else:
                    ready_for_scaling = True  # could not locate the base model -> fall back to "always ready"

                if (ready_for_scaling
                        and not self.parameter_scaling
                        and lam < self.lam_min*10
                        and iter >= self.parameter_scaling_iter_min):

                    self.parameter_scaling = True
                    print(f"[LM] Enabling parameter scaling {iter=}, lambda={lam:.4e}")

            # region optional periodic sparsity re-probe
            if (self._separable_groups is not None and
                self._reprobe_separable_every is not None and
                iter > 0 and iter % self._reprobe_separable_every == 0):
                Sep = probe_jacobian_sparsity(self.residual_modules,
                                               batches_per_rm=2,
                                               device=self.device)
                self._separable_groups, self._dimension_map_full = \
                    incidence_to_groups(Sep)
            # endregion

            # let every provider get ready for this epoch:
            for rm in self.residual_modules:
                for pr in getattr(rm, "providers", []):
                    if hasattr(pr, "prepare_epoch"):
                        pr.prepare_epoch(iter, device=self.device)

            its_prev, pred_reduction = self._blockwise_lm_update(p_h, p_h_lin, lam, h_prev=h_prev, allow_gauss_seidel=True, iteration=iter, lam_LM=lam)
            # NOTE - p_h and p_h_lin have been updated in-place by _blockwise_lm_update()

            f_h_sq     = self.accum_f_sq(self.residual_modules, p_h)

            # region geodesic acceleration
            if self.use_geodesic_acceleration:
                if iter > 0 and lam > self.ga_lam_min: # GA is rarely useful for small λ
                    # g_old was saved by _blockwise_lm_update
                    g_old = self.state.get("last_g", None)
                    if g_old is None:
                        g_old = self._accum_gradient(self.residual_modules, p)

                    # g_new at p + h  (p_h already contains p+h)
                    g_new = self._accum_gradient(self.residual_modules, p_h)

                    dg_dir = (g_new - g_old)
                    norm_h = torch.linalg.norm(p_h - p) + self.vtiny
                    dg_dir /= norm_h                         # directional derivative

                    # reuse the *same* linear solver we just used for h
                    # JTJ operator list is still live in `its_prev` scope
                    a, _, _ = self._lm_linear_step(
                        operators_nested=[self._last_JTJ_ops],
                        g_total=dg_dir,
                        n=p.numel(),
                        lam=self.state['lam'],                  # identical damping
                        x_prev=None,
                        tiny=self.tiny,
                        verbose=False,
                        verbose_chosen=False,
                    )

                    # safety-cap
                    max_norm = self.ga_max_ratio * norm_h          # ga_max_ratio ~ 0.3
                    if torch.linalg.norm(a) > max_norm:
                        a = a * (max_norm / torch.linalg.norm(a))

                    # back-tracking on alpha
                    alpha = self.ga_alpha                          # e.g. 0.5
                    for _ in range(5):  # try up to 5 times
                        p_ga = p + (p_h - p) + alpha * a
                        f_ga_sq = self.accum_f_sq(self.residual_modules, p_ga)
                        if f_ga_sq < f_h_sq:
                            p_h, f_h_sq = p_ga, f_ga_sq            # accept GA
                            p_h_lin.copy_(p_h)                     # start linear LS *from* GA
                            self.quadratic_p_buffer.appendleft(p_h.clone())
                            if self.verbose:
                                print(f"[LM] GA accepted: {iter=}, alpha={alpha:.3f},  ‖a‖/‖h‖={torch.linalg.norm(a)/norm_h:.2f}")
                            break
                        alpha *= 0.5                               # else shrink α
            # endregion

            if self.linear_refinement:
                f_h_lin_sq = self.accum_f_sq(self.residual_modules, p_h_lin)
                if f_h_lin_sq < f_h_sq:
                    # if the linearized step is better, use it
                    p_h = p_h_lin.clone()
                    f_h_sq = f_h_lin_sq.clone()
                    accepted_linear = True

            if self.iter_info is not None and iter % self.iter_info == 0:
                print(f"iter: {iter}, f_h_sq: {f_h_sq}, lam: {lam}")

                if self.verbose_action_angles:
                    for mod in self.residual_modules:
                        if mod.dataloader is not None:
                            # For modules with a dataloader (empirical data)
                            for batch in mod.dataloader:
                                inputs, targets = mod.get_data_batch(batch, p_h.device)
                                res = mod.fun_residuals(None, self.model, (inputs, targets))
                                mad_ts   = torch.mean(torch.abs(res[...,0:6]))
                                mad_Js   = torch.mean(torch.abs(res[...,6:9]))
                                print(f"iter: {iter}, f_h_sq: {f_h_sq}, lam: {lam}, ts: {mad_ts.item():.8f}, Js: {mad_Js.item():.8f}")

            accepted = False    
            if self.lambda_scheme == "marquardt":  # The original and best !
                if f_h_sq < f_sq:                  # Accept the new parameters if the residual has improved
                    accepted = True
                    lam = max(lam / self.lam_decrease_factor, self.lam_min)
                else:
                    lam = lam * self.lam_increase_factor
                    if lam >= self.lam_max:
                        print("[LM] Stopping: lam has reached lam_max")
                        state['halt'] = True
                    lam = min(lam, self.lam_max)
            elif self.lambda_scheme == "dennis_more":  # very disappointing for highly non-linear problems
                if pred_reduction is None:
                    pred_reduction = torch.tensor(0., dtype=f_h_sq.dtype, device=f_h_sq.device)
                actual_reduction = 0.5 * (f_sq - f_h_sq)     # note the 0.5 so it matches theory
                pred_reduction_f = pred_reduction.item()
                actual_reduction_f = actual_reduction.item()
                print(f"[LM] {iter=}, actual_reduction: {actual_reduction_f:.4e}, pred_reduction: {pred_reduction_f:.4e}, lam: {lam:.4e}")
                # guard against tiny / negative predictions
                if pred_reduction_f <= 0:
                    rho = -float('inf')            # force rejection and increase lam
                else:
                    rho = actual_reduction_f / pred_reduction_f
                if rho > self.rho_hi:          # strong success
                    accepted = True
                    shrink = max(1/3, 1 - (2*rho - 1)**3)
                    lam    = max(lam * shrink, self.lam_min)
                elif rho < self.rho_lo:        # failure
                    accepted = False
                    lam    = lam * 2
                else:                              # mediocre - accept but keep lam
                    accepted = True

                if (not accepted and lam >= self.lam_max):
                    print(f"[LM] {iter=}, Dennis-More degenerate, switching to marquardt and resetting lambda")
                    self.lambda_scheme = "marquardt"
                    lam = self.lam0                  # reset trust-region size
                    self.linear_refinement = True    # re-enable linear refinement
                    last_lin = iter

                lam = min(lam, self.lam_max)
            else:
                raise ValueError(f"Unknown lambda_scheme: {self.lambda_scheme}")

            if accepted:                                      
                # region Quadratic extrapolation acceptance logic
                if self.use_quadratic_extrapolation:
                    self.quadratic_p_buffer.appendleft(p_h.clone())       # push onto the deque
                    coeffs = self._compute_quadratic_coeffs()
                    if coeffs is not None:
                        quad_attempts += 1
                        raw = int(math.floor(quad_jump + 0.5))
                        t_int = max(self.quad_min, min(raw, self.quad_max))
                        t_fit = -t_int                          # future is negative
                        p_fit = coeffs[0] + coeffs[1]*t_fit + coeffs[2]*t_fit**2
                        f_fit_sq = self.accum_f_sq(self.residual_modules, p_fit)

                        if f_fit_sq < f_h_sq:
                            for t_fill in range(-1, t_fit, -1):            # fill in the steps we've jumped over with our quadratic fit
                                self.quadratic_p_buffer.appendleft(coeffs[0] + coeffs[1]*t_fill + coeffs[2]*t_fill**2)
                            self.quadratic_p_buffer.appendleft(p_fit)      # add the final step of the quadratic fit to the buffer
                            p_h, f_h_sq = p_fit.clone(), f_fit_sq.clone()
                            iaccept_Quad += 1
                            naccept_Quad += 1
                            quad_skipped += t_int
                            total_skipped_Quad += t_int # like quad_skipped, but cumulative

                    # Every quad_window attempts, retune jump size
                    if quad_attempts >= self.quad_window:
                        metric = quad_skipped / quad_attempts  # = J · p_success
                        if metric > quad_prev_metric:
                            # we improved: try a slightly bigger float jump
                            quad_jump = min(self.quad_max, quad_jump * 1.1)
                        else:
                            # it got worse: tone it down
                            quad_jump = max(self.quad_min, quad_jump * 0.9)

                        if self.verbose:
                            print(f"Quadratic jump size: {quad_jump:.2f}, metric: {metric:.2f}, prev_metric: {quad_prev_metric:.2f}, skipped: {quad_skipped}, attempts: {quad_attempts}")
                        # prepare for next window
                        quad_prev_metric = metric
                        quad_attempts    = 0
                        quad_skipped     = 0
                # endregion

                h_prev = p_h - p # the accepted update vector
                p = p_h.clone()
                f_sq = f_h_sq.clone()

                iaccept += 1; naccept += 1
                if accepted_linear:
                    naccept_lin += 1
                    last_lin = iter

            if accepted and self.enable_reseeding and iter < self.reseed_iter_cutoff:
                offenders_all = []
                for rm in self.residual_modules:
                    for pr in rm.providers:
                        offenders_all.extend(pr.base_model.report_K_colinearity(tau=0.99, silent=True))

                # fresh batch at *accepted* params p
                x_b, r_b = self._sample_residual_batch(p)

                # --- pick *any* provider that owns a base_model -------------
                target_pr = next(pr
                                for rm in self.residual_modules
                                for pr in rm.providers
                                if hasattr(pr, "base_model"))

                if offenders_all and self.state.get("n_reseeds", 0) < self.max_reseeds:
                    offenders_all.sort(key=lambda d: -abs(d["cos"]))
                    worst_offender_pair = offenders_all[0]

                    # --- Get the live model parameters to calculate strengths ---
                    a_pieces, _, _, _ = target_pr.base_model.get_parameters()
                    O = target_pr.base_model.Nout_size
                    W = target_pr.base_model.seg_width

                    s_i, o_i = worst_offender_pair['seg_i'], worst_offender_pair['out_i']
                    a_block_i = a_pieces[s_i].view(O, W)
                    strength_i = torch.linalg.norm(a_block_i[o_i, :])

                    s_j, o_j = worst_offender_pair['seg_j'], worst_offender_pair['out_j']
                    a_block_j = a_pieces[s_j].view(O, W)
                    strength_j = torch.linalg.norm(a_block_j[o_j, :])

                    # --- Choose the weaker one to reseed ---
                    if strength_i < strength_j:
                        seg_to_fix = s_i
                    else:
                        seg_to_fix = s_j

                    ret = target_pr.base_model.reseed_segment(
                            seg_to_fix,                 # which segment
                            x_b,                        # the fresh batch of inputs
                            r_b,                        # the fresh batch of residuals
                            self.residual_modules,      # full training residual-modules (for LS)
                            iter_now=iter,              # iteration stamp
                            cooldown=20,
                            max_tries=5,)

                    if ret is not None:                     # we really reseeded
                        idx, new_vals = ret                 # 1-D tensors on same device / dtype
                        chisq_pre_reseed = f_sq.item()
                        cos_bad = worst_offender_pair["cos"]     # offending similarity

                        # update the flat parameter vector that LM owns
                        p[idx] = new_vals                   # p is the live clone in this step
                        self._copy_into_params(self.params, p)   # scatter into nn.Parameters

                        # propagate into every analytic provider
                        for rm in self.residual_modules + (self.residual_modules_val or []):
                            for pr in rm.providers:
                                _refresh_NestyNet_params(pr, p)

                        # reset bookkeeping and recompute losses
                        f_sq      = self.accum_f_sq(self.residual_modules,       p)
                        if self.residual_modules_val is not None:
                            fval_sq = self.accum_f_sq(self.residual_modules_val, p)

                        chisq      = f_sq.item()
                        print(f"[LM] Reseeding segment {seg_to_fix} at iter {iter}, |cos|={abs(cos_bad):.4f}, chisq {chisq_pre_reseed} -> {chisq}")
                        chisq_old  = chisq          # new baseline
                        h_prev     = None
                        its_prev   = 0
                        self.quadratic_p_buffer.clear()
                        self._reset_lambda()

                        self.state['n_reseeds'] += 1

            iter += 1
                
            # region Check for convergence from time to time
            if (iter==1 or iter%self.iter_check==0):
                if in_notebook(): clear_output(wait=True)

                chisq = f_sq.item()                              # chi^2. Well, chi^2-like, as we're ingnoring uncertainties...
                chisq_diff = chisq_old-chisq
                chisq_old = chisq
    
                if self.datagen_val is not None:
                    fval_sq = self.accum_f_sq(self.residual_modules_val, p)
                    chisq_val = fval_sq.item()
                    if in_notebook():
                        display(f"Iter {iter}, chisq: {chisq}, improvement: {chisq_diff}, val-set chisq: {chisq_val}, nacc: {naccept}, nacc_lin: {naccept_lin}, skipped_Quad: {total_skipped_Quad}, acc_frac: {iaccept/(iter-iter_old)}, lambda: {lam}")
                    else:
                        print(f"Iter {iter}, chisq: {chisq}, improvement: {chisq_diff}, val-set chisq: {chisq_val}, nacc: {naccept}, nacc_lin: {naccept_lin}, skipped_Quad: {total_skipped_Quad}, acc_frac: {iaccept/(iter-iter_old)}, lambda: {lam}")
                else:
                    if in_notebook():
                        display(f"Iter {iter}, chisq: {chisq}, improvement: {chisq_diff}, nacc: {naccept}, nacc_lin: {naccept_lin}, skipped_Quad: {total_skipped_Quad}, acc_frac: {iaccept/(iter-iter_old)}, lambda: {lam}")
                    else:
                        print(f"Iter {iter}, chisq: {chisq}, improvement: {chisq_diff}, nacc: {naccept}, nacc_lin: {naccept_lin}, skipped_Quad: {total_skipped_Quad}, acc_frac: {iaccept/(iter-iter_old)}, lambda: {lam}")

                if self.verbose_action_angles:
                    for mod in self.residual_modules:
                        if mod.dataloader is not None:
                            # For modules with a dataloader (empirical data)
                            for batch in mod.dataloader:
                                inputs, targets = mod.get_data_batch(batch, p.device)
                                res = mod.fun_residuals(None, self.model, (inputs, targets))
                                mad_ts   = torch.mean(torch.abs(res[...,0:6]))
                                mad_Js   = torch.mean(torch.abs(res[...,6:9]))
                                print(f"iter: {iter}, f_sq: {f_sq}, lam: {lam}, ts: {mad_ts.item():.8f}, Js: {mad_Js.item():.8f}")

                if self.verbose:
                    time_now = timeit.default_timer()
                    elapsed_time = (time_now - state['start_time'])/3600.0
                    frac_done=iter/self.max_iter
                    print("elapsed time, time left, total",elapsed_time,elapsed_time/frac_done-elapsed_time,elapsed_time/frac_done)

                iter_old = iter
                iaccept = 0 
                    
                if chisq_diff < self.chisq_tol: state['halt'] = True

                if self.Time_max is not None:
                    time_now = timeit.default_timer()
                    elapsed_time = (time_now - state['start_time'])/3600.0
                    if elapsed_time*3600.0 > self.Time_max:
                        state['halt'] = True
                        print("Halting - time limit reached")
        # endregion

        # adaptive ridge floor for linear refinement
        if self.linear_refinement:
            if (iter - last_lin) >= self.lin_ridge_halflife:
                self.lin_ridge_floor *= 0.5
                last_lin = iter        # avoid multiple hits
                if self.verbose:
                    print(f"[linear refinement] ridge floor reduced to {self.lin_ridge_floor:.1e}")
            if lam > 1.0e6:
                print("INFO: Levenberg-Marquardt damping is now too large, stopping linear refinement.")
                self.linear_refinement = False  # turn off linear refinement for good when damping gets too large

        # region Update optimizer state
        state['lam'] = lam
        state['iter'] = iter
        state['iter_old'] = iter_old
        state['chisq'] = chisq
        state['chisq_old'] = chisq_old
        state['iaccept'] = iaccept
        state['iaccept_Quad'] = iaccept_Quad
        state['naccept'] = naccept
        state['naccept_Quad'] = naccept_Quad
        state['naccept_lin'] = naccept_lin
        state['last_lin'] = last_lin
        state['f_sq'] = f_sq
        state['fval_sq'] = fval_sq
        state['h_prev'] = h_prev
        state['its_prev'] = its_prev
        state['quad_jump'] = quad_jump
        state['quad_attempts'] = quad_attempts
        state['quad_skipped'] = quad_skipped
        state['quad_prev_metric'] = quad_prev_metric
        state['total_skipped_Quad'] = total_skipped_Quad
        state['lambda_scheme'] = self.lambda_scheme
        state['init'] = False

        if iter >= self.max_iter: state['halt'] = True
        self._update_param_groups(p)    # Update the original parameters in-place
        # endregion

        if self.force_provider_sync:
            for rm in self.residual_modules:
                for pr in getattr(rm, "providers", ()):
                    _refresh_NestyNet_params(pr, p)   # cheap, cached permutation

        loss = f_sq.item()
        loss_val = fval_sq.item() if self.datagen_val is not None else None

        return loss, loss_val
