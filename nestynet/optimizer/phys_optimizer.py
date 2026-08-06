# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import itertools
import statistics
from collections import deque
from typing import Dict

import torch

from nestynet.optimizer.logging_utils import get_optimizer_logger

# --------------------------------- helpers ------------------------------

def nonlinear_score(block, closure, delta_scale=1e-3):
    """Return rho for the given Parameter (or list[Parameter])."""
    # 1) Linear prediction
    loss0 = closure().detach()
    grads = torch.autograd.grad(loss0, block, retain_graph=True, create_graph=False)
    gflat = torch.cat([g.reshape(-1) for g in grads if g is not None])
    if gflat.numel() == 0: return 0.0

    # 2) Probe step  (reuse last Adam step length if available)
    with torch.no_grad():
        Delta_theta = delta_scale * torch.randn_like(gflat)
        off = 0
        for p in block:
            n = p.numel()
            p.add_(Delta_theta[off:off+n].view_as(p))
            off += n

    loss1 = closure().detach()

    # 3) Restore parameters
    off = 0
    with torch.no_grad():
        for p in block:
            n = p.numel();  p.sub_(Delta_theta[off:off+n].view_as(p)); off += n

    # 4) Score
    lin_pred = (gflat * Delta_theta).sum()
    return float(abs((loss1 - loss0) - lin_pred) / (abs(lin_pred) + 1e-12))

def split_if_nonlinear(mod, closure, tau_lin=0.2, tau_nl=0.4, min_params=50):
    """
    Returns a list of (name, block, tag) where tag ∈ {'linear', 'LM'}.
    """
    params = list(mod.parameters(recurse=False))
    n = sum(p.numel() for p in params)
    if n == 0:
        return []

    rho = nonlinear_score(params, closure)

    # large and non-linear?  dive into children
    if rho > tau_nl and n > min_params and any(mod.children()):
        out = []
        for child_name, child in mod.named_children():
            out += [(f"{child_name}.{name}", b, t)
                    for name, b, t in split_if_nonlinear(child, closure, tau_lin, tau_nl, min_params)]
        return out

    tag = 'LM' if rho >= tau_nl else 'linear'
    return [(mod._get_name(), _BlockView(params), tag)]

# A Block is a *view* (list) of the model's genuine tensors - we do NOT
# create duplicate Parameters any more.
class _BlockView(list):
    """Thin wrapper that adds .flat() and .grads() without owning data."""
    def flat(self):
        return torch.cat([p.view(-1) for p in self])

    def grads(self):
        return torch.cat([
            (p.grad if p.grad is not None else torch.zeros_like(p)).view(-1)
            for p in self
        ])

def _power_iters(matvec, dim, device, dtype, n=3):
    v = torch.randn(dim, device=device, dtype=dtype)
    for _ in range(n):
        v = matvec(v);  v /= v.norm()
    top = v.dot(matvec(v))

    w = torch.randn(dim, device=device, dtype=dtype)
    w = w - w.dot(v) * v
    for _ in range(n):
        w = matvec(w);  w = (w - w.dot(v)*v);  w /= w.norm()
    bot = w.dot(matvec(w))
    return top.sqrt(), bot.sqrt()


def _make_jtj_matvec(block, g0, create_graph=False):
    """Return v ↦ (JᵀJ) v  using a fixed 1st-order gradient g0 that
       *is still connected to the graph* (requires_grad=True)."""
    shapes = [p.shape for p in block]
    sizes  = [p.numel() for p in block]
    offs   = [0] + list(itertools.accumulate(sizes))

    def _flat(tensors):
        return torch.cat([t.reshape(-1) for t in tensors])

    def _unflat(vec):
        return [vec[offs[i]:offs[i+1]].view(shapes[i]) for i in range(len(block))]

    def matvec(v):
        v_split = _unflat(v)
        dot     = sum((g * v).sum() for g, v in zip(g0, v_split))
        hv      = torch.autograd.grad(
                    dot, block,
                    retain_graph=True, create_graph=create_graph,
                    allow_unused=True)
        hv = [h if h is not None else torch.zeros_like(p)
              for h, p in zip(hv, block)]
        return _flat(hv).detach()

    return matvec


# ------------------------- block-building strategies --------------------
class BlockStrategy:
    """Abstract base for block grouping."""
    def create(self, model): raise NotImplementedError

class SegmentBlockStrategy(BlockStrategy):
    """One block per segment for Segmented_Base_Model."""
    def create(self, model):
        # unwrap a wrapper such as NestyNet_Model -------------------------
        if not hasattr(model, "a_size") and hasattr(model, "base_model"):
            # delegate to the real segmented core
            model = model.base_model

        if not hasattr(model, "num_segments"):
            return {}
        blocks = {}
        for s in range(model.num_segments):
            block = []
            if model.a_size: block.append(model.a_pieces_fixed[s])
            if model.b_size: block.append(model.b_pieces_fixed[s])
            if model.c_size: block.append(model.c_pieces_fixed[s])
            if model.K_size: block.append(model.K_pieces_fixed[s])
            blocks[f"seg{s}"] = _BlockView(block)
        return blocks

class ParameterBlockStrategy(BlockStrategy):
    """Fallback: one block per Parameter tensor."""
    def create(self, model):
        return {f"param{i}": _BlockView([p])
                for i, p in enumerate(model.parameters())}

class CompositeBlockStrategy(BlockStrategy):
    def __init__(self):
        self.segment = SegmentBlockStrategy()
        self.param   = ParameterBlockStrategy()
    def create(self, model):
        out = {}
        for name, mod in model.named_modules():
            if hasattr(mod, "num_segments"):
                prefix = (name+".") if name else ""
                sub = self.segment.create(mod)
                out.update({prefix+k: v for k,v in sub.items()})
        # any leftover parameter tensors that were not captured:
        captured = {id(p) for blk in out.values() for p in blk}
        rest = [p for p in model.parameters() if id(p) not in captured]
        for i,p in enumerate(rest):
            out[f"extra{i}"] = _BlockView([p])
        return out

# ------------------------- numeric stiffness detector -------------------

def detect_stiff_blocks(model, blocks: Dict[str, _BlockView], closure,
                        cond_thresh=1e1, grad_ratio=5.0):
    """
    Return {name->info} with .is_stiff bool (κ̂ & grad criteria).

    NOTE: The 'kappa' returned here is the condition number of the **Jacobian** J,
    estimated via power iteration on JᵀJ.
       kappa = sqrt( lambda_max(JᵀJ) / lambda_min(JᵀJ) ) = sigma_max(J) / sigma_min(J)

    If you are thinking in terms of the Hessian H ≈ JᵀJ, remember that:
       kappa(H) = kappa(J)²
    So a threshold of 10 here implies a Hessian condition number of 100.
    """
    # ------------------------------------------------------------------
    # First call may come straight after an LM burst: the closure then
    # returns a *detached* scalar.  Re-call once to get a fresh graph.
    # ------------------------------------------------------------------
    loss = closure()
    if not loss.requires_grad:
        loss = closure()            # rebuild graph
    if not loss.requires_grad:      # still False → skip detection
        return {name: dict(is_stiff=False, kappa=0.0, gnorm=0.0)
                for name in blocks}

    all_grad_norms = []
    info = {}
    for name, blk_all in blocks.items():
        # keep only trainable tensors
        blk = [p for p in blk_all if p.requires_grad]
        if not blk:
            info[name] = dict(is_stiff=False, kappa=0.0, gnorm=0.0)
            continue

        # first-order grads
        g = torch.autograd.grad(loss, blk, retain_graph=True,
                                create_graph=True, allow_unused=True)
        # keep only (p, g) where g requires grad
        pairs = [(p, gi) for p, gi in zip(blk, g) if gi is not None and gi.requires_grad]
        if not pairs:                   # nothing to test -> treat as non-stiff
            info[name] = dict(is_stiff=False, kappa=0.0, gnorm=0.0)
            continue
        blk, g = zip(*pairs)
        g_flat = torch.cat([gi.reshape(-1) for gi in g])
        gnorm  = g_flat.norm().item();  all_grad_norms.append(gnorm)
        # diagonal GN estimate
        matvec = _make_jtj_matvec(blk, g, False)
        top, bot = _power_iters(matvec, g_flat.numel(), blk[0].device, blk[0].dtype)
        kappa = (top/bot).item()
        info[name] = dict(kappa=kappa, gnorm=gnorm, is_stiff=False)

    if not all_grad_norms:
        return info

    g_med = statistics.median(all_grad_norms)
    for d in info.values():
        d["is_stiff"] = (d["kappa"] >= cond_thresh) or (d["gnorm"] >= grad_ratio*g_med)
    return info

# ======================================================================
#                           Plateau & patience helpers
# ======================================================================

class PlateauGuard:
    """Detects stagnation of the training loss."""
    def __init__(self, win=6, tol=3e-3):
        self.win, self.tol = win, tol
        self.hist = deque(maxlen=win)
    def update(self, loss_val: float) -> bool:
        self.hist.append(loss_val)
        if len(self.hist) < self.win:
            return False
        max_l, min_l = max(self.hist), min(self.hist)
        return (max_l - min_l) / max_l < self.tol

# ------------------------------------------------------------------
# Patience counter (Adam stagnation)
# ------------------------------------------------------------------
PATIENCE_MAX = 10        # outer steps with ΔL ≤ IMPR_TOL before we force LM
IMPR_TOL     = 1e-6

# --------------------------- sub-solvers --------------------------------
class _BlockLBFGS:
    def __init__(self, history_size=10, max_iter=10): self.hist, self.max = history_size, max_iter
    def solve(self, blk, closure):
        opt = torch.optim.LBFGS(blk, history_size=self.hist, max_iter=self.max, line_search_fn='strong_wolfe')
        loss0 = closure().detach()
        opt.step(closure)
        return loss0

class _BlockLM:
    """
    Adapter around an *already-constructed* ``Predictive_LM_Optimizer``.
    ``fn`` is that optimiser's ``step`` method (signature: () -> (loss, loss_val)).
    ``n_iter`` = number of LM iterations to execute in one burst.

    ``solve`` accepts arbitrary *args so it can be called exactly like the
    block solvers; it ignores them because LM always acts on the *whole*
    parameter set.
    """
    def __init__(self, fn, n_iter: int = 100):
        self.fn, self.n_iter = fn, n_iter

    def solve(self, *_, **__):
        if not callable(self.fn):
            raise RuntimeError(
                "LM solver is unavailable: expected a callable `lm_fn` (typically "
                "`Predictive_LM_Optimizer.step`) when constructing PhysOptimizer."
            )
        last = None
        for _ in range(self.n_iter):
            prev = torch.is_grad_enabled()      # <── save state
            last, _ = self.fn()                 # LM step (may flip it)
            torch.set_grad_enabled(prev)        # <── restore immediately

            # ---------- early exit if the inner LM hit lam_max ----------
            owner = getattr(self.fn, "__self__", None)
            if owner is not None and getattr(owner, "state", {}).get('halt', False):
                break

        # ensure a tensor is handed back so later torch.isnan() works
        return torch.as_tensor(last, dtype=torch.get_default_dtype())

# -------------------------- cycle scheduler -----------------------------
class CycleScheduler:
    def __init__(self, K_adam=100, N_inner=100):
        self.K, self.N = K_adam, N_inner          # cadence & inner-loop length
        self.mode, self.k, self.n = 'adam', 0, 0  # k = Adam counter; n = LM counter

    #  need_lm=True  when stiff blocks / plateau / patience / cadence trigger
    def update(self, need_lm: bool):
        if self.mode == 'adam':
            # -------------------------------------------------------------
            #  Immediate override:  any *need_lm* event forces a switch
            #  (bypasses the usual k ≥ K cadence gate).
            # -------------------------------------------------------------
            if need_lm:
                self.mode, self.n, self.k = 'lm', self.N, 0
            else:
                # normal cadence counter
                self.k += 1
                if self.k >= self.K:
                    self.mode, self.n, self.k = 'lm', self.N, 0
        else:  # currently in LM
            self.n -= 1
            if self.n <= 0:
                self.mode, self.k = 'adam', 0      # reset Adam counter
    @property
    def current(self): return self.mode

# --------------------------- main optimiser -----------------------------
class PhysOptimizer(torch.optim.Optimizer):
    def __init__(self, model, *, lr=1e-3, lm_fn=None, reset_lm_on_entry=True,
                 block_strategy=None, adam_cfg=None, lbfgs_cfg=None, verbose=False):
        super().__init__(model.parameters(), dict(lr=lr))
        self.model = model
        self.adam  = torch.optim.Adam(self.param_groups, **(adam_cfg or {}))
        self.lbfgs = _BlockLBFGS(**(lbfgs_cfg or {}))
        self.lm    = _BlockLM(lm_fn)
        self._lm_available = callable(lm_fn)
        self.reset_lm_on_entry = reset_lm_on_entry

        # -------- block grouping ----------------------------------------
        if block_strategy is None:
            block_strategy = CompositeBlockStrategy()
        self.blocks = block_strategy.create(model)

        self.sched = CycleScheduler()         # controls Adam <-> LM cadence

        # ---------- freeze bookkeeping -------------------------------
        self._FREEZE_EPOCHS = 3               # outer steps to keep blocks frozen
        self._freeze_log: dict[torch.Tensor, int] = {}   # {param -> step_unfreeze}
        self._last_stiff_blocks = []          # blocks that triggered last LM

        # --- plateau, patience & lam_max helpers ----------------------------
        self._plateau = PlateauGuard(win=6, tol=3e-3)
        self._adam_patience = 0
        self._force_every = 200            # FORCE_LM_EVERY

        # ---------- new lam_max guard ------------------------------
        self._lammax_limit   = 10          # configurable
        self._lammax_counter = 0
        self._lm_disabled    = not self._lm_available  # permanently disable LM if unavailable

        # Setup logging
        self.logger = get_optimizer_logger("nestynet.optimizer.phys")
        self.logger.info(f"PhysOptimizer: {len(self.blocks)} blocks (strategy: {type(block_strategy).__name__})")

        self.state['halt'] = False
        self.verbose   = verbose
        self._step_idx = 0

    # ----------------- freeze / unfreeze helpers --------------------------
    def _freeze_blocks(self, blocks):
        """Temporarily set requires_grad=False for every Parameter in *blocks*."""
        until = self._step_idx + self._FREEZE_EPOCHS
        for blk in blocks:
            for p in blk:
                p.requires_grad_(False)
                self._freeze_log[p] = until

    def _unfreeze_due(self):
        """Re-enable grad on parameters whose freeze window elapsed."""
        for p, until in list(self._freeze_log.items()):
            if self._step_idx >= until:
                p.requires_grad_(True)
                del self._freeze_log[p]

    # ——— internal helpers ———
    def _inject_adam_moments(self, blk, closure):
        beta1, beta2 = self.adam.param_groups[0]['betas']
        loss = closure(); loss.backward()
        for p in blk:
            st = self.adam.state[p]; st['step'] += 1
            st['exp_avg'   ].mul_(beta1).add_(p.grad, alpha=1-beta1)
            st['exp_avg_sq'].mul_(beta2).addcmul_(p.grad, p.grad, value=1-beta2)
            if 'max_exp_avg_sq' in st: st['max_exp_avg_sq'].maximum_(st['exp_avg_sq'])

    def _reset_adam_moments(self):
        """Zero Adam momentum buffers after a global LM update."""
        for p in self.model.parameters():
            st = self.adam.state[p]
            if 'exp_avg' in st:               # state exists only after 1st step
                st['exp_avg'].zero_()
                st['exp_avg_sq'].fill_(1e-6)  # small > 0 avoids div/0 at step 0

    def _log(self, msg):
        if self.verbose:
            self.logger.debug(f"[{self._step_idx:05d}] {msg}")

    def _ensure_requires_grad(self):
        for p in self.model.parameters():
            if not p.requires_grad:
                p.requires_grad_(True)

    # ——— public API ———
    def step(self, *, closure_train, closure_val=None):
        """
        One outer-loop iteration.
        Returns (loss_train, loss_val).
        """
        # after a global LM burst `torch.no_grad()` may still be active;
        # make sure autograd is re-enabled for the new outer step
        torch.set_grad_enabled(True)

        # ----------- thaw parameters whose timer expired --------------
        self._unfreeze_due()

        self._step_idx += 1
        mode = self.sched.current
        force_lm = (self._step_idx % self._force_every) == 0 and not self._lm_disabled

        if mode == 'lm' and self._lm_disabled:
            self._log("LM requested but lm_fn is unavailable; switching back to ADAM.")
            self.sched.mode = 'adam'
            mode = 'adam'

        if mode == 'adam':
            # -- detect stiffness BEFORE the Adam update -------------------
            prev_loss = closure_train().detach()          # loss **before** Adam step
            stats = detect_stiff_blocks(self.model, self.blocks, closure_train)
            stiff_blocks = [blk for n, blk in self.blocks.items()
                            if stats[n]['is_stiff']]

            # -- perform Adam update ---------------------------------------
            _ = self.adam.step(closure_train)             # Adam.step returns None

            # -- evaluate loss **after** the update ------------------------
            loss = closure_train().detach()
            impr = prev_loss - loss                       # positive => loss decreased
            self._plateau.update(loss.item())

            # ---- patience counter ----------------------------------------
            if impr < IMPR_TOL:
                self._adam_patience += 1
            else:
                self._adam_patience = 0

            # ---- logging (now we know impr) ------------------------------
            k_vals = [v['kappa'] for v in stats.values()]
            self._log(f"Adam  | ΔL={impr:+.3e} | patience="
                      f"{self._adam_patience}/{PATIENCE_MAX} "
                      f"| loss={loss.item():.3e} | κ_max={max(k_vals):.1e} "
                      f"| stiff={len(stiff_blocks)}")

        else:            # mode elem {'lm', 'lbfgs'}  ->  inner second-order solve
            solver_name = 'LM' if mode == 'lm' else 'LBFGS'
            self._log(f"{solver_name} | entering inner loop")

            stiff_blocks = []                                              # needed for scheduler

            loss = closure_train().detach()        # will be overwritten below
            if mode == 'lm':
                # -------- single *global* LM burst -----------------------
                loss = self.lm.solve()              # runs n_iter LM steps
                self._reset_adam_moments()          # wipe Adam momentum
                self._ensure_requires_grad()        # re-enable grads
                torch.set_grad_enabled(True)        # re-enable grad-mode

                # ---------------------------------------------------------
                #  Bail-out if the inner LM stopped because λ reached λ_max
                # ---------------------------------------------------------
                lm_state = self.lm.fn.__self__.state
                if lm_state.get('halt', False):          # lam_max or similar
                    self._lammax_counter += 1
                    self._log(f"LM halted at λ_max "
                              f"({self._lammax_counter}/{self._lammax_limit})")

                    # soft-reset inner optimiser & clear the ‘halt’ flag
                    if hasattr(self.lm.fn.__self__, "soft_reset"):
                        self.lm.fn.__self__.soft_reset()
                    lm_state['halt'] = False

                    # immediately hand control back to Adam
                    self.sched.mode, self.sched.k = 'adam', 0

                    # if we exceeded the retry budget, stay with Adam
                    if self._lammax_counter >= self._lammax_limit:
                        self._log("LM λ_max retry budget exhausted – "
                                  "stopping optimisation.")
                        self.state['halt'] = True        # <-- stop outer loop
                        return loss, torch.nan           # optional: early-exit

                else:
                    self._lammax_counter = 0             # reset on success

                self._adam_patience = 0             # reset after LM burst
                self._log(f"LM   | inner loss≈{float(loss):.3e}")
            else:
                solver = self.lbfgs
                for blk in self.blocks.values():
                    self.model.zero_grad(set_to_none=True)
                    solver.solve(blk, closure_train)
                    self._inject_adam_moments(blk, closure_train)
                loss   = closure_train().detach()
                self._log(f"LBFGS | inner loss≈{loss.item():.3e}")

        # -- optional validation pass --------------------------------------
        if closure_val is not None:
            with torch.enable_grad():          # guarantee grad tracking
                loss_val = closure_val().detach()
        else:
            loss_val = torch.nan

        # ── detect a mode switch *after* scheduler update -----------------
        prev_mode = mode
        need_lm   = (
            (mode == 'adam') and
            (bool(stiff_blocks) or force_lm             # optionally add: or plateau
             or self._adam_patience >= PATIENCE_MAX)
        )

        # remember which blocks triggered the upcoming LM burst
        if need_lm and stiff_blocks:
            self._last_stiff_blocks = stiff_blocks.copy()

        # never request LM again once it is disabled
        if self._lm_disabled:
            need_lm = False

        self.sched.update(need_lm)
        if self.sched.current != prev_mode:
            self._log(f"Switched -> {self.sched.current.upper()}")
            # if hasattr(self.lm.fn.__self__, "soft_reset"):
            #     self.lm.fn.__self__.soft_reset()

            # -------- after a completed LM burst, freeze those blocks -----
            if prev_mode == 'lm' and self._last_stiff_blocks:
                self._freeze_blocks(self._last_stiff_blocks)
                self._last_stiff_blocks = []

        # -- update halt flag ----------------------------------------------
        if torch.isnan(loss):
            self._log("NaN loss detected; halting optimization.")
            self.state['halt'] = True

        # ------------------------------------------------------------------
        #  GLOBAL TERMINATION:  Adam is stuck *and* LM is disabled.
        # ------------------------------------------------------------------
        if (self._lm_disabled
                and self._adam_patience >= PATIENCE_MAX
                and self._plateau.hist                        # plateau buffer full
                and self._plateau.update(loss.item())):
            self._log("No further progress possible - stopping optimisation.")
            self.state['halt'] = True

        return loss, loss_val

    # ---------------------------------------------------------------------
    # Uncertainty quantification (delegates to Predictive_LM_Optimizer)
    # ---------------------------------------------------------------------
    def estimate_parameter_uncertainty(self, *args, **kwargs):
        """Delegate to the underlying Predictive_LM_Optimizer (if available).

        This is a convenience wrapper when PhysOptimizer was constructed with
        `lm_fn=lm_optimizer.step`.
        """
        lm_fn = getattr(getattr(self, 'lm', None), 'fn', None)
        lm_obj = getattr(lm_fn, '__self__', None)
        if lm_obj is None or not hasattr(lm_obj, 'estimate_parameter_uncertainty'):
            raise RuntimeError(
                "Underlying LM optimizer is not accessible (or does not implement estimate_parameter_uncertainty). "
                "Construct PhysOptimizer with lm_fn=lm_optimizer.step, or call estimate_parameter_uncertainty on the LM optimizer directly."
            )
        return lm_obj.estimate_parameter_uncertainty(*args, **kwargs)
