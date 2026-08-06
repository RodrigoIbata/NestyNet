# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# training_utils/trainer.py
import json
import os
import time
from contextlib import contextmanager
from math import sqrt
from typing import Any, Dict, Iterable, List, Optional

import torch

from nestynet.nets.base import Segmented_Base_Model
from nestynet.training_utils.anneal_ops import AnnealOps
from nestynet.training_utils.canonical_init import canonical_initialize_model

try:
    pass  # torch>=2.0
except Exception:  # pragma: no cover
    pass  # fallback

# ---- canonical subphase labels ----------------------------------------------
SUBP_FREEZE = "FreezeOld"   # was "A"
SUBP_NORMAL = "Normal"      # was "B"
SUBP_ANNEAL = "Anneal"      # was "C"

class IncrementalTrainer:
    """
    Manages the training process, supporting both standard and incremental training
    with Levenberg-Marquardt, including checkpointing.
    """
    def __init__(self,
                 model: torch.nn.Module,
                 lm_optimizer,
                 config: Dict[str, Any],
                 device: torch.device):
        """
        Initializes the Trainer.

        Args:
            model: The PyTorch model to train (must have a 'base_model' attribute
                   with a 'set_active_segments' method).
            lm_optimizer: The Levenberg-Marquardt optimizer instance.
            config: A dictionary containing training configuration:
                - 'checkpoint_path' (str): Path to save/load checkpoints.
                - 'load_checkpoint' (bool): Whether to load from checkpoint.
                - 'Epochs_LM' (int): Total maximum epochs for the entire training.
                - 'incremental_training' (bool): Enable incremental mode.
                - 'num_segments' (int): Total number of segments in the model.
                # --- Incremental Training Specific Config (if incremental_training is True) ---
                - 'segments_to_activate_per_phase' (int): New segments per phase.
                - 'epochs_freezeold' (int): Epochs for training new segments only.
                - 'epochs_normal (int): Epochs for training all active segments.
            device: The torch device (e.g., 'cuda' or 'cpu').
        """
        self.model = model
        self.lm_optimizer = lm_optimizer
        self.config = config
        self.anneal_ops = AnnealOps(self.lm_optimizer)
        try:
            pot = None
            for name in ("provider","pot","model","module","_model","base_model"):
                if hasattr(self.model, name):
                    cand = getattr(self.model, name)
                    if hasattr(cand, "grad") and hasattr(cand, "grad_grad"):
                        pot = cand; break
            if pot is not None:
                self.anneal_ops.set_provider_model(pot)
        except Exception:
            pass
        self.device = device

        self.promotion = self.config.get('promotion', None)
        self.on_reject_policy = str(self.config.get('on_reject_policy','stop')).lower()

        # --------------------------------------------------------------
        # Locate the underlying Segmented_Base_Model once and keep it.
        # --------------------------------------------------------------
        self._bm = self._find_base_model(model)
        if self._bm is None:
            raise RuntimeError("Could not locate a Segmented_Base_Model in the supplied model/adaptor.")

        print("Found base model :", type(self._bm))

        self._seg_adaptors = self._collect_segmented_adaptors()
        print(f"Found {len(self._seg_adaptors)} SegmentedAdaptor instances wrapping the base model.")

        # --- Essential Config Validation ---
        required_keys = ['checkpoint_path', 'load_checkpoint', 'Epochs_LM', 'incremental_training', 'num_segments']
        if self.config['incremental_training']:
            required_keys.extend(['segments_to_activate_per_phase', 'epochs_normal'])
        for key in required_keys:
            if key not in self.config:
                raise ValueError(f"Missing required config key: '{key}'")

        # --- Internal State ---
        self.checkpoint_path = self.config['checkpoint_path']
        self.max_epochs = self.config['Epochs_LM']
        self.total_epochs_run = 0
        self.current_phase = 0
        self.current_subphase = 'A' # Default starting subphase
        self.all_active_indices = set() # Stores ALL indices activated so far cumulatively
        self.training_losses = []
        self.validation_losses = []
        self.halt_requested = False
        self.canonical_metrics: List[Dict[str, Any]] = []
        self._canonical_metrics_path = self._resolve_canonical_metrics_artifact_path()

        # --- Incremental Setup (if applicable) ---
        if self.config['incremental_training']:
            self.segments_per_phase = self.config['segments_to_activate_per_phase']
            # Back-compat & canonical names for subphase epochs
            self.epochs_freeze  = self.config.get('epochs_freezeold', self.config.get('epochs_subphase_A', 0))
            self.epochs_normal  = self.config.get('epochs_normal',    self.config.get('epochs_subphase_B', 0))
            self.epochs_anneal  = self.config.get('epochs_anneal',    self.config.get('epochs_subphase_C', 0))
            self.num_segments = self.config['num_segments']
            self.num_phases = (self.num_segments + self.segments_per_phase - 1) // self.segments_per_phase
        else:
             self.num_segments = self.config['num_segments'] # Still need this for non-incremental

        self._ext_rhs_cb = None
        # verbosity (default: print trainer messages but *not* per-activation spam)
        self.config.setdefault('verbose_trainer', True)
        self.config.setdefault('verbose_activation_during_C', True)
        self.verbose_trainer: bool = bool(self.config['verbose_trainer'])

        # ---- Anneal defaults (safe if keys are absent) -------------------------
        # Keep both new and legacy config keys working
        self.config.setdefault('epochs_anneal', self.config.get('epochs_subphase_C', 0))
        self.config.setdefault('anneal_strategy', 'fs_diversity')   # 'fs_diversity' | 'd_opt' | 'a_opt' | 'mixed' | 'none'
        self.config.setdefault('anneal_batch_size', 1024)
        self.config.setdefault('anneal_temperature0', 0.25)
        self.config.setdefault('anneal_beta0', 0.05)                # scales external gradient
        self.config.setdefault('anneal_decay', 0.1)                 # multiplicative end factor
        self.config.setdefault('anneal_mu0', 0.02)                  # initial weight for D/A-opt gradient
        self.config.setdefault('cond_variant', 'D')                 # 'D' or 'A'
        self.config.setdefault('cond_k', 4)                         # probe count
        self.config.setdefault('cond_restrict_to', 'new')           # fs-diversity respects this; D/A-opt currently uses 'all'
        self.config.setdefault('null_kicks_per_epoch', 0)           # disabled by default
        self.config.setdefault('lam_warmup_mult_on_phase_change', 10.0)  # ≥1.0 shrinks first step after subphase change
        # live knobs for the callback
        self._anneal_beta_eff: float = float(self.config['anneal_beta0'])
        self._anneal_mu_eff: float = float(self.config['anneal_mu0'])
        self._anneal_restrict_indices: Optional[List[int]] = None

        # --- Load Checkpoint ---
        self._load_checkpoint()
        # Canonicalize current_subphase label (after possible checkpoint load)
        self.current_subphase = self._normalize_subphase(self.current_subphase or SUBP_FREEZE)
        self._sync_lm_observability_state()

    @contextmanager
    def _activation_logging(self, enabled: bool):
        """Temporarily enable/disable activation printouts."""
        prev = self.verbose_trainer
        self.verbose_trainer = bool(enabled)
        try:
            yield
        finally:
            self.verbose_trainer = prev

    def _find_base_model(self, root):
        """
        Prefer a *real* Segmented_Base_Model; only fall back to composites.
        """
        if hasattr(self, "_cached_bm"): return self._cached_bm
        seen, stack = set(), [root]
        candidate = None
        while stack:
            obj = stack.pop()
            if id(obj) in seen: continue
            seen.add(id(obj))
            if hasattr(obj, "base_model"):
                bm = getattr(obj, "base_model")
                # Prefer an actual segmented model
                if isinstance(bm, Segmented_Base_Model):
                    self._cached_bm = bm
                    return bm
                candidate = candidate or bm
            # Explore common adaptor/container patterns
            for name in ("provider","pot","model","module","_model","stage0","stage1","up","down"):
                if hasattr(obj, name): stack.append(getattr(obj, name))
            if hasattr(obj, "_stages"): stack.extend(getattr(obj, "_stages"))
            if hasattr(obj, "leaf"): stack.extend(getattr(obj, "leaf"))
        self._cached_bm = candidate  # fall back to composite if nothing else
        return self._cached_bm


    # -- label normalization for back-compat -----------------------------------
    def _normalize_subphase(self, label: str | None) -> str:
        if label is None: return SUBP_FREEZE
        s = str(label).strip().lower()
        if s in ('a', 'freeze', 'freezeold'): return SUBP_FREEZE
        if s in ('b', 'normal'):              return SUBP_NORMAL
        if s in ('c', 'anneal'):              return SUBP_ANNEAL
        # default fallback
        return SUBP_FREEZE

    def _collect_as(self, obj, bag, seen=None):
        """
        Depth-first walk through *all* composite adaptors.
        Append every SegmentedAdaptor we encounter to `bag`.
        """
        if seen is None:
            seen = set()
        if id(obj) in seen:
            return
        seen.add(id(obj))

        # ---- leaf --------------------------------------------------------
        from nestynet.adaptors import SegmentedAdaptor  # local import
        if isinstance(obj, SegmentedAdaptor):
            bag.append(obj)          # keep every SA, no identity check
            # do not return – another SA may be nested inside this one

        # ---- recurse into common container fields -----------------------
        # (1) sequential pipelines
        if hasattr(obj, "_stages"):
            for st in obj._stages:
                self._collect_as(st, bag, seen)

        # (2) dual adaptors
        for name in ("up", "down"):
            if hasattr(obj, name):
                self._collect_as(getattr(obj, name), bag, seen)

        # (3) one-child wrappers (LeapfrogStepAdaptor, AutogradAdaptor, …)
        for name in ("pot", "provider", "model", "module", "_model"):
            if hasattr(obj, name):
                self._collect_as(getattr(obj, name), bag, seen)

    def _collect_segmented_adaptors(self):
        """
        Return all SegmentedAdaptor instances that wrap the *underlying* segmented
        base model(s) used by the optimiser. Works for single and composite bases.
        """
        from nestynet.adaptors import SegmentedAdaptor
        from nestynet.nets.base import Segmented_Base_Model

        # Build the target set of segmented base models.
        targets = set()
        bm = self._bm
        if isinstance(bm, Segmented_Base_Model):
            targets.add(bm)
        else:
            # composite: descend into the outer adaptor (if present) and collect leaves
            outer = getattr(bm, "_o", None)
            def collect_bm(obj, seen=set()):
                if id(obj) in seen: return
                seen.add(id(obj))
                if hasattr(obj, "base_model"):
                    b = getattr(obj, "base_model")
                    if isinstance(b, Segmented_Base_Model): targets.add(b)
                for name in ("stage0","stage1","up","down"):
                    if hasattr(obj, name): collect_bm(getattr(obj, name), seen)
                if hasattr(obj, "_stages"):
                    for st in getattr(obj, "_stages"): collect_bm(st, seen)
                if hasattr(obj, "leaf"):
                    for lf in getattr(obj, "leaf"): collect_bm(lf, seen)
            collect_bm(outer or self.model)
        # Fallback: if still empty, scan the user model graph.
        if not targets:
            collect_bm(self.model)

        bag, seen = [], set()
        def dfs(obj):
            if id(obj) in seen: return
            seen.add(id(obj))
            if isinstance(obj, SegmentedAdaptor):
                bm_local = getattr(obj, "base_model", None)
                if bm_local in targets: bag.append(obj)
            for name in ("provider","pot","model","module","_model","inner","stage0","stage1","up","down"):
                if hasattr(obj, name): dfs(getattr(obj, name))
            if hasattr(obj, "_stages"):
                for st in getattr(obj, "_stages"): dfs(st)
            if hasattr(obj, "leaf"):
                for lf in getattr(obj, "leaf"): dfs(lf)
        # Scan both the user-supplied model and the optimiser’s providers
        dfs(self.model)
        for rm in getattr(self.lm_optimizer, "residual_modules", []):
            for pr in getattr(rm, "providers", []): dfs(pr)
        return bag

    def _collect_canonical_init_data(self):
        """Collect a (possibly truncated) training set snapshot for canonical init.

        Returns (x, y, y_sigma) on self.device. If no dataloader is available,
        returns (None, None, None).
        """
        max_batches = int(self.config.get("canonical_init_max_batches", 0) or 0)
        max_points  = int(self.config.get("canonical_init_max_points", 0) or 0)

        rms = getattr(self.lm_optimizer, "residual_modules", [])
        if not rms:
            return None, None, None

        rm = None
        for cand in rms:
            if getattr(cand, "dataloader", None) is not None:
                rm = cand
                break
        if rm is None or rm.dataloader is None:
            return None, None, None

        xs, ys, sigs = [], [], []
        scalar_sigma = None
        n_pts = 0
        for bi, batch in enumerate(rm.dataloader):
            if max_batches and bi >= max_batches:
                break
            x, y, y_sigma = rm.get_data_batch(batch, self.device)
            xs.append(x.detach())
            ys.append(y.detach())
            if y_sigma is not None:
                s = torch.as_tensor(y_sigma)
                if s.ndim == 0:
                    scalar_sigma = float(s.item())
                else:
                    sigs.append(s.detach())
            n_pts += x.shape[0]
            if max_points and n_pts >= max_points:
                break

        if not xs:
            return None, None, None

        X = torch.cat(xs, dim=0)
        Y = torch.cat(ys, dim=0)
        if scalar_sigma is not None and not sigs:
            Sigma = scalar_sigma
        elif sigs:
            Sigma = torch.cat(sigs, dim=0)
        else:
            Sigma = None

        return X, Y, Sigma

    def _run_canonical_initialization(self, segments, *, phase: int, subphase: str, scope: str):
        seg_list = [int(s) for s in segments]
        if not self.config.get("canonical_init", False) or not seg_list:
            return None

        X, Y, Sigma = self._collect_canonical_init_data()
        if X is None or Y is None:
            return None

        canonical_info = canonical_initialize_model(
            self.model,
            self.lm_optimizer,
            data=(X, Y, Sigma),
            device=self.device,
            segments=seg_list,
            config=self.config,
        )
        self._record_canonical_metrics_event(
            phase=int(phase),
            subphase=str(subphase),
            scope=str(scope),
            segments_requested=seg_list,
            canonical_info=canonical_info,
        )
        return canonical_info

    def _resolve_canonical_metrics_artifact_path(self) -> Optional[str]:
        if "canonical_metrics_artifact" in self.config:
            raw = self.config.get("canonical_metrics_artifact", None)
            if raw is None or raw is False:
                return None
            txt = str(raw).strip()
            if not txt or txt.lower() in {"none", "off", "false", "disabled"}:
                return None
            return os.path.abspath(os.path.expanduser(txt))

        ckpt = self.config.get("checkpoint_path", None)
        if not ckpt:
            return None
        ckpt_abs = os.path.abspath(os.path.expanduser(str(ckpt)))
        ckpt_dir = os.path.dirname(ckpt_abs) or os.getcwd()
        stem = os.path.splitext(os.path.basename(ckpt_abs))[0] or "checkpoint"
        return os.path.join(ckpt_dir, f"{stem}.canonical_metrics.json")

    def _canonical_metrics_summary(self) -> Dict[str, Any]:
        n_events = int(len(self.canonical_metrics))
        n_segments = 0
        delta_total = 0.0
        e_total = 0.0
        for event in self.canonical_metrics:
            rows = event.get("segments", []) or []
            n_segments += len(rows)
            for row in rows:
                try:
                    delta_total += float(row.get("delta_s", 0.0) or 0.0)
                except Exception:
                    pass
                try:
                    e_total += float(row.get("E_s", 0.0) or 0.0)
                except Exception:
                    pass
        return {
            "event_count": n_events,
            "segment_count": int(n_segments),
            "delta_total": float(delta_total),
            "E_total": float(e_total),
        }

    def _canonical_metrics_payload(self) -> Dict[str, Any]:
        return {
            "events": self.canonical_metrics,
            "summary": self._canonical_metrics_summary(),
            "updated_at_epoch": int(self.total_epochs_run),
        }

    def _write_canonical_metrics_artifact(self) -> None:
        payload = self._canonical_metrics_payload()
        # Always mirror into optimizer state so callers (e.g. GUI/MCP) can consume it
        try:
            self.lm_optimizer.state["canonical_metrics"] = payload
            if self._canonical_metrics_path:
                self.lm_optimizer.state["canonical_metrics_path"] = self._canonical_metrics_path
        except Exception:
            pass

        if not self._canonical_metrics_path:
            return

        try:
            out_dir = os.path.dirname(self._canonical_metrics_path) or "."
            os.makedirs(out_dir, exist_ok=True)
            tmp_path = self._canonical_metrics_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, sort_keys=True)
                f.write("\n")
            os.replace(tmp_path, self._canonical_metrics_path)
        except Exception as e:
            print(f"[canonical_init] failed to write canonical metrics artifact: {e}")

    def _record_canonical_metrics_event(
        self,
        *,
        phase: int,
        subphase: str,
        scope: str,
        segments_requested: List[int],
        canonical_info: Dict[str, Any],
    ) -> None:
        if not isinstance(canonical_info, dict):
            return
        metrics = canonical_info.get("_canonical_metrics", None)
        if not isinstance(metrics, dict):
            return

        rows = metrics.get("segments", []) or []
        event = {
            "event_index": int(len(self.canonical_metrics)),
            "epoch": int(self.total_epochs_run),
            "phase": int(phase),
            "subphase": str(subphase),
            "scope": str(scope),
            "segments_requested": [int(s) for s in segments_requested],
            "weighted": bool(metrics.get("weighted", False)),
            "affine_first": bool(metrics.get("affine_first", False)),
            "objective_pre": float(metrics.get("objective_pre", 0.0) or 0.0),
            "objective_post": float(metrics.get("objective_post", 0.0) or 0.0),
            "delta_total": float(metrics.get("delta_total", 0.0) or 0.0),
            "segments": rows,
        }
        self.canonical_metrics.append(event)
        self._write_canonical_metrics_artifact()

        seg_n = len(rows)
        e_sum = 0.0
        for row in rows:
            try:
                e_sum += float(row.get("E_s", 0.0) or 0.0)
            except Exception:
                pass
        print(
            f"    [canonical_init] metrics: {seg_n} segment(s), "
            f"Δ_total={event['delta_total']:.4e}, E_total={e_sum:.4e}"
        )

    def _load_checkpoint(self):
        checkpoint = None
        if self.config['load_checkpoint'] and os.path.exists(self.checkpoint_path):
            print(f"Loading checkpoint from {self.checkpoint_path}...")
            try:
                checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.lm_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                self.total_epochs_run = checkpoint['epoch']
                self.training_losses = checkpoint.get('training_losses', [])
                self.validation_losses = checkpoint.get('validation_losses', [])
                loaded_canonical = checkpoint.get('canonical_metrics', [])
                if isinstance(loaded_canonical, list):
                    self.canonical_metrics = loaded_canonical
                else:
                    self.canonical_metrics = []

                if 'phase' in checkpoint and checkpoint['phase'] != -1:
                    self.current_phase = checkpoint.get('phase', 0)
                    self.current_subphase = self._normalize_subphase(checkpoint.get('subphase', SUBP_FREEZE))
                    self.all_active_indices = checkpoint.get('active_indices', set())
                    print(f"Resuming incremental training from global epoch {self.total_epochs_run + 1}, "
                        f"phase {self.current_phase + 1}, subphase {self.current_subphase}")
                    print(f"Resuming with active indices: {sorted(list(self.all_active_indices))}")
                elif 'active_indices' in checkpoint:
                    self.all_active_indices = checkpoint.get('active_indices', set())
                    print(f"Resuming standard training from global epoch {self.total_epochs_run + 1}")
                    print(f"Resuming with active indices: {sorted(list(self.all_active_indices))}")
                else:
                    print(f"Resuming standard training from global epoch {self.total_epochs_run + 1} (no active index info found)")
                    if not self.config['incremental_training']:
                        self.all_active_indices = set(range(self.num_segments))

                # --- load promotion state (only once, and only if present) ---
                if (self.promotion is not None) and ('promotion_state' in checkpoint):
                    try:
                        self.promotion.load_state_dict(checkpoint['promotion_state'], self)
                    except Exception:
                        pass
                self._write_canonical_metrics_artifact()

            except Exception as e:
                print(f"Error loading checkpoint: {e}. Starting fresh.")
                self.total_epochs_run = 0
                self.current_phase = 0
                self.current_subphase = 'A'
                self.all_active_indices = set()
                self.training_losses = []
                self.validation_losses = []
                self.canonical_metrics = []
                if self._bm is not None and hasattr(self._bm, 'set_active_segments'):
                    self._bm.set_active_segments([])

        else:
            print("No checkpoint found or load_checkpoint=False. Starting fresh.")
            if self.config['incremental_training'] and (self._bm is not None) and hasattr(self._bm, 'set_active_segments'):
                self._bm.set_active_segments([])
            elif not self.config['incremental_training']:
                self.all_active_indices = set(range(self.num_segments))

    def _save_checkpoint(self, phase: int = -1, subphase: str = ''):
        """Saves the current training state."""
        if self.checkpoint_path is None:
            return  # Checkpointing disabled
        state = {
            'epoch': self.total_epochs_run,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.lm_optimizer.state_dict(),
            'active_indices': self.all_active_indices, # Always save all activated indices
            'training_losses': self.training_losses, # Save losses
            'validation_losses': self.validation_losses,
            'canonical_metrics': self.canonical_metrics,
        }
        if self.config['incremental_training']:
            state['phase'] = phase
            state['subphase'] = subphase # Save 'A' or 'B'
        else:
            state['phase'] = -1 # Indicate non-incremental save

        if self.promotion is not None:
            state['promotion_state'] = self.promotion.state_dict()

        temp_path = self.checkpoint_path + ".tmp"
        torch.save(state, temp_path)
        # Atomic rename: prevents corruption if saving is interrupted
        os.replace(temp_path, self.checkpoint_path)
        self._write_canonical_metrics_artifact()
        # print(f"Checkpoint saved to {self.checkpoint_path}") # Optional: reduce verbosity

    # -------------------------- pretty printing helpers -------------------------
    def _print_subphase_header(self, label: str, detail: str) -> None:
        # e.g. "  -- Sub-Phase Normal: Training ALL Active Segments [0, 1, 2]"
        print(f"\n  -- Sub-Phase {label}: {detail}")

    def _print_subphase_footer(self, label: str, epochs: int, *, unit: str | None = None) -> None:
        """
        FreezeOld/Normal: "... finished (NN epochs run) --"
        Anneal:           "... finished (NN epochs) --"
        """
        if unit is None:
            unit = "epochs" if label == SUBP_ANNEAL else "epochs run"
        print(f"  -- Sub-Phase {label} finished ({int(epochs)} {unit}) --")

    def _reseed_lm_baseline(self):
        with torch.no_grad():
            p_flat = torch.cat([p.reshape(-1) for p in self.lm_optimizer.params])
            # Ensure providers/offsets are registered (build once, no-op if present).
            try:
                if not getattr(self.lm_optimizer, "_A_ops_global", None):
                    _ = self.lm_optimizer._blockwise_lm_update(
                        p_flat.clone(), p_flat.clone(),
                        float(self.lm_optimizer.state.get('lam', self.lm_optimizer.lam0))
                    )
            except Exception:
                pass
            f_now  = self.lm_optimizer.accum_f_sq(self.lm_optimizer.residual_modules, p_flat)

        st = self.lm_optimizer.state
        st['f_sq']      = f_now.clone()
        st['chisq_old'] = 1e30
        st['halt']      = False

    # --------------------------------------------------------------------------
    # Anneal helpers: external RHS callback for function-space diversity
    # --------------------------------------------------------------------------
    def _make_external_rhs_callback(self):
        """
        Returns a closure that, when called by the optimizer at each LM step,
        computes a *flat* external gradient (same sign as J^T r) that penalizes
        segment contribution *correlation* on a small anneal batch.
        """
        strategy = str(self.config.get('anneal_strategy', 'fs_diversity')).lower()
        bs       = int(self.config.get('anneal_batch_size', 1024))
        device   = self.device

        if strategy not in ('fs_diversity', 'd_opt', 'a_opt', 'mixed', 'none'):
            print(f"[anneal] anneal_strategy='{strategy}' not recognized; using 'fs_diversity'.")
            strategy = 'fs_diversity'

        def cb(*_args, **_kw) -> Optional[torch.Tensor]:
            if strategy == 'none':
                return None
            pair = self._sample_anneal_batch_with_targets(bs)
            if pair is None:
                return None
            # IMPORTANT: the LM step runs under torch.no_grad(); re-enable here.
            with torch.enable_grad():
                x, y = pair

                # pick which segments to target
                if self.config.get('cond_restrict_to', 'new') == 'new' and self._anneal_restrict_indices:
                    seg_idx = list(self._anneal_restrict_indices)
                else:
                    seg_idx = sorted(self.all_active_indices)
                g_accum = None
                if strategy in ('fs_diversity','mixed'):
                    if len(seg_idx) > 1:
                        beta = float(getattr(self, "_anneal_beta_eff", self.config.get('anneal_beta0', 0.05)))
                        try:
                            gfs = self._fs_diversity_grad_from_batch(x, seg_idx, beta)
                            g_accum = gfs if g_accum is None else (g_accum + gfs)
                        except Exception as e:
                            print(f"[anneal] fs_diversity grad failed: {e}")
                if strategy in ('d_opt','a_opt','mixed'):
                    try:
                        var = 'D' if strategy=='d_opt' else ('A' if strategy=='a_opt' else self.config.get('cond_variant','D'))
                        k   = int(self.config.get('cond_k', 4))
                        mu  = float(getattr(self, "_anneal_mu_eff", self.config.get('anneal_mu0', 0.02)))
                        gc  = self._cond_grad_from_batch(x, y, mu=mu, k=k, variant=var)
                        g_accum = gc if g_accum is None else (g_accum + gc)
                    except Exception as e:
                        print(f"[anneal] cond_grad failed: {e}")
                if g_accum is None:
                    return None
                g_accum = g_accum.to(device=device, dtype=self.lm_optimizer.params[0].dtype).view(-1)
                # We don’t want the outer LM to keep a graph; return a plain tensor.
                return g_accum.detach()

        return cb

    def _sample_anneal_batch_with_targets(self, bs: int) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """
        Draw a small input batch from the first dataloader we can find.
        Returns x of shape (B, Nx). If no data-backed provider exists, returns None.
        """
        rm = next((rm for rm in getattr(self.lm_optimizer, "residual_modules", [])
                   if rm.dataloader is not None), None)
        if rm is None:
            return None
        try:
            it = iter(rm.dataloader)
            x, y = rm.get_data_batch(next(it), self.device)
        except StopIteration:
            return None
        except Exception:
            # fallback: try to build a tiny synthetic input
            bm = self._bm
            Nx = getattr(bm, "Nx_size", 1)
            Ny = getattr(bm, "Nout_size", 1)
            x  = torch.zeros(min(bs, 1), Nx, device=self.device, dtype=self.lm_optimizer.params[0].dtype)
            y  = torch.zeros(min(bs, 1), Ny, device=self.device, dtype=self.lm_optimizer.params[0].dtype)
        if x.shape[0] > bs:
            x = x[:bs]; y = y[:bs]
        return x, y

    def _fs_diversity_grad_from_batch(self, x: torch.Tensor, seg_idx: List[int], beta: float) -> torch.Tensor:
        device = self.device
        dtype  = self.lm_optimizer.params[0].dtype

        # Flat live parameter vector θ (leaf so autograd can accumulate ∂L/∂θ)
        theta_pieces = [p.view(-1) for p in self.lm_optimizer.params]
        P = sum(p.numel() for p in self.lm_optimizer.params)
        theta = torch.cat(theta_pieces, dim=0).detach().clone().to(device=device, dtype=dtype)
        theta.requires_grad_(True)

        # Functional (stateless) model is required to do safe overrides
        fmodel = getattr(self.lm_optimizer, "_functional_model", None)
        if fmodel is None:
            # Attempt to materialize it (harmless if already built)
            try:
                if not getattr(self.lm_optimizer, "_A_ops_global", None):
                    p = torch.cat([p.view(-1) for p in self.lm_optimizer.params])
                    _ = self.lm_optimizer._blockwise_lm_update(p.clone(), p.clone(), self.lm_optimizer.state['lam'])
                fmodel = getattr(self.lm_optimizer, "_functional_model", None)
            except Exception:
                fmodel = None
        if fmodel is None:
            return torch.zeros(P, device=device, dtype=dtype)

        # ---- Map the functional model's named_parameters to flat θ slices ----
        # Prefer exact object-ID matching against LM params; fall back to a monolithic buffer if present.
        pdict = dict(fmodel.named_parameters())

        flat_slices, ptr = {}, 0
        for p in self.lm_optimizer.params:
            flat_slices[id(p)] = (ptr, p.numel()); ptr += p.numel()

        named_layout = []  # [(name, ref_tensor, (start, n)), ...]
        for name, mp in pdict.items():
            sl = flat_slices.get(id(mp), None)
            if sl is not None and mp.numel() == sl[1]:
                named_layout.append((name, mp, sl))

        if not named_layout:
            # Last resort: monolithic buffer named like '*_managed_params'
            mono = None
            for nm, t in pdict.items():
                if nm.endswith("_managed_params") and t.numel() == P:
                    mono = (nm, t, (0, P))
                    break
            if mono is None:
                return torch.zeros(P, device=device, dtype=dtype)
            named_layout = [mono]

        def named_from(theta_vec: torch.Tensor):
            """Split flat θ into the functional model's managed named tensors."""
            return {
                nm: theta_vec.narrow(0, start, n).view_as(ref)
                for (nm, ref, (start, n)) in named_layout
            }

        # ---- Build per-segment masks over the *flat* θ -----------------------
        # Try the base model's declared per-segment size; fall back to inference when needed.
        bm  = self._bm
        S   = int(getattr(bm, 'num_segments', 0)) or max(seg_idx + [0]) + 1

        # Preferred: Psm provided by the base model and consistent with P
        Psm = int(getattr(bm, 'Psm', 0))
        slices = None
        if Psm > 0 and (Psm * S == P):
            slices = [(k * Psm, (k + 1) * Psm) for k in range(S)]
        else:
            # Infer from the functional model’s managed buffers if they together span P
            total = sum(n for _, _, (_, n) in named_layout)
            if total == P and (S > 0) and (P % S == 0):
                Psm = P // S
                slices = [(k * Psm, (k + 1) * Psm) for k in range(S)]

        if slices is None:
            # Cannot construct masks safely → no external gradient
            return torch.zeros(P, device=device, dtype=dtype)

        seg_idx_t = torch.as_tensor(seg_idx, device=device, dtype=torch.long)

        def masked_named(theta_base: torch.Tensor, k: int):
            """Return a dict of named managed params for 'functional_call' with only segment k active."""
            start, stop = slices[k]
            Mk = torch.zeros(P, device=device, dtype=dtype)
            Mk[start:stop] = 1.0
            theta_k = theta_base * Mk
            return named_from(theta_k)

        # ---- Compute per-segment outputs and the diversity loss --------------
        Ys = []
        for k in seg_idx_t.tolist():
            yk = torch.func.functional_call(fmodel, masked_named(theta, k), (x,))
            yk = yk.reshape(yk.shape[0], -1).reshape(-1)   # [B*O]
            Ys.append(yk)
        if not Ys or len(Ys) <= 1:
            return torch.zeros(P, device=device, dtype=dtype)

        Y = torch.stack(Ys, dim=1)  # [N, S_sel] with N=B*O
        N, S_sel = Y.shape

        # Normalized Gram correlation
        G = (Y.transpose(0, 1) @ Y) / max(1, N)
        d = (torch.diag(G).clamp_min(1e-12)).rsqrt()
        C = (d[:, None] * G) * d[None, :]
        M = C - torch.eye(S_sel, device=device, dtype=dtype)
        off = ~torch.eye(S_sel, dtype=torch.bool, device=device)

        L = float(beta) * (M[off].square().sum())

        # ---- ∂L/∂θ (flat) and return in trainer/LM layout --------------------
        (g_theta,) = torch.autograd.grad(L, theta, retain_graph=False, allow_unused=True)
        if g_theta is None:
            g_theta = torch.zeros_like(theta)
        return g_theta

    @torch.no_grad()
    def _soft_nullspace_kick(self):
        """
        Soft-nullspace kick:
          y = lam_eff * A^{-1} ξ,  ξ~N(0,I);  choose σ so that ||J(σ y)|| ≈ sqrt(κ) ||r|| on the anneal batch.
        """
        pair = self._sample_anneal_batch_with_targets(max(16, int(self.config.get('anneal_batch_size', 256)//4)))
        if pair is None: return
        x, y_true = pair
        P = sum(p.numel() for p in self.lm_optimizer.params)
        xi = torch.randn(P, device=self.device, dtype=self.lm_optimizer.params[0].dtype)
        # Solve A u = xi
        u = self.anneal_ops.normal_eq_solve(xi)
        # lam_eff (respect observation temperature)
        lam_eff = float(self.lm_optimizer.state['lam']) * (1.0 + float(self.lm_optimizer.state.get('obs_temperature', 0.0)))
        y_dir = lam_eff * u
        # Predicted output perturbation magnitude on small batch
        try:
            j = self.anneal_ops.jvp_params(y_dir, x, y_true, create_graph=False)
        except RuntimeError as e:
            print(f"[anneal] nullspace_kick skipped: {e}")
            return
        jn = float(j.norm().detach().cpu())
        rnorm = float(self.lm_optimizer.state['f_sq'].sqrt().detach().cpu())
        kappa = 1e-3
        if jn < 1e-20: return
        sigma = (sqrt(kappa) * rnorm) / jn
        # Apply update in-place to parameters
        # (plain add_ under no_grad, not .data.add_, so the in-place version
        # counter advances; parameter-state fingerprints rely on it)
        ptr = 0
        with torch.no_grad():
            for p in self.lm_optimizer.params:
                n = p.numel()
                p.add_(sigma * y_dir[ptr:ptr+n].view_as(p))
                ptr += n
        # Let providers rebuild their analytic buffers
        p_flat = torch.cat([p.view(-1) for p in self.lm_optimizer.params])
        for rm in self.lm_optimizer.residual_modules:
            for pr in getattr(rm, "providers", []):
                try:
                    from nestynet.adaptors.param_refresh import _refresh_NestyNet_params
                    _refresh_NestyNet_params(pr, p_flat)
                except Exception:
                    pass

    # ----------------------------- Conditioning gradient (D/A-opt) -------------
    def _cond_grad_from_batch(self, x: torch.Tensor, y: torch.Tensor, *, mu: float, k: int, variant: str) -> torch.Tensor:
        """
        Graph‑free conditioning gradient (D/A-opt) via finite differences.
        We approximate, for K probe pairs, the parameter‑space vector:

            g ≈ ∑_{i=1..K} ∇_θ [ uᵀ J(θ) z_i ]    with   u := -2 · J(θ) s_i,
            s_i = (JᵀJ + λI)^{-1} z_i    (and applied twice for A-opt).

        Everything is done *without* autograd; only residual evaluations and the LM
        normal‑equation solver are used. The gradient ∇_θ ψ is recovered block‑wise
        (per segment) from directional derivatives via a tiny least‑squares.
        """
        import math

        from torch.func import functional_call

        device = self.device
        dtype  = self.lm_optimizer.params[0].dtype
        P      = sum(p.numel() for p in self.lm_optimizer.params)
        K      = max(1, int(k))
        g_sum  = torch.zeros(P, device=device, dtype=dtype)

        # --- pick a stateless module for functional_call ---
        module = getattr(self.lm_optimizer, "_functional_model", None)
        if module is None:
            try:
                if not getattr(self.lm_optimizer, "_A_ops_global", None):
                    p = torch.cat([p.view(-1) for p in self.lm_optimizer.params])
                    _ = self.lm_optimizer._blockwise_lm_update(p.clone(), p.clone(), self.lm_optimizer.state['lam'])
                module = getattr(self.lm_optimizer, "_functional_model", None)
            except Exception:
                module = None
        if module is None:
            module = getattr(self.anneal_ops, "_discover_root_module")()
        if module is None:
            return g_sum  # nothing we can do

        # --- layout: map each named_parameter that LM manages to its flat slice ---
        flat_slices, ptr = {}, 0
        for p in self.lm_optimizer.params:
            flat_slices[id(p)] = (ptr, p.numel()); ptr += p.numel()

        named_layout = []  # [(name, ref_param, (start, n)), ...]
        for name, mp in module.named_parameters():
            sl = flat_slices.get(id(mp), None)
            if sl is not None and mp.numel() == sl[1]:
                named_layout.append((name, mp, sl))
        if not named_layout:
            return g_sum

        # --- helpers to build stateless overrides from a flat θ ---
        theta0 = torch.cat([p.view(-1) for p in self.lm_optimizer.params]).detach().to(device=device, dtype=dtype)

        def named_from(theta_vec: torch.Tensor):
            named = {}
            for (nm, ref, (start, n)) in named_layout:
                named[nm] = theta_vec.narrow(0, start, n).view_as(ref)
            return named

        @torch.no_grad()
        def residual(theta_vec: torch.Tensor) -> torch.Tensor:
            y_pred = functional_call(module, named_from(theta_vec), (x,))
            return (y - y_pred).reshape(-1)

        # Directional‑derivative helper in parameter space (central diff)
        def J_times(theta_vec: torch.Tensor, v: torch.Tensor, h_scale: float = 1e-3) -> torch.Tensor:
            v = v.to(device=theta_vec.device, dtype=theta_vec.dtype)
            vn = float(v.norm().detach().cpu())
            if vn < 1e-20:
                return torch.zeros_like(residual(theta_vec))
            h = h_scale / vn
            rp = residual(theta_vec + h * v)
            rm = residual(theta_vec - h * v)
            return (rp - rm) * (0.5 / h)

        # Which segments to target
        bm  = self._bm
        Psm = int(getattr(bm, 'Psm', 0)) or 0
        if Psm <= 0:
            # fall back: treat full vector as one block
            seg_blocks = [(0, P)]
        else:
            if self.config.get('cond_restrict_to', 'new') == 'new' and self._anneal_restrict_indices:
                idx_list = list(self._anneal_restrict_indices)
            else:
                idx_list = sorted(self.all_active_indices)
            seg_blocks = [(k*Psm, min((k+1)*Psm, P)) for k in idx_list]

        # Hyperparameters (small, stable steps)
        eps_theta = float(self.config.get('cond_fd_eps_theta', 1e-3))  # for θ‑finite differences
        eps_dir   = float(self.config.get('cond_fd_eps_dir',   1e-3))  # for z/s directional diffs
        dirs_per_block = int(self.config.get('cond_block_dirs', 0)) or None  # default: n per block

        # Base θ for this anneal call
        theta = theta0.clone()

        with torch.no_grad():
            for i in range(K):
                # Probe direction in parameter space
                z = torch.randn(P, device=device, dtype=dtype)
                # Solve (JTJ+λI) s = z  (A‑opt: apply twice)
                s = self.anneal_ops.normal_eq_solve(z)
                if str(variant).upper().startswith('A'):
                    s = self.anneal_ops.normal_eq_solve(s)

                # Residual‑space vectors (graph‑free)
                Js = J_times(theta, s, h_scale=eps_dir)      # J s at θ
                u  = (-2.0 * Js)                             # treat u as constant in ∇

                # Define ψ(θ) := uᵀ J(θ) z  via directional residual FD
                def psi_at(theta_vec: torch.Tensor) -> torch.Tensor:
                    Jz = J_times(theta_vec, z, h_scale=eps_dir)
                    return torch.dot(u, Jz)                  # scalar

                # Block‑wise gradient reconstruction by directional FDs
                for (start, stop) in seg_blocks:
                    n = stop - start
                    if n <= 0:
                        continue
                    M = n if dirs_per_block is None else min(dirs_per_block, n)

                    # Random ±1 directions in the block (rows of A)
                    A = torch.empty(M, n, device=device, dtype=dtype)
                    A.bernoulli_(0.5).mul_(2.0).sub_(1.0)     # ±1
                    A.mul_(1.0 / math.sqrt(n))               # normalize columns in expectation

                    d_meas = torch.empty(M, device=device, dtype=dtype)
                    for j in range(M):
                        alpha_blk = A[j]                      # shape [n]
                        # embed block direction into full parameter vector
                        alpha = torch.zeros(P, device=device, dtype=dtype)
                        alpha[start:stop] = alpha_blk

                        # central diff for ψ along α
                        an = float(alpha_blk.norm().detach().cpu())
                        h  = (eps_theta / max(an, 1e-20))
                        psi_p = psi_at(theta + h * alpha)
                        psi_m = psi_at(theta - h * alpha)
                        d_meas[j] = 0.5 * (psi_p - psi_m) / h

                    # Least‑squares: A g_block ≈ d_meas
                    # Use normal equations (small n) or lstsq
                    # g_block = (Aᵀ A)^(-1) Aᵀ d
                    At = A.transpose(0,1)                    # [n, M]
                    ATA = At @ A + 1e-8 * torch.eye(n, device=device, dtype=dtype)
                    ATd = At @ d_meas
                    g_block = torch.linalg.solve(ATA, ATd)   # [n]

                    g_sum[start:stop] += g_block

        return float(mu) * g_sum

    def _flatten_grads(self, grads: Iterable[Optional[torch.Tensor]]) -> torch.Tensor:
        dtype = self.lm_optimizer.params[0].dtype
        device= self.device
        pieces = []
        for p, g in zip(self.lm_optimizer.params, grads):
            pieces.append(torch.zeros(p.numel(), device=device, dtype=dtype) if g is None else g.reshape(-1).to(device=device, dtype=dtype))
        return torch.cat(pieces, dim=0)

    def _run_epoch(self) -> bool:
        """Runs a single training epoch using the LM optimizer."""
        self._sync_lm_observability_state()
        loss, loss_test = self.lm_optimizer.step()
        self.training_losses.append(loss)
        self.validation_losses.append(loss_test)
        self.total_epochs_run += 1
        self._sync_lm_observability_state()
        self.halt_requested = self.lm_optimizer.state['halt']
        return self.halt_requested

    def _sync_lm_observability_state(self) -> None:
        """Mirror trainer phase metadata into optimizer state for observability."""
        state = getattr(self.lm_optimizer, "state", None)
        if not isinstance(state, dict):
            return
        state["trainer_phase"] = int(self.current_phase)
        state["trainer_epoch_global"] = int(self.total_epochs_run)
        state["trainer_incremental"] = bool(self.config.get("incremental_training", False))
        state["trainer_subphase"] = self._normalize_subphase(self.current_subphase)
        try:
            active = getattr(self, "_last_active_key", None)
            active_count = len(active) if active is not None else len(self.all_active_indices)
        except Exception:
            active_count = len(self.all_active_indices)
        state["trainer_active_segment_count"] = int(active_count)
        ever = getattr(self._bm, "_ever_active", None)
        if torch.is_tensor(ever):
            state["trainer_ever_active_segment_count"] = int(ever.to(dtype=torch.int64).sum().item())
        else:
            state["trainer_ever_active_segment_count"] = int(active_count)

    def _set_active_segments(self, indices: Optional[List[int]]):
        if indices is None:
            indices = list(range(self.num_segments))
        key = tuple(int(i) for i in indices)   # immutable, device-agnostic
        if getattr(self, "_last_active_key", None) == key:
            return
        self._last_active_key = key
        idx_t = torch.as_tensor(indices, dtype=torch.long, device=self.device)

        self._bm.set_active_segments(idx_t)
        if not self._seg_adaptors:
            self._seg_adaptors = self._collect_segmented_adaptors()
        for ad in self._seg_adaptors:
            ad.segments = idx_t
        gauge_ctrl = getattr(self.lm_optimizer, "gauge_controller", None)
        if gauge_ctrl is None:
            gauge_ctrl = getattr(self.lm_optimizer, "evidence_controller", None)
        if gauge_ctrl is not None:
            try:
                gauge_ctrl.on_active_segments_changed(idx_t)
            except Exception as exc:
                print(f"[_set_active_segments] gauge_controller.on_active_segments_changed failed: {exc}")
        self._sync_lm_observability_state()
        if self.verbose_trainer:
            print(f"[_set_active_segments]  Activating segments: {sorted(indices)}")

    def _select_new_segments_with_evidence(self, default_indices: List[int]) -> List[int]:
        ctrl = getattr(self.lm_optimizer, "gauge_controller", None)
        if ctrl is None:
            ctrl = getattr(self.lm_optimizer, "evidence_controller", None)
        activation_enabled = (
            bool(ctrl.activation_ranking_enabled())
            if ctrl is not None and hasattr(ctrl, "activation_ranking_enabled")
            else bool(getattr(getattr(ctrl, "cfg", None), "activation_ranking_enabled", False))
        )
        if ctrl is None or not activation_enabled:
            return [int(i) for i in default_indices]

        default = [int(i) for i in default_indices]
        active = set(int(i) for i in self.all_active_indices)
        remaining = max(0, int(self.num_segments) - len(active))
        target_k = min(len(default), remaining)
        if target_k <= 0:
            return []

        mode = str(getattr(ctrl.cfg, "candidate_pool_mode", "never_active")).strip().lower()
        if mode in {"phase_window", "default", "contiguous"}:
            candidates = [idx for idx in default if idx not in active]
        elif mode == "dormant":
            candidates = [idx for idx in range(int(self.num_segments)) if idx not in active]
        else:
            ever = getattr(self._bm, "_ever_active", None)
            if ever is None:
                candidates = [idx for idx in range(int(self.num_segments)) if idx not in active]
            else:
                candidates = [
                    idx
                    for idx in range(int(self.num_segments))
                    if idx not in active and not bool(ever[int(idx)].item())
                ]

        if not candidates:
            return default[:target_k]

        try:
            selected = [int(v) for v in ctrl.suggest_activation_segments(candidate_indices=candidates, k=target_k)]
        except Exception as exc:
            print(f"    [evidence] candidate ranking failed; using default phase window. {exc}")
            return default[:target_k]

        selected = [idx for idx in selected if idx not in active]
        if len(selected) < target_k:
            for idx in default:
                idx = int(idx)
                if idx in active or idx in selected:
                    continue
                selected.append(idx)
                if len(selected) >= target_k:
                    break
        if len(selected) < target_k:
            for idx in candidates:
                idx = int(idx)
                if idx in active or idx in selected:
                    continue
                selected.append(idx)
                if len(selected) >= target_k:
                    break

        selected = selected[:target_k]
        if self.verbose_trainer and selected != default[:target_k]:
            ranking = self.lm_optimizer.state.get("evidence_candidate_ranking", [])
            top = [
                f"{int(item['segment'])}:{float(item.get('gain', float('-inf'))):.3e}"
                for item in ranking[: min(3, len(ranking))]
                if "segment" in item
            ]
            print(f"    [evidence] ranked activations: {selected} (top gains: {', '.join(top)})")
        return selected

    def _maybe_prune_segments_from_evidence(self, *, protected_indices: Optional[List[int]] = None) -> List[int]:
        ctrl = getattr(self.lm_optimizer, "gauge_controller", None)
        if ctrl is None:
            ctrl = getattr(self.lm_optimizer, "evidence_controller", None)
        prune_enabled = (
            bool(ctrl.prune_enabled())
            if ctrl is not None and hasattr(ctrl, "prune_enabled")
            else bool(getattr(getattr(ctrl, "cfg", None), "prune_enabled", False))
        )
        if ctrl is None or not prune_enabled:
            return []

        active_sorted = sorted(int(i) for i in self.all_active_indices)
        min_active = max(1, int(getattr(ctrl.cfg, "prune_min_active", 1)))
        if len(active_sorted) <= min_active:
            return []

        protect = []
        if bool(getattr(ctrl.cfg, "protect_newly_added_from_prune", True)):
            protect = [int(i) for i in (protected_indices or [])]

        try:
            suggestions = ctrl.suggest_prune_segments(
                active_indices=active_sorted,
                protected_indices=protect,
            )
        except Exception as exc:
            print(f"    [evidence] prune scoring failed; skipping prune step. {exc}")
            return []

        to_prune: List[int] = []
        remaining = len(active_sorted)
        for item in suggestions:
            seg = int(item["segment"])
            if seg not in self.all_active_indices or seg in to_prune:
                continue
            if (remaining - 1) < min_active:
                break
            to_prune.append(seg)
            remaining -= 1

        if not to_prune:
            return []

        self.all_active_indices.difference_update(to_prune)
        self._last_active_key = None
        self._set_active_segments(sorted(self.all_active_indices))
        try:
            self.lm_optimizer.soft_reset()
            self._reseed_lm_baseline()
        except Exception:
            pass

        if self.verbose_trainer:
            details = []
            for item in suggestions[: len(to_prune)]:
                if int(item["segment"]) not in set(to_prune):
                    continue
                delta = item.get("prune_delta", None)
                alpha = item.get("alpha", None)
                gamma = item.get("gamma", None)
                parts = [str(int(item["segment"]))]
                if delta is not None:
                    parts.append(f"delta={float(delta):.3e}")
                if alpha is not None:
                    parts.append(f"alpha={float(alpha):.3e}")
                if gamma is not None:
                    parts.append(f"gamma={float(gamma):.3e}")
                details.append(" ".join(parts))
            print(f"    [evidence] pruned segments: {', '.join(details)}")

        return to_prune

    def train(self):
        """Starts the training process based on the configuration."""
        start_time = time.time()

        # ------------------------------------------------------------------
        # Opt-in staged segment-introduction semantics for canonical training.
        #
        # Default behaviour is unchanged unless config['canonical_init'] is set.
        # On a fresh run (no checkpoint, epoch 0), this also clears the
        # ever-active mask so segments can be introduced deterministically.
        # ------------------------------------------------------------------
        if self.config.get("canonical_init", False) and hasattr(self._bm, "enable_segment_introduction"):
            try:
                ckpt_exists = bool(self.config.get('load_checkpoint', False)) and os.path.exists(self.checkpoint_path)
                reset_state = (not ckpt_exists) and (self.total_epochs_run == 0)
                self._bm.enable_segment_introduction(True, reset_state=reset_state, zero_all=reset_state)
            except Exception:
                pass

        if self.config['incremental_training']:
            self._train_incremental()
        else:
            self._train_standard()

        end_time = time.time()
        print(f"\nTraining finished in {end_time - start_time:.2f} seconds.")
        print(f"Total epochs run: {self.total_epochs_run}")
        if self.halt_requested:
             print("Training halted early by optimizer.")

        # Return losses for potential plotting outside the class
        return self.training_losses, self.validation_losses

    def _train_standard(self):
        """Runs the standard training loop (all segments active)."""
        print("Starting standard training (all segments active)...")
        self.current_subphase = SUBP_NORMAL
        self.lm_optimizer.state["trainer_subphase"] = SUBP_NORMAL
        self._sync_lm_observability_state()
        # Ensure all segments are active from the start or resumed state
        initial_active = list(self.all_active_indices) if self.all_active_indices else list(range(self.num_segments))
        self._set_active_segments(initial_active)

        # Optional: canonical / deterministic init (only when starting from scratch)
        if self.config.get("canonical_init", False):
            try:
                ckpt_exists = bool(self.config.get('load_checkpoint', False)) and os.path.exists(self.checkpoint_path)
                if (not ckpt_exists) and (self.total_epochs_run == 0):
                    canonical_info = self._run_canonical_initialization(
                        initial_active,
                        phase=0,
                        subphase="StandardInit",
                        scope="all_active",
                    )
                    if canonical_info is not None:
                        print(f"    [canonical_init] initialised segments: {initial_active}")
            except Exception as e:
                print(f"    [canonical_init] failed: {e}")
        # Fresh regime: flush caches and reseed LM baseline
        try:
            self.lm_optimizer.soft_reset()
            self._reseed_lm_baseline()
        except Exception:
            pass
        start_epoch = self.total_epochs_run # Use loaded epoch count
        halt = False

        for epoch in range(start_epoch, self.max_epochs):
            halt = self._run_epoch()

            if self.total_epochs_run % 100 == 0:
                if self.validation_losses[-1] is None:
                    print(f"Epoch {self.total_epochs_run}/{self.max_epochs}, Train Loss: {self.training_losses[-1]:.4e}")
                else:
                    print(f"Epoch {self.total_epochs_run}/{self.max_epochs}, Train Loss: {self.training_losses[-1]:.4e}, Val Loss: {self.validation_losses[-1]:.4e}")
                self._save_checkpoint() # Save progress

            if halt:
                print(f"Training halted by optimizer at epoch {self.total_epochs_run}")
                break

        # Final save
        if not halt:
             print(f"Completed {self.max_epochs} epochs.")
        self._save_checkpoint()

    def _train_anneal(self, new_indices: Optional[List[int]] = None):
        self.current_subphase = SUBP_ANNEAL
        self.lm_optimizer.state['is_anneal'] = True
        self.lm_optimizer.state["trainer_subphase"] = SUBP_ANNEAL
        self._sync_lm_observability_state()
        E = int(self.epochs_anneal)  # ← canonical source
        if E <= 0:
            print("  -- Sub-Phase Anneal skipped (epochs_anneal=0) --")
            return

        self._print_subphase_header(SUBP_ANNEAL, f"(conditioning/diversity) -- (epochs={E})")
        # expose which segments to target ('new' or 'all')
        self._anneal_restrict_indices = list(new_indices) if new_indices is not None else None

        # make sure *all* active segments are open during anneal steps (quiet by default)
        with self._activation_logging(self.config.get('verbose_activation_during_C', False)):
            self._set_active_segments(sorted(self.all_active_indices))

        # install external RHS callback
        ext_cb = self._make_external_rhs_callback()
        self.anneal_ops.set_external_rhs_callback(ext_cb)

        # start Anneal with a clean solver state (freeze λ history; quad buffer)
        prev_lam = float(self.lm_optimizer.state.get('lam', self.lm_optimizer.lam0))
        self.lm_optimizer.soft_reset()
        self.lm_optimizer.state['lam'] = prev_lam
        self.lm_optimizer.state['halt'] = False   # ensure no stale halt carries in
        T0 = float(self.config.get('anneal_temperature0', 0.0))
        self.anneal_ops.set_observation_temperature(T0)

        start = self.total_epochs_run

        # schedules
        beta0  = float(self.config.get('anneal_beta0', 0.05))
        beta_f = beta0 * float(self.config.get('anneal_decay', 0.1))
        mu0    = float(self.config.get('anneal_mu0', 0.02))
        mu_f   = mu0   * float(self.config.get('anneal_decay', 0.1))

        for e in range(E):
            if self.total_epochs_run >= self.max_epochs:
                break

            # linear cool for T; smooth exponential for beta/mu
            frac = (E - 1 - e) / max(E - 1, 1)
            self.anneal_ops.set_observation_temperature(T0 * frac)
            self._anneal_beta_eff = beta0 * ((beta_f / max(1e-16, beta0)) ** (1.0 - frac))
            self._anneal_mu_eff   = mu0   * ((mu_f   / max(1e-16, mu0))   ** (1.0 - frac))

            # optional null kicks
            for _ in range(max(0, int(self.config.get('null_kicks_per_epoch', 0)))):
                self._soft_nullspace_kick()

            halt = self._run_epoch()
            if halt:
                break

        epochs_done = self.total_epochs_run - start
        self._print_subphase_footer(SUBP_ANNEAL, epochs_done, unit="epochs")

        # clean up anneal state
        self.anneal_ops.set_observation_temperature(0.0)
        self.anneal_ops.set_external_rhs_callback(None)
        self.lm_optimizer.soft_reset()
        self._anneal_beta_eff = 0.0
        # We are about to enter Normal; ensure caches and baseline belong to the new regime
        try:
            self._reseed_lm_baseline()
        except Exception:
            pass
        self._anneal_restrict_indices = None

        # ready for Normal
        self._save_checkpoint(phase=self.current_phase, subphase=SUBP_NORMAL)
        self.lm_optimizer.state['is_anneal'] = False
        self.lm_optimizer.state["trainer_subphase"] = SUBP_NORMAL
        self.current_subphase = SUBP_NORMAL
        self._sync_lm_observability_state()

    def _train_incremental(self):
        """Runs the incremental training loop with clear sub‑phases:
        FreezeOld (optional) → Anneal (optional) → Normal (required)."""

        print("Starting incremental training (FreezeOld (optional) -> Anneal (optional) -> Normal)...")

        T_last = 0.0
        # Walk main phases from wherever we last left off
        for phase_idx in range(self.current_phase, self.num_phases):
            self.current_phase = phase_idx  # keep state consistent

            # --- segments introduced in this phase ---------------------------------
            phase_start_seg = phase_idx * self.segments_per_phase
            phase_end_seg   = min(phase_start_seg + self.segments_per_phase, self.num_segments)
            default_new_indices = list(range(phase_start_seg, phase_end_seg))
            new_indices = self._select_new_segments_with_evidence(default_new_indices)

            newly_added = set(new_indices) - self.all_active_indices
            self.all_active_indices.update(new_indices)

            if self.promotion and newly_added and not getattr(self.promotion, 'active', False):
                self.promotion.begin(self, new_indices)

            print(f"\n--- Entering Main Phase {phase_idx + 1}/{self.num_phases} "
                f"(Potential New Segments: {new_indices}) ---")
            if newly_added:
                print(f"    Adding new segments: {sorted(list(newly_added))}")
            print(f"    Cumulative Active Segments Now: {sorted(list(self.all_active_indices))}")

            # ---- Time-horizon curriculum hook for DSSA-like models ----
            if hasattr(self.model, "set_active_steps"):
                phase_steps_cfg = self.config.get("phase_active_steps", None)
                if isinstance(phase_steps_cfg, (list, tuple)):
                    idx = min(phase_idx, len(phase_steps_cfg)-1)
                    nsteps = int(phase_steps_cfg[idx])
                elif isinstance(phase_steps_cfg, (int, float)):
                    nsteps = int(phase_steps_cfg + phase_idx)
                else:
                    # default: keep current, or use total number of stages if present
                    nsteps = int(getattr(self.model, "active_steps",
                                len(getattr(self.model, "_stages", []))))
                try:
                    self.model.set_active_steps(nsteps)
                    print(f"    [horizon] Active steps set to {nsteps}")
                    self.lm_optimizer.soft_reset()   # flush JTJ/J caches after horizon change
                    self._reseed_lm_baseline()       # reset χ² baseline for the new horizon
                except Exception as e:
                    print(f"    [horizon] set_active_steps failed: {e}")

            # Ensure subphase label is canonical (handles legacy 'A'/'B'/'C')
            self.current_subphase = self._normalize_subphase(self.current_subphase)

            # --- sub‑phase state machine for this main phase -----------------------
            while True:
                # ------------------------------------------------------------------
                # 1) FreezeOld — train ONLY the newly added segments (may be 0 epochs)
                # ------------------------------------------------------------------
                if self.current_subphase == SUBP_FREEZE:
                    self.lm_optimizer.state["trainer_subphase"] = SUBP_FREEZE
                    self.lm_optimizer._reset_lambda()
                    self._set_active_segments(new_indices)

                    # Optional: canonical / deterministic init for newly added segments
                    if self.config.get("canonical_init", False) and newly_added:
                        try:
                            segs = sorted(int(s) for s in newly_added)
                            canonical_info = self._run_canonical_initialization(
                                segs,
                                phase=int(phase_idx),
                                subphase=SUBP_FREEZE,
                                scope="newly_added",
                            )
                            if canonical_info is not None:
                                print(f"    [canonical_init] initialised segments: {segs}")
                        except Exception as e:
                            print(f"    [canonical_init] failed: {e}")
                    # New regime: recompute baseline so acceptance test is fair
                    try:
                        self.lm_optimizer.soft_reset()
                        self._reseed_lm_baseline()
                    except Exception:
                        pass

                    E_freeze = int(self.epochs_freeze)
                    self._print_subphase_header(SUBP_FREEZE, f"Training ONLY Segments {new_indices}")
                    sub_start = self.total_epochs_run

                    for e in range(E_freeze):
                        if self.total_epochs_run >= self.max_epochs: break
                        halt = self._run_epoch()

                        # periodic progress + checkpoint
                        if (self.total_epochs_run % 100 == 0) or (e == E_freeze - 1):
                            if self.validation_losses[-1] is None:
                                print(f"  Global Epoch {self.total_epochs_run}, "
                                    f"Phase {phase_idx + 1}.{SUBP_FREEZE}, "
                                    f"SubEpoch {e + 1}/{E_freeze}, "
                                    f"Train Loss: {self.training_losses[-1]:.4e}")
                            else:
                                print(f"  Global Epoch {self.total_epochs_run}, "
                                    f"Phase {phase_idx + 1}.{SUBP_FREEZE}, "
                                    f"SubEpoch {e + 1}/{E_freeze}, "
                                    f"Train Loss: {self.training_losses[-1]:.4e}, "
                                    f"Val Loss: {self.validation_losses[-1]:.4e}")
                            self._save_checkpoint(phase=self.current_phase, subphase=SUBP_FREEZE)

                        if halt: break

                    self._print_subphase_footer(SUBP_FREEZE, self.total_epochs_run - sub_start)

                    # Next sub‑phase in this phase: Anneal if configured, else Normal
                    self.current_subphase = SUBP_ANNEAL if int(self.epochs_anneal) > 0 else SUBP_NORMAL
                    self._save_checkpoint(phase=self.current_phase, subphase=self.current_subphase)

                    # global stops?
                    if self.halt_requested or self.total_epochs_run >= self.max_epochs:
                        print(f"Halting or total epochs reached after Sub-Phase {SUBP_FREEZE}.")
                        break

                    continue  # proceed inside this phase

                # ------------------------------------------------------------------
                # 2) Anneal — function-space diversity / conditioning nudges (optional)
                # ------------------------------------------------------------------
                if self.current_subphase == SUBP_ANNEAL:
                    T_last = float(self.lm_optimizer.state.get('obs_temperature', 0.0))

                    # Runs for exactly self.epochs_anneal epochs (or until global cap)
                    self._train_anneal(new_indices=new_indices)

                    # Proceed to Normal next
                    self.current_subphase = SUBP_NORMAL
                    self._save_checkpoint(phase=self.current_phase, subphase=SUBP_NORMAL)

                    if self.halt_requested or self.total_epochs_run >= self.max_epochs:
                        print(f"Halting or total epochs reached after Sub-Phase {SUBP_ANNEAL}.")
                        break

                    continue  # proceed inside this phase

                # ------------------------------------------------------------------
                # 3) Normal — train with ALL active segments (required every phase)
                # ------------------------------------------------------------------
                if self.current_subphase == SUBP_NORMAL:
                    self.lm_optimizer.state["trainer_subphase"] = SUBP_NORMAL
                    # Start Normal with a clean LM state
                    # Preserve λ found during Anneal (just clear caches)
                    prev_lam = float(self.lm_optimizer.state.get('lam', self.lm_optimizer.lam0))
                    self.lm_optimizer.soft_reset()
                    # optional trust-region warm-up: start with a slightly larger λ so first trial step is small
                    lam_warm = max(prev_lam * (1.0 + T_last), self.lm_optimizer.lam0) \
                            * float(self.config.get('lam_warmup_mult_on_phase_change', 1.0))
                    self.lm_optimizer.state['lam'] = lam_warm

                    self._set_active_segments(list(self.all_active_indices))
                    # --- Reseed χ² baseline so Normal doesn't inherit Anneal's tiny f_sq ---
                    self._reseed_lm_baseline()

                    self._print_subphase_header(SUBP_NORMAL, f"Training ALL Active Segments {sorted(list(self.all_active_indices))}")
                    sub_start = self.total_epochs_run

                    is_final_phase = (phase_idx == self.num_phases - 1)
                    if is_final_phase:
                        try:
                            flag_final = self.config.get('use_rho_with_marquardt_final', False)
                            prev_flag = bool(getattr(self.lm_optimizer, 'use_rho_with_marquardt', False))
                            if bool(flag_final) != prev_flag:
                                print(f"[trainer] Final Normal: setting optimizer.use_rho_with_marquardt={bool(flag_final)}")
                            setattr(self.lm_optimizer, 'use_rho_with_marquardt', bool(flag_final))
                        except Exception:
                            pass
                        E_normal = max(0, self.max_epochs - self.total_epochs_run)
                        print(f"     Final phase: Training up to global epoch limit ({E_normal} more epochs)...")
                    else:
                        E_normal = min(int(self.epochs_normal), max(0, self.max_epochs - self.total_epochs_run))

                    sub_start = self.total_epochs_run

                    for e in range(E_normal):
                        if self.total_epochs_run >= self.max_epochs: break
                        halt = self._run_epoch()

                        if self.promotion and newly_added:
                            act = self.promotion.update(self)
                            if act == 'promote':
                                print("[popper] promote"); self.promotion.on_promote(self)
                                self._save_checkpoint(phase=self.current_phase, subphase=SUBP_NORMAL)
                                break  # proceed to next phase early
                            if act == 'reject':
                                print("[popper] reject"); self.promotion.on_reject(self, new_indices)
                                self._save_checkpoint(phase=self.current_phase, subphase=SUBP_FREEZE)
                                if self.on_reject_policy == 'stop':
                                    self.halt_requested = True
                                break

                        # periodic progress + checkpoint
                        if (self.total_epochs_run % 100 == 0) or (e == E_normal - 1):
                            if self.validation_losses[-1] is None:
                                print(f"  Global Epoch {self.total_epochs_run}, "
                                    f"Phase {phase_idx + 1}.{SUBP_NORMAL}, "
                                    f"SubEpoch {e + 1}/{E_normal}, "
                                    f"Train Loss: {self.training_losses[-1]:.4e}")
                            else:
                                print(f"  Global Epoch {self.total_epochs_run}, "
                                    f"Phase {phase_idx + 1}.{SUBP_NORMAL}, "
                                    f"SubEpoch {e + 1}/{E_normal}, "
                                    f"Train Loss: {self.training_losses[-1]:.4e}, "
                                    f"Val Loss: {self.validation_losses[-1]:.4e}")
                            self._save_checkpoint(phase=self.current_phase, subphase=SUBP_NORMAL)

                        if halt: break

                    self._print_subphase_footer(SUBP_NORMAL, self.total_epochs_run - sub_start)

                    pruned_segments = self._maybe_prune_segments_from_evidence(
                        protected_indices=sorted(int(s) for s in newly_added),
                    )
                    if pruned_segments:
                        self._save_checkpoint(phase=self.current_phase, subphase=SUBP_NORMAL)

                    # Prepare to start next main phase at FreezeOld
                    self.current_subphase = SUBP_FREEZE
                    self._save_checkpoint(phase=self.current_phase, subphase=SUBP_FREEZE)

                    # Move on to the next main phase
                    break

                # ------------------------------------------------------------------
                # Fallback for unexpected labels
                # ------------------------------------------------------------------
                print(f"[trainer] Unknown subphase '{self.current_subphase}', defaulting to {SUBP_FREEZE}")
                self.current_subphase = SUBP_FREEZE

            # global stops?
            if self.halt_requested or self.total_epochs_run >= self.max_epochs:
                break

        # Final save regardless of how we exited the loop
        print("\nSaving final checkpoint...")
        self._save_checkpoint(phase=self.current_phase,
                            subphase=self._normalize_subphase(self.current_subphase))
