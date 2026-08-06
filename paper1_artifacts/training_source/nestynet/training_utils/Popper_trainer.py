# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import copy
import math
from itertools import cycle

import torch
import torch.nn.functional as F

import nestynet
from nestynet.nets.base import Segmented_Base_Model
from nestynet.training_utils.trainer import IncrementalTrainer


class PopperTrainer:
    """
    Thin wrapper that decides when the LM-trained *candidate* replaces the
    frozen *incumbent* parameters based on an anytime-valid e-value.

    Works in log-space to avoid numerical issues.
    """
    def __init__(self, model, lm_opt, test_loader, alpha=0.01, R=5.0, lam_frac=0.9, device='cpu'):
        self.incumbent = copy.deepcopy(model).to(device).eval()
        self.candidate = model
        self.opt = lm_opt
        self.test_iter = cycle(test_loader)
        self.promote_log = -math.log(alpha)
        self.reject_log  =  math.log(alpha)
        self.R = R
        self.lam = lam_frac / R
        self.device = device
        self.logE = 0.0

    @torch.no_grad()
    def _e_step(self):
        x, y = next(self.test_iter); x, y = x.to(self.device), y.to(self.device)
        was_train = self.candidate.training
        self.candidate.eval(); self.incumbent.eval()
        try:
            Delta = F.mse_loss(self.candidate(x), y, reduction='none') - F.mse_loss(self.incumbent(x), y, reduction='none')
            Delta = Delta.clamp(-self.R, self.R)
        finally:
            if was_train: self.candidate.train(True)
        self.logE += float((self.lam*(-Delta) - 0.5*(self.lam**2)*(self.R**2)).sum().cpu())

    def _copy_into(self, target, source):
        src, tgt = source.state_dict(), target.state_dict()
        target.load_state_dict({k: v for k, v in src.items() if k in tgt}, strict=False)

    def step(self, S_steps=10):
        for _ in range(S_steps): self.opt.step()
        self._e_step()
        if self.logE >= self.promote_log:
            self._copy_into(self.incumbent, self.candidate); self.logE = 0.0
            print("Promote -> incumbent updated")
        elif self.logE <= self.reject_log:
            self._copy_into(self.candidate, self.incumbent); self.opt._reset_lambda(); self.logE = 0.0
            print("Revert -> candidate reset")

class PopperGate:
    def __init__(self,test_loader,alpha=0.01,R=5.0,lam_frac=0.9, loss_fn=None, weight_fn=None,device='cpu'):
        self.tl=test_loader
        self.alpha=alpha; self.R=R; self.lam_frac=lam_frac
        # require reduction='none' in supplied loss_fn
        self.loss_fn = loss_fn or (lambda yhat,y: F.mse_loss(yhat,y,reduction='none'))
        # weight_fn(x, y) -> broadcastable weights per-sample (optional)
        self.weight_fn = weight_fn

        self._min_batches = 5
        self._batches_seen = 0

        self.dev=device
        self.reset()

    def reset(self): self.logE=0.0; self.active=False; self.inc=None; self.inc_mask=None
    def _set_mask(self,mod,idx):
        t=torch.as_tensor(idx,device=self.dev,dtype=torch.long)
        for name in ("base_model","model","module","_model",None):
            o=getattr(mod,name,None) if name else mod
            if hasattr(o,"set_active_segments"): o.set_active_segments(t); return
            if hasattr(o,"base_model") and hasattr(o.base_model,"set_active_segments"): o.base_model.set_active_segments(t); return
    def begin(self,trainer,new_idx):
        self.inc=copy.deepcopy(trainer.model).to(self.dev).eval()
        self.inc_mask=sorted(list(trainer.all_active_indices - set(new_idx)))
        self._set_mask(self.inc,self.inc_mask)
        self.it=iter(self.tl); self.logE=0.0; self.active=True

        try:
            x,y = next(self.it); x,y = x.to(self.dev), y.to(self.dev)
            with torch.no_grad():
                cand = trainer.model.eval()
                inc  = self.inc.eval()
                yh_c = cand(x); yh_i = inc(x)
                Delta = (F.mse_loss(yh_c, y, reduction='none') - F.mse_loss(yh_i, y, reduction='none')).reshape(-1)
                self.R = max(1e-6, torch.quantile(Delta.abs(), 0.9).item())
                B = Delta.numel()
                self.lam_frac = min(0.5, 0.5*math.sqrt(2*math.log(1.0/self.alpha)/B))
                self.logE = 0.0
        except StopIteration:
            pass

    @torch.no_grad()
    def update(self, trainer):
        if not self.active: return 'continue'
        try:
            x,y = next(self.it)
        except StopIteration:
            self.it = iter(self.tl); x,y = next(self.it)
        x,y = x.to(self.dev), y.to(self.dev)

        self._batches_seen += 1
        if self._batches_seen < getattr(self,'_min_batches',1):
            return 'continue'

        m = trainer.model
        was_train = m.training
        m.eval(); self.inc.eval()
        try:
            yh_c = m(x); yh_i = self.inc(x)
            Delta = self.loss_fn(yh_c, y) - self.loss_fn(yh_i, y)  # reduction='none'
            if self.weight_fn is not None:
                w = self.weight_fn(x, y)
                Delta = Delta * w
            Delta = Delta.clamp(-self.R, self.R)
        finally:
            if was_train: m.train(True)

        lam = self.lam_frac / self.R
        self.logE += float((lam*(-Delta) - 0.5*(lam**2)*(self.R**2)).sum().cpu())
        if self.logE >= -math.log(self.alpha):
            self.inc.load_state_dict(m.state_dict(), strict=False)
            self.logE = 0.0
            return 'promote'
        if self.logE <= math.log(self.alpha):
            return 'reject'
        return 'continue'

    def on_reject(self,trainer,new_idx):
        trainer.model.load_state_dict(self.inc.state_dict(),strict=False)
        trainer.all_active_indices=set(self.inc_mask); trainer._set_active_segments(self.inc_mask)
        try: trainer.lm_optimizer.soft_reset(); trainer._reseed_lm_baseline()
        except Exception: pass
        self.reset()  # sets active=False

    def on_promote(self,trainer):
        self.inc_mask=sorted(list(trainer.all_active_indices))
        self.logE=0.0
        self.active=False  # <-- allow next phase to call begin()

    def state_dict(self):
        return {'logE':self.logE,'inc_sd':(self.inc.state_dict() if self.inc else None),'inc_mask':self.inc_mask,'active':self.active}

    def load_state_dict(self,d,trainer):
        self.logE=d.get('logE',0.0); self.inc_mask=d.get('inc_mask',None); self.active=d.get('active',False)
        sd=d.get('inc_sd',None)
        if sd is not None:
            self.inc=copy.deepcopy(trainer.model).to(self.dev).eval(); self.inc.load_state_dict(sd,strict=False)
            if self.inc_mask is not None: self._set_mask(self.inc,self.inc_mask)

class PopperIncrementalTrainer(IncrementalTrainer):
    def __init__(self, model, lm_optimizer, config, device, test_loader, **kw):
        gate = PopperGate(test_loader, alpha=config.get('popper_alpha',0.01),
                          R=config.get('popper_R',5.0),
                          lam_frac=config.get('popper_lam_frac',0.9),
                          device=device)
        config = dict(config); config['promotion']=gate
        super().__init__(model,lm_optimizer,config,device)

class PopperFairFightGate:
    """
    Popper 'twin learners' with masked forward:
      - Works with SegmentedAdaptor and DualSegmentedAdaptor.
      - Calibrates R, λ robustly; warmup/recalibration knobs.
      - Uses masked forward for e-value (so dormant segments never leak).
    """

    def __init__(self, test_loader, alpha=0.01, R=None, lam_frac=None,
                 loss_fn=None, weight_fn=None, device='cpu',
                 S_steps=10, S_steps_inc=None,      # incumbent steps (auto if None)
                 share_cfg=True,
                 warmup_batches=5, recalibrate_every=0, calib='mad'):
        self.tl=test_loader; self.alpha=float(alpha)
        self.R_init=R; self.lam_frac_init=lam_frac
        self.loss_fn = loss_fn or (lambda yhat,y: F.mse_loss(yhat,y,reduction='none'))
        self.weight_fn = weight_fn
        self.dev=device
        self.S_steps = int(S_steps)
        self.S_steps_inc = (None if S_steps_inc is None else int(S_steps_inc))
        self.share_cfg=bool(share_cfg)
        self.warmup_batches=int(max(0, warmup_batches))
        self.recal_every=int(max(0, recalibrate_every))
        self.calib=str(calib).lower().strip()
        self.reset()

    # ---------------- book-keeping ----------------
    def reset(self):
        self.logE=0.0; self.active=False
        self.inc=None; self.cand=None
        self.opt_inc=None; self.opt_cand=None
        self.inc_mask=None; self.all_mask=None
        self.promote_log=None; self.reject_log=None
        self.R=None; self.lam_frac=None
        self._it=None; self._updates=0

    # ---------------- structure helpers ----------------
    def _iter_nodes(self, root):
        seen, stack = set(), [root]
        while stack:
            o = stack.pop()
            if o is None or id(o) in seen: continue
            seen.add(id(o)); yield o
            for nm in ("up","down","stage0","stage1","provider","pot",
                       "model","module","_model","base_model"):
                if hasattr(o, nm): stack.append(getattr(o, nm))
            if hasattr(o, "_stages"): stack.extend(getattr(o, "_stages"))
            if hasattr(o, "leaf"):
                v = getattr(o, "leaf")
                if isinstance(v, (list, tuple)): stack.extend(v)

    def _find_segmented_base(self, obj):
        for node in self._iter_nodes(obj):
            bm = getattr(node, "base_model", None)
            if isinstance(bm, Segmented_Base_Model): return bm
            if isinstance(node, Segmented_Base_Model): return node
        return None

    def _get_dual_children(self, model):
        up   = getattr(model, "up",   None) or getattr(model, "stage0", None)
        down = getattr(model, "down", None) or getattr(model, "stage1", None)
        if (up is not None) and (down is not None): return up, down
        leaf = getattr(model, "leaf", None)
        if isinstance(leaf, (list, tuple)) and len(leaf) == 2: return leaf[0], leaf[1]
        return None, None

    def _set_mask_all(self, mod, idx):
        t = torch.as_tensor(idx, device=self.dev, dtype=torch.long)
        for o in self._iter_nodes(mod):
            try:
                if hasattr(o, "set_active_segments"): o.set_active_segments(t)
                bm = getattr(o, "base_model", None)
                if isinstance(bm, Segmented_Base_Model) and hasattr(bm, "set_active_segments"):
                    bm.set_active_segments(t)
            except Exception: pass

    # ---------------- masked forward (G_Model) ----------------
    @torch.no_grad()
    def _forward_masked_g(self, bm: Segmented_Base_Model, x: torch.Tensor, mask):
        # If no segments: zero output
        if mask is None or len(mask) == 0:
            return torch.zeros(x.shape[0], bm.Nout_size, device=x.device, dtype=x.dtype)

        # If not a G_Model, fall back to full forward (best effort)
        if type(bm).__name__ != "G_Model":
            return bm(x)

        a_p, b_p, _, K_p = bm.get_parameters()   # lists per-segment
        sel = list(mask)
        a = torch.stack([a_p[s] for s in sel], dim=-1).reshape(bm.Nout_size, -1)
        b = torch.stack([b_p[s] for s in sel], dim=-1).reshape(bm.Nout_size, -1)
        K = torch.stack([K_p[s] for s in sel], dim=-1).reshape(bm.Nout_size, bm.Nx_size, -1)

        z    = torch.einsum('...m,omw->...ow', x, K) + b
        soft = bm.act(z)
        y    = torch.einsum('ow,...ow->...o', a, soft)
        return y

    @torch.no_grad()
    def _predict_masked(self, model_like, x, mask):
        # Dual case
        up, down = self._get_dual_children(model_like)
        if (up is not None) and (down is not None):
            bm1 = self._find_segmented_base(up)
            bm2 = self._find_segmented_base(down)
            h   = self._forward_masked_g(bm1, x, mask)
            y   = self._forward_masked_g(bm2, h, mask)
            return y
        # Single segmented model
        bm = self._find_segmented_base(model_like)
        if bm is not None:
            return self._forward_masked_g(bm, x, mask)
        # Fallback (non segmented)
        return model_like(x)

    # ---------------- cloning ----------------
    def _safe_clone_model(self, model):
        import copy as _copy
        try:
            return _copy.deepcopy(model).to(self.dev).eval()
        except Exception:
            pass

        up, down = self._get_dual_children(model)
        if (up is not None) and (down is not None):
            sa1 = self._clone_segmented_leaf(up)
            sa2 = self._clone_segmented_leaf(down)
            dual_new = nestynet.adaptors.DualSegmentedAdaptor(sa1, sa2).to(self.dev)
            try: dual_new.load_state_dict(model.state_dict(), strict=False)
            except Exception: pass
            return dual_new.eval()

        return self._clone_segmented_leaf(model).to(self.dev).eval()

    def _clone_segmented_leaf(self, leaf_like):
        bm = self._find_segmented_base(leaf_like)
        if bm is None:
            raise RuntimeError("PopperFairFightGate: no Segmented_Base_Model to clone.")
        wrap = nestynet.nets.NestyNet_Model(
            type(bm).__name__, bm.Nout_size, bm.Nx_size, bm.num_segments,
            bm.model_scale, bm.dtype, self.dev
        ).to(self.dev).to(bm.dtype)
        sa_new = nestynet.adaptors.SegmentedAdaptor(
            wrap,
            segments=torch.arange(wrap.base_model.num_segments, device=self.dev)
        )
        try: sa_new.load_state_dict(leaf_like.state_dict(), strict=False)
        except Exception: pass
        return sa_new

    # ---------------- calibration ----------------
    @torch.no_grad()
    def _calibrate_R_lambda_from(self, Delta):
        Delta = Delta.reshape(-1)
        if self.calib == 'mad':
            med = torch.median(Delta)
            mad = torch.median(torch.abs(Delta - med)).item()
            R = max(1e-10, 1.4826 * mad)
        else:
            R = max(1e-10, torch.quantile(Delta.abs(), 0.90).item())
        if self.R_init is not None:        R = float(self.R_init)
        if self.lam_frac_init is None:
            B = max(1, Delta.numel())
            lam_frac = min(0.5, 0.5*math.sqrt(2*math.log(1.0/self.alpha)/B))
        else:
            lam_frac = float(self.lam_frac_init)
        return R, lam_frac

    @torch.no_grad()
    def _calibrate_R_lambda(self):
        try: x,y = next(self._it)
        except StopIteration:
            self._it = iter(self.tl); x,y = next(self._it)
        x,y = x.to(self.dev), y.to(self.dev)
        yh_c = self._predict_masked(self.cand, x, self.all_mask)
        yh_i = self._predict_masked(self.inc,  x, self.inc_mask)
        Delta = self.loss_fn(yh_c, y) - self.loss_fn(yh_i, y)
        if self.weight_fn is not None: Delta = Delta * self.weight_fn(x,y)
        return self._calibrate_R_lambda_from(Delta)

    # ---------------- lifecycle ----------------
    def begin(self, trainer, new_idx):
        self.all_mask = sorted(list(trainer.all_active_indices | set(new_idx)))
        self.inc_mask = sorted(list(trainer.all_active_indices - set(new_idx)))

        self.cand = trainer.model
        self.inc  = self._safe_clone_model(trainer.model)
        self._set_mask_all(self.cand, self.all_mask)
        self._set_mask_all(self.inc,  self.inc_mask)

        # reuse trainer loaders & cfg
        def rm_factory(provider, dl):
            def factory(_optim):
                return nestynet.optimizer.ResidualsModule([provider], dataloader=dl, device=self.dev)
            return factory

        # Prefer instantiated residual_modules to grab the dataloaders;
        # fallback to factories if needed.
        src_tr  = getattr(trainer.lm_optimizer, "residual_modules", None)
        if not src_tr:
            src_tr = [fac(trainer.lm_optimizer)
                      for fac in getattr(trainer.lm_optimizer, "residual_module_factories", [])]
        src_va  = getattr(trainer.lm_optimizer, "residual_modules_val", None)
        if not src_va:
            src_va = [fac(trainer.lm_optimizer)
                      for fac in getattr(trainer.lm_optimizer, "residual_module_factories_val", [])]

        rms_tr     = [rm_factory(self.cand, rm.dataloader) for rm in (src_tr or [])]
        rms_va     = [rm_factory(self.cand, rm.dataloader) for rm in (src_va or [])]
        rms_tr_inc = [rm_factory(self.inc,  rm.dataloader) for rm in (src_tr or [])]
        rms_va_inc = [rm_factory(self.inc,  rm.dataloader) for rm in (src_va or [])]

        cfg_src = getattr(trainer.lm_optimizer, "cfg", None)
        cfg = cfg_src if (self.share_cfg and cfg_src is not None) \
             else nestynet.optimizer.LMConfig(LM_strategy='direct_solve')

        self.opt_cand = nestynet.optimizer.Predictive_LM_Optimizer(
            list(self.cand.parameters()), rms_tr, residual_module_factories_val=rms_va, cfg=cfg)
        self.opt_inc  = nestynet.optimizer.Predictive_LM_Optimizer(
            list(self.inc.parameters()),  rms_tr_inc, residual_module_factories_val=rms_va_inc, cfg=cfg)
        for o, tag in ((self.opt_cand, 'popper:cand'), (self.opt_inc, 'popper:inc')):
            if o is None: continue
            o.tag = tag
            o.verbose = False         # silence detailed Armijo/etc. logs
            o.iter_info = None        # disable per-iter “[Info]”
            o.iter_check = 10**9      # suppress periodic report

        self._it = iter(self.tl)
        self.R, self.lam_frac = self._calibrate_R_lambda()
        a_eff = float(self.alpha)
        self.promote_log = -math.log(a_eff)
        self.reject_log  =  math.log(a_eff)
        self.logE=0.0; self.active=True; self._updates=0

    def update(self, trainer):
        if not self.active:
            return 'continue'

        # --- decide how many steps to give to each side
        inc_has_any = bool(len(self.inc_mask or []) > 0)
        s_inc = self.S_steps if (self.S_steps_inc is None) else self.S_steps_inc
        if not inc_has_any and self.S_steps_inc is None:
            s_inc = 0  # do not step empty incumbent in phase 1

        # --- equal-compute inner steps
        for _ in range(self.S_steps):
            self.opt_cand.step()
            if s_inc > 0:
                self.opt_inc.step()
            # keep the solvers alive if they hit lam_max
            for opt in (self.opt_cand, self.opt_inc):
                try:
                    if opt and opt.state.get('halt', False):
                        opt.soft_reset()
                        opt.state['halt'] = False
                except Exception:
                    pass

        # --- fresh test batch
        try:
            x, y = next(self._it)
        except StopIteration:
            self._it = iter(self.tl)
            x, y = next(self._it)
        x, y = x.to(self.dev), y.to(self.dev)

        yh_c = self._predict_masked(self.cand, x, self.all_mask)
        yh_i = self._predict_masked(self.inc,  x, self.inc_mask)
        Delta = self.loss_fn(yh_c, y) - self.loss_fn(yh_i, y)
        if self.weight_fn is not None:
            Delta = Delta * self.weight_fn(x, y)
        Delta = Delta.clamp(-self.R, self.R)

        lam = self.lam_frac / max(self.R, 1e-12)
        self.logE += float((lam * (-Delta) - 0.5 * (lam ** 2) * (self.R ** 2)).sum().cpu())

        self._updates += 1
        if self.recal_every > 0 and (self._updates % self.recal_every == 0):
            R_new, lamf_new = self._calibrate_R_lambda_from(Delta)
            self.R = min(self.R, R_new)          # tighten only
            self.lam_frac = max(self.lam_frac, lamf_new)

        # --- defer judgment until warm-up finished
        if self._updates < self.warmup_batches:
            return 'continue'

        # --- promote if the evidence is strong enough
        if self.logE >= self.promote_log:
            trainer.all_active_indices = set(self.all_mask)
            trainer._set_active_segments(self.all_mask)
            try:
                trainer.lm_optimizer.soft_reset()
                trainer._reseed_lm_baseline()
            except Exception:
                pass
            self.inc_mask = sorted(list(trainer.all_active_indices))
            self.logE = 0.0
            self.active = False
            self.opt_inc = None
            self.opt_cand = None
            self.inc = None
            self._it = None
            return 'promote'

        # --- do NOT reject while the incumbent is empty ########################
        if (not inc_has_any) and (self.logE <= self.reject_log):
            return 'continue'
        # -----------------------------------------------------------------------

        # --- normal reject path (incumbent has some segments)
        if self.logE <= self.reject_log:
            try:
                trainer.model.load_state_dict(self.inc.state_dict(), strict=False)
            except Exception:
                pass
            trainer.all_active_indices = set(self.inc_mask)
            trainer._set_active_segments(self.inc_mask)
            try:
                trainer.lm_optimizer.soft_reset()
                trainer._reseed_lm_baseline()
            except Exception:
                pass
            self.reset()
            return 'reject'

        return 'continue'


    # --------------- trainer hooks ---------------
    def on_promote(self, trainer):
        try:
            if hasattr(trainer, "lm_optimizer"):
                trainer.lm_optimizer.soft_reset(); trainer._reseed_lm_baseline()
        except Exception: pass
        try: self.inc_mask = sorted(list(trainer.all_active_indices))
        except Exception: pass
        self.logE=0.0; self.active=False
        self.opt_inc=None; self.opt_cand=None; self.inc=None; self._it=None

    def on_reject(self, trainer, new_idx):
        try:
            if getattr(self, "active", False) and (self.inc is not None):
                trainer.model.load_state_dict(self.inc.state_dict(), strict=False)
                fallback = (self.inc_mask
                            if self.inc_mask is not None
                            else sorted(list(set(trainer.all_active_indices) - set(new_idx))))
                trainer.all_active_indices = set(fallback)
                trainer._set_active_segments(sorted(trainer.all_active_indices))
        except Exception: pass
        try:
            if hasattr(trainer, "lm_optimizer"):
                trainer.lm_optimizer.soft_reset(); trainer._reseed_lm_baseline()
        except Exception: pass
        self.reset()

    # --------------- checkpoint plumbing ---------------
    def state_dict(self):
        d = dict(active=bool(self.active), logE=float(self.logE),
                 inc_mask=self.inc_mask, all_mask=self.all_mask,
                 R=self.R, lam_frac=self.lam_frac)
        try:
            d['inc_sd'] = (self.inc.state_dict() if (self.active and self.inc is not None) else None)
        except Exception:
            d['inc_sd'] = None
        return d

    def load_state_dict(self, d, trainer):
        self.active   = bool(d.get('active', False))
        self.logE     = float(d.get('logE', 0.0))
        self.inc_mask = d.get('inc_mask', None)
        self.all_mask = d.get('all_mask', None)
        self.R        = d.get('R', None)
        self.lam_frac = d.get('lam_frac', None)
        self._it      = iter(self.tl); self._updates = 0
        self.cand     = trainer.model
        if not self.active:
            self.inc=None; self.opt_inc=None; self.opt_cand=None; return

        self.inc = self._safe_clone_model(trainer.model)
        inc_sd = d.get('inc_sd', None)
        if inc_sd is not None:
            try: self.inc.load_state_dict(inc_sd, strict=False)
            except Exception: pass

        if self.inc_mask is None: self.inc_mask = sorted(list(trainer.all_active_indices))
        if self.all_mask is None: self.all_mask = sorted(list(trainer.all_active_indices))
        self._set_mask_all(self.cand, self.all_mask)
        self._set_mask_all(self.inc,  self.inc_mask)

        def rm_factory(provider, dl):
            def factory(_optim):
                return nestynet.optimizer.ResidualsModule([provider], dataloader=dl, device=self.dev)
            return factory

        src_tr  = getattr(trainer.lm_optimizer, "residual_modules", None)
        if not src_tr:
            src_tr = [fac(trainer.lm_optimizer)
                      for fac in getattr(trainer.lm_optimizer, "residual_module_factories", [])]
        src_va  = getattr(trainer.lm_optimizer, "residual_modules_val", None)
        if not src_va:
            src_va = [fac(trainer.lm_optimizer)
                      for fac in getattr(trainer.lm_optimizer, "residual_module_factories_val", [])]

        rms_tr     = [rm_factory(self.cand, rm.dataloader) for rm in (src_tr or [])]
        rms_va     = [rm_factory(self.cand, rm.dataloader) for rm in (src_va or [])]
        rms_tr_inc = [rm_factory(self.inc,  rm.dataloader) for rm in (src_tr or [])]
        rms_va_inc = [rm_factory(self.inc,  rm.dataloader) for rm in (src_va or [])]

        cfg_src = getattr(trainer.lm_optimizer, "cfg", None)
        cfg = cfg_src if (self.share_cfg and cfg_src is not None) \
             else nestynet.optimizer.LMConfig(LM_strategy='direct_solve')

        self.opt_cand = nestynet.optimizer.Predictive_LM_Optimizer(
            list(self.cand.parameters()), rms_tr, residual_module_factories_val=rms_va, cfg=cfg)
        self.opt_inc  = nestynet.optimizer.Predictive_LM_Optimizer(
            list(self.inc.parameters()),  rms_tr_inc, residual_module_factories_val=rms_va_inc, cfg=cfg)

