# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import nestynet

__all__ = ['LMParticle', 'Swarm']


def _row_unit(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Return a matrix whose rows are unit-length (safe for zero rows)."""
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    nrm[nrm < eps] = 1.0                          # avoid divide-by-zero
    return x / nrm


def hungarian_sorter(particle, ref_K, return_perm=False):
    """
    Permute `particle` so its segments match those of a *reference* particle
    according to the cosine of their K-direction vectors.

    Parameters
    ----------
    particle : LMParticle  (has .K, .pos, .vel, .seg_slices)
    ref_K    : torch.Tensor shape (M, d)   (same #segments M, any dimension d)

    Returns
    -------
    new_pos, new_vel : torch.Tensor
        Permuted parameter and velocity vectors.
    """
    # ---- 1. move to CPU / NumPy & normalise rows -------------------
    Kp_np  = _row_unit(particle.K.detach().cpu().numpy())   # (M, d)
    ref_np = _row_unit(ref_K.detach().cpu().numpy())        # (M, d)

    # ---- 2. cost_{ij} = 1 − |cosθ|  for faster Hungarian ----------
    cost   = 1.0 - np.abs(Kp_np @ ref_np.T)                 # (M, M)

    row_ind, col_ind = linear_sum_assignment(cost)          # SciPy
    # perm[j] = index of particle segment assigned to reference seg j
    perm = torch.empty_like(torch.tensor(col_ind), dtype=torch.long)
    for r, c in zip(row_ind, col_ind):
        perm[c] = r

    # ---- 3. apply permutation -------------------------------------
    new_pos = particle.pos.clone()
    new_vel = particle.vel.clone()
    new_best = particle.best_pos.clone()

    for new_id, old_id in enumerate(perm):
        s_old, e_old = particle.seg_slices[old_id.item()]
        s_new, e_new = particle.seg_slices[new_id]

        new_pos[s_new:e_new]  = particle.pos[s_old:e_old]
        new_vel[s_new:e_new]  = particle.vel[s_old:e_old]
        new_best[s_new:e_new] = particle.best_pos[s_old:e_old]

    if return_perm:
        return new_pos, new_vel, new_best, perm
    return new_pos, new_vel, new_best


class LMParticle:
    """
    A PSO particle that embeds a NestyNet Predictive-LM optimiser.

    Parameters
    ----------
    model_factory : callable
        Function returning *fresh* NestyNet model instances.
    train_loader : DataLoader
        Loader that supplies (x, y) batches for χ² evaluation and for the LM
        residual module.
    num_segments : int
        Total number of segments in the model; passed to SegmentedAdaptor.
    device, dtype : torch.device / torch.dtype
    t_LM : int
        Run LM every t_LM swarm iterations.
    n_LM_iter : int
        How many LM iterations to execute when LM is triggered.
    block_size_target : int or None
        Passed straight to SegmentedAdaptor.
    lm_cfg_kwargs : dict
        Extra keyword args for `nestynet.optimizer.LMConfig`.
    """
    def __init__(self, *,
                 model_factory,
                 train_loader,
                 num_segments,
                 device='cpu',
                 dtype=torch.float64,
                 t_LM=3,
                 n_LM_iter=5,
                 block_size_target=None,
                 lm_cfg_kwargs=None):

        self.device, self.dtype = device, dtype
        self.model = model_factory().to(device).to(dtype)
        self.params = list(self.model.parameters())

        # flat parameter vector & PSO housekeeping
        with torch.no_grad():
            self.pos  = parameters_to_vector(self.params).clone()
        self.vel       = torch.zeros_like(self.pos)
        self.best_pos  = self.pos.clone()
        self.best_loss = math.inf

        # LM plumbing -------------------------------------------------
        self.train_loader   = train_loader
        self.num_segments   = num_segments
        self.block_size_tgt = block_size_target
        self.t_LM           = t_LM
        self.n_LM_iter      = n_LM_iter
        self.lm_cfg_kwargs  = lm_cfg_kwargs or {}

        self._tick = 0              # swarm iteration counter
        self._build_segment_adaptor()
        self._build_lm()
        self.update_K()                                       # first cache

    def update_K(self):
        """
        Build a tensor  self.K  of shape (num_segments, K_len) containing
        the raw K-parameter vector for each segment, **using self.pos**.
        Works no matter how the model stores its parameters.
        """
        base = getattr(self.model,
                       getattr(self.model, "model_attr_name", ""),
                       self.model)

        seg_size = base.seg_size           # parameters per segment (a+b+c+K)
        K_len    = base.K_size             # how many belong to K
        K_offset = seg_size - K_len        # first K index within a segment

        # self.pos is already up-to-date -> just slice it
        rows = [
            self.pos[i * seg_size + K_offset : i * seg_size + K_offset + K_len]
            for i in range(base.num_segments)
        ]
        self.K = torch.stack(rows).to(self.device)

    def _build_segment_adaptor(self):
        self.seg_adapt = nestynet.adaptors.SegmentedAdaptor(
            self.model,
            segments=torch.arange(self.num_segments, device=self.device),
            block_size_target=self.block_size_tgt
        )
        # ------- build global OSTP slices --------------------------------
        base       = getattr(self.model, getattr(self.model, "model_attr_name",
                        ""), self.model)            # unwrap if needed
        seg_size   = base.seg_size                  # (a+b+c+K)
        self.seg_slices = [
            (i * seg_size, (i + 1) * seg_size)      # inclusive, exclusive
            for i in range(base.num_segments)
            ]

    def _build_lm(self):
        def seg_factory(_):
            return nestynet.optimizer.ResidualsModule(
                providers=[self.seg_adapt],
                dataloader=self.train_loader,
                device=self.device
            )
        cfg = nestynet.optimizer.LMConfig(**self.lm_cfg_kwargs)
        self.lm = nestynet.optimizer.Predictive_LM_Optimizer(
            self.params,
            residual_module_factories=[seg_factory],
            cfg=cfg
        )

    # helpers ---------------------------------------------------------
    @torch.no_grad()
    def push(self, vec):          # flat -> model
        vector_to_parameters(vec, self.params)

    def pull(self):               # model -> flat
        with torch.no_grad():
            self.pos.copy_(parameters_to_vector(self.params))

    # χ² over the training set
    def _chisq(self):
        s = 0.0
        with torch.no_grad():
            for x, y in self.train_loader:
                x = x.to(self.device).to(self.dtype)
                y = y.to(self.device).to(self.dtype)
                s += torch.sum((self.model(x) - y) ** 2).item()
        return s

    # -----------------------------------------------------------------
    def step(self, t: int):
        """One particle update; returns current loss (float)."""
        # -- local LM refinement every t_LM steps --------------------
        if self._tick % self.t_LM == 0:
            self._build_lm()                       # fresh optimiser, fresh λ
            for _ in range(self.n_LM_iter):
                loss = self.lm.step()
                if self.lm.state['halt']:
                    break
        else:
            loss = self._chisq()

        # bring .pos in sync for the swarm update
        self.pull()
        self.update_K()
        self._tick += 1
        return loss


class Swarm:
    """
    Generic PSO driver.  The particle_factory *must* return objects that expose
    the attributes .pos, .vel, .best_pos, .best_loss and implement .push(vec)
    and .step(t) -> float.
    """
    def __init__(self, particle_factory, n,
                 omega=.7, c1=1.4, c2=1.4, freeze_elite=True,
                 prune_quantile=None, prune_interval=50,
                 respawn_mode='clone_gauss', sigma=0.1):
        self.p = [particle_factory() for _ in range(n)]
        self.omega, self.c1, self.c2 = omega, c1, c2
        self.g_best_particle = None
        self.freeze_elite   = freeze_elite

        self.g_best_pos  = None
        self.g_best_loss = math.inf

        # pruning ---------------------------------------------------
        self.prune_q   = prune_quantile      # None => disabled
        self.prune_int = prune_interval
        self.respawn_mode = respawn_mode
        self.sigma     = sigma

    # -----------------------------------------------------------------

    def _maybe_prune(self, t: int):
        if self.prune_q is None or t % self.prune_int:
            return                       # pruning disabled or not this step

        elite = self.g_best_particle
        # 1. gather current *best* losses
        losses = torch.tensor([q.best_loss for q in self.p])
        thresh = torch.quantile(losses, 1.0 - self.prune_q).item()

        for q in self.p:
            if q is elite:
                continue                 # never prune the elite
            if q.best_loss > thresh:
                self._respawn(q, elite)

    def _respawn(self, particle, elite):
        """Replace `particle` in-place according to respawn_mode."""
        if self.respawn_mode == 'random':
            # pure random re-initialisation
            with torch.no_grad():
                particle.pos.uniform_(-1, 1)
                particle.vel.zero_()
        elif self.respawn_mode == 'inherit_best':
            # deterministic clone of the current global best
            particle.pos.copy_(elite.pos)
            particle.vel.zero_()
        else:   # 'clone_gauss'  (default)
            noise = torch.randn_like(elite.pos) * self.sigma * elite.pos.abs().mean()
            particle.pos.copy_(elite.pos + noise)
            particle.vel.zero_()

        # sync the model & bookkeeping
        particle.push(particle.pos)
        particle.best_pos  = particle.pos.clone()
        particle.best_loss = math.inf          # will be re-evaluated next step
        particle.update_K()


    def step(self, t: int):
        # ask every particle to act independently
        for q in self.p:
            res = q.step(t)
            # allow both signatures: float  OR  (train, val)
            if isinstance(res, tuple):
                loss, loss_val = res
            else:
                loss, _loss_val = res, None

            # personal best
            if loss < q.best_loss:
                q.best_loss, q.best_pos = loss, q.pos.clone()

            # global best
            if loss < self.g_best_loss:
                self.g_best_loss, self.g_best_pos = loss, q.pos.clone()
                self.g_best_particle = q

        # ---------- 1. align every particle to reference ordering ----------
        elite = self.g_best_particle
        if elite is not None:
            ref_K = self.g_best_particle.K
            for q in self.p:
                if q is elite:                  # skip the elite
                    continue
                new_pos, new_vel, new_best, perm = hungarian_sorter(
                    q, ref_K, return_perm=True)

                # any segment that changed slot loses its momentum
                moved = perm != torch.arange(len(perm), device=perm.device)
                for idx, m in enumerate(moved):
                    if m:
                        s, e = q.seg_slices[idx]
                        new_vel[s:e].zero_()

                q.pos, q.vel, q.best_pos = new_pos, new_vel, new_best

        # ---------- 2. PSO velocity / position update ----------------------
        for q in self.p:
            if self.freeze_elite and q is elite:
                continue                        # keep it untouched
            r1, r2 = torch.rand_like(q.pos), torch.rand_like(q.pos)
            cognitive = self.c1 * r1 * (q.best_pos - q.pos)
            social    = self.c2 * r2 * (self.g_best_pos - q.pos)
            q.vel = self.omega * q.vel + cognitive + social
            q.pos = q.pos + q.vel
            q.push(q.pos)

        # ---------- 3. optional pruning ------------------------------------
        self._maybe_prune(t)

        return self.g_best_loss, None
