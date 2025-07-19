import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import math, torch
import nestynet
from typing import Optional, Sequence
from nestynet.adaptors import AutogradAdaptor      # ← reuse its JVP/VJP machinery
from nestynet.optimizer.registry import provider_offset


# train_poisson_lm.py
from nestynet.optimizer   import Predictive_LM_Optimizer, LMConfig

dtype   = torch.float64
device  = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.set_default_dtype(dtype)


class PoissonPDEAdaptor(AutogradAdaptor):
    def __init__(self, model, n_collocation=1024, dtype=torch.float64):
        super().__init__(model)
        self.n_collocation = int(n_collocation)
        self.dtype = dtype
        self.x_coll = None

    # ---------- epoch hook -------------------------------------------------
    def prepare_epoch(self, epoch: int, *, device: torch.device):
        self.x_coll = torch.rand(self.n_collocation, 1,
                                 device=device, dtype=self.dtype,
                                 requires_grad=True)

    # ---------- cache ------------------------------------------------------
    def build_cache(self, _data_unused=None, **kw):
        if self.x_coll is None:
            raise RuntimeError("call prepare_epoch() first")

        x = self.x_coll
        # just placeholders so the dict has the expected keys
        dummy_y = torch.zeros_like(x)

        # residual
        with torch.set_grad_enabled(True):
            u   = self.model(x)
            du  = torch.autograd.grad(u, x, torch.ones_like(u),
                                       create_graph=True, retain_graph=True)[0]
            d2u = torch.autograd.grad(du, x, torch.ones_like(du),
                                       create_graph=True, retain_graph=True)[0]
            r   = d2u + torch.sin(math.pi * x)

        Ptot = sum(p.numel() for p in self.model.parameters())
        return dict(x=x, y=dummy_y, r=r, S=1, Pseg=Ptot, O=1, SegmentedModel=False)

    # ---------- residual vector -------------------------------------------
    def residuals(self, cache, _data_unused=None, track_grad=False):
        r = cache["r"]
        return r if track_grad else r.detach()

    # -----------------------------------------------------------------------
    # Helper: residual_flat(params_dict) that *never* calls autograd.grad
    # -----------------------------------------------------------------------
    def _residual_flat(self, params_dict, buffers, x):
        # scalar forward pass ------------------------------------------------
        def u_scalar(x_scalar):
            # x_scalar is (,) , need (1,1) for the network
            return torch.func.functional_call(
                       self.model,
                       (params_dict, buffers),
                       (x_scalar.unsqueeze(0).unsqueeze(0),)
                   ).squeeze()                     # → scalar

        # 1st and 2nd spatial derivatives, vectorised over the batch ---------
        du_dx   = torch.vmap(torch.func.grad(u_scalar))(x.squeeze(-1))            # (B,)
        d2u_dx2 = torch.vmap(torch.func.grad(torch.func.grad(u_scalar)))(x.squeeze(-1))      # (B,)

        r = d2u_dx2 + torch.sin(math.pi * x.squeeze(-1))         # (B,)
        return r.reshape(-1)                                     # flat (B,)

    # -----------------------------------------------------------------------
    # Jᵀ·w  (vector-Jacobian product wrt θ)
    # -----------------------------------------------------------------------
    def autograd_vjp(self, cache, w, out_dim=None, **kw):
        x       = cache["x"]
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}

        def res_flat(params_dict):
            return self._residual_flat(params_dict, buffers, x)

        params_dict = {k: p.detach() for k, p in self.model.named_parameters()}
        _, vjp_fn   = torch.func.vjp(res_flat, params_dict)
        grad_tree   = vjp_fn(w.reshape(-1))[0]          # dict of parameter grads
        return self._tree_to_vec(
                   [grad_tree[k] for k, _ in self.model.named_parameters()]
               ).unsqueeze(0)                           # shape (1, P)

    # -----------------------------------------------------------------------
    # J·v  (Jacobian-vector product wrt θ)
    # -----------------------------------------------------------------------
    def autograd_jvp(self, cache, v, out_dim=None, **kw):
        x       = cache["x"]
        buffers = {k: b.detach() for k, b in self.model.named_buffers()}

        params_dict  = {k: p.detach() for k, p in self.model.named_parameters()}
        vec_as_tree  = self._vec_to_tree(v.flatten(), self._param_tup)
        tangent_dict = {k: t for (k, _), t in zip(self.model.named_parameters(),
                                                  vec_as_tree)}

        def res_flat(params_dict):
            return self._residual_flat(params_dict, buffers, x)

        _, jvp_out = torch.func.jvp(res_flat, (params_dict,), (tangent_dict,))
        return jvp_out                                    # already flat (R,)

    # ---------- small helper so optimiser finds parameters ---------------
    def blocks(self, *a, **k):
        offset = provider_offset[id(self)]
        g = torch.arange(self.num_parameters(),
                         device=next(self.model.parameters()).device)
        yield dict(segments=None,
                   global_map  = offset + g,
                   analytic_map= offset + g,
                   dimension_map=None)



class PoissonNet(torch.nn.Module):
    def __init__(self, hidden: int = 32, dtype=torch.float64):
        super().__init__()
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(1, hidden, dtype=dtype),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden, 1, dtype=dtype)
        )
    def forward(self, x):         # x shape (B,1)
        nn_out = self.mlp(x)
        return x*(1.0 - x)*nn_out  # enforces u(0)=u(1)=0
    

# ---------- register one provider ----------------------------------
model  = PoissonNet(dtype=dtype).to(device)
pde_pr = PoissonPDEAdaptor(model, n_collocation=2048, dtype=dtype).to(device)

# registry entry needed by optimiser’s bookkeeping
provider_offset[id(pde_pr)] = 0        # first (and only) provider ⇒ offset 0

def poisson_factory(optim):
    provider = PoissonPDEAdaptor(model, n_collocation=2048, dtype=dtype).to(device)
    return nestynet.optimizer.ResidualsModule(
               providers=[provider],
               dataloader=None,
               device=device,
           )

params = list(model.parameters())
cfg = LMConfig(verbose=True)
optim = Predictive_LM_Optimizer(params, [poisson_factory], cfg=cfg)

# ---------- train ---------------------------------------------------
for epoch in range(1000):
    loss, _ = optim.step()             # analytic ⇒ loss_val is None
    if epoch % 50 == 0:
        print(f"{epoch:5d}  χ² = {loss:.3e}")
    if optim.state['halt']:
        break
