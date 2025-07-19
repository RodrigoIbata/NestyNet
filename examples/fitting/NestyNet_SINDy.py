import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch
from torch.utils.data import DataLoader, TensorDataset
import numpy as np

# --- import the SINDy adaptor ----------
from nestynet.adaptors import AnalyticSINDy, Identity, Power   # adjust path

# ---------------------------------------------------------------------
# synthetic training data
# ---------------------------------------------------------------------
B = 1_000                       # number of samples
x = torch.linspace(-1, 1, B).unsqueeze(1)         # (B,1)
y = 1.5 * x + 0.8 * x**2                          # (B,1)

ds  = TensorDataset(x, y)
dl  = DataLoader(ds, batch_size=1_000, shuffle=False)

# ---------------------------------------------------------------------
# A trivial “upstream” LAProvider – identity map
# ---------------------------------------------------------------------
class IdentityProvider(torch.nn.Module):
    O = 1

    def forward(self, x): return x           # (B,1)

    # ------------------------------------------------------------------
    # LAProvider stubs
    # ------------------------------------------------------------------
    def build_cache(self, data, **kw):
        x, y = data
        return dict(
            f = x,           # forward value
            Pseg = 0,        # <<-- NO parameters
            S = 1, O = 1,
            x = x, y = y,
        )

    def num_parameters(self):                 # still 0
        return 0

    def analytic_jvp_from_cache(self, cache, v, out_dim=None):
        return v                              # J = 1

    def analytic_vjp_from_cache(self, cache, w, out_dim=None):
        return torch.empty(0, device=w.device)  #  ∅ gradient

    def analytic_Hessian_diag_from_cache(self, cache, out_dim_to_process=None):
        return torch.empty(0, device=cache['x'].device)

    def blocks(self,*_,**__):
        yield dict(global_map=torch.empty(0, dtype=torch.long),
                   analytic_map=torch.empty(0, dtype=torch.long),
                   dimension_map=None, weight=1.0)

# ---------------------------------------------------------------------
# Build the SINDy model
# ---------------------------------------------------------------------
upstream   = IdentityProvider()
lib_funcs  = [Identity(), Power(2)]
model      = AnalyticSINDy(upstream, lib_funcs, n_outputs=1)

# ---------------------------------------------------------------------
# Wrap in ResidualsModule for the matrix-free LM optimiser
# ---------------------------------------------------------------------
from nestynet.optimizer import LMConfig, Predictive_LM_Optimizer, ResidualsModule

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model  = model.to(device)
x, y   = x.to(device), y.to(device)

def factory(_optim):
    return ResidualsModule(
        providers  = [model],          # AnalyticSINDy is an LAProvider
        dataloader = dl,
        device     = device,
    )

cfg = LMConfig(verbose=True, LM_strategy='matfree')
lm_optimizer  = Predictive_LM_Optimizer(list(model.parameters()), [lambda _: factory(None)],
                            #   residual_module_factories_val=[lambda _: factory(None)],
                              cfg=cfg)


# region Train the model
Epochs_LM = 1000
training_losses_LM = []
validation_losses_LM = []

for epoch in range(Epochs_LM):
    loss, loss_val = lm_optimizer.step() # chisq
    training_losses_LM.append(loss)
    validation_losses_LM.append(loss_val)

    if lm_optimizer.state['halt']:
        print(f"Training halted at epoch {epoch+1}")
        break
#endregion

# ---------------------------------------------------------------------
# Show learned coefficients
# ---------------------------------------------------------------------
g_hat = model.c.detach().cpu().flatten()
print("\nlearned coefficients:", g_hat.numpy())
# expected ≈ [1.5, 0.8]
