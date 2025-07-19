import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch, math, random, itertools
from torch.utils.data import DataLoader, TensorDataset
from functools import partial
import nestynet

from nestynet.default_setup import dtype, np_dtype, initialize_environment
prng_global = initialize_environment(seed=42)

torch.set_default_dtype(torch.float64)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- synthetic data -------------------------------------------------
G=M=a=b=1.
def phi(R,z): return -(G*M)/torch.sqrt(R**2 + (a + torch.sqrt(z**2 + b**2))**2)

Ntrain = Nval = 2_000
def sample(N):
    R = torch.empty(N, dtype=dtype).uniform_(0.,2.)           # cylindrical radius
    z = torch.empty(N, dtype=dtype).uniform_(-1.,1.)
    return torch.stack((R,z),1)
x_train,x_val = sample(Ntrain), sample(Nval)
y_train,y_val = phi(x_train[:,0],x_train[:,1]).unsqueeze(1), phi(x_val[:,0],x_val[:,1]).unsqueeze(1)

batch=Ntrain
dl_train=DataLoader(TensorDataset(x_train,y_train),batch_size=batch,shuffle=True,drop_last=True)
dl_val  =DataLoader(TensorDataset(x_val,y_val),    batch_size=batch,shuffle=False,drop_last=False)

# --- three segmented models -------------------------------------------
Nx, N1, N2, Nout = 2, 4, 4, 1
seg1 = seg2 = seg3 = 3          # segments per stage

model0   = nestynet.nets.NestyNet_Model('G_Model', N1,   Nx, seg1, 0.1, torch.float64, device).to(device)
model1   = nestynet.nets.NestyNet_Model('G_Model', N2,   N1, seg1, 0.1, torch.float64, device).to(device)
model2   = nestynet.nets.NestyNet_Model('G_Model', Nout, N2, seg2, 0.1, torch.float64, device).to(device)

adapt0   = nestynet.adaptors.SegmentedAdaptor(model0,   segments=torch.arange(seg1))
adapt1   = nestynet.adaptors.SegmentedAdaptor(model1,   segments=torch.arange(seg1))
adapt2   = nestynet.adaptors.SegmentedAdaptor(model2,   segments=torch.arange(seg1))

model = nestynet.adaptors.SequentialAdaptor(*[adapt0, adapt1, adapt2])

# --- residual-module factories --------------------------------------
def factory(loader):
    def fac(_):
        return nestynet.optimizer.ResidualsModule([model], loader, device)
    return fac

res_train = [factory(dl_train)]
res_val   = [factory(dl_val)]

# --- LM optimiser ----------------------------------------------------
cfg   = nestynet.optimizer.LMConfig(verbose=False) #, LM_strategy='explicit')
params = list(model.parameters())
opt    = nestynet.optimizer.Predictive_LM_Optimizer(params, res_train, cfg=cfg,
                residual_module_factories_val=res_val)

# --- training loop ---------------------------------------------------
for epoch in range(500):
    loss, loss_val = opt.step()
    if opt.state['halt']: break