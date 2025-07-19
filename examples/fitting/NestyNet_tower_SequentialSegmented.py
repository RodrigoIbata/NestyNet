import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import torch, math, random, itertools
from torch.utils.data import DataLoader, TensorDataset
from functools import partial
import nestynet

from nestynet.default_setup import dtype, np_dtype, initialize_environment
prng_global = initialize_environment(seed=42)


def build_nestynet_chain(
        dims:      list[int] | tuple[int, ...],          # e.g. [Nx, N1, N2, Nout]
        num_segments:  int,
        *,
        model_name: str = "G_Model",
        model_scale: float = 0.1,
        dtype      = torch.float64,
        device     = "cpu",
) -> nestynet.adaptors.SequentialSegmentedAdaptor:
    if len(dims) < 2:
        raise ValueError("`dims` must contain at least [input_dim, output_dim].")

    segs = torch.arange(num_segments)
    adaptors = []
    for stage, (din, dout) in enumerate(zip(dims[:-1], dims[1:])):
        # --- create the network for this stage --------------------------------
        net = nestynet.nets.NestyNet_Model(
            model_name, dout, din, num_segments, model_scale, dtype, device,).to(device)

        # --- wrap it in a SegmentedAdaptor ------------------------------------
        adaptor = nestynet.adaptors.SegmentedAdaptor(net, segments=segs)
        adaptors.append(adaptor)

        print(f"Stage {stage}:  {din:>3} → {dout:<3} segments={num_segments}  params={adaptor.num_parameters()}")

    # --- finally chain everything --------------------------------------------
    return nestynet.adaptors.SequentialSegmentedAdaptor(*adaptors)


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


model = build_nestynet_chain(
    dims         = [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1],
    num_segments = 2, dtype=dtype, device=device,)

print(f"Total parameters: {model.num_parameters()}")


# --- residual-module factories --------------------------------------
def factory(loader):
    def fac(_):
        return nestynet.optimizer.ResidualsModule([model], loader, device)
    return fac

res_train = [factory(dl_train)]
res_val   = [factory(dl_val)]

# --- LM optimiser ----------------------------------------------------
cfg   = nestynet.optimizer.LMConfig(verbose=False, LM_strategy='direct_solve')
params = itertools.chain(model.parameters())
opt    = nestynet.optimizer.Predictive_LM_Optimizer(params, res_train, cfg=cfg,
                residual_module_factories_val=res_val)

# --- training loop ---------------------------------------------------
for epoch in range(5000):
    loss, loss_val = opt.step()
    if opt.state['halt']: break
