import numpy as np, torch

dtype = torch.float64
np_dtype = np.float64

global_seed = 42

np.random.seed(global_seed)
torch.manual_seed(global_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(global_seed)
    torch.cuda.manual_seed_all(global_seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

prng_global = np.random.default_rng(global_seed)

def initialize_environment(seed=None):
    seed = seed or global_seed
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return np.random.default_rng(seed)
