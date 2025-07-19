import torch
import math

# Inject once; guard so re-import is harmless
if not hasattr(torch, "invsqrt2pi"):
    torch.invsqrt2pi = 1.0 / math.sqrt(2 * math.pi)
    torch.sqrt2 = math.sqrt(2.0)
