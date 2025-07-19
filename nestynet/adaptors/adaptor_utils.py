import torch
import nestynet

def _infer_device(module: torch.nn.Module, fallback: torch.device) -> torch.device:
    """Return the device of the first Parameter or `fallback` if none exist."""
    for p in module.parameters(recurse=True):
        return p.device
    return fallback

def get_detailed_dims(bm: 'nestynet.nets.Segmented_Base_Model'): # Use string hint
    """Helper to get consistent dimensional counts from the base model."""
    S = bm.num_segments
    O = bm.Nout_size
    Nx = bm.Nx_size
    W = bm.seg_width # For G_Model, this is well-defined.

    if bm.K_Hermitian: # This path is NOT taken for G_Model
        Na_ps = 1  # Params for A per (Output, Segment)
        Nb_ps = Nx # Params for B per (Output, Segment)
        NK_ps = Nx * (Nx + 1) // 2 # Params for K per (Output, Segment)
    else: # G_Model path (K_Hermitian is False)
        Na_ps = W
        Nb_ps = W
        NK_ps = W * Nx
    
    Psm_ps = Na_ps + Nb_ps + NK_ps # Total params for one (Output, Segment) pair, A+B+K

    # Total parameters for each type block in TSOP order
    total_A_params = S * O * Na_ps
    total_B_params = S * O * Nb_ps
    total_K_params = S * O * NK_ps
    P_total = total_A_params + total_B_params + total_K_params
    
    return {
        'S': S, 'O': O, 'Nx': Nx, 'W': W, 'K_H': bm.K_Hermitian,
        'Na_ps': Na_ps, 'Nb_ps': Nb_ps, 'NK_ps': NK_ps,
        'Psm_ps': Psm_ps,
        'P_total': P_total
    }

