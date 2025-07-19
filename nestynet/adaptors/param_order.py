import torch

def ostp_to_tsop(vec_ostp: torch.Tensor, bm) -> torch.Tensor:
    """Re-order a parameter vector from OSTP to the canonical TSOP that
    Segmented_Base_Model.update_model_parameters() expects."""
    idx = bm.all_global_map
    inv_idx = torch.argsort(idx)
    tsop = vec_ostp[inv_idx]
    return tsop

def tsop_to_ostp(vec_tsop: torch.Tensor, bm) -> torch.Tensor:
    """Re-order a parameter vector from canonical TSOP to OSTP.
    """
    idx = bm.all_global_map
    ostp = vec_tsop[idx]
    return ostp
