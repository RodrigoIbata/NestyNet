import torch
from nestynet.optimizer.registry import provider_offset
from nestynet.adaptors.param_order import ostp_to_tsop, tsop_to_ostp

def _refresh_NestyNet_params(pr, p_vec):
    """
    Walk the adaptor tree `pr` and push the appropriate slice of the *global*
    parameter vector `p_vec` back into each leaf Segmented_Base_Model.

    Ordering rules
    --------------
    * Providers registered directly with the LM driver already use TSOP order - no
      transformation is needed.

    * Providers that the LM driver registered *via* SequentialAdaptor were
      stored in output-major (OM) order; convert them to TSOP before the call to
      base_model.update_model_parameters().
    """
    # ---------------------------------------------------------------- leaves
    if (hasattr(pr, "base_model") and 
        hasattr(pr.base_model, "update_model_parameters")):

        off = provider_offset.get(id(pr))          # where this provider starts
        if off is None:                            # not part of the fit
            return

        bm   = pr.base_model
        n   = pr.num_parameters()
        slc = p_vec[off: off + n]                  # flat slice for *this* provider

        if getattr(pr, "_registered_output_major", False):
            #  OSTP -> TSOP so that Segmented_Base_Model understands it
            slc = ostp_to_tsop(slc, bm)

        bm.update_model_parameters(slc)

        # make every parameter visible to .get_parameters()
        bm.set_fitting_parameters(None, None, None, None)
        return

    # ---------------------------------------------------------------- nodes
    if hasattr(pr, "_stages"):                     # SequentialAdaptor
        for st in pr._stages:
            _refresh_NestyNet_params(st, p_vec)

    elif hasattr(pr, "up") and hasattr(pr, "down"):  # DualAdaptor
        _refresh_NestyNet_params(pr.up,   p_vec)
        _refresh_NestyNet_params(pr.down, p_vec)

    elif hasattr(pr, "leaf"):                     # CompositeSegmentedAdaptor
        for lf in pr.leaf:
            _refresh_NestyNet_params(lf, p_vec)

    # Other adaptor types (AutogradAdaptor, etc.) that do not own a
    # Segmented_Base_Model are leaves with nothing further to recurse into.


#  Inverse of _refresh_NestyNet_params:  provider -> global vector
# ---------------------------------------------------------------------
#  provider → global vector  (now truly flattening every tensor)
# ---------------------------------------------------------------------
from nestynet.adaptors.param_order import tsop_to_ostp

def _collect_NestyNet_params(pr, p_vec_out: torch.Tensor) -> None:
    if not (hasattr(pr, "base_model") and hasattr(pr.base_model, "get_parameters")):
        # recurse through composite adaptors
        if hasattr(pr, "_stages"):                 # SequentialAdaptor
            for st in pr._stages:
                _collect_NestyNet_params(st, p_vec_out)
        elif hasattr(pr, "up") and hasattr(pr, "down"):  # DualAdaptor
            _collect_NestyNet_params(pr.up,   p_vec_out)
            _collect_NestyNet_params(pr.down, p_vec_out)
        return

    # ------------------------- leaf adaptor --------------------------
    off = provider_offset.get(id(pr))
    if off is None:
        return

    bm = pr.base_model

    # flatten *all* parameter tensors in TSOP order
    a,b,c,k = bm.get_parameters()
    flat_tsop = torch.cat([t.view(-1) for t in (a+b+c+k)])   # every list item is a tensor

    # convert to OSTP if this provider was registered output-major
    if getattr(pr, "_registered_output_major", False):
        flat_ostp = tsop_to_ostp(flat_tsop, bm)
    else:
        flat_ostp = flat_tsop

    p_vec_out[off : off + flat_ostp.numel()] = flat_ostp
