from .base import Segmented_Base_Model
from .builder import build

# side-effect imports: register concrete models
from . import g_model, p_model #, t_model, tj_model

# now it is safe to import the wrapper; it can call build()
from .nestynet import NestyNet_Model

from .g_model import G_Model
from .g_wn_model import G_WN_Model
from .g_wns_model_varpro import G_WNs_Model_varpro
from .p_model import P_Model

# import the real facade class
from .nestynet import NestyNet_Model

__all__ = [
    "NestyNet_Model",
    "Segmented_Base_Model",
    "G_Model", "G_WN_Model", "G_WNs_Model_varpro", "P_Model", #"T_Model", "tJ_Model",
]
