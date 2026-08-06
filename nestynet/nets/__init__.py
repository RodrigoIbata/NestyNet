# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

# side-effect imports: register concrete models
from . import (  # noqa: F401
    complex_g_model,  # noqa: F401
    g_model,
    p_model,
    radial_mixture_base,
    spherical_density_model,
    spherical_df_model,
    t_model,
    tj_model,
)
from .base import Segmented_Base_Model
from .builder import build  # noqa: F401
from .complex_g_model import Complex_G_Model
from .g_model import G_Model, G_Model_ZeroAtOrigin
from .g_wn_model import G_WN_Model
from .g_wns_model_varpro import G_WNs_Model_varpro

# now it is safe to import the wrapper; it can call build()
from .nestynet import NestyNet_Model
from .p_model import P_Model
from .p_time_model import P_Time_Model
from .radial_mixture_base import (
    EllipsoidalBump_Model,
    FlatTopBumpRadialKernel,
    GaussianRadialKernel,
    RadialGaussianP_Model,
    RadialMixtureBase,
)
from .spherical_density_model import Spherical_Density_Model
from .spherical_df_model import Spherical_DF_Model
from .t_model import T_Model
from .tj_model import tJ_Model

# import the real facade class

__all__ = [
    "NestyNet_Model",
    "Segmented_Base_Model",
    "G_Model", "G_Model_ZeroAtOrigin", "Complex_G_Model", "G_WN_Model", "G_WNs_Model_varpro", "P_Model", "RadialMixtureBase", "RadialGaussianP_Model", "EllipsoidalBump_Model", "GaussianRadialKernel", "FlatTopBumpRadialKernel", "Spherical_Density_Model", "Spherical_DF_Model", "P_Time_Model", "tJ_Model", "T_Model",
]
