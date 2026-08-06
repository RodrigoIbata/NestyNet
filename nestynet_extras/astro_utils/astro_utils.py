# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import numpy as np
import torch


class AstroConstants:
    """Class containing astrophysical constants and unit conversions."""

    def __init__(self, dtype=torch.float64):
        # Time units
        self.yr_unit = 31.5576e6          # in s
        self.Gyr_unit = self.yr_unit * 1.0e9   # in s

        # Distance units
        self.AU_unit = 149.597870700e6    # in km
        self.kpc_unit = 3.0857e16         # in km

        # Velocity units
        self.vel_unit = self.kpc_unit/self.Gyr_unit  # i.e. 1 vel_unit=0.97803 km/s
        self.PM_unit = self.AU_unit/self.yr_unit     # in km/s (=4.74047)
        self.PM_conv_masyr_radGyr = 0.20626

        # Coordinate system parameters
        self.xr_G = 192.85948402*torch.pi/180.0  # Poleski's 2013 alpha_G  NGP in equatorial coordinates
        self.xd_G = 27.12829637*torch.pi/180.0   # his delta_G
        self.sin_xd_G = np.sin(self.xd_G)
        self.cos_xd_G = np.cos(self.xd_G)

        # North pole in Galactic coordinates
        self.xl_NP = 122.93193212*torch.pi/180.0
        self.xb_NP = 27.12835496*torch.pi/180.0
        self.sin_xb_NP = np.sin(self.xb_NP)
        self.cos_xb_NP = np.cos(self.xb_NP)

        # Coordinate conversion matrix
        self.RMAT_EqGal = torch.tensor([
            [-0.054875539726, -0.873437108010, -0.483834985808],
            [0.494109453312, -0.444829589425, 0.746982251810],
            [-0.867666135858, -0.198076386122, 0.455983795705]
        ], dtype=dtype)  # for use in Equatorial to Galactic coordinate conversion

        # Solar motion parameters
        self.vSun_pec = torch.tensor([11.1, 7.2, 7.25], dtype=dtype)  # Schoenrich et al (2010) for U,W; V from Bovy (2020)
        self.vc_Sun = torch.tensor([0.0, 243.0, 0.0], dtype=dtype)   # +/- 8 km/s  Bovy (2020)
        self.Rsun = 8.224  # +/- 8 km/s      Bovy (2020)
        self.zsun = 0.000  # 2.8 pc Widmark et al. (2021), rounded down to zero for mu_l and mu_b to be simple in R and z
        self.vSun = self.vc_Sun + self.vSun_pec

    def scale_units(self, pos_scale, vel_scale):
        self.Rsun = self.Rsun / pos_scale
        self.zsun = self.zsun / pos_scale
        self.vc_Sun = self.vc_Sun / vel_scale
        self.vSun_pec = self.vSun_pec / vel_scale
        self.vSun = self.vSun / vel_scale

def convert_input2xv(SetOfStars, Rsun, zsun):
    # Convert star parameters from observational to Galactocentric coordinates.

    dis = SetOfStars[..., 0:1]
    xl = SetOfStars[..., 1:2]
    xb = SetOfStars[..., 2:3]
    vr = SetOfStars[..., 3:4]
    ldot_CB_vcorr = SetOfStars[..., 4:5]
    bdot_vcorr = SetOfStars[..., 5:6]

    cos_xl = torch.cos(xl)
    sin_xl = torch.sin(xl)
    cos_xb = torch.cos(xb)
    sin_xb = torch.sin(xb)

    rvec = torch.cat((cos_xl*cos_xb, sin_xl*cos_xb, sin_xb), axis=-1)
    lvec = torch.cat((-sin_xl, cos_xl, torch.zeros_like(cos_xl)), axis=-1)
    bvec = torch.cat((-cos_xl*sin_xb, -sin_xl*sin_xb, cos_xb), axis=-1)
    rlbRMAT = torch.stack([rvec, lvec, bvec], dim=-1)

    vl = ldot_CB_vcorr * dis
    vb = bdot_vcorr * dis
    vec_vcorr = torch.cat([vr, vl, vb], dim=-1)

    x = dis*rlbRMAT[..., 0:1, 0] - Rsun      # the position vector from the GC
    y = dis*rlbRMAT[..., 1:2, 0]
    z = dis*rlbRMAT[..., 2:3, 0] + zsun

    vx = torch.einsum('...i,...i->...', vec_vcorr, rlbRMAT[..., 0, :])[..., None]
    vy = torch.einsum('...i,...i->...', vec_vcorr, rlbRMAT[..., 1, :])[..., None]
    vz = torch.einsum('...i,...i->...', vec_vcorr, rlbRMAT[..., 2, :])[..., None]

    SetOfStars_xv = torch.cat([x, y, z, vx, vy, vz], dim=-1)

    return SetOfStars_xv
