# SPDX-License-Identifier: MPL-2.0
# Copyright (c) 2023-2026 Rodrigo Ibata
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.
# This Source Code Form is "Incompatible With Secondary Licenses", as defined by the Mozilla Public License, v. 2.0.

import torch


def _smooth_abs(x, eps):
    """Smooth approximation to |x|: sqrt(x^2 + eps^2).

    Differentiable everywhere, with derivative x / sqrt(x^2 + eps^2).
    """
    return torch.sqrt(x**2 + eps**2)


def _smooth_abs_deriv(x, eps):
    """Derivative of smooth abs: x / sqrt(x^2 + eps^2)."""
    return x / torch.sqrt(x**2 + eps**2)


def Isochrone_energy_from_xv(SetOfStars, M_iso, b_iso, tiny=1.0e-10, clamp_unbound: bool = False):
    """
    Energy from phase-space in the isochrone potential.
    SetOfStars: (...,6) with (x,y,z,vx,vy,vz)
    Returns E: (...,1)
    """
    x = SetOfStars[..., 0:1]
    y = SetOfStars[..., 1:2]
    z = SetOfStars[..., 2:3]
    vx = SetOfStars[..., 3:4]
    vy = SetOfStars[..., 4:5]
    vz = SetOfStars[..., 5:6]
    r2 = x**2 + y**2 + z**2
    r_soft = torch.sqrt(b_iso**2 + r2)
    pot = -M_iso / (b_iso + r_soft)
    v2 = vx**2 + vy**2 + vz**2
    E = pot + 0.5 * v2
    if clamp_unbound:
        E = torch.where(E > -tiny, E.new_full(E.shape, -tiny), E)
    return E


def Isochrone_H0_from_actions(J, M_iso, b_iso, tiny=1.0e-10, smooth_abs: float = 0.0):
    """
    Isochrone Hamiltonian in action space: E = H0(Lz, J2, J3)

    Parameters
    ----------
    J : Tensor
        Actions with shape (..., 3) containing (Lz, J2, J3).
    M_iso : float
        Mass parameter.
    b_iso : float
        Scale parameter.
    tiny : float, default 1e-10
        Small value for numerical stability.
    smooth_abs : float, default 0.0
        If > 0, use smooth approximation |Lz| ≈ sqrt(Lz^2 + smooth_abs^2).
        This removes the non-differentiable kink at Lz=0, improving LM stability.
        If 0, use exact |Lz|.

    Returns
    -------
    E : Tensor
        Energy with shape (..., 1). Negative for bound orbits.
    """
    Lz = J[..., 0:1]
    J2 = J[..., 1:2]
    J3 = J[..., 2:3]

    # L = J2 + |Lz|, with optional smooth approximation
    if smooth_abs > 0:
        L = J2 + _smooth_abs(Lz, smooth_abs)
    else:
        L = J2 + torch.abs(Lz)

    alpha = torch.sqrt(L**2 + 4.0 * M_iso * b_iso + tiny)
    denom = J3 + 0.5 * (L + alpha)
    denom = torch.clamp(denom, min=tiny)
    E = -(M_iso**2) / (2.0 * denom**2)
    return E


def Isochrone_dH0_dJ_from_actions(J, M_iso, b_iso, tiny=1.0e-10, smooth_abs: float = 0.0):
    """
    Gradient of the isochrone Hamiltonian wrt actions: dE/d(Lz, J2, J3).

    In an integrable action-angle system this equals the frequencies:
      (Omega_phi, Omega_z, Omega_r) in the (Lz, J2, J3) convention.

    Parameters
    ----------
    J : Tensor
        Actions with shape (..., 3) containing (Lz, J2, J3).
    M_iso : float
        Mass parameter.
    b_iso : float
        Scale parameter.
    tiny : float, default 1e-10
        Small value for numerical stability.
    smooth_abs : float, default 0.0
        If > 0, use smooth approximation |Lz| ≈ sqrt(Lz^2 + smooth_abs^2).
        The derivative becomes Lz / sqrt(Lz^2 + smooth_abs^2) instead of sign(Lz).
        If 0, use exact |Lz| with sign(Lz) derivative.

    Returns
    -------
    grad : Tensor
        Gradient (frequencies) with shape (..., 3).
    """
    Lz = J[..., 0:1]
    J2 = J[..., 1:2]
    J3 = J[..., 2:3]

    # L = J2 + |Lz|, with optional smooth approximation
    if smooth_abs > 0:
        L = J2 + _smooth_abs(Lz, smooth_abs)
    else:
        L = J2 + torch.abs(Lz)

    alpha = torch.sqrt(L**2 + 4.0 * M_iso * b_iso + tiny)
    denom = J3 + 0.5 * (L + alpha)
    denom = torch.clamp(denom, min=tiny)

    # E = -(M^2)/(2 denom^2) => dE/ddenom = M^2 / denom^3
    dE_ddenom = (M_iso**2) / (denom**3)

    # ddenom/dL = 0.5*(1 + L/alpha)
    ddenom_dL = 0.5 * (1.0 + L / (alpha + tiny))
    dE_dL = dE_ddenom * ddenom_dL  # equals Omega_z in your forward code

    dE_dJ3 = dE_ddenom  # equals Omega_r
    dE_dJ2 = dE_dL  # since dL/dJ2 = 1

    # dL/dLz: sign(Lz) for exact, or Lz/sqrt(Lz^2 + eps^2) for smooth
    if smooth_abs > 0:
        dL_dLz = _smooth_abs_deriv(Lz, smooth_abs)
    else:
        # sign(Lz); pick +1 at Lz=0 by convention
        dL_dLz = torch.where(Lz >= 0.0, torch.ones_like(Lz), -torch.ones_like(Lz))

    dE_dLz = dE_dL * dL_dLz  # equals Omega_phi (sign-flipped for Lz<0)

    return torch.cat([dE_dLz, dE_dJ2, dE_dJ3], dim=-1)


def Isochrone_Analytic_fun(SetOfStars,M_iso,b_iso, tiny=1.0e-10):
    # Some Convenience functions
    def replace_slice(a,b,condition):
        mask = (condition).float()
        return mask*b + (1 - mask)*a

    def replace_slice_val(a,val,condition):
        mask = (condition).float()
        return mask*val + (1 - mask)*a

    def switch_slice(a,b,switch):
        mask = switch.float()
        return mask*b + (1 - mask)*a,mask*a + (1 - mask)*b

    x=SetOfStars[...,0:1]
    y=SetOfStars[...,1:2]
    z=SetOfStars[...,2:3]
    vx=SetOfStars[...,3:4]
    vy=SetOfStars[...,4:5]
    vz=SetOfStars[...,5:6]

    r2 = x**2+y**2+z**2
    r  = torch.sqrt(r2)
    r_soft = torch.sqrt(b_iso**2+r2)
    R2 = x**2+y**2
    R  = torch.sqrt(R2)
    phi= torch.atan2(y,x)
    v2 = vx**2+vy**2+vz**2
    vR = (x*vx+y*vy)/R

    Lx = y*vz-z*vy
    Ly = z*vx-x*vz
    Lz = x*vy-y*vx

    L2 = Lx**2+Ly**2+Lz**2
    L  = torch.sqrt(L2)

    pot= -M_iso/(b_iso+r_soft)
    E  = pot+0.5*v2
    mask_unbound = (E > -tiny)
    E = replace_slice_val(E,-tiny,mask_unbound) # NOTE!!! energy of unbound orbits is fudged here to avoid numerical problems below

    J2 = L - torch.abs(Lz)
    J3 = M_iso/torch.sqrt(-2.0*E)-0.5*(L+torch.sqrt(L2+4*M_iso*b_iso))
    J3 = replace_slice_val(J3,tiny,torch.isnan(J3))


    #Frequencies
    Omegar= (-2.0*E)**1.5/M_iso
    Omegar=replace_slice_val(Omegar,0.0,torch.isnan(Omegar))
    Omegaz= 0.5*(1.0+L/torch.sqrt(L2+4.0*M_iso*b_iso))*Omegar
    Omegap= Omegaz.clone()

    indx= (Lz < 0.0)
    Omegap = replace_slice(Omegap,-Omegap,indx)

    #Angles
    c  = -M_iso/2.0/E-b_iso
    e  = torch.sqrt( 1.0 - L2/M_iso/c*(1.0+b_iso/c) )

    if b_iso == 0.0:
        coseta = 1.0/e*(1.0-torch.sqrt(r2)/c)
    else:
        s= 1.0+torch.sqrt(1.0+r2/b_iso**2)
        coseta= 1.0/e*(1.0-b_iso/c*(s-2.0))

    coseta = torch.clamp(coseta, min=-1.0,max=1.0)
    eta= torch.acos(coseta)
    costheta= z/r
    sintheta= R/r
    vrindx= ((vR*sintheta+vz*costheta) < 0.0)
    eta = replace_slice(eta,2.0*torch.pi-eta,vrindx)
    angler= eta-e*c/(c+b_iso)*torch.sin(eta)
    tan11= torch.atan(torch.sqrt((1.0+e)/(1.0-e))*torch.tan(0.5*eta))
    tan12= torch.atan(torch.sqrt((1.0+e+2.0*b_iso/c)/(1.0-e+2.0*b_iso/c))*torch.tan(0.5*eta))

    vzindx= ((-vz*sintheta+vR*costheta) > 0.0)

    tan11 = replace_slice(tan11,tan11+torch.pi,tan11 < 0.0)
    tan12 = replace_slice(tan12,tan12+torch.pi,tan12 < 0.0)

    pindx1= (Lz/L >  1.0)
    pindx2= (Lz/L < -1.0)
    Lz_clamped = Lz.clone()
    Lz_clamped = replace_slice(Lz_clamped, L,pindx1)
    Lz_clamped = replace_slice(Lz_clamped,-L,pindx2)

    sini= torch.sqrt(L2-Lz_clamped**2)/L
    tani= torch.sqrt(L2-Lz_clamped**2)/Lz_clamped
    sinpsi= costheta/sini

    pindx1= (sinpsi > 1.0)*torch.isfinite(sinpsi)
    sinpsi = replace_slice_val(sinpsi,1.0,pindx1)
    pindx2= (sinpsi < -1.0)*torch.isfinite(sinpsi)
    sinpsi = replace_slice_val(sinpsi,-1.0,pindx2)

    psi= torch.asin(sinpsi)
    psi = replace_slice(psi,torch.pi-psi,vzindx)

    # For non-inclined orbits, set Omega=0 by convention
    psi = replace_slice(psi,phi,~torch.isfinite(psi))
    psi= psi % (2.0*torch.pi)
    anglez= psi+Omegaz/Omegar*angler-tan11-1.0/torch.sqrt(1.0+4*M_iso*b_iso/L2)*tan12
    sinu= z/R/tani

    pindx3= (sinu > 1.0)*torch.isfinite(sinu)
    sinu = replace_slice_val(sinu,1.0,pindx3)
    pindx4= (sinu < -1.0)*torch.isfinite(sinu)
    sinu = replace_slice_val(sinu,-1.0,pindx4)

    u= torch.asin(sinu)
    u = replace_slice(u,torch.pi-u,vzindx)

    # For non-inclined orbits, set Omega=0 by convention
    u = replace_slice(u,phi,~torch.isfinite(u))
    Omega = phi-u
    anglep= Omega.clone()

    anglep = replace_slice(anglep,anglep-anglez,indx)
    anglep = replace_slice(anglep,anglep+anglez,~indx)

    indxp = torch.isnan(anglep)
    indxz = torch.isnan(anglez)
    indxr = torch.isnan(angler)

    Anglep= anglep % (2*torch.pi)
    Anglez= anglez % (2*torch.pi)
    Angler= angler % (2*torch.pi)

    Anglep = replace_slice_val(Anglep,0.0,indxp)
    Anglez = replace_slice_val(Anglez,0.0,indxz)
    Angler = replace_slice_val(Angler,0.0,indxr)

    acc_fac = M_iso/( r_soft * (b_iso+r_soft)**2 )
    ax = -x*acc_fac
    ay = -y*acc_fac
    az = -z*acc_fac

    return (torch.cat([Anglep,Anglez,Angler,Lz,J2,J3],dim=-1),
            torch.cat([Omegap,Omegaz,Omegar],dim=-1),
            torch.cat([ax,ay,az],dim=-1) )

def Isochrone_Analytic_fun_xJ_to_tv(SetOfStars, M_iso, b_iso,
    inbound=False,       # if True, flip radial angle to "inward" branch
    crossingUp=False,    # if True, flip 'vertical crossing' angles
    tiny=1.0e-10):
    """
    Invert (x,y,z, Lz,J2,J3) -> (Anglep, Anglez, Angler, vx, vy, vz)
    for the isochrone potential.  Matches the sign/branch logic in
    Isochrone_Analytic_fun as closely as possible.
    """

    x, y, z, Lz, J2, J3 = SetOfStars[...,0:1], SetOfStars[...,1:2], SetOfStars[...,2:3], SetOfStars[...,3:4], SetOfStars[...,4:5], SetOfStars[...,5:6]

    # 1) Basic geometry
    r2   = x**2 + y**2 + z**2
    r    = torch.sqrt(r2 + tiny)
    R2   = x**2 + y**2
    R    = torch.sqrt(R2 + tiny)
    phi  = torch.atan2(y, x) % (2.0*torch.pi)
    costheta = z / (r + tiny)
    sintheta = R / (r + tiny)

    # 2) Reconstruct total L, energy
    #    Lz, J2 => L = J2 + |Lz|
    L = J2 + torch.abs(Lz)
    # alpha = sqrt(L^2 + 4 M_iso b_iso)
    alpha = torch.sqrt(L**2 + 4.0*M_iso*b_iso + tiny)

    # from forward code:   J3 = M_iso / sqrt(-2E) - 0.5*( L + alpha )
    # => M_iso / sqrt(-2E) = J3 + 0.5*(L + alpha)
    # => E = - M_iso^2 / [ 2 * (J3 + 0.5*(L + alpha))^2 ]
    denom = J3 + 0.5*(L + alpha)
    denom = torch.clamp(denom, min=tiny)
    E = - (M_iso**2) / (2.0 * denom**2)

    # 3) Orbit shape parameters c, e
    # c = - M_iso/(2E) - b_iso
    # e = sqrt(1 - (L^2/(M_iso*c))*(1 + b_iso/c))
    # clamp to avoid negative radicands
    c = (M_iso / (-2.0*E + tiny)) - b_iso
    c = torch.clamp(c, min=tiny)

    tmp = 1.0 - (L**2 / (M_iso*c + tiny))*(1.0 + b_iso/(c + tiny))
    tmp = torch.clamp(tmp, min=0.0)
    e   = torch.sqrt(tmp)

    # 4) Reconstruct the radial angle "eta"
    #    forward code does:
    #      if b_iso=0: cos(eta) = (1 - r/c)/ e
    #      else: s = 1 + sqrt(1 + r^2/b_iso^2), cos(eta)=1/e*(1 - (b_iso/c)*(s-2))
    if b_iso == 0.0:
        coseta = (1.0 - r/(c+tiny)) / (e+tiny)
    else:
        s = 1.0 + torch.sqrt(1.0 + r2/(b_iso**2) + tiny)
        coseta = (1.0 - (b_iso/(c+tiny))*(s - 2.0)) / (e+tiny)

    coseta = torch.clamp(coseta, -1.0, 1.0)
    eta    = torch.acos(coseta)

    # The forward transform flips eta -> (2π - eta) if (vR*sinθ + vz*cosθ) < 0
    # We do not yet know (vR, vz), so we interpret 'inbound=True' to mean "flip eta"
    if inbound:
        eta = 2.0*torch.pi - eta

    # radial angle:  angler = eta - ( e*c/(c+b_iso ))* sin(eta)
    angler = eta - (e*c/(c + b_iso + tiny))*torch.sin(eta)
    angler = angler % (2.0*torch.pi)

    # 5) The forward code uses:
    #    tan11 = atan( sqrt((1+e)/(1-e))* tan(0.5*eta))
    #    tan12 = atan( sqrt((1+ e + 2b_iso/c)/(1- e + 2b_iso/c))* tan(0.5*eta))
    # Then if either is <0 => add π, so angles are in [0, π].
    t11 = torch.sqrt((1.0+e)/(1.0-e+tiny)) * torch.tan(0.5*eta + tiny)
    t12 = torch.sqrt(( (1.0+e)+(2.0*b_iso/(c+tiny)) ) /
                     ( (1.0-e)+(2.0*b_iso/(c+tiny)) + tiny )) * torch.tan(0.5*eta + tiny)
    tan11 = torch.atan(t11)
    tan12 = torch.atan(t12)
    # fix negative
    mask11 = (tan11 < 0.0)
    mask12 = (tan12 < 0.0)
    tan11[mask11] += torch.pi
    tan12[mask12] += torch.pi

    # 6) Reconstruct inclination geometry
    #    forward code: Lz is clamped to +/-L if out of range, then define:
    #         sini = sqrt(L^2 - Lz^2)/L, sinpsi = costheta / sini
    #         psi = asin(sinpsi), etc., then "psi = pi - psi" if (-vz sinθ + vR cosθ)>0
    # We do the same, but we do not yet have (vR,vz).  We'll interpret crossingUp=True
    # to do the same flip that forward code did if that expression was >0.

    # clamp Lz in range
    Lz_clamped = Lz.clone()
    Lz_clamped = torch.where(Lz_clamped >  L, L*torch.ones_like(Lz_clamped), Lz_clamped)
    Lz_clamped = torch.where(Lz_clamped < -L, -L*torch.ones_like(Lz_clamped), Lz_clamped)

    L2 = L**2
    tmp_sini2 = torch.clamp(L2 - Lz_clamped**2, min=0.0)
    sini = torch.sqrt(tmp_sini2)/(L + tiny)
    # sinpsi = costheta/sini
    sinpsi = costheta / (sini + tiny)
    sinpsi = torch.clamp(sinpsi, -1.0, 1.0)
    psi = torch.asin(sinpsi)

    # forward code flips psi->π-psi if crossing the plane "the other way":
    if crossingUp:
        psi = torch.pi - psi

    # 7) Frequencies from forward code, used in anglez:
    #    Omegar= (-2E)^(3/2) / M_iso
    #    Omegaz= 0.5*(1 + L/sqrt(L^2+4M_iso b_iso)) * Omegar
    #    Omegap= Omegaz; if Lz<0 => Omegap= -Omegap
    minus2E = -2.0*E
    minus2E = torch.clamp(minus2E, min=0.0)
    Omegar = (minus2E**1.5)/(M_iso + tiny)  # handle E close to 0
    denomL  = torch.sqrt(L2 + 4.0*M_iso*b_iso + tiny)
    Omegaz  = 0.5*(1.0 + L/ (denomL + tiny)) * Omegar
    Omegap  = Omegaz.clone()
    negmask = (Lz < 0.0)
    Omegap[negmask] = -Omegap[negmask]

    # 8) Put it all together for anglez
    #    forward code does:
    #      anglez= psi + (Omegaz/Omegar)*angler - tan11 - 1/sqrt(1+4M_iso b_iso/L^2)*tan12
    ratio   = Omegaz/(Omegar + tiny)
    ratio2  = 1.0 / torch.sqrt(1.0 + 4.0*M_iso*b_iso/(L2 + tiny) + tiny)
    anglez = psi + ratio*angler - tan11 - ratio2*tan12

    anglez = anglez % (2.0*torch.pi)

    # 9) Reconstruct the “u” angle (used in forward code to define anglep)
    #    forward code: sinu= z/(R*tani), u=asin(sinu), then if crossingUp => u= π-u
    #    but we need 'tani = sqrt(L^2 - Lz^2)/Lz' or something. Actually the code does:
    #       tani= sqrt(L^2 - Lz^2)/ Lz_clamped
    #       sinu= (z/R)/tani
    tani = (torch.sqrt(tmp_sini2) + tiny) / (Lz_clamped + tiny)
    sinu = (z/(R + tiny)) / (tani + tiny)
    sinu = torch.clamp(sinu, -1.0, 1.0)
    u = torch.asin(sinu)
    if crossingUp:
        u = torch.pi - u

    #  Angle p = phi - u
    Omega = phi - u
    # in forward code, anglep = Omega, then anglep is adjusted by +/- anglez depending on sign(Lz)
    #   anglep = replace_slice(anglep, anglep-anglez, indx) where indx= (Lz<0)
    #   else anglep= anglep+ anglez
    anglep = Omega.clone()
    negLzmask = (Lz < 0)
    # if Lz<0 => anglep -= anglez
    anglep[negLzmask] -= anglez[negLzmask]
    # if Lz>0 => anglep += anglez
    posLzmask = ~negLzmask
    anglep[posLzmask] += anglez[posLzmask]

    anglep = anglep % (2.0*torch.pi)

    # 10) Final angle outputs: (Anglep, Anglez, Angler)
    #     forward code clamps NaNs => 0.0, etc.
    def safe_angle(a):
        return torch.where(torch.isnan(a), torch.zeros_like(a), a) % (2.0*torch.pi)

    Anglep = safe_angle(anglep)
    Anglez = safe_angle(anglez)
    Angler = safe_angle(angler)

    # --------------------------------------------------
    # Now for the velocities.
    # We know E = 0.5 v^2 + pot(r), so 0.5 v^2 = E - pot(r).
    # pot(r) = - M_iso / (b_iso + sqrt(b_iso^2 + r^2))
    # => v^2 = 2 [E - pot(r)]
    # Also L = |r x v| = r * v_perp in plane (if we choose the axis properly).
    # But there is a tilt/inclination that sets the vertical part of velocity.
    #   vR   = sign(...) * ...
    #   vphi = Lz / R
    #   etc., or we can do the full L^2 decomposition.

    # 1) total speed from kinetic energy
    r_soft = torch.sqrt(b_iso**2 + r2)
    pot    = -M_iso / (b_iso + r_soft + tiny)
    KE     = E - pot
    KE     = torch.clamp(KE, min=0.0)
    v_tot  = torch.sqrt(2.0*KE + tiny)

    # 2) break velocity into radial vs. tangential
    #    from the forward code, L^2 = r^2 v^2 - r^2 v_r^2 => v_r^2 = v^2 - (L^2 / r^2).
    #    We'll set the radial sign based on inbound/outbound.
    v_perp_sq = L2 / (r2 + tiny)
    v_r_sq    = v_tot**2 - v_perp_sq
    v_r_sq    = torch.clamp(v_r_sq, min=0.0)
    v_r_mag   = torch.sqrt(v_r_sq + tiny)
    v_r = v_r_mag * ( -1.0 if inbound else 1.0 )  # negative if inbound

    # 3) Now distribute the “vertical” part.  We also want Lz = x vy - y vx, etc.
    #    In full 3D, L^2 = Lz^2 + Lx^2 + Ly^2.  Because we know Lz, we can fix vφ in the plane
    #    so that R * vφ = Lz.  Then the rest of the perpendicular velocity must go into ±vθ.
    #
    #    So:
    #       v_phi_plane = Lz / R   ( sign is the sign of Lz if R>0 )
    #       the leftover tangential speed = sqrt(v_perp_sq - v_phi_plane^2)
    #       that leftover is the polar direction (±vθ).  We'll choose sign so that
    #       the 3D cross product r×v matches the direction of L = (Lx,Ly,Lz).
    #
    # For simpler code: we can do standard spherical coordinates with
    #   v_r along +r
    #   v_theta along +θ
    #   v_phi   along +φ
    # Then transform to Cartesian.  That ensures the correct L².  Next we fix
    #   v_phi * r*sinθ  = L_z   => v_phi = L_z / (r sinθ).
    # Then the leftover tangential speed is v_perp = sqrt(v^2 - v_r^2).
    # => v_theta = ± sqrt(v_perp^2 - v_phi^2).  The sign is chosen so that total L
    # has the correct “magnitude” in x and y directions.  We also handle crossingUp
    # to pick v_θ≥0 or <0.  Let’s do it:

    sinth = sintheta.clone()
    sinth = torch.clamp(sinth, min=tiny)  # avoid dividing by zero if near poles

    v_phi = Lz / (r * sinth + tiny)
    v_perp2 = v_perp_sq
    v_phi2  = v_phi**2
    v_theta2 = v_perp2 - v_phi2
    v_theta2 = torch.clamp(v_theta2, min=0.0)
    # pick sign of v_theta.  If crossingUp==True => vθ>0 => motion "northward" in polar coords
    # otherwise vθ<0 => going downward in polar coords
    v_theta_mag = torch.sqrt(v_theta2)
    v_theta = v_theta_mag * (+1.0 if crossingUp else -1.0)

    # 4) Convert (v_r, v_theta, v_phi) in spherical coords to Cartesian (vx,vy,vz).
    #    Spherical basis:
    #     e_r     = (sinθ cosφ,  sinθ sinφ, cosθ)
    #     e_θ     = (cosθ cosφ,  cosθ sinφ, -sinθ)
    #     e_φ     = (-sinφ,      cosφ,       0   )
    #
    #   so:
    #     v_x = v_r e_r.x + v_θ e_θ.x + v_φ e_φ.x
    #     ...
    cosφ = torch.cos(phi)
    sinφ = torch.sin(phi)
    cosθ = costheta

    vx = v_r*(sinth*cosφ) + v_theta*(cosθ*cosφ) + v_phi*(-sinφ)
    vy = v_r*(sinth*sinφ) + v_theta*(cosθ*sinφ) + v_phi*( cosφ)
    vz = v_r*cosθ         + v_theta*(-sinth)

    # Done.  Return angles + velocities
    angles = torch.cat([Anglep, Anglez, Angler], dim=-1)
    vel    = torch.cat([vx, vy, vz],             dim=-1)
    return torch.cat([angles, vel], dim=-1)

def Isochrone_Analytic_fun_xJ_to_tv_AllBranches(SetOfStars, M_iso, b_iso, tiny=1.0e-10):
    """
    Returns *all* sign branches for the inverse isochrone map:
       (x,y,z, Lz,J2,J3) -> (Anglep, Anglez, Angler, vx, vy, vz)
    Specifically, we produce 4 solutions for each star:
      1) inbound + crossingUp
      2) inbound + crossingDown
      3) outbound + crossingUp
      4) outbound + crossingDown
    all in a differentiable manner (no 'if inbound:' etc.),
    so you can pick or combine them as needed.

    The returned shapes are:
      angles: [N,4,3]   => (Anglep, Anglez, Angler) for each branch
      vel:    [N,4,3]   => (vx, vy, vz) for each branch.
    """

    x, y, z, Lz, J2, J3 = SetOfStars[...,0:1], SetOfStars[...,1:2], SetOfStars[...,2:3], SetOfStars[...,3:4], SetOfStars[...,4:5], SetOfStars[...,5:6]

    # 1) Basic geometry
    r2       = x**2 + y**2 + z**2
    r        = torch.sqrt(r2 + tiny)
    R2       = x**2 + y**2
    R        = torch.sqrt(R2 + tiny)
    phi      = torch.atan2(y, x) % (2.0*torch.pi)
    costheta = z / (r + tiny)
    sintheta = R / (r + tiny)

    # 2) Reconstruct total L, energy
    L_abs  = J2 + torch.abs(Lz)      # L = J2 + |Lz|
    L2     = L_abs**2
    alpha  = torch.sqrt(L2 + 4.0*M_iso*b_iso + tiny)

    denom  = J3 + 0.5*(L_abs + alpha)
    denom  = torch.clamp(denom, min=tiny)
    E      = - (M_iso**2)/(2.0 * denom**2)  # negative for bound orbits

    c = (M_iso / torch.clamp(-2.0*E, min=tiny)) - b_iso
    c = torch.clamp(c, min=tiny)

    tmp = 1.0 - (L2/(torch.clamp(M_iso*c, tiny))) * (1.0 + b_iso/(c + tiny))
    tmp = torch.clamp(tmp, min=0.0)
    e   = torch.sqrt(tmp)  # eccentricity param

    # 3) Radial angle: two possibilities (inbound vs. outbound)
    #    forward code: if b_iso=0 => cos(eta) = (1 - r/c)/e
    #                  else => cos(eta)=1/e[1 - (b_iso/c)(s-2)],
    #                           s=1 + sqrt(1 + r^2/b_iso^2)
    if b_iso == 0.0:
        coseta = (1.0 - r/(c+tiny)) / (e+tiny)
    else:
        s = 1.0 + torch.sqrt(1.0 + r2/(b_iso**2) + tiny)
        coseta = (1.0 - (b_iso/(c + tiny))*(s - 2.0)) / (e+tiny)
    coseta = torch.clamp(coseta, -1.0, 1.0)
    eta0   = torch.acos(coseta)  # 'outbound' by convention

    # inbound => eta_in= 2π - eta0, outbound => eta_out= eta0
    eta_in  = 2.0*torch.pi - eta0
    eta_out = eta0

    # radial angle: Angler= eta - ( e*c/(c+b_iso))*sin(eta)
    def get_angler(eta_val):
        return (eta_val - ( e*c/(c + b_iso+tiny))*torch.sin(eta_val)) % (2.0*torch.pi)

    angler_in  = get_angler(eta_in)
    angler_out = get_angler(eta_out)

    # 4) angles for vertical crossing: up/down => psi -> pi - psi, etc.
    #   from forward: psi= asin(costheta/sin i).
    #   i.e. Lz_clamped= in [-L_abs,+L_abs]
    Lz_clamped = torch.where(Lz >  L_abs, L_abs, Lz)
    Lz_clamped = torch.where(Lz < -L_abs, -L_abs, Lz)
    tmp_sini2  = torch.clamp(L2 - Lz_clamped**2, min=0.0)
    sini       = torch.sqrt(tmp_sini2)/(L_abs + tiny)
    sinpsi0    = costheta/(sini + tiny)
    sinpsi0    = torch.clamp(sinpsi0, -1.0, 1.0)
    psi0       = torch.asin(sinpsi0)

    psi_up   = psi0
    psi_down = torch.pi - psi0

    # Also from forward code: u= asin( z/(R*tani) ), then up->u, down->π-u
    tani  = (torch.sqrt(tmp_sini2)+tiny)/(Lz_clamped + tiny)
    sinu0 = (z/(R+tiny)) / (tani + tiny)
    sinu0 = torch.clamp(sinu0, -1.0, 1.0)
    u0    = torch.asin(sinu0)

    u_up   = u0
    u_down = torch.pi - u0

    # 5) anglez, anglep
    # Frequencies:
    minus2E = torch.clamp(-2.0*E, min=0.0)
    Omegar  = minus2E**1.5/(M_iso+tiny)
    denomL  = torch.sqrt(L2 + 4.0*M_iso*b_iso + tiny)
    Omegaz  = 0.5*(1.0 + L_abs/(denomL + tiny))*Omegar
    signLz  = torch.sign(Lz + tiny)  # ±1
    ratio   = Omegaz/(Omegar + tiny)
    ratio2  = 1.0/torch.sqrt(1.0 + (4.0*M_iso*b_iso)/(L2+tiny) + tiny)

    # needed: tan11= atan( sqrt((1+e)/(1-e)) * tan(0.5 eta) ), etc.
    # We'll define a small utility:
    def fix_angle_range(a):
        # replicate forward code: if <0 => +π
        a_ = torch.atan(a)
        mask= (a_ < 0.0)
        return torch.where(mask, a_+torch.pi, a_)

    def get_t11_t12(eta_val):
        # broadcast carefully
        half_val = 0.5*eta_val
        sqrt1    = torch.sqrt((1.0+e)/(1.0-e+tiny))
        sqrt2    = torch.sqrt( (1.0+ e + 2.0*b_iso/(c+tiny)) /
                               (1.0- e + 2.0*b_iso/(c+tiny) + tiny) )
        t11_ = fix_angle_range( sqrt1*torch.tan(half_val+tiny) )
        t12_ = fix_angle_range( sqrt2*torch.tan(half_val+tiny) )
        return (t11_, t12_)

    def get_anglez(psi_val, angler_val, t11, t12):
        return (psi_val + ratio*angler_val - t11 - ratio2*t12) % (2.0*torch.pi)

    def get_anglep(phi_val, u_val, anglez_val):
        # forward code: anglep= (phi - u) + sign(Lz)*anglez
        base = (phi_val - u_val)
        return (base + signLz*anglez_val) % (2.0*torch.pi)

    # compute angle sets for inbound vs. outbound => 2; up vs. down => 2; total 4
    def angles_for_branch(eta_val, angler_val, psi_val, u_val):
        t11_val, t12_val = get_t11_t12(eta_val)
        anglez_val = get_anglez(psi_val, angler_val, t11_val, t12_val)
        anglep_val = get_anglep(phi, u_val, anglez_val)
        return anglep_val, anglez_val, angler_val

    # inbound + up
    a_p_iup, a_z_iup, a_r_iup = angles_for_branch(eta_in, angler_in, psi_up,   u_up)
    # inbound + down
    a_p_idn, a_z_idn, a_r_idn = angles_for_branch(eta_in, angler_in, psi_down, u_down)
    # outbound + up
    a_p_oup, a_z_oup, a_r_oup = angles_for_branch(eta_out, angler_out, psi_up,   u_up)
    # outbound + down
    a_p_odn, a_z_odn, a_r_odn = angles_for_branch(eta_out, angler_out, psi_down, u_down)

    # 6) velocities:
    # total speed v_tot= sqrt(2*(E - pot(r)));  pot(r)= - M_iso/(b_iso+ sqrt(b_iso^2+r^2))
    r_soft = torch.sqrt(b_iso**2 + r2 + tiny)
    pot    = -M_iso/(b_iso + r_soft + tiny)
    KE     = torch.clamp(E - pot, min=0.0)
    v_tot  = torch.sqrt(2.0*KE + tiny)

    # radial/tangential split
    # L_abs^2= r^2*(v_perp^2). => v_perp^2= L_abs^2/r^2
    v_perp_sq = L2/(r2 + tiny)
    v_r_sq    = torch.clamp(v_tot**2 - v_perp_sq, min=0.0)
    v_r_mag   = torch.sqrt(v_r_sq + tiny)

    # inbound=> radial sign= -1, outbound=> +1
    # up=> v_theta= +..., down=> -...
    # v_phi= Lz/(r sinθ)
    sinth = torch.clamp(sintheta, min=tiny)
    v_phi = Lz/(r*sinth + tiny)
    v_phi_sq = v_phi**2
    v_theta_sq = torch.clamp(v_perp_sq - v_phi_sq, min=0.0)
    v_theta_mag= torch.sqrt(v_theta_sq + tiny)

    # branch array of signs (inbound+up, inbound+down, outbound+up, outbound+down)
    # radial sign: inbound=>-1, outbound=>+1
    # vertical sign: up=>+1, down=>-1
    # rad_sign  = torch.tensor([-1.0, -1.0, +1.0, +1.0], device=x.device)
    # vert_sign = torch.tensor([+1.0, -1.0, +1.0, -1.0], device=x.device)
    rad_sign  = torch.tensor([-1.0, -1.0, +1.0, +1.0], device=x.device)
    vert_sign = torch.tensor([-1.0, +1.0, -1.0, +1.0], device=x.device)

    # produce shape [...,4] by unsqueezing & expanding
    # e.g. if v_r_mag is [batch,N], we want [batch,N,4].
    # We'll do: v_r_mag.unsqueeze(-1).expand(-1,...,4).
    v_r_4   = v_r_mag*rad_sign
    v_th_4  = v_theta_mag*vert_sign
    v_ph_4  = v_phi.expand_as(v_r_4)

    # spherical->Cartesian
    cosφ = torch.cos(phi)
    sinφ = torch.sin(phi)
    cosθ = costheta

    # We want final shape [...,4], so we do a function that handles each slice
    def sph_to_cart(vr, vtheta, vphi):
        # shapes: [...., 4]
        # e_r = (sinθ cosφ, sinθ sinφ, cosθ)
        # e_θ = (cosθ cosφ, cosθ sinφ, -sinθ)
        # e_φ = (-sinφ, cosφ, 0)
        vx_ = vr*sintheta*cosφ + vtheta*cosθ*cosφ + vphi*(-sinφ)
        vy_ = vr*sintheta*sinφ + vtheta*cosθ*sinφ + vphi*(cosφ)
        vz_ = vr*cosθ          + vtheta*(-sintheta)
        return vx_, vy_, vz_

    vx_4, vy_4, vz_4 = sph_to_cart(v_r_4, v_th_4, v_ph_4)

    # 7) Final stacking of angles & velocities in dimension -2
    angles_iup = torch.stack([a_p_iup, a_z_iup, a_r_iup], dim=-1)
    # inbound+down
    angles_idn = torch.stack([a_p_idn, a_z_idn, a_r_idn], dim=-1)
    # outbound+up
    angles_oup = torch.stack([a_p_oup, a_z_oup, a_r_oup], dim=-1)
    # outbound+down
    angles_odn = torch.stack([a_p_odn, a_z_odn, a_r_odn], dim=-1)
    angles_all = torch.cat([angles_iup, angles_idn, angles_oup, angles_odn], dim=-2)

    vel_all = torch.stack([vx_4, vy_4, vz_4], dim=-1)  # shape [...,4,3]

    return torch.cat([angles_all, vel_all], dim=-1)

class Isochrone_Analytic(torch.nn.Module):
    def __init__(self, verbose=False, tiny=1.0e-10):
        super().__init__()
        self.tiny = tiny

    def forward(self, SetOfStars, M_iso, b_iso):
        return Isochrone_Analytic_fun(SetOfStars, M_iso, b_iso, self.tiny)

class Isochrone_Analytic_xJ_to_tv(torch.nn.Module):
    def __init__(self, verbose=False, tiny=1.0e-10):
        super().__init__()
        self.tiny = tiny

    def forward(self, SetOfStars, M_iso, b_iso):
        return Isochrone_Analytic_fun_xJ_to_tv(SetOfStars, M_iso, b_iso, self.tiny)

class Isochrone_Analytic_xJ_to_tv_AllBranches(torch.nn.Module):
    def __init__(self, verbose=False, tiny=1.0e-10):
        super().__init__()
        self.tiny = tiny

    def forward(self, SetOfStars, M_iso, b_iso):
        return Isochrone_Analytic_fun_xJ_to_tv_AllBranches(SetOfStars, M_iso, b_iso, self.tiny)
