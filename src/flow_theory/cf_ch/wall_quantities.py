"""Dimensional wall quantities, freestream normalization and wall units for cf/ch."""

# --------------------------------------------------
# References (full citations: docs/theory):
# White (2006), Eqs. (7-39), p. 517, and (7-44), p. 521: C_f and C_h
# White (2006), Eq. (7-104), p. 548: wall units with wall values
# Moraru (2015), Eq. (5.3), p. 27: freestream Stanton number
#
# Sign convention: q_w > 0 is heat flowing into the wall.
# --------------------------------------------------

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from flow_state import FlowState
    from gas_models.transport import TransportModel


# --------------------------------------------------
# result types
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class EdgeDimensional:
    """Dimensional edge state rebuilt from the nondimensional cf/ch inputs.

    Attributes:
        dens: Edge density [kg/m^3].
        uvel: Edge velocity [m/s].
        pres: Edge (and wall) pressure [Pa].
        mu: Edge viscosity [Pa s].
    """

    dens: float
    uvel: float
    pres: float
    mu: float


@dataclass(frozen=True, slots=True)
class WallUnits:
    """Viscous wall units of one estimate along the stations.

    Attributes:
        u_tau: Friction velocity u_tau = (tau_w / rho_w)^(1/2) [m/s].
        viscous_length: Viscous length nu_w / u_tau [m].
        wall_spacing: Wall spacing for the target spacing in wall units,
            wall_spacing_plus * nu_w / u_tau [m].
    """

    u_tau: np.ndarray
    viscous_length: np.ndarray
    wall_spacing: np.ndarray


# --------------------------------------------------
# public API: dimensional edge state
# --------------------------------------------------
def edge_dimensional_state(
    mach: float,
    temp_edge: float,
    re1: float,
    gamma: float,
    gas_constant: float,
    visc_model: TransportModel,
) -> EdgeDimensional:
    """Edge density, velocity, pressure and viscosity of a calorically perfect gas.

    u_e = M_e (gamma R T_e)^(1/2), mu_e = mu(T_e), rho_e = Re1_e mu_e / u_e and
    p_e = rho_e R T_e.

    Args:
        mach: Edge Mach number.
        temp_edge: Edge temperature [K].
        re1: Edge unit Reynolds number [1/m].
        gamma: Specific heat ratio.
        gas_constant: Specific gas constant R [J/(kg K)].
        visc_model: Viscosity law.

    Returns:
        EdgeDimensional with rho_e, u_e, p_e and mu_e.

    Raises:
        ValueError: If the gas constant is not positive or the Mach number is zero.
    """

    # validate inputs that the cf/ch inputs do not check
    if not math.isfinite(gas_constant) or gas_constant <= 0.0:
        raise ValueError(f"gas_constant must be finite and positive: {gas_constant}")
    if mach <= 0.0:
        raise ValueError("dimensional wall quantities need a positive edge Mach number")

    # velocity from the Mach number, density from the unit Reynolds number
    uvel = mach * math.sqrt(gamma * gas_constant * temp_edge)
    mu = float(visc_model.mu(temp_edge))
    dens = re1 * mu / uvel
    pres = dens * gas_constant * temp_edge

    state = EdgeDimensional(dens=dens, uvel=uvel, pres=pres, mu=mu)

    return state


# --------------------------------------------------
# public API: freestream normalization
# --------------------------------------------------
def freestream_coefficients(
    tau_wall: np.ndarray,
    q_wall: np.ndarray,
    freestream: FlowState,
    temp_wall: float,
    enthalpy_total: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Skin friction and Stanton number based on the freestream state.

        c_f,inf = tau_w / (rho_inf U_inf^2 / 2),
        C_h,inf = q_w / [rho_inf U_inf (H_0 - c_p T_w)].

    H_0 is the freestream total enthalpy: by default c_p T_0 of the freestream
    state, which gives the form c_p (T_0 - T_w); a given enthalpy_total gives the
    form (H_0 - c_p T_w) of the AEDC Tunnel 9 data reduction (Moraru 2015,
    Eq. 5.3, p. 27), where H_0 is the measured supply enthalpy. c_p is the
    freestream gas's c_p.

    Args:
        tau_wall: Wall shear stress [Pa].
        q_wall: Wall heat flux [W/m^2], positive into the wall.
        freestream: Freestream state (density, velocity, c_p, total enthalpy).
        temp_wall: Wall temperature [K].
        enthalpy_total: Total enthalpy H_0 [J/kg], or None for c_p T_0.

    Returns:
        (c_f,inf, C_h,inf, H_0 - c_p T_w [J/kg]).

    Raises:
        ValueError: If the freestream state lacks a velocity or total enthalpy,
            or if H_0 - c_p T_w is not positive.
    """

    # validate the freestream reference
    if freestream.uvel is None or freestream.uvel <= 0.0:
        raise ValueError("freestream normalization needs a freestream velocity")

    # total enthalpy: the given value or the freestream's c_p T_0
    if enthalpy_total is None:
        if freestream.enth_stag is None:
            raise ValueError("freestream normalization needs the total enthalpy")
        enthalpy_reference = float(freestream.enth_stag)
    else:
        enthalpy_reference = float(enthalpy_total)

    # driving enthalpy difference of the Stanton number
    enthalpy_difference = enthalpy_reference - freestream.cp * temp_wall
    if enthalpy_difference <= 0.0:
        raise ValueError(
            "freestream normalization needs H_0 - c_p T_w > 0: got "
            f"{enthalpy_difference} J/kg (H_0 = {enthalpy_reference} J/kg, "
            f"T_w = {temp_wall} K)"
        )

    # freestream dynamic pressure and mass flux
    dynamic_pressure = 0.5 * freestream.dens * freestream.uvel**2
    mass_flux = freestream.dens * freestream.uvel

    # coefficients based on the freestream
    cf_freestream = np.asarray(tau_wall, dtype=float) / dynamic_pressure
    ch_freestream = np.asarray(q_wall, dtype=float) / (mass_flux * enthalpy_difference)

    return cf_freestream, ch_freestream, enthalpy_difference


# --------------------------------------------------
# public API: viscous wall units
# --------------------------------------------------
def wall_units(
    tau_wall: np.ndarray,
    pres_wall: float,
    temp_wall: float,
    gas_constant: float,
    visc_model: TransportModel,
    wall_spacing_plus: float = 1.0,
) -> WallUnits:
    """Friction velocity, viscous length and wall spacing for a target in wall units.

    White (2006), Eq. (7-104), p. 548 (the compressible form of Eq. 6-35,
    p. 416, with wall values): u_tau = (tau_w / rho_w)^(1/2) and
    y+ = y u_tau / nu_w. The wall density is rho_w = p_w / (R T_w) with the
    wall pressure equal to the edge pressure (no pressure change across the
    boundary layer). The spacing for a target Delta+ is Delta+ nu_w / u_tau.

    Args:
        tau_wall: Wall shear stress [Pa].
        pres_wall: Wall pressure [Pa].
        temp_wall: Wall temperature [K].
        gas_constant: Specific gas constant R [J/(kg K)].
        visc_model: Viscosity law for mu_w = mu(T_w).
        wall_spacing_plus: Target spacing in wall units (Delta+).

    Returns:
        WallUnits with u_tau, nu_w / u_tau and the spacing.

    Raises:
        ValueError: If the target spacing is not positive.
    """

    # validate the target spacing
    if not math.isfinite(wall_spacing_plus) or wall_spacing_plus <= 0.0:
        raise ValueError(
            f"wall_spacing_plus must be finite and positive: {wall_spacing_plus}"
        )

    # wall density and kinematic viscosity
    dens_wall = pres_wall / (gas_constant * temp_wall)
    nu_wall = float(visc_model.mu(temp_wall)) / dens_wall

    # friction velocity and viscous length
    u_tau = np.sqrt(np.asarray(tau_wall, dtype=float) / dens_wall)
    viscous_length = nu_wall / u_tau
    wall_spacing = wall_spacing_plus * viscous_length

    units = WallUnits(
        u_tau=u_tau,
        viscous_length=viscous_length,
        wall_spacing=wall_spacing,
    )

    return units
