"""Fay-Riddell stagnation-point heat flux: stagnation state, velocity gradient, heat flux."""

# --------------------------------------------------
# References (full citations: docs/theory):
# Fay and Riddell (1958), Eqs. (61), (63), (64) and footnote, pp. 81-82; range p. 80
# Anderson (2006), Eq. (17.89), p. 737, and Eq. (6.121), p. 312: same relations
# --------------------------------------------------

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math

import numpy as np
from flow_state import FlowState, from_pres_temp, stat_to_stag
from gas_models.thermo import PerfectGas
from gas_models.transport import transport_model_from_spec
from gasdyn import solve_normal_shock

# --------------------------------------------------
# constants
# --------------------------------------------------

# leading coefficient a and Prandtl exponent b of q ~ a Pr^b
# (Fay and Riddell 1958, footnote p. 81; Anderson 2006, Eq. 17.89)
FAY_RIDDELL_COEFFICIENT = 0.76
FAY_RIDDELL_PRANDTL_EXPONENT = -0.6

# exponent of the Lewis number in the equilibrium boundary layer (Eq. 63, p. 81)
FAY_RIDDELL_LEWIS_EXPONENT = 0.52

# Prandtl number of the numerical solutions (p. 80, item a)
FAY_RIDDELL_PRANDTL = 0.71

# ranges of the numerical solutions (p. 80, items b, d, e):
# Lewis number, flight velocity 5,800 to 22,800 ft/s [m/s], altitude
# 25,000 to 120,000 ft [m], wall temperature [K]; 1 ft = 0.3048 m exactly
# (U.S. Standard Atmosphere 1976, NOAA-S/T 76-1562, table 1, p. 2)
FAY_RIDDELL_LEWIS_RANGE = (1.0, 2.0)
FAY_RIDDELL_VELOCITY_RANGE = (5800.0 * 0.3048, 22800.0 * 0.3048)
FAY_RIDDELL_ALTITUDE_RANGE = (25000.0 * 0.3048, 120000.0 * 0.3048)
FAY_RIDDELL_WALL_TEMPERATURE_RANGE = (300.0, 3000.0)


# --------------------------------------------------
# public API: stagnation state behind a normal shock
# --------------------------------------------------
def stagnation_state(freestream: FlowState) -> FlowState:
    """Stagnation-point state behind the normal part of the bow shock.

    Calorically perfect gas with the freestream's gamma and gas constant: the
    normal-shock relations (gasdyn) give the post-shock pressure, temperature
    and Mach number, and the isentropic relations (flow-state) take the
    post-shock flow to rest. The state carries the freestream's viscosity law
    and Prandtl number, so it has rho_s and mu_s.

    Args:
        freestream: Freestream state with Mach number (> 1) and transport model.

    Returns:
        The stagnation state as a flow-state FlowState at rest.

    Raises:
        ValueError: If the freestream has no supersonic Mach number or no
            transport model.
    """

    # validate the freestream
    if freestream.mach is None or freestream.mach <= 1.0:
        raise ValueError(
            f"the stagnation state needs a supersonic freestream: mach = {freestream.mach}"
        )
    if freestream.transport_model is None:
        raise ValueError("the freestream state needs a transport (viscosity) model")

    # normal shock: post-shock pressure, temperature and Mach number
    shock = solve_normal_shock(mach_1=freestream.mach, gamma=freestream.gamma)
    pres_shock = freestream.pres * shock.pres_ratio
    temp_shock = freestream.temp * shock.temp_ratio

    # isentropic compression of the post-shock flow to rest
    stag = stat_to_stag(
        mach=shock.mach_2,
        pres=pres_shock,
        temp=temp_shock,
        gamma=freestream.gamma,
        r_gas=freestream.r_gas,
    )

    # build the state at rest with the freestream's gas and viscosity law
    gas = PerfectGas.custom(
        gamma=freestream.gamma,
        r_gas=freestream.r_gas,
        name=freestream.gas_model,
    )
    visc_model = transport_model_from_spec(freestream.transport_model)
    state = from_pres_temp(
        stag.pres,
        stag.temp,
        gas,
        transport=visc_model,
        pr=freestream.pr,
        notes="stagnation point behind a normal shock (calorically perfect gas)",
    )

    return state


# --------------------------------------------------
# public API: wall state at the stagnation point
# --------------------------------------------------
def wall_state(
    freestream: FlowState,
    stagnation: FlowState,
    temp_wall: float,
) -> FlowState:
    """Gas state at the wall: the stagnation pressure at the wall temperature.

    The pressure is constant across the thin boundary layer, so the wall state
    is the stagnation pressure at T_w, with the freestream's gas, viscosity
    law and Prandtl number (the gas at the cold wall is undissociated).

    Args:
        freestream: Freestream state (gas constant, gamma, transport model).
        stagnation: Stagnation state (its pressure).
        temp_wall: Wall temperature T_w [K].

    Returns:
        The wall state as a flow-state FlowState at rest.

    Raises:
        ValueError: If the wall temperature is not finite and positive.
    """

    # validate the wall temperature
    if not math.isfinite(temp_wall) or temp_wall <= 0.0:
        raise ValueError(f"temp_wall must be finite and positive: {temp_wall}")

    # build the state at rest with the freestream's gas and viscosity law
    gas = PerfectGas.custom(
        gamma=freestream.gamma,
        r_gas=freestream.r_gas,
        name=freestream.gas_model,
    )
    visc_model = transport_model_from_spec(freestream.transport_model)
    state = from_pres_temp(
        stagnation.pres,
        temp_wall,
        gas,
        transport=visc_model,
        pr=freestream.pr,
        notes="wall state at the stagnation point",
    )

    return state


# --------------------------------------------------
# public API: Newtonian stagnation-point velocity gradient
# --------------------------------------------------
def newtonian_velocity_gradient(
    nose_radius: float | np.ndarray,
    pres_stag: float,
    pres_inf: float,
    dens_stag: float,
) -> np.ndarray:
    """Stagnation-point velocity gradient of modified Newtonian flow.

    Fay and Riddell (1958), Eq. (64), p. 82; Anderson (2006), Eq. (6.121), p. 312:

        (du_e/dx)_s = (1 / R_n) [2 (p_s - p_inf) / rho_s]^(1/2).

    Args:
        nose_radius: Nose radius R_n [m], scalar or array.
        pres_stag: Stagnation pressure p_s [Pa].
        pres_inf: Freestream pressure p_inf [Pa].
        dens_stag: Stagnation density rho_s [kg/m^3].

    Returns:
        The velocity gradient [1/s] as a numpy array.

    Raises:
        ValueError: If a nose radius is not positive or p_s <= p_inf.
    """

    # validate inputs
    radius_values = np.asarray(nose_radius, dtype=float)
    if not np.all(np.isfinite(radius_values)) or np.any(radius_values <= 0.0):
        raise ValueError(f"nose_radius must be finite and positive: {radius_values}")
    if not pres_stag > pres_inf:
        raise ValueError(
            f"the stagnation pressure must exceed the freestream pressure: "
            f"p_s = {pres_stag} Pa, p_inf = {pres_inf} Pa"
        )

    # Fay and Riddell (1958), Eq. (64)
    gradient = np.sqrt(2.0 * (pres_stag - pres_inf) / dens_stag) / radius_values

    return gradient


# --------------------------------------------------
# public API: Fay-Riddell heat flux
# --------------------------------------------------
def fay_riddell_heat_flux(
    dens_stag: float,
    mu_stag: float,
    dens_wall: float,
    mu_wall: float,
    enth_stag: float,
    enth_wall: float,
    velocity_gradient: float | np.ndarray,
    pr: float = FAY_RIDDELL_PRANDTL,
    lewis_number: float = 1.0,
    dissociation_enthalpy: float = 0.0,
) -> np.ndarray:
    """Stagnation-point heat flux of an equilibrium boundary layer (Fay-Riddell).

    Fay and Riddell (1958), Eq. (63), p. 81, with the Prandtl-number form of
    the footnote on p. 81 (Anderson 2006, Eq. 17.89, p. 737):

        q_w = 0.76 Pr^(-0.6) (rho_w mu_w)^0.1 (rho_s mu_s)^0.4
              [1 + (Le^0.52 - 1)(h_D / h_s)] (h_s - h_w) (du_e/dx)_s^(1/2).

    At Pr = 0.71 the coefficient 0.76 Pr^(-0.6) is 0.933; Eq. (63) prints 0.94
    (= 0.67 / 0.71 from Eqs. 45 and 58). The Lewis-number term is 1 for
    Le = 1 or h_D = 0 (the default).

    Args:
        dens_stag: Stagnation density rho_s [kg/m^3].
        mu_stag: Stagnation viscosity mu_s [Pa s].
        dens_wall: Density at the wall rho_w [kg/m^3].
        mu_wall: Viscosity at the wall mu_w [Pa s].
        enth_stag: Stagnation enthalpy h_s [J/kg].
        enth_wall: Wall enthalpy h_w [J/kg].
        velocity_gradient: Stagnation-point velocity gradient [1/s], scalar or
            array (e.g. one value per nose radius).
        pr: Prandtl number.
        lewis_number: Lewis number Le of the atom-molecule mixture.
        dissociation_enthalpy: Dissociation enthalpy h_D of the external flow
            [J/kg] (Fay and Riddell Eq. 61).

    Returns:
        Heat flux q_w [W/m^2], positive into the wall, as a numpy array.

    Raises:
        ValueError: If a property is not positive, or Le or h_D is out of range.
    """

    # validate inputs
    for name, value in (
        ("dens_stag", dens_stag),
        ("mu_stag", mu_stag),
        ("dens_wall", dens_wall),
        ("mu_wall", mu_wall),
        ("enth_stag", enth_stag),
        ("pr", pr),
        ("lewis_number", lewis_number),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive: {value}")
    if not math.isfinite(enth_wall):
        raise ValueError(f"enth_wall must be finite: {enth_wall}")
    if not math.isfinite(dissociation_enthalpy) or dissociation_enthalpy < 0.0:
        raise ValueError(
            f"dissociation_enthalpy must be finite and non-negative: {dissociation_enthalpy}"
        )
    gradient_values = np.asarray(velocity_gradient, dtype=float)
    if not np.all(np.isfinite(gradient_values)) or np.any(gradient_values <= 0.0):
        raise ValueError(
            f"velocity_gradient must be finite and positive: {gradient_values}"
        )

    # leading coefficient 0.76 Pr^(-0.6) (footnote p. 81)
    coefficient = FAY_RIDDELL_COEFFICIENT * pr**FAY_RIDDELL_PRANDTL_EXPONENT

    # property factors across the boundary layer
    wall_factor = (dens_wall * mu_wall) ** 0.1
    edge_factor = (dens_stag * mu_stag) ** 0.4

    # Lewis-number and dissociation-enthalpy term (1 for Le = 1 or h_D = 0)
    lewis_term = 1.0 + (lewis_number**FAY_RIDDELL_LEWIS_EXPONENT - 1.0) * (
        dissociation_enthalpy / enth_stag
    )

    # Eq. (63), with the driving enthalpy difference h_s - h_w
    heat_flux = (
        coefficient
        * wall_factor
        * edge_factor
        * lewis_term
        * (enth_stag - enth_wall)
        * np.sqrt(gradient_values)
    )

    return heat_flux
