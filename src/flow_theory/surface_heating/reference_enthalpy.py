"""Laminar and turbulent heat flux by Eckert's reference-enthalpy method.

The wall temperature may vary from station to station: every station is
evaluated with its own wall enthalpy (local similarity), so an array of wall
temperatures gives an array of heat fluxes. The gas enters through a GasTable
(enthalpy, its inverse and the viscosity), so a gas with vibrational
excitation (gas-models ParkAir) works the same way as a perfect gas.
"""

# --------------------------------------------------
# References (full citations: docs/theory):
# Eckert (1955), Eqs. (2)-(17), pp. 586-587: reference enthalpy, laminar and turbulent
# Hirschel (2015), Eq. (7.142), p. 257: turbulent power law
# Mangler (1948) and White (2006), pp. 540, 560-561: cone factors
# --------------------------------------------------

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from flow_theory.cf_ch.cone import (
    MANGLER_FACTOR,
    TURBULENT_CONE_M_RANGE,
    turbulent_cone_factor,
)

from .gas_table import GasTable

# --------------------------------------------------
# constants
# --------------------------------------------------

# Eckert (1955) Eq. (7): weights of the wall and recovery terms of i*
REFERENCE_WALL_WEIGHT = 0.5
REFERENCE_RECOVERY_WEIGHT = 0.22

# Eckert (1955) Eq. (11): laminar flat-plate c_f sqrt(Re*)
LAMINAR_CF_CONSTANT = 0.664

# Eckert (1955) Eq. (15): Schultz-Grunow turbulent c_f = A / (log10 Re*)^B
SCHULTZ_GRUNOW_A = 0.370
SCHULTZ_GRUNOW_B = 2.584

# lowest Re* of the Schultz-Grunow law: at Re* = exp(B) = 13.2 its local slope
# n = B / ln Re* reaches 1 and the momentum thickness no longer grows with s
SCHULTZ_GRUNOW_RE_MIN = math.exp(SCHULTZ_GRUNOW_B)

# turbulent power law c_f = 0.0592 Re*^(-1/5) (1/7-power velocity profile,
# low Reynolds numbers): Hirschel (2015), Eq. (7.142), p. 257; Anderson
# (2006), Eq. (6.160), p. 343, with Re at the reference state, Eq. (6.161).
# St = 0.0296 Re*^(-0.2) Pr^(-2/3), the law of the cone_heating script
POWER_LAW_C = 0.0592
POWER_LAW_N = 0.2

# turbulent friction laws of the reference-enthalpy method
TURBULENT_LAWS = ("schultz_grunow", "power_law")

# boundary-layer modes
MODES = ("laminar", "turbulent")

# body types
BODIES = ("plate", "cone")


# --------------------------------------------------
# result type
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class ReferenceHeating:
    """Reference-enthalpy heat flux of one boundary-layer mode at every station.

    Attributes:
        mode: "laminar" or "turbulent".
        recovery_factor: r (sqrt(Pr) laminar, Pr^(1/3) turbulent).
        enth_recovery: Recovery enthalpy i_r [J/kg] (one value).
        enth_wall: Wall enthalpy i_w [J/kg] per station.
        enth_ref: Reference enthalpy i* [J/kg] per station.
        temp_ref: Reference temperature T*(i*) [K] per station.
        dens_ref: Reference density rho* = p_e / (R T*) [kg/m^3] per station.
        mu_ref: Reference viscosity mu(T*) [Pa s] per station.
        re_ref: Reference Reynolds number rho* u_e s / mu* per station.
        cf_ref: Skin friction based on rho*, with the body factor.
        stanton_ref: Stanton number based on rho*, with the body factor.
        body_factor: Cone-to-plate factor applied (1 for a plate).
        q_wall: Heat flux into the wall [W/m^2] per station.
    """

    mode: str
    recovery_factor: float
    enth_recovery: float
    enth_wall: np.ndarray
    enth_ref: np.ndarray
    temp_ref: np.ndarray
    dens_ref: np.ndarray
    mu_ref: np.ndarray
    re_ref: np.ndarray
    cf_ref: np.ndarray
    stanton_ref: np.ndarray
    body_factor: np.ndarray
    q_wall: np.ndarray


# --------------------------------------------------
# public API
# --------------------------------------------------
def reference_enthalpy_heating(
    s: np.ndarray,
    pres_edge: float,
    temp_edge: float,
    uvel_edge: float,
    temp_wall: float | np.ndarray,
    table: GasTable,
    pr: float,
    mode: str,
    *,
    body: str = "cone",
    turbulent_law: str = "schultz_grunow",
    cone_m: float | None = None,
) -> ReferenceHeating:
    """Heat flux of a laminar or turbulent boundary layer by the reference-enthalpy method.

    Eckert (1955), Eqs. (2), (4), (5)/(16), (7), (11)/(15), (13), (14)/(17):

        i_r = i_e + r u_e^2 / 2,     i* = i_e + 0.5 (i_w - i_e) + 0.22 (i_r - i_e),
        Re* = rho* u_e s / mu*,      St* = (c_f* / 2) Pr^(-2/3),
        q_w = rho* u_e St* (i_r - i_w),

    with c_f* = 0.664 / sqrt(Re*) (laminar), 0.370 / (log10 Re*)^2.584
    (turbulent, ``schultz_grunow``) or 0.0592 Re*^(-1/5) (turbulent,
    ``power_law``). The Prandtl number is one constant value (Eckert evaluates
    it at the reference state; its variation is small for air, p. 586).

    On a cone, c_f* and St* are multiplied by sqrt(3) (laminar, Mangler) or by
    (2 + m)^(m/(m+1)) (turbulent, White 2006 Eq. 7-139). For the turbulent
    exponent: ``cone_m = None`` takes m from the local slope of the friction
    law, m = n / (1 - n) with n = -d ln c_f / d ln Re (n = 1/5 gives m = 1/4
    for the power law; n = 2.584 / ln Re* for Schultz-Grunow), limited to the
    turbulent range 1/8 <= m <= 1/4 (White 2006, p. 560), so the factor lies
    between 1.087 and 1.176.

    The turbulent Schultz-Grunow values are NaN where Re* <= 13.2 (stations
    within micrometers of the tip), because the law has no meaning there.

    Args:
        s: Running length from the (virtual) leading edge or tip [m], 1D.
        pres_edge: Edge pressure [Pa].
        temp_edge: Edge temperature [K].
        uvel_edge: Edge velocity [m/s].
        temp_wall: Wall temperature [K], one value or one per station.
        table: Gas table (enthalpy, inverse, viscosity, gas constant).
        pr: Prandtl number.
        mode: "laminar" or "turbulent".
        body: "cone" (default) or "plate".
        turbulent_law: "schultz_grunow" (Eckert 1955, default) or "power_law".
        cone_m: Turbulent cone exponent m, or None for the local slope.

    Returns:
        ReferenceHeating with the heat flux and the reference state.

    Raises:
        ValueError: If an option is unknown or an input is out of range.
    """

    # validate inputs
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}: got {mode!r}")
    if body not in BODIES:
        raise ValueError(f"body must be one of {BODIES}: got {body!r}")
    if turbulent_law not in TURBULENT_LAWS:
        raise ValueError(
            f"turbulent_law must be one of {TURBULENT_LAWS}: got {turbulent_law!r}"
        )
    s_values = np.atleast_1d(np.asarray(s, dtype=float))
    if s_values.ndim != 1 or np.any(s_values <= 0.0):
        raise ValueError("s must be a 1D array of positive running lengths")
    for label, value in (
        ("pres_edge", pres_edge),
        ("temp_edge", temp_edge),
        ("pr", pr),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{label} must be finite and positive: {value}")
    if not math.isfinite(uvel_edge) or uvel_edge <= 0.0:
        raise ValueError(f"uvel_edge must be finite and positive: {uvel_edge}")

    # wall temperature per station
    temp_wall_values = np.broadcast_to(
        np.asarray(temp_wall, dtype=float), s_values.shape
    ).copy()

    # recovery factor of the mode, Eckert (1955) Eq. (5) and Eq. (16)
    if mode == "laminar":
        recovery_factor = math.sqrt(pr)
    else:
        recovery_factor = pr ** (1.0 / 3.0)

    # edge, recovery and wall enthalpies, Eq. (4)
    enth_edge = float(table.enthalpy(temp_edge))
    enth_recovery = enth_edge + recovery_factor * 0.5 * uvel_edge**2
    enth_wall = table.enthalpy(temp_wall_values)

    # reference enthalpy, Eq. (7), and the properties there
    enth_ref = (
        enth_edge
        + REFERENCE_WALL_WEIGHT * (enth_wall - enth_edge)
        + REFERENCE_RECOVERY_WEIGHT * (enth_recovery - enth_edge)
    )
    temp_ref = table.temperature(enth_ref)
    dens_ref = pres_edge / (table.r_gas * temp_ref)
    mu_ref = table.viscosity(temp_ref)
    re_ref = dens_ref * uvel_edge * s_values / mu_ref

    # flat-plate skin friction at the reference state, and the cone factor
    if mode == "laminar":
        cf_plate = LAMINAR_CF_CONSTANT / np.sqrt(re_ref)
        cone_factor = np.full(s_values.shape, MANGLER_FACTOR)
    elif turbulent_law == "schultz_grunow":
        re_law = np.where(re_ref > SCHULTZ_GRUNOW_RE_MIN, re_ref, np.nan)
        cf_plate = SCHULTZ_GRUNOW_A / np.log10(re_law) ** SCHULTZ_GRUNOW_B
        slope = SCHULTZ_GRUNOW_B / np.log(re_law)
        cone_factor = _turbulent_factor(slope, cone_m)
    else:
        cf_plate = POWER_LAW_C * re_ref ** (-POWER_LAW_N)
        slope = np.full(s_values.shape, POWER_LAW_N)
        cone_factor = _turbulent_factor(slope, cone_m)

    # apply the body factor
    if body == "cone":
        body_factor = cone_factor
    else:
        body_factor = np.ones(s_values.shape)
    cf_ref = body_factor * cf_plate

    # Stanton number, Eqs. (14) and (17), and the heat flux, Eqs. (2) and (13)
    stanton_ref = 0.5 * cf_ref * pr ** (-2.0 / 3.0)
    q_wall = dens_ref * uvel_edge * stanton_ref * (enth_recovery - enth_wall)

    result = ReferenceHeating(
        mode=mode,
        recovery_factor=recovery_factor,
        enth_recovery=enth_recovery,
        enth_wall=enth_wall,
        enth_ref=enth_ref,
        temp_ref=temp_ref,
        dens_ref=dens_ref,
        mu_ref=mu_ref,
        re_ref=re_ref,
        cf_ref=cf_ref,
        stanton_ref=stanton_ref,
        body_factor=body_factor,
        q_wall=q_wall,
    )

    return result


def laminar_momentum_thickness(
    s: np.ndarray,
    laminar: ReferenceHeating,
    dens_edge: float,
    body: str = "cone",
) -> np.ndarray:
    """Laminar momentum thickness from the reference-enthalpy skin friction.

    The flat-plate momentum integral, c_f / 2 = d theta / dx with c_f based on
    the edge density, and c_f ~ x^(-1/2) give theta = c_f x. With Eckert's
    c_f = (rho*/rho_e) 0.664 / sqrt(Re*) (Eq. 11 converted to the edge
    density), theta_plate = 0.664 s (rho*/rho_e) / sqrt(Re*). On a cone the
    laminar boundary layer is thinner by 1/sqrt(3) at the same s (Mangler
    1948, Eq. 18, p. 100).

    Args:
        s: Running length [m], 1D.
        laminar: The laminar ReferenceHeating at the same stations.
        dens_edge: Edge density [kg/m^3].
        body: "cone" (default) or "plate".

    Returns:
        Momentum thickness theta [m] per station.

    Raises:
        ValueError: If the heating is not laminar or the body is unknown.
    """

    # validate inputs
    if laminar.mode != "laminar":
        raise ValueError("laminar_momentum_thickness needs the laminar heating")
    if body not in BODIES:
        raise ValueError(f"body must be one of {BODIES}: got {body!r}")

    # flat plate: theta = c_f s with c_f based on the edge density
    s_values = np.asarray(s, dtype=float)
    theta_plate = (
        LAMINAR_CF_CONSTANT
        * s_values
        * (laminar.dens_ref / dens_edge)
        / np.sqrt(laminar.re_ref)
    )

    # cone: Mangler's thinner boundary layer
    if body == "cone":
        theta = theta_plate / MANGLER_FACTOR
    else:
        theta = theta_plate

    return theta


# --------------------------------------------------
# helpers
# --------------------------------------------------
def _turbulent_factor(slope: np.ndarray, cone_m: float | None) -> np.ndarray:
    """Turbulent cone factor per station from a fixed m or from the local slope n."""

    # fixed exponent: one factor for all stations
    if cone_m is not None:
        factor = np.full(slope.shape, turbulent_cone_factor(cone_m))
    else:
        # local exponent: c_f ~ Re_x^(-n) and theta ~ x^(1-n) give m = n / (1 - n),
        # limited to the range of a turbulent layer
        m_local = np.clip(slope / (1.0 - slope), *TURBULENT_CONE_M_RANGE)
        factor = (2.0 + m_local) ** (m_local / (m_local + 1.0))

    return factor
