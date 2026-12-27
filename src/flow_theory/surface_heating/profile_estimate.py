"""Laminar boundary-layer profile estimate: thickness and the state at a roughness height.

The velocity profile is the Blasius profile u/u_e = f'(eta) from similarity-bl;
the enthalpy follows from the velocity through the Crocco-Busemann relation
with the laminar recovery enthalpy; the wall-normal coordinate is stretched
from the transformed (incompressible) one with the density ratio (Howarth-
Dorodnitsyn), and scaled so that the momentum thickness equals the given one.
This is the profile the cone_heating script uses for its roughness
parameters; it is a laminar-flow estimate for zero pressure gradient.
"""

# --------------------------------------------------
# References (full citations: docs/theory):
# Blasius (1908): velocity profile (solved by simbl)
# Schlichting and Gersten (2017), Eqs. (10.55)-(10.57a), p. 245: Crocco-Busemann
#   (recovery instead of total enthalpy for Pr != 1: Walz)
# Reda (2008), Fig. 1, p. 211, and p. 214: Re_kk and X
# --------------------------------------------------

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid
from simbl import SimilarityInputs, SolverOptions, solve_similarity

from .gas_table import GasTable

# --------------------------------------------------
# constants
# --------------------------------------------------

# edge Mach number and temperature of the incompressible Blasius solve: the
# Mach number only has to be small enough for f' to be the Blasius profile
BLASIUS_MACH = 1.0e-3
BLASIUS_TEMP = 300.0

# velocity ratio that defines the boundary-layer thickness delta_99
DELTA_VELOCITY_RATIO = 0.99


# --------------------------------------------------
# result type
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class LaminarProfile:
    """Laminar profile estimate at every station.

    Attributes:
        u_ratio: u/u_e on the similarity grid, shape (n_eta,).
        y: Wall distance [m], shape (n_stations, n_eta).
        temp: Temperature [K], shape (n_stations, n_eta).
        delta: Thickness delta_99 [m] per station.
    """

    u_ratio: np.ndarray
    y: np.ndarray
    temp: np.ndarray
    delta: np.ndarray


# --------------------------------------------------
# public API
# --------------------------------------------------
def laminar_profile_estimate(
    theta: np.ndarray,
    temp_edge: float,
    enth_wall: np.ndarray,
    enth_recovery: float,
    table: GasTable,
) -> LaminarProfile:
    """Velocity and temperature profiles of the laminar boundary layer at every station.

    Args:
        theta: Momentum thickness [m] per station.
        temp_edge: Edge temperature [K].
        enth_wall: Wall enthalpy [J/kg] per station.
        enth_recovery: Laminar recovery enthalpy [J/kg].
        table: Gas table.

    Returns:
        LaminarProfile.
    """

    # blasius profile and its momentum thickness in the similarity variable
    eta, u_ratio = _blasius_profile()
    theta_eta = np.trapezoid(u_ratio * (1.0 - u_ratio), eta)

    # crocco-busemann enthalpy and the temperature of the profile
    enth_edge = float(table.enthalpy(temp_edge))
    enth_wall_col = np.asarray(enth_wall, dtype=float)[:, None]
    enth = (
        enth_wall_col
        + (enth_recovery - enth_wall_col) * u_ratio[None, :]
        - (enth_recovery - enth_edge) * u_ratio[None, :] ** 2
    )
    temp = table.temperature(enth)

    # howarth-dorodnitsyn stretching (rho_e / rho = T / T_e at constant
    # pressure and gas constant), scaled to the momentum thickness
    length_scale = np.asarray(theta, dtype=float)[:, None] / theta_eta
    y = length_scale * cumulative_trapezoid(temp / temp_edge, eta, axis=1, initial=0.0)

    # thickness where u/u_e reaches 0.99 (linear interpolation in u_ratio)
    index = int(np.searchsorted(u_ratio, DELTA_VELOCITY_RATIO))
    weight = (DELTA_VELOCITY_RATIO - u_ratio[index - 1]) / (
        u_ratio[index] - u_ratio[index - 1]
    )
    delta = y[:, index - 1] + weight * (y[:, index] - y[:, index - 1])

    profile = LaminarProfile(u_ratio=u_ratio, y=y, temp=temp, delta=delta)

    return profile


def state_at_height(
    profile: LaminarProfile,
    height: float,
    uvel_edge: float,
    pres_edge: float,
    temp_wall: np.ndarray,
    theta: np.ndarray,
    dens_edge: float,
    table: GasTable,
) -> dict[str, np.ndarray]:
    """State of the smooth-wall laminar profile at a roughness height, and Re_kk.

    Reda (2008), Fig. 1 and p. 211: the critical roughness Reynolds number
    of distributed roughness is [rho_k u_k k / mu_w]_tr, with density and
    velocity "in the smooth-wall laminar boundary layer at the roughness
    height" and the viscosity at the wall temperature; p. 214: the
    correlation holds for 0.5 <= X <= 2.5, X = rho_k u_k k / (rho_e u_e theta).

    Args:
        profile: The laminar profile estimate.
        height: Wall distance k [m] (the roughness height).
        uvel_edge: Edge velocity [m/s].
        pres_edge: Edge pressure [Pa].
        temp_wall: Wall temperature [K] per station.
        theta: Laminar momentum thickness [m] per station.
        dens_edge: Edge density [kg/m^3].
        table: Gas table.

    Returns:
        ``{"uvel", "temp", "dens", "mu_wall", "re_kk", "x_reda"}`` per
        station; ``re_kk`` = rho_k u_k k / mu_w and ``x_reda`` = Reda's X.
        Above the profile's top the edge values are used.
    """

    # interpolate u/u_e and T in y at every station
    n_stations = profile.y.shape[0]
    u_k = np.empty(n_stations)
    temp_k = np.empty(n_stations)
    for i in range(n_stations):
        u_k[i] = np.interp(height, profile.y[i], profile.u_ratio) * uvel_edge
        temp_k[i] = np.interp(height, profile.y[i], profile.temp[i])

    # density at the height, viscosity at the wall, Re_kk and Reda's X
    dens_k = pres_edge / (table.r_gas * temp_k)
    mu_wall = table.viscosity(np.asarray(temp_wall, dtype=float))
    re_kk = dens_k * u_k * height / mu_wall
    x_reda = (
        dens_k * u_k * height / (dens_edge * uvel_edge * np.asarray(theta, dtype=float))
    )

    state = {
        "uvel": u_k,
        "temp": temp_k,
        "dens": dens_k,
        "mu_wall": mu_wall,
        "re_kk": re_kk,
        "x_reda": x_reda,
    }
    return state


# --------------------------------------------------
# helpers
# --------------------------------------------------
@lru_cache(maxsize=1)
def _blasius_profile() -> tuple[np.ndarray, np.ndarray]:
    """Blasius f'(eta) from similarity-bl, solved once and cached."""

    # incompressible flat plate: beta = 0, adiabatic wall at a vanishing Mach number
    inputs = SimilarityInputs(
        mach_edge=BLASIUS_MACH,
        temp_edge=BLASIUS_TEMP,
        wall_bc="adiabatic",
        prandtl=0.72,
        beta=0.0,
    )
    solution, result = solve_similarity(inputs, SolverOptions(bvp_fallback=True))
    if not result.converged:
        raise RuntimeError("simbl Blasius solve did not converge")

    eta = np.asarray(solution.eta, dtype=float)
    u_ratio = np.asarray(solution.fp, dtype=float)
    return eta, u_ratio
