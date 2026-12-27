"""Sutton-Graves stagnation-point heat flux: quick estimate from the freestream."""

# --------------------------------------------------
# References (full citations: docs/theory):
# Sutton and Graves (1971), Eq. (33), p. 13; Table II, p. 39; range p. 7
# Bertin (1994), Eqs. (5-40)-(5-42), p. 256: hypersonic form
# Tauber (1989), Eq. (40), p. 6: wall-enthalpy factor
# --------------------------------------------------

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math

import numpy as np
from atmosphere_models.constants import P0_SEA_LEVEL

# --------------------------------------------------
# constants
# --------------------------------------------------

# Sutton-Graves heat-transfer coefficient of air [kg/(s m^(3/2) atm^(1/2))]
# (Sutton and Graves 1971, Table II, p. 39)
SUTTON_GRAVES_K_AIR = 0.1113

# one standard atmosphere [Pa] (U.S. Standard Atmosphere 1976, table 2, p. 2)
PRES_ATM = P0_SEA_LEVEL

# the coefficient in SI units [kg/(s m^(3/2) Pa^(1/2))] = [kg^(1/2)/m]: K / sqrt(atm)
SUTTON_GRAVES_K_AIR_SI = SUTTON_GRAVES_K_AIR / math.sqrt(PRES_ATM)

# the constant of the quick form q = k (rho / R_n)^(1/2) V^3 [kg^(1/2)/m]:
# p_s = rho V^2 and h_s - h_w = V^2 / 2 in Eq. (33) give k = K_SI / 2
# (Bertin 1994, Eq. 5-41, p. 256); k = 1.7483e-4 kg^(1/2)/m
SUTTON_GRAVES_CONSTANT = 0.5 * SUTTON_GRAVES_K_AIR_SI

# range of the boundary-layer solutions behind the correlation
# (Sutton and Graves 1971, p. 7)
SUTTON_GRAVES_ENTHALPY_RANGE = (2.3e6, 116.2e6)
SUTTON_GRAVES_PRESSURE_RANGE = (0.001 * PRES_ATM, 100.0 * PRES_ATM)
SUTTON_GRAVES_WALL_TEMPERATURES = (300.0, 1111.0)

# average and maximum error of the air correlation (Table II, p. 39)
SUTTON_GRAVES_ERROR_AVERAGE = 0.033
SUTTON_GRAVES_ERROR_MAXIMUM = 0.098


# --------------------------------------------------
# public API
# --------------------------------------------------
def sutton_graves_heat_flux(
    dens: float | np.ndarray,
    uvel: float | np.ndarray,
    nose_radius: float | np.ndarray,
    wall_enthalpy_ratio: float | np.ndarray | None = None,
) -> np.ndarray:
    """Stagnation-point heat flux of a blunt axisymmetric nose in air (Sutton-Graves).

    The original relation (Sutton and Graves 1971, Eq. 33, p. 13, with the air
    coefficient of Table II, p. 39) is

        q_w = K (p_s / R_n)^(1/2) (h_s - h_w),

    with p_s in atm. Its quick form with p_s = rho V^2 and h_s - h_w = V^2 / 2
    (Bertin 1994, Eq. 5-41, p. 256), the cold-wall estimate, is

        q_w = k (rho_inf / R_n)^(1/2) V^3,   k = K / (2 sqrt(atm)) = 1.7483e-4 kg^(1/2)/m.

    The wall-enthalpy correction is a separate, optional factor: with
    ``wall_enthalpy_ratio = h_w / h_s`` the quick form is multiplied by
    (1 - h_w / h_s), the form of Tauber (1989, Eq. 40, p. 6), which keeps the
    driving enthalpy difference h_s - h_w of Eq. (33).

    Inputs broadcast against each other (numpy rules).

    Args:
        dens: Freestream density rho_inf [kg/m^3].
        uvel: Freestream velocity V [m/s].
        nose_radius: Nose radius R_n [m].
        wall_enthalpy_ratio: h_w / h_s for the wall-enthalpy correction, or
            None for the original cold-wall form.

    Returns:
        Heat flux q_w [W/m^2], positive into the wall, as a numpy array.

    Raises:
        ValueError: If a density, velocity or nose radius is not finite and
            positive, or a wall-enthalpy ratio is not finite.
    """

    # convert to arrays
    dens_values = np.asarray(dens, dtype=float)
    uvel_values = np.asarray(uvel, dtype=float)
    radius_values = np.asarray(nose_radius, dtype=float)

    # validate inputs
    for name, values in (
        ("dens", dens_values),
        ("uvel", uvel_values),
        ("nose_radius", radius_values),
    ):
        if not np.all(np.isfinite(values)) or np.any(values <= 0.0):
            raise ValueError(f"{name} must be finite and positive: {values}")

    # cold-wall quick form (Bertin 1994, Eq. 5-41, with the Sutton-Graves K)
    heat_flux = (
        SUTTON_GRAVES_CONSTANT * np.sqrt(dens_values / radius_values) * uvel_values**3
    )

    # optional wall-enthalpy correction (Tauber 1989, Eq. 40)
    if wall_enthalpy_ratio is not None:
        ratio_values = np.asarray(wall_enthalpy_ratio, dtype=float)
        if not np.all(np.isfinite(ratio_values)):
            raise ValueError(f"wall_enthalpy_ratio must be finite: {ratio_values}")
        heat_flux = heat_flux * (1.0 - ratio_values)

    return heat_flux
