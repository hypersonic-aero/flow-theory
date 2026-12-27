"""Ranges of validity of the surface-heating estimates, checked station by station.

Every check returns a boolean array (True: inside the range of the source)
and carries the limit and its source, so a caller can flag each trajectory
point and station as applicable or outside the range. The checks do not
change any number; whether a value outside its range is shown is the
caller's decision.
"""

# --------------------------------------------------
# References (full citations: docs/theory):
# Eckert (1955), pp. 586-587: range of the reference-enthalpy method
# Berry and Horvath (2008), pp. 217-223; Reda (2008), p. 214; Schneider (1999), p. 11
# Anderson (2006), p. 18, p. 459: gas models; pp. 381-392: viscous interaction
# --------------------------------------------------

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --------------------------------------------------
# constants
# --------------------------------------------------

# Rankine to kelvin
_RANKINE = 5.0 / 9.0

# Eckert (1955), p. 586: range of the comparison with exact solutions
ECKERT_MACH_MAX = 20.0
ECKERT_TEMP_EDGE_RANGE = (400.0 * _RANKINE, 800.0 * _RANKINE)
ECKERT_TEMP_WALL_RANGE = (400.0 * _RANKINE, 2000.0 * _RANKINE)

# upper temperature of each gas model [K]: perfect gas below the onset of
# vibrational excitation (Anderson 2006, p. 18), ParkAir below the onset of
# O2 dissociation at 1 atm (Anderson 2006, Fig. 9.12, p. 459). At lower
# pressure dissociation starts at lower temperature, so the ParkAir limit is
# optimistic in flight.
GAS_MODEL_TEMP_MAX = {
    "perfect_air": 800.0,
    "park_air": 2000.0,
}


# Anderson (2006), Eq. (7.43), p. 388: chi_bar > 3 strong, < 3 weak viscous
# interaction; Eqs. (7.10)-(7.11), p. 381: chi_bar = M^3 sqrt(C / Re_x),
# C = rho_w mu_w / (rho_e mu_e); pp. 391-392: on a cone with the inviscid
# cone-surface values
VISCOUS_INTERACTION_MAX = 3.0

# Berry and Horvath (2008), Fig. 8, p. 221: k/delta span of the discrete-roughness
# data, read from the figure (its axis runs from 0.1 to 10)
K_DELTA_RANGE = (0.25, 1.0)

# Reda (2008), p. 214: range of X = rho_k u_k k / (rho_e u_e theta) of Re_kk = 250
REDA_X_RANGE = (0.5, 2.5)


# --------------------------------------------------
# result type
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class RangeCheck:
    """One validity check.

    Attributes:
        name: Short name of the check.
        inside: True where the estimate is inside its range (per station).
        limit: The range in words.
        source: Where the range comes from.
        range_stated: False when the source states no range; ``inside`` is
            then True everywhere and ``limit`` says what is known.
    """

    name: str
    inside: np.ndarray
    limit: str
    source: str
    range_stated: bool = True


# --------------------------------------------------
# public API
# --------------------------------------------------
def reference_enthalpy_checks(
    mach_edge: float,
    temp_edge: float,
    temp_wall: np.ndarray,
    temp_ref: np.ndarray,
    gas_name: str,
) -> list[RangeCheck]:
    """Validity checks of the reference-enthalpy heat flux at every station.

    Args:
        mach_edge: Edge Mach number.
        temp_edge: Edge temperature [K].
        temp_wall: Wall temperature [K] per station.
        temp_ref: Highest reference temperature of the modes [K] per station.
        gas_name: Name of the gas model of the table.

    Returns:
        List of RangeCheck (Mach number, edge temperature, wall temperature,
        gas model).
    """

    # station count from the wall temperature
    temp_wall_values = np.asarray(temp_wall, dtype=float)
    ones = np.ones(temp_wall_values.shape, dtype=bool)

    # Eckert's Mach number range
    mach_check = RangeCheck(
        name="reference_enthalpy_mach",
        inside=ones & (mach_edge <= ECKERT_MACH_MAX),
        limit=f"M_e <= {ECKERT_MACH_MAX:g}",
        source="Eckert (1955), p. 586",
    )

    # Eckert's edge (stream) temperature range
    low, high = ECKERT_TEMP_EDGE_RANGE
    edge_check = RangeCheck(
        name="reference_enthalpy_temp_edge",
        inside=ones & (low <= temp_edge <= high),
        limit=f"{low:.0f} K <= T_e <= {high:.0f} K",
        source="Eckert (1955), p. 586",
    )

    # Eckert's wall temperature range
    low, high = ECKERT_TEMP_WALL_RANGE
    wall_check = RangeCheck(
        name="reference_enthalpy_temp_wall",
        inside=(temp_wall_values >= low) & (temp_wall_values <= high),
        limit=f"{low:.0f} K <= T_w <= {high:.0f} K",
        source="Eckert (1955), p. 586",
    )

    # gas model: the properties are evaluated at T*, so T* must be inside the model
    temp_max = GAS_MODEL_TEMP_MAX[gas_name]
    gas_check = RangeCheck(
        name="gas_model",
        inside=np.asarray(temp_ref, dtype=float) <= temp_max,
        limit=f"T* <= {temp_max:g} K ({gas_name})",
        source="Anderson (2006), p. 18 and Fig. 9.12, p. 459",
    )

    checks = [mach_check, edge_check, wall_check, gas_check]
    return checks


def viscous_interaction_check(
    mach_edge: float,
    re_s_edge: np.ndarray,
    dens_wall_mu_wall: np.ndarray,
    dens_edge_mu_edge: float,
) -> RangeCheck:
    """Weak viscous interaction: chi_bar = M_e^3 sqrt(C / Re_s) below 3.

    Args:
        mach_edge: Edge Mach number of the cone surface.
        re_s_edge: Edge Reynolds number rho_e u_e s / mu_e per station.
        dens_wall_mu_wall: rho_w mu_w per station [kg^2/(m^4 s)].
        dens_edge_mu_edge: rho_e mu_e [kg^2/(m^4 s)].

    Returns:
        RangeCheck "viscous_interaction".
    """

    # chapman-rubesin factor at the wall and the interaction parameter
    chapman_rubesin = np.asarray(dens_wall_mu_wall, dtype=float) / dens_edge_mu_edge
    chi_bar = mach_edge**3 * np.sqrt(
        chapman_rubesin / np.asarray(re_s_edge, dtype=float)
    )

    check = RangeCheck(
        name="viscous_interaction",
        inside=chi_bar < VISCOUS_INTERACTION_MAX,
        limit=f"chi_bar = M_e^3 sqrt(C/Re_s) < {VISCOUS_INTERACTION_MAX:g} (weak interaction)",
        source="Anderson (2006), Eqs. (7.10), (7.11), (7.43), pp. 381-388; cones pp. 391-392",
    )
    return check


def criterion_checks(
    criterion: str,
    n_stations: int,
    k_over_delta: np.ndarray | None = None,
    x_reda: np.ndarray | None = None,
) -> list[RangeCheck]:
    """Validity checks of a transition criterion on a sharp cone.

    Args:
        criterion: Name of the criterion.
        n_stations: Number of stations.
        k_over_delta: k / delta_99 per station (discrete-roughness criterion).
        x_reda: Reda's X per station (distributed-roughness criterion).

    Returns:
        List of RangeCheck (empty for the forced criteria).
    """

    # station-shaped constants
    all_true = np.ones(n_stations, dtype=bool)
    all_false = np.zeros(n_stations, dtype=bool)
    checks: list[RangeCheck] = []

    # smooth-wall Re_theta / M_e: no range stated by its sources
    if criterion == "re_theta_me":
        checks.append(
            RangeCheck(
                name="re_theta_me_range",
                inside=all_true,
                limit=(
                    "no range stated; Re_theta scatters about a factor of 3 at a given "
                    "M_e (Schneider 1999, p. 11); 150: NASP generic criterion "
                    "(Schneider 1999, p. 11); 305: NASP value for the X-43A "
                    "(Berry and Horvath 2008, p. 223)"
                ),
                source="Schneider (1999), p. 11; Berry and Horvath (2008), pp. 217, 223",
                range_stated=False,
            )
        )

    # discrete roughness: moderately blunt lifting bodies, k/delta of the data base
    if criterion == "roughness_k_delta":
        checks.append(
            RangeCheck(
                name="k_delta_configuration",
                inside=all_false,
                limit="moderately blunt lifting bodies (Shuttle, X-33, X-38), not a sharp cone",
                source="Berry and Horvath (2008), pp. 216, 221",
            )
        )
        low, high = K_DELTA_RANGE
        checks.append(
            RangeCheck(
                name="k_delta_range",
                inside=(k_over_delta >= low) & (k_over_delta <= high),
                limit=f"{low:g} <= k/delta <= {high:g} (span of the data, read from the figure)",
                source="Berry and Horvath (2008), Fig. 8, p. 221",
            )
        )

    # distributed roughness: blunt bodies, Reda's X range
    if criterion == "roughness_re_kk":
        checks.append(
            RangeCheck(
                name="re_kk_configuration",
                inside=all_false,
                limit="blunt bodies (hemispheres, blunt large-angle cones), not a sharp cone",
                source="Reda (2008), pp. 214-215",
            )
        )
        low, high = REDA_X_RANGE
        checks.append(
            RangeCheck(
                name="re_kk_x_range",
                inside=(x_reda >= low) & (x_reda <= high),
                limit=f"{low:g} <= rho_k u_k k / (rho_e u_e theta) <= {high:g}",
                source="Reda (2008), p. 214",
            )
        )

    return checks
