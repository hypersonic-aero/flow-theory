"""Validity notes for the stagnation-point heat flux: ranges of the sources, gas model."""

# --------------------------------------------------
# References (full citations: docs/theory):
# Sutton and Graves (1971), p. 7 and Table II, p. 39
# Fay and Riddell (1958), p. 80
# Anderson (2006), pp. 18-19: onset of vibration and dissociation
# Bertin (1994), Exercise 5.2, pp. 251-255: perfect gas against equilibrium air
#
# The enthalpy limit of the constant-cp stagnation state is derived on the theory page.
# --------------------------------------------------

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

from typing import TYPE_CHECKING

from .fay_riddell import (
    FAY_RIDDELL_ALTITUDE_RANGE,
    FAY_RIDDELL_LEWIS_RANGE,
    FAY_RIDDELL_PRANDTL,
    FAY_RIDDELL_VELOCITY_RANGE,
    FAY_RIDDELL_WALL_TEMPERATURE_RANGE,
)
from .sutton_graves import (
    PRES_ATM,
    SUTTON_GRAVES_ENTHALPY_RANGE,
    SUTTON_GRAVES_PRESSURE_RANGE,
    SUTTON_GRAVES_WALL_TEMPERATURES,
)

if TYPE_CHECKING:
    from flow_state import FlowState

# --------------------------------------------------
# constants
# --------------------------------------------------

# stagnation enthalpy above which the Fay-Riddell heat flux with the
# constant-cp stagnation state is flagged [J/kg]: there (about 5 km/s) it is
# 4 % above the equilibrium-air correlation and the difference grows with speed
GAS_MODEL_ENTHALPY_LIMIT = 12.5e6

# wall-enthalpy ratio h_w / h_s above which the cold-wall Sutton-Graves form
# is flagged: it overpredicts q by the factor 1 / (1 - h_w / h_s), > 5 % here
COLD_WALL_ENTHALPY_RATIO = 0.05


# --------------------------------------------------
# public API: Sutton-Graves notes
# --------------------------------------------------
def sutton_graves_notes(
    freestream: FlowState,
    temp_wall: float,
    enth_wall: float,
    wall_correction: bool,
) -> list[str]:
    """Notes where the Sutton-Graves estimate leaves the range of its source.

    Args:
        freestream: Freestream state (density, velocity, total enthalpy).
        temp_wall: Wall temperature [K].
        enth_wall: Wall enthalpy h_w [J/kg].
        wall_correction: Whether the wall-enthalpy correction is applied.

    Returns:
        One line per note; empty when the estimate is inside its range.
    """

    notes: list[str] = []

    # stagnation enthalpy and the quick-form stagnation pressure rho V^2
    enth_stag = float(freestream.enth_stag)
    pres_stag = float(freestream.dens * freestream.uvel**2)

    # computed range of the boundary-layer solutions (Sutton and Graves, p. 7)
    enth_low, enth_high = SUTTON_GRAVES_ENTHALPY_RANGE
    if not enth_low <= enth_stag <= enth_high:
        notes.append(
            f"sutton_graves: h_s = {enth_stag / 1e6:.3g} MJ/kg is outside the computed "
            f"range {enth_low / 1e6:.3g} to {enth_high / 1e6:.4g} MJ/kg "
            "(Sutton and Graves 1971, p. 7)"
        )
    pres_low, pres_high = SUTTON_GRAVES_PRESSURE_RANGE
    if not pres_low <= pres_stag <= pres_high:
        notes.append(
            f"sutton_graves: p_s = rho V^2 = {pres_stag / PRES_ATM:.3g} atm is outside "
            "the computed range 0.001 to 100 atm (Sutton and Graves 1971, p. 7)"
        )
    temp_low, temp_high = SUTTON_GRAVES_WALL_TEMPERATURES
    if not temp_low <= temp_wall <= temp_high:
        notes.append(
            f"sutton_graves: T_w = {temp_wall:.4g} K is outside the computed wall "
            f"temperatures {temp_low:.0f} and {temp_high:.0f} K "
            "(Sutton and Graves 1971, p. 7)"
        )

    # the cold-wall form neglects h_w
    enthalpy_ratio = enth_wall / enth_stag
    if not wall_correction and enthalpy_ratio > COLD_WALL_ENTHALPY_RATIO:
        notes.append(
            f"sutton_graves: cold-wall form with h_w/h_s = {enthalpy_ratio:.3g}; "
            "the wall-enthalpy correction (1 - h_w/h_s) would lower q by "
            f"{100.0 * enthalpy_ratio:.3g} %"
        )

    return notes


# --------------------------------------------------
# public API: Fay-Riddell notes
# --------------------------------------------------
def fay_riddell_notes(
    freestream: FlowState,
    temp_wall: float,
    stagnation: FlowState,
    perfect_gas_stagnation: bool,
    pr: float,
    lewis_number: float,
) -> list[str]:
    """Notes where the Fay-Riddell estimate leaves the range of its source or gas model.

    Args:
        freestream: Freestream state (velocity, optional altitude).
        temp_wall: Wall temperature [K].
        stagnation: The stagnation state used.
        perfect_gas_stagnation: True when the stagnation state is the
            calorically perfect one of stagnation_state (not given by the
            caller).
        pr: Prandtl number used in the coefficient.
        lewis_number: Lewis number used in the Lewis-number term.

    Returns:
        One line per note; empty when the estimate is inside its range.
    """

    notes: list[str] = []

    # flight velocity and altitude of the numerical solutions (p. 80, item d)
    uvel_low, uvel_high = FAY_RIDDELL_VELOCITY_RANGE
    uvel = float(freestream.uvel)
    if not uvel_low <= uvel <= uvel_high:
        notes.append(
            f"fay_riddell: V = {uvel:.4g} m/s is outside the computed range "
            f"{uvel_low:.4g} to {uvel_high:.4g} m/s (Fay and Riddell 1958, p. 80)"
        )
    altitude_low, altitude_high = FAY_RIDDELL_ALTITUDE_RANGE
    if freestream.altitude is not None:
        altitude = float(freestream.altitude)
        if not altitude_low <= altitude <= altitude_high:
            notes.append(
                f"fay_riddell: altitude {altitude / 1e3:.4g} km is outside the computed "
                f"range {altitude_low / 1e3:.4g} to {altitude_high / 1e3:.4g} km "
                "(Fay and Riddell 1958, p. 80)"
            )

    # wall temperature (p. 80, item e)
    temp_low, temp_high = FAY_RIDDELL_WALL_TEMPERATURE_RANGE
    if not temp_low <= temp_wall <= temp_high:
        notes.append(
            f"fay_riddell: T_w = {temp_wall:.4g} K is outside the computed range "
            f"{temp_low:.0f} to {temp_high:.0f} K (Fay and Riddell 1958, p. 80)"
        )

    # Prandtl and Lewis numbers (p. 80, items a and b; footnote p. 81)
    if abs(pr - FAY_RIDDELL_PRANDTL) > 0.005:
        notes.append(
            f"fay_riddell: Pr = {pr:.3g}; the solutions are for Pr = 0.71, the factor "
            "0.76 Pr^-0.6 is the authors' recommendation for other values "
            "(Fay and Riddell 1958, footnote p. 81)"
        )
    lewis_low, lewis_high = FAY_RIDDELL_LEWIS_RANGE
    if not lewis_low <= lewis_number <= lewis_high:
        notes.append(
            f"fay_riddell: Le = {lewis_number:.3g} is outside the computed range "
            f"{lewis_low:.0f} to {lewis_high:.0f} (Fay and Riddell 1958, p. 80)"
        )

    # constant-cp stagnation state at high enthalpy: dissociation lowers T_s
    # (Anderson 2006, pp. 18-19) and the perfect-gas heat flux comes out high
    enth_stag = float(freestream.enth_stag)
    if perfect_gas_stagnation and enth_stag > GAS_MODEL_ENTHALPY_LIMIT:
        notes.append(
            f"fay_riddell: constant-cp stagnation state at h_s = {enth_stag / 1e6:.3g} MJ/kg "
            f"> {GAS_MODEL_ENTHALPY_LIMIT / 1e6:.3g} MJ/kg (T_s = {stagnation.temp:.4g} K, "
            "overpredicted): q is high against equilibrium air, by about 4 % at "
            "5 km/s, 8 % at 7 km/s, 11 % at 7.3 km/s (Bertin 1994, Ex. 5.2); "
            "pass a stagnation state of a better gas model"
        )

    return notes
