"""Tabulated enthalpy and viscosity of a gas model, for array evaluation.

gas-models evaluates one temperature at a time. The surface-heating estimates
need the enthalpy, its inverse and the viscosity at every station of a body
and at every point of a trajectory, so they tabulate the gas model once and
interpolate linearly. With the default 1 K spacing the interpolation error of
h(T) is below 1e-6 relative (h is smooth; the error is h'' dT^2 / 8).
"""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from gas_models.thermo import ParkAir, PerfectGas

# --------------------------------------------------
# constants
# --------------------------------------------------

# thermodynamic models by name: the gas models the surface-heating estimates accept
THERMO_MODELS = {
    "perfect_air": PerfectGas.air,
    "park_air": ParkAir.air,
}

# default table range [K] and spacing [K]: from below the coldest freestream
# to above the recovery temperature of a 7 km/s flight with frozen chemistry
TABLE_TEMP_MIN = 20.0
TABLE_TEMP_MAX = 20000.0
TABLE_TEMP_STEP = 1.0

# pressure passed to the gas model [Pa]; both accepted models are thermally
# perfect, so the value does not change the table
TABLE_PRES = 1.0e5


# --------------------------------------------------
# result type
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class GasTable:
    """Enthalpy, viscosity and gas constant of one gas model on a temperature grid.

    Attributes:
        name: Name of the thermodynamic model ("perfect_air", "park_air").
        temp: Temperature grid [K], increasing.
        enth: Sensible enthalpy h(T) [J/kg], zero at 0 K, increasing.
        mu: Viscosity mu(T) [Pa s] of the transport model.
        r_gas: Specific gas constant [J/(kg K)].
        transport_name: Name of the transport model.
    """

    name: str
    temp: np.ndarray
    enth: np.ndarray
    mu: np.ndarray
    r_gas: float
    transport_name: str

    def enthalpy(self, temp: Any) -> np.ndarray:
        """Sensible enthalpy [J/kg] at the temperature(s) temp [K]."""

        # check: no extrapolation outside the table
        temp_values = np.asarray(temp, dtype=float)
        _check_range(temp_values, self.temp, "temperature [K]")

        enth = np.interp(temp_values, self.temp, self.enth)
        return enth

    def temperature(self, enth: Any) -> np.ndarray:
        """Temperature [K] of the sensible enthalpy (or enthalpies) enth [J/kg]."""

        # check: no extrapolation outside the table
        enth_values = np.asarray(enth, dtype=float)
        _check_range(enth_values, self.enth, "enthalpy [J/kg]")

        temp = np.interp(enth_values, self.enth, self.temp)
        return temp

    def viscosity(self, temp: Any) -> np.ndarray:
        """Viscosity [Pa s] at the temperature(s) temp [K]."""

        # check: no extrapolation outside the table
        temp_values = np.asarray(temp, dtype=float)
        _check_range(temp_values, self.temp, "temperature [K]")

        mu = np.interp(temp_values, self.temp, self.mu)
        return mu


# --------------------------------------------------
# public API
# --------------------------------------------------
def build_gas_table(
    thermo: str,
    transport: Any,
    temp_min: float = TABLE_TEMP_MIN,
    temp_max: float = TABLE_TEMP_MAX,
    temp_step: float = TABLE_TEMP_STEP,
) -> GasTable:
    """Tabulate a gas-models thermodynamic and transport model.

    Args:
        thermo: Name of the thermodynamic model, a key of THERMO_MODELS.
        transport: gas-models transport model (with a scalar ``mu(temp)``).
        temp_min: Lowest temperature of the table [K].
        temp_max: Highest temperature of the table [K].
        temp_step: Temperature spacing [K].

    Returns:
        The GasTable.

    Raises:
        ValueError: If the model name is unknown or the range is empty.
    """

    # validate inputs
    if thermo not in THERMO_MODELS:
        raise ValueError(
            f"thermo must be one of {tuple(THERMO_MODELS)}: got {thermo!r}"
        )
    if not 0.0 < temp_min < temp_max or temp_step <= 0.0:
        raise ValueError(
            f"need 0 < temp_min < temp_max and temp_step > 0: "
            f"got {temp_min}, {temp_max}, {temp_step}"
        )

    # build the gas model and the grid
    gas = THERMO_MODELS[thermo]()
    n_points = int(round((temp_max - temp_min) / temp_step)) + 1
    temp = np.linspace(temp_min, temp_max, n_points)

    # tabulate point by point (gas-models works on scalars)
    enth = np.array([gas.enthalpy(value, TABLE_PRES) for value in temp])
    mu = np.array([transport.mu(value) for value in temp])

    table = GasTable(
        name=thermo,
        temp=temp,
        enth=enth,
        mu=mu,
        r_gas=float(gas.r_gas(temp_min, TABLE_PRES)),
        transport_name=type(transport).__name__,
    )

    return table


# --------------------------------------------------
# helpers
# --------------------------------------------------
def _check_range(values: np.ndarray, grid: np.ndarray, label: str) -> None:
    """Raise ValueError if a value lies outside the table grid."""

    # check: finite and inside [grid[0], grid[-1]]
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{label} must be finite")
    if np.any(values < grid[0]) or np.any(values > grid[-1]):
        raise ValueError(
            f"{label} outside the gas table [{grid[0]:.6g}, {grid[-1]:.6g}]: "
            f"min {float(np.min(values)):.6g}, max {float(np.max(values)):.6g}"
        )
