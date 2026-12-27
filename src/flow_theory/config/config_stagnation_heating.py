"""Configuration model for the [stagnation_heating] section."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from flow_theory.stagnation_heating import STAGNATION_HEATING_METHODS

from .section import NonNegativeSweep, NormalizedName, PositiveSweep, SectionConfig

# atmosphere models of flow-state for trajectory points
ATMOSPHERE_MODELS = ("ussa76", "cira86")


# --------------------------------------------------
# typed configuration
# --------------------------------------------------
class StagnationHeatingConfig(SectionConfig):
    """Validated inputs for a stagnation-point heating calculation.

    Attributes:
        flow_conditions: FlowState JSON with the freestream: the condition, and
            the gas, viscosity law and Prandtl number for trajectory points.
        nose_radius: Nose radius [m], one value or a list.
        temp_wall: Wall temperature [K], one value or one per trajectory point.
        altitude: Altitudes of trajectory points [m], or None for the
            flow_conditions condition only.
        uvel: Velocities of trajectory points [m/s] (with altitude).
        atmosphere: Atmosphere model of the trajectory points.
        method: "sutton_graves", "fay_riddell", or None for both.
        wall_correction: Apply (1 - h_w/h_s) to Sutton-Graves.
        lewis_number: Lewis number of the Fay-Riddell Lewis-number term.
        dissociation_enthalpy: Dissociation enthalpy h_D [J/kg] of that term.
        output: Optional Tecplot output path.
    """

    section_name = "stagnation_heating"

    flow_conditions: Path
    nose_radius: PositiveSweep
    temp_wall: PositiveSweep
    altitude: NonNegativeSweep | None = None
    uvel: PositiveSweep | None = None
    atmosphere: Annotated[Literal[ATMOSPHERE_MODELS], NormalizedName] = "ussa76"
    method: Annotated[Literal[STAGNATION_HEATING_METHODS] | None, NormalizedName] = None
    wall_correction: bool = False
    lewis_number: Annotated[float, Field(gt=0.0, allow_inf_nan=False)] = 1.0
    dissociation_enthalpy: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] = 0.0
    output: Path | None = None

    @model_validator(mode="after")
    def _check_trajectory(self) -> StagnationHeatingConfig:
        """Trajectory points need both altitude and velocity."""

        # altitude and uvel come together
        has_altitude = self.altitude is not None
        has_uvel = self.uvel is not None
        if has_altitude != has_uvel:
            raise ValueError("trajectory points need both altitude and uvel")

        return self
