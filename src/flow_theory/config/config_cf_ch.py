"""Configuration model for the [cf_ch] section."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import BeforeValidator, ConfigDict, Field, model_validator

from ..cf_ch import VALID_MODES
from ..cf_ch.cf_laminar import LAMINAR_METHODS
from ..cf_ch.cf_turbulent import TURBULENT_METHODS
from ..cf_ch.compute_cf_ch import VALID_NORMALIZATIONS
from ..cf_ch.cone import CONE_RULES, VALID_BODIES, X_COORDINATES
from .section import NormalizedName, Positive, SectionConfig


# --------------------------------------------------
# private helpers
# --------------------------------------------------
def _resolve_x_points(spec: object) -> np.ndarray:
    """Turn a scalar or sweep specification into a 1D point array.

    Supported forms:
    - 1.0 -> single point
    - [xs, xe, nx] -> linear sweep with count
    - [xs, xe, dx] -> linear sweep with spacing

    Args:
        spec: Scalar or item sequence describing the x locations.

    Returns:
        1D numpy array of x locations.

    Raises:
        ValueError: If the specification is invalid.
    """

    # validate that the required x specification was provided
    if spec is None:
        raise ValueError("Missing required key: [cf_ch] x")

    # build the final value array and return once at the end
    values: np.ndarray

    # convert a scalar specification to a single-point array
    if isinstance(spec, (int, float)):
        value = float(spec)

        # ensure that the single point is non-negative
        if value < 0.0:
            raise ValueError("[cf_ch] x must be non-negative")

        values = np.asarray([value], dtype=float)
    else:
        # validate that a sweep specification is a three-item sequence
        if not isinstance(spec, (list, tuple)):
            raise ValueError(
                "Invalid [cf_ch] x type. Use a scalar value, "
                "[xs, xe, nx], or [xs, xe, dx]"
            )

        if len(spec) != 3:
            raise ValueError(
                "[cf_ch] x list must have exactly 3 entries: "
                "[xs, xe, nx] or [xs, xe, dx]"
            )

        # convert the start, end, and sweep arguments to numeric values
        try:
            start = float(spec[0])
        except (TypeError, ValueError):
            raise ValueError("[cf_ch] x[0] (start) must be a numeric value")

        try:
            end = float(spec[1])
        except (TypeError, ValueError):
            raise ValueError("[cf_ch] x[1] (end) must be a numeric value")

        try:
            sweep_arg = float(spec[2])
        except (TypeError, ValueError):
            raise ValueError("[cf_ch] x[2] must be a numeric value")

        # validate the sweep bounds and third argument
        if start < 0.0:
            raise ValueError("[cf_ch] x[0] (start) must be non-negative")

        if end <= start:
            raise ValueError("[cf_ch] x[1] (end) must be greater than start")

        if sweep_arg <= 0.0:
            raise ValueError("[cf_ch] x[2] must be positive")

        # interpret an integer-valued third argument as a point count
        sweep_arg_rounded = int(round(sweep_arg))
        is_count = abs(sweep_arg - sweep_arg_rounded) < 1e-12

        if is_count:
            if sweep_arg_rounded < 2:
                raise ValueError(
                    "[cf_ch] x interpreted as [start, stop, count], "
                    "and count must be at least 2"
                )

            values = np.linspace(start, end, sweep_arg_rounded, dtype=float)
        else:
            # generate points using the requested spacing
            step = sweep_arg
            count = int(math.floor((end - start) / step))
            values = start + step * np.arange(count + 1, dtype=float)

            # append the exact endpoint when the spacing does not land on it
            endpoint_tolerance = max(1e-14, 1e-12 * end)
            endpoint_is_present = np.isclose(
                values[-1],
                end,
                rtol=0.0,
                atol=endpoint_tolerance,
            )
            if not endpoint_is_present:
                values = np.append(values, end)

    return values


# --------------------------------------------------
# typed configuration
# --------------------------------------------------
class CfChConfig(SectionConfig):
    """Validated inputs for a cf/ch calculation.

    Attributes:
        flow_conditions: FlowState JSON with the freestream state. For a plate it
            is also the edge state; for a cone the edge state follows from it with
            the Taylor-Maccoll solution.
        x: Streamwise stations [m]: given as one value, [xs, xe, nx] or [xs, xe, dx],
            stored as the resolved point array.
        mode: "laminar", "turbulent", or None for both.
        method: Correlation name, or None for all methods of the selected mode(s).
        wall_type: "adiabatic" or "isothermal".
        temp_wall: Wall temperature [K] (isothermal walls).
        body: "plate" (default) or "cone" (sharp cone at zero angle of attack).
        half_angle: Cone half-angle [deg] (cone only).
        x_coordinate: "surface" (default: x along the wall from the virtual
            origin) or "axial" (x along the axis, converted with the half-angle).
        x_offset: Offset added to x to reach the virtual origin [m], default 0.
        cone_rule: Turbulent cone rule (cone only): "reynolds" (default) or
            "factor".
        cone_m: Exponent m of the turbulent power law c_f ~ theta^(-m) (cone
            only), default 1/7.
        analogy_factor: Reynolds-analogy factor 2 Ch / cf, or None for Pr^(-2/3).
        normalization: "edge" (default) or "freestream" (adds the freestream
            columns).
        enthalpy_total: Total enthalpy H_0 [J/kg] of the freestream Stanton number
            (freestream normalization only); None for the freestream's c_p T_0.
        wall_spacing_plus: Target wall spacing in wall units (e.g. 1.0) for the
            wall-unit columns, or None for none.
        output: Optional Tecplot output path.
    """

    # the resolved x stations are a numpy array
    model_config = ConfigDict(arbitrary_types_allowed=True)

    section_name = "cf_ch"

    flow_conditions: Path
    x: Annotated[np.ndarray, BeforeValidator(_resolve_x_points)]
    mode: Annotated[Literal[VALID_MODES] | None, NormalizedName] = None
    method: Annotated[
        Literal[LAMINAR_METHODS + TURBULENT_METHODS] | None, NormalizedName
    ] = None
    wall_type: Annotated[Literal["adiabatic", "isothermal"], NormalizedName] = (
        "adiabatic"
    )
    temp_wall: Positive | None = None
    body: Annotated[Literal[VALID_BODIES], NormalizedName] = "plate"
    half_angle: Annotated[float, Field(gt=0.0, lt=90.0, allow_inf_nan=False)] | None = (
        None
    )
    x_coordinate: Annotated[Literal[X_COORDINATES], NormalizedName] = "surface"
    x_offset: Annotated[float, Field(allow_inf_nan=False)] = 0.0
    cone_rule: Annotated[Literal[CONE_RULES] | None, NormalizedName] = None
    cone_m: Annotated[float, Field(ge=0.0, allow_inf_nan=False)] | None = None
    analogy_factor: Positive | None = None
    normalization: Annotated[Literal[VALID_NORMALIZATIONS], NormalizedName] = "edge"
    enthalpy_total: Positive | None = None
    wall_spacing_plus: Positive | None = None
    output: Path | None = None

    @model_validator(mode="after")
    def _check_wall_temperature(self) -> CfChConfig:
        """An isothermal wall needs its temperature."""

        # ensure temp_wall is set when wall_type is isothermal
        if self.wall_type == "isothermal" and self.temp_wall is None:
            raise ValueError("temp_wall is required when wall_type='isothermal'")

        return self

    @model_validator(mode="after")
    def _check_body_options(self) -> CfChConfig:
        """Cone keys need body = "cone", and a cone needs its half-angle."""

        # a cone needs its half-angle
        if self.body == "cone" and self.half_angle is None:
            raise ValueError("half_angle is required when body='cone'")

        # the cone keys mean nothing for a plate
        if self.body == "plate":
            cone_keys = []
            if self.half_angle is not None:
                cone_keys.append("half_angle")
            if self.cone_rule is not None:
                cone_keys.append("cone_rule")
            if self.cone_m is not None:
                cone_keys.append("cone_m")
            if cone_keys:
                raise ValueError(
                    f"{', '.join(cone_keys)}: only for body='cone' (got body='plate')"
                )

        # H_0 belongs to the freestream Stanton number
        if self.enthalpy_total is not None and self.normalization != "freestream":
            raise ValueError("enthalpy_total needs normalization='freestream'")

        return self
