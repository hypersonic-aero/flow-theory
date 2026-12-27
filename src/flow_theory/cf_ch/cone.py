"""Sharp-cone edge state, cone rules and surface coordinate for the cf/ch estimates."""

# --------------------------------------------------
# References (full citations: docs/theory):
# Taylor and Maccoll (1933): conical flow (solved by gasdyn)
# Mangler (1948), Eq. (18), p. 100: laminar cone factor sqrt(3)
# White (2006), Eqs. (7-137)-(7-139), pp. 560-561: turbulent cone rules
# van Driest (1956), p. 32: turbulent rule for m = 0
# Tetervin (1969), as in White et al. (1972), p. 55: range of m
# --------------------------------------------------

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from flow_state import FlowState, from_mach_pres_temp
from gas_models.thermo import PerfectGas
from gas_models.transport import transport_model_from_spec
from gasdyn import solve_taylor_maccoll

# --------------------------------------------------
# constants
# --------------------------------------------------

# body types of the cf/ch estimates
VALID_BODIES = ("plate", "cone")

# turbulent cone rules: "factor" scales c_f at the same Re_x (White Eq. 7-139),
# "reynolds" evaluates the plate at Re_x / (2 + m) (White Eq. 7-138)
CONE_RULES = ("factor", "reynolds")

# running-length coordinates: "surface" is the distance along the wall,
# "axial" the distance along the body axis (converted with the half-angle)
X_COORDINATES = ("surface", "axial")

# default turbulent cone rule: the cone-to-plate ratio follows the friction law at
# the local Reynolds number and hardly depends on m, unlike the fixed factor
DEFAULT_CONE_RULE = "reynolds"

# default exponent m of the turbulent power law c_f ~ theta^(-m): m = 1/N with
# N = 7, the middle of Tetervin's range N = 5 to 9 (White et al. 1972, p. 55)
DEFAULT_CONE_M = 1.0 / 7.0

# range of m of a turbulent layer, 1/8 < m < 1/4 (White 2006, p. 560)
TURBULENT_CONE_M_RANGE = (1.0 / 8.0, 1.0 / 4.0)

# laminar Mangler factor: c_f,cone / c_f,plate at the same running length
MANGLER_FACTOR = math.sqrt(3.0)


# --------------------------------------------------
# result type
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class ConeEdgeState:
    """Inviscid surface state of a sharp cone at zero angle of attack.

    Attributes:
        freestream: The freestream state the cone flies in.
        edge: The inviscid cone-surface state (the boundary-layer edge state),
            with the freestream's gas constant, ratio of specific heats,
            Prandtl number and viscosity law.
        half_angle: Cone half-angle [deg].
        shock_angle: Conical shock angle [deg].
    """

    freestream: FlowState
    edge: FlowState
    half_angle: float
    shock_angle: float


# --------------------------------------------------
# public API: inviscid sharp-cone edge state
# --------------------------------------------------
def cone_edge_state(freestream: FlowState, half_angle: float) -> ConeEdgeState:
    """Boundary-layer edge state of a sharp cone from the Taylor-Maccoll solution.

    The Taylor-Maccoll equation (Taylor and Maccoll 1933, solved by gasdyn)
    gives the surface Mach number and the surface-to-freestream pressure and
    temperature ratios of a calorically perfect gas. The edge state is built
    from them with the freestream's gas constant, ratio of specific heats,
    Prandtl number and viscosity law; its total temperature equals the
    freestream's.

    Args:
        freestream: Freestream state (flow-state FlowState with Mach number,
            pressure, temperature, gas constant, gamma and a transport model).
        half_angle: Cone half-angle [deg].

    Returns:
        ConeEdgeState with the edge state and the shock angle.

    Raises:
        ValueError: If the freestream has no Mach number or no transport
            model, if the half-angle is not positive, or if the shock is
            detached (no attached Taylor-Maccoll solution).
    """

    # validate inputs
    if freestream.mach is None:
        raise ValueError("the freestream state needs a Mach number for a cone")
    if freestream.transport_model is None:
        raise ValueError("the freestream state needs a transport (viscosity) model")
    if not math.isfinite(half_angle) or half_angle <= 0.0:
        raise ValueError(f"half_angle must be finite and positive: {half_angle}")

    # solve the inviscid conical flow: surface Mach number and state ratios
    taylor_maccoll = solve_taylor_maccoll(
        mach=freestream.mach,
        cone_angle=half_angle,
        gamma=freestream.gamma,
    )

    # build the edge state with the freestream's gas and viscosity law
    gas = PerfectGas.custom(
        gamma=freestream.gamma,
        r_gas=freestream.r_gas,
        name=freestream.gas_model,
    )
    visc_model = transport_model_from_spec(freestream.transport_model)
    pres_edge = freestream.pres * float(taylor_maccoll.surface_pressure_ratio)
    temp_edge = freestream.temp * float(taylor_maccoll.surface_temp_ratio)
    edge = from_mach_pres_temp(
        float(taylor_maccoll.mach_cone),
        pres_edge,
        temp_edge,
        gas,
        transport=visc_model,
        pr=freestream.pr,
        notes=f"Taylor-Maccoll surface state, cone half-angle {half_angle} deg",
    )

    state = ConeEdgeState(
        freestream=freestream,
        edge=edge,
        half_angle=float(half_angle),
        shock_angle=float(taylor_maccoll.shock_angle),
    )

    return state


# --------------------------------------------------
# public API: turbulent cone factor
# --------------------------------------------------
def turbulent_cone_factor(cone_m: float = DEFAULT_CONE_M) -> float:
    """Turbulent cone-to-plate skin-friction ratio at the same Reynolds number.

    White (2006), Eq. (7-139), p. 561: for a power law c_f ~ theta^(-m),

        c_f,cone / c_f,plate = (2 + m)^(m / (m + 1)),

    1.087 for m = 1/8 and 1.176 for m = 1/4 (White's turbulent range
    1/8 < m < 1/4, p. 560); m = 1/7 gives (15/7)^(1/8) = 1.09995.

    Args:
        cone_m: Exponent m of the power law c_f ~ theta^(-m).

    Returns:
        The factor (2 + m)^(m / (m + 1)).

    Raises:
        ValueError: If cone_m is negative or not finite.
    """

    # validate the exponent
    if not math.isfinite(cone_m) or cone_m < 0.0:
        raise ValueError(f"cone_m must be finite and non-negative: {cone_m}")

    # White (2006) Eq. (7-139)
    factor = (2.0 + cone_m) ** (cone_m / (cone_m + 1.0))

    return factor


# --------------------------------------------------
# public API: running length along the surface
# --------------------------------------------------
def surface_distance(
    x: float | np.ndarray,
    half_angle: float = 0.0,
    x_coordinate: str = "surface",
    x_offset: float = 0.0,
) -> np.ndarray:
    """Running length s along the wall from the (virtual) leading edge or tip.

    - ``x_coordinate = "surface"``: s = x + x_offset, with x along the wall.
    - ``x_coordinate = "axial"``: s = (x + x_offset) / cos(half_angle), with x
      along the body axis.

    x_offset moves the origin of x to the virtual sharp tip (or leading edge):
    for x measured from the nose of a spherically blunted cone of nose radius
    r_n, the virtual sharp tip lies r_n (1/sin(theta) - 1) upstream of the nose
    along the axis, so x_offset = r_n (1/sin(theta) - 1) with axial x.

    Args:
        x: Stations [m], as a scalar or one-dimensional array.
        half_angle: Body half-angle [deg] (0 for a plate).
        x_coordinate: "surface" or "axial".
        x_offset: Offset added to x before the conversion [m].

    Returns:
        The running length s [m] as a one-dimensional array.

    Raises:
        ValueError: If the coordinate is unknown, an input is not finite, or a
            running length is not positive.
    """

    # validate inputs
    if x_coordinate not in X_COORDINATES:
        raise ValueError(
            f"x_coordinate must be one of {X_COORDINATES}: got {x_coordinate!r}"
        )
    if not math.isfinite(x_offset):
        raise ValueError(f"x_offset must be finite: {x_offset}")
    if not math.isfinite(half_angle) or not 0.0 <= half_angle < 90.0:
        raise ValueError(f"half_angle must be in [0, 90) deg: {half_angle}")

    # convert x to a one-dimensional array
    x_values = np.atleast_1d(np.asarray(x, dtype=float))

    # shift to the virtual origin, then project onto the wall for axial x
    shifted = x_values + x_offset
    if x_coordinate == "axial":
        s_values = shifted / math.cos(math.radians(half_angle))
    else:
        s_values = shifted

    # check: the running length must be positive at every station
    if np.any(s_values <= 0.0):
        raise ValueError(
            "the running length s = x + x_offset (over cos(half_angle) for axial x) "
            f"must be positive at every station: min s = {float(np.min(s_values))} m"
        )

    return s_values
