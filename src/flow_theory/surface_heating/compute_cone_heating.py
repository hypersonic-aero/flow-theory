"""Heat flux, boundary-layer state and transition front on a sharp cone at one flight condition.

One call per trajectory point: the freestream state and the wall temperature
at every station go in; the laminar, turbulent and transitional heat flux,
the transition front, the boundary-layer parameters of the criteria and the
validity flags come out. A caller that marches along a trajectory feeds the
wall temperature of its wall model back in at the next point.
"""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from gas_models.transport import transport_model_from_spec

from flow_theory.cf_ch.cf_laminar import LAMINAR_METHODS
from flow_theory.cf_ch.cf_turbulent import TURBULENT_METHODS
from flow_theory.cf_ch.compute_cf_ch import compute_cf_ch
from flow_theory.cf_ch.cone import DEFAULT_CONE_M, ConeEdgeState, cone_edge_state

from .gas_table import THERMO_MODELS, GasTable, build_gas_table
from .intermittency import intermittency
from .profile_estimate import laminar_profile_estimate, state_at_height
from .reference_enthalpy import (
    laminar_momentum_thickness,
    reference_enthalpy_heating,
)
from .transition_criteria import (
    TransitionResult,
    criterion_needs_roughness,
    evaluate_transition,
)
from .validity import (
    RangeCheck,
    criterion_checks,
    reference_enthalpy_checks,
    viscous_interaction_check,
)

if TYPE_CHECKING:
    from flow_state import FlowState

# --------------------------------------------------
# constants
# --------------------------------------------------

# the reference-enthalpy method of this subpackage (array wall temperature, any gas table)
REFERENCE_METHOD = "reference_enthalpy"

# heat-flux methods per mode: the reference-enthalpy method, or a cf_ch method
# (calorically perfect gas, evaluated station by station with its wall temperature)
# sources of the model choices, recorded with every result
MODEL_SOURCES = {
    "edge_state": "Taylor and Maccoll (1933), solved by gasdyn; calorically perfect gas",
    "reference_enthalpy": "Eckert (1955), J. Aeronaut. Sci. 22(8), Eqs. (2), (4)-(7), (11), (13)-(17), pp. 586-587",
    "schultz_grunow": "Eckert (1955), Eq. (15), p. 587",
    "power_law": "Hirschel (2015), Eq. (7.142), p. 257; Anderson (2006), Eq. (6.160), p. 343",
    "laminar_cone_factor": "Mangler (1948), Eq. (18), p. 100; White (2006), Eq. (7-83a), p. 540",
    "turbulent_cone_factor": "White (2006), Eqs. (7-137)-(7-139), pp. 560-561",
    "park_air": "gas-models ParkAir: harmonic-oscillator vibration, Anderson (2006), Eq. (11.61), p. 529; no dissociation",
    "perfect_air": "gas-models PerfectGas: gamma = 1.4, R = 287.0531 J/(kg K)",
    "momentum_thickness": "flat-plate momentum integral c_f/2 = d theta/dx (White 2006, Eq. 7-60, p. 529, zero pressure gradient) with Eckert's c_f; Mangler 1/sqrt(3)",
    "profile_estimate": "Blasius f' from similarity-bl, Crocco-Busemann (Schlichting and Gersten 2017, Eqs. 10.55-10.57a, p. 245), Howarth-Dorodnitsyn stretching",
    "re_theta_me": "Schneider (1999), p. 11 (150, NASP); Berry and Horvath (2008), pp. 217, 223 (150-300; 305 for the X-43A)",
    "roughness_k_delta": "Berry and Horvath (2008), p. 221: (Re_theta/M_e)(k/delta) = 70 +/- 20 % (effective)",
    "roughness_re_kk": "Reda (2008), Fig. 1, p. 211: rho_k u_k k / mu_w = 250 +/- 20 %",
    "quadratic": "Zoby et al. (1971), NASA TM X-2335, Eq. (15), p. 21, and Fig. 8, p. 22",
    "dhawan_narasimha": "Dhawan and Narasimha (1958), J. Fluid Mech. 3(4) (not checked against the paper)",
    "linear": "no source (the ramp of the cone_heating script)",
    "step": "transition at a point (Anderson 2006, p. 328)",
}

# options when the cone has no attached shock
NO_ATTACHED_SHOCK_OPTIONS = ("raise", "zero_heating")

HEATING_METHODS = {
    "laminar": (REFERENCE_METHOD, *LAMINAR_METHODS),
    "turbulent": (REFERENCE_METHOD, *TURBULENT_METHODS),
}


# --------------------------------------------------
# public API
# --------------------------------------------------
def compute_cone_heating(
    s: float | np.ndarray,
    freestream: FlowState,
    half_angle: float,
    temp_wall: float | np.ndarray,
    *,
    gas: str = "park_air",
    laminar_method: str = REFERENCE_METHOD,
    turbulent_method: str = REFERENCE_METHOD,
    turbulent_law: str = "schultz_grunow",
    cone_m: float | None = None,
    criterion: str = "laminar",
    threshold: float | None = None,
    roughness_height: float | None = None,
    intermittency_model: str = "quadratic",
    transition_length_ratio: float = 0.75,
    no_attached_shock: str = "raise",
) -> dict[str, object]:
    """Heat flux and transition on a sharp cone at zero angle of attack.

    Chain at one flight condition:

    1. Edge state: Taylor-Maccoll surface state of a calorically perfect gas
       (cf_ch.cone_edge_state, through gasdyn).
    2. Laminar and turbulent heat flux at every station with its own wall
       temperature: the reference-enthalpy method (reference_enthalpy, with
       the gas table of ``gas``) or a cf_ch method (perfect gas).
    3. Laminar momentum thickness (reference enthalpy, Mangler), Re_theta,
       and for roughness criteria the profile estimate (delta_99, Re_kk).
    4. Transition criterion and front; intermittency gamma(s) downstream of
       the front; q = (1 - gamma) q_laminar + gamma q_turbulent.
    5. Validity checks per station.

    Args:
        s: Running length along the surface from the sharp tip [m], 1D.
        freestream: Freestream state (flow-state FlowState with a Mach number,
            a transport model and a Prandtl number).
        half_angle: Cone half-angle [deg].
        temp_wall: Wall temperature [K], one value or one per station.
        gas: Gas table of the reference-enthalpy method, a key of
            gas_table.THERMO_MODELS ("park_air": vibration, no dissociation;
            "perfect_air").
        laminar_method: "reference_enthalpy" or a cf_ch laminar method.
        turbulent_method: "reference_enthalpy" or a cf_ch turbulent method.
        turbulent_law: Friction law of the turbulent reference-enthalpy
            method, "schultz_grunow" or "power_law".
        cone_m: Turbulent cone exponent m; None: the local slope for the
            reference-enthalpy method, 1/7 for the cf_ch methods (which use
            the "reynolds" cone rule, see compute_cf_ch).
        criterion: Transition criterion (transition_criteria.CRITERIA).
        threshold: Threshold of the criterion.
        roughness_height: Roughness height k [m] of the roughness criteria.
        intermittency_model: "step", "linear", "quadratic" (default, after
            Zoby et al. 1971, Eq. 15) or "dhawan_narasimha".
        transition_length_ratio: Length of the transition region over the
            front's running length; default 0.75, the middle of the range
            Delta Re_x = (0.5 to 1) Re_x,beg read from Zoby et al. (1971),
            Fig. 8, for near sharp cones.
        no_attached_shock: What to do when the cone has no attached conical
            shock (subsonic flight, or a Mach number below detachment):
            "raise" (default), or "zero_heating": return zero heat flux and
            NaN boundary-layer parameters, with the validity check
            "attached_cone_shock" False. The estimates do not apply there;
            "zero_heating" lets a caller march a wall model through such
            points (low-speed convective heating is small).

    Returns:
        Dictionary with per-station arrays ``s``, ``temp_wall``,
        ``q_laminar``, ``q_turbulent``, ``q_wall`` [W/m^2], ``gamma``,
        ``theta``, ``re_theta``, ``re_theta_me``, ``delta`` and ``re_kk``
        (NaN without a roughness criterion), ``temp_ref`` (mode -> array),
        ``radius`` and ``area_per_length`` (2 pi r, dA/ds of the cone);
        ``edge`` (ConeEdgeState), ``transition`` (TransitionResult),
        ``validity`` (list of validity.RangeCheck) and ``model`` (the method
        choices).

    Raises:
        ValueError: If an option is unknown or an input is out of range.
    """

    # validate inputs
    if laminar_method not in HEATING_METHODS["laminar"]:
        raise ValueError(
            f"laminar_method must be one of {HEATING_METHODS['laminar']}: got {laminar_method!r}"
        )
    if turbulent_method not in HEATING_METHODS["turbulent"]:
        raise ValueError(
            f"turbulent_method must be one of {HEATING_METHODS['turbulent']}: "
            f"got {turbulent_method!r}"
        )
    if gas not in THERMO_MODELS:
        raise ValueError(f"gas must be one of {tuple(THERMO_MODELS)}: got {gas!r}")
    if freestream.pr is None:
        raise ValueError("the freestream state needs a Prandtl number")
    s_values = np.atleast_1d(np.asarray(s, dtype=float))
    if (
        s_values.ndim != 1
        or np.any(s_values <= 0.0)
        or np.any(np.diff(s_values) <= 0.0)
    ):
        raise ValueError("s must be a 1D array of positive, increasing running lengths")
    temp_wall_values = np.asarray(temp_wall, dtype=float)
    if temp_wall_values.ndim != 0 and temp_wall_values.shape != s_values.shape:
        raise ValueError(
            f"temp_wall must be one temperature or one per station: got shape "
            f"{temp_wall_values.shape} for {s_values.size} stations"
        )
    if not np.all(np.isfinite(temp_wall_values)) or np.any(temp_wall_values <= 0.0):
        raise ValueError("temp_wall must be finite and positive")
    temp_wall_values = np.broadcast_to(temp_wall_values, s_values.shape).copy()

    if no_attached_shock not in NO_ATTACHED_SHOCK_OPTIONS:
        raise ValueError(
            f"no_attached_shock must be one of {NO_ATTACHED_SHOCK_OPTIONS}: "
            f"got {no_attached_shock!r}"
        )

    # 1. edge state of the sharp cone (perfect gas, Taylor-Maccoll); without an
    # attached shock there is no estimate
    attached = freestream.mach is not None and freestream.mach > 1.0
    if attached:
        try:
            cone_state = cone_edge_state(freestream, half_angle)
        except ValueError:
            attached = False
    if not attached:
        if no_attached_shock == "raise":
            raise ValueError(
                f"no attached conical shock at M = {freestream.mach} for a "
                f"{half_angle} deg cone"
            )
        result = _no_estimate(s_values, temp_wall_values, half_angle, freestream)
    else:
        result = _estimate(
            s_values,
            freestream,
            cone_state,
            half_angle,
            temp_wall_values,
            gas,
            laminar_method,
            turbulent_method,
            turbulent_law,
            cone_m,
            criterion,
            threshold,
            roughness_height,
            intermittency_model,
            transition_length_ratio,
        )

    return result


# --------------------------------------------------
# helpers
# --------------------------------------------------
def _estimate(
    s_values: np.ndarray,
    freestream: FlowState,
    cone_state: ConeEdgeState,
    half_angle: float,
    temp_wall_values: np.ndarray,
    gas: str,
    laminar_method: str,
    turbulent_method: str,
    turbulent_law: str,
    cone_m: float | None,
    criterion: str,
    threshold: float | None,
    roughness_height: float | None,
    intermittency_model: str,
    transition_length_ratio: float,
) -> dict[str, object]:
    """Steps 2 to 5 of compute_cone_heating, with an attached cone shock."""

    edge = cone_state.edge
    table = _gas_table(gas, freestream.transport_model)
    pr = float(freestream.pr)

    # 2. reference-enthalpy heating of both modes (the laminar one also gives theta)
    reference = {}
    for mode in ("laminar", "turbulent"):
        reference[mode] = reference_enthalpy_heating(
            s_values,
            float(edge.pres),
            float(edge.temp),
            float(edge.uvel),
            temp_wall_values,
            table,
            pr,
            mode,
            body="cone",
            turbulent_law=turbulent_law,
            cone_m=cone_m,
        )

    # heat flux of each mode with the chosen method
    q_by_mode = {}
    for mode, method in (("laminar", laminar_method), ("turbulent", turbulent_method)):
        if method == REFERENCE_METHOD:
            q_by_mode[mode] = reference[mode].q_wall
        else:
            q_by_mode[mode] = _cf_ch_heat_flux(
                s_values,
                freestream,
                edge,
                half_angle,
                temp_wall_values,
                mode,
                method,
                cone_m,
            )

    # 3. laminar boundary-layer parameters of the transition criteria
    theta = laminar_momentum_thickness(s_values, reference["laminar"], float(edge.dens))
    re_theta = float(edge.dens) * float(edge.uvel) * theta / float(edge.mu)
    delta = np.full(s_values.shape, np.nan)
    re_kk = np.full(s_values.shape, np.nan)
    x_reda = np.full(s_values.shape, np.nan)
    if criterion_needs_roughness(criterion):
        if roughness_height is None or roughness_height <= 0.0:
            raise ValueError(
                f"criterion {criterion!r} needs a positive roughness_height"
            )
        profile = laminar_profile_estimate(
            theta,
            float(edge.temp),
            reference["laminar"].enth_wall,
            reference["laminar"].enth_recovery,
            table,
        )
        delta = profile.delta
        roughness_state = state_at_height(
            profile,
            roughness_height,
            float(edge.uvel),
            float(edge.pres),
            temp_wall_values,
            theta,
            float(edge.dens),
            table,
        )
        x_reda = roughness_state["x_reda"]
        re_kk = roughness_state["re_kk"]

    # 4. transition front and intermittency-weighted heat flux
    quantities = {
        "s": s_values,
        "re_theta": re_theta,
        "mach_edge": float(edge.mach),
        "delta": delta,
        "re_kk": re_kk,
    }
    options = {"threshold": threshold, "roughness_height": roughness_height}
    transition = evaluate_transition(criterion, quantities, options)
    gamma = intermittency(
        s_values, transition.front_s, intermittency_model, transition_length_ratio
    )
    turbulent_part = gamma > 0.0
    undefined = turbulent_part & ~np.isfinite(q_by_mode["turbulent"])
    if np.any(undefined):
        raise ValueError(
            f"no turbulent estimate at s = {s_values[undefined][0]:g} m: the station is too "
            f"close to the tip (Re* = {reference['turbulent'].re_ref[undefined][0]:.3g})"
        )
    q_wall = np.where(
        turbulent_part,
        (1.0 - gamma) * q_by_mode["laminar"] + gamma * q_by_mode["turbulent"],
        q_by_mode["laminar"],
    )

    # 5. validity of the reference-enthalpy estimates
    temp_ref_max = np.maximum(
        reference["laminar"].temp_ref, reference["turbulent"].temp_ref
    )
    validity = reference_enthalpy_checks(
        float(edge.mach), float(edge.temp), temp_wall_values, temp_ref_max, gas
    )
    validity.append(_attached_check(s_values.shape, True))

    # weak viscous interaction, with the wall state of each station
    dens_wall = float(edge.pres) / (table.r_gas * temp_wall_values)
    re_s_edge = float(edge.dens) * float(edge.uvel) * s_values / float(edge.mu)
    validity.append(
        viscous_interaction_check(
            float(edge.mach),
            re_s_edge,
            dens_wall * table.viscosity(temp_wall_values),
            float(edge.dens) * float(edge.mu),
        )
    )

    # range of the transition criterion
    if roughness_height is None:
        k_over_delta = None
    else:
        k_over_delta = roughness_height / delta
    validity.extend(criterion_checks(criterion, s_values.size, k_over_delta, x_reda))

    # cone geometry of the stations: radius and wetted area per running length
    radius = s_values * math.sin(math.radians(half_angle))
    area_per_length = 2.0 * math.pi * radius

    result = {
        "s": s_values,
        "temp_wall": temp_wall_values,
        "q_laminar": q_by_mode["laminar"],
        "q_turbulent": q_by_mode["turbulent"],
        "q_wall": q_wall,
        "gamma": gamma,
        "theta": theta,
        "re_theta": re_theta,
        "re_theta_me": re_theta / float(edge.mach),
        "delta": delta,
        "re_kk": re_kk,
        "x_reda": x_reda,
        "temp_ref": {mode: reference[mode].temp_ref for mode in reference},
        "enth_recovery": {mode: reference[mode].enth_recovery for mode in reference},
        "radius": radius,
        "area_per_length": area_per_length,
        "edge": cone_state,
        "transition": transition,
        "validity": validity,
        "model": {
            "edge_state": "Taylor-Maccoll, calorically perfect gas (gasdyn)",
            "gas": gas,
            "laminar_method": laminar_method,
            "turbulent_method": turbulent_method,
            "turbulent_law": turbulent_law,
            "cone_m": cone_m,
            "criterion": criterion,
            "threshold": threshold,
            "roughness_height": roughness_height,
            "intermittency_model": intermittency_model,
            "transition_length_ratio": transition_length_ratio,
            "sources": _model_sources(
                gas,
                laminar_method,
                turbulent_method,
                turbulent_law,
                criterion,
                intermittency_model,
            ),
        },
    }

    return result


def _model_sources(
    gas: str,
    laminar_method: str,
    turbulent_method: str,
    turbulent_law: str,
    criterion: str,
    intermittency_model: str,
) -> dict[str, str]:
    """Sources of the model choices of one call (cf_ch methods: see their docs)."""

    # every call: edge state, gas, momentum thickness and cone factors
    sources = {
        "edge_state": MODEL_SOURCES["edge_state"],
        "gas": MODEL_SOURCES[gas],
        "momentum_thickness": MODEL_SOURCES["momentum_thickness"],
        "laminar_cone_factor": MODEL_SOURCES["laminar_cone_factor"],
        "turbulent_cone_factor": MODEL_SOURCES["turbulent_cone_factor"],
    }

    # heat-flux methods
    for mode, method in (("laminar", laminar_method), ("turbulent", turbulent_method)):
        if method == REFERENCE_METHOD:
            sources[f"{mode}_method"] = MODEL_SOURCES["reference_enthalpy"]
        else:
            sources[f"{mode}_method"] = (
                f"flow_theory.cf_ch method {method!r} (see its docstring)"
            )
    if turbulent_method == REFERENCE_METHOD:
        sources["turbulent_law"] = MODEL_SOURCES[turbulent_law]

    # transition criterion and intermittency
    if criterion in MODEL_SOURCES:
        sources["criterion"] = MODEL_SOURCES[criterion]
        sources["intermittency"] = MODEL_SOURCES[intermittency_model]
    if criterion in ("roughness_k_delta", "roughness_re_kk"):
        sources["profile_estimate"] = MODEL_SOURCES["profile_estimate"]

    return sources


def _attached_check(shape: tuple[int, ...], attached: bool) -> RangeCheck:
    """Validity check of the attached conical shock (Taylor-Maccoll solution exists)."""

    check = RangeCheck(
        name="attached_cone_shock",
        inside=np.full(shape, attached),
        limit="attached conical shock (Taylor-Maccoll solution exists)",
        source="Taylor and Maccoll (1933), solved by gasdyn",
    )
    return check


def _no_estimate(
    s: np.ndarray, temp_wall: np.ndarray, half_angle: float, freestream: FlowState
) -> dict[str, object]:
    """Result without an estimate: zero heat flux, NaN parameters, the check False."""

    # zero heat flux, NaN for everything that needs an edge state
    zeros = np.zeros(s.shape)
    nans = np.full(s.shape, np.nan)
    radius = s * math.sin(math.radians(half_angle))
    transition = TransitionResult(
        criterion="none",
        parameter=nans,
        threshold=np.nan,
        exceeded=np.zeros(s.shape, dtype=bool),
        front_index=None,
        front_s=np.nan,
    )
    result = {
        "s": s,
        "temp_wall": temp_wall,
        "q_laminar": zeros,
        "q_turbulent": zeros,
        "q_wall": zeros,
        "gamma": zeros,
        "theta": nans,
        "re_theta": nans,
        "re_theta_me": nans,
        "delta": nans,
        "re_kk": nans,
        "x_reda": nans,
        "temp_ref": {"laminar": nans, "turbulent": nans},
        "enth_recovery": {"laminar": np.nan, "turbulent": np.nan},
        "radius": radius,
        "area_per_length": 2.0 * math.pi * radius,
        "edge": None,
        "transition": transition,
        "validity": [_attached_check(s.shape, False)],
        "model": {"edge_state": f"none: no attached shock at M = {freestream.mach}"},
    }
    return result


def _gas_table(gas: str, transport_spec: object) -> GasTable:
    """Gas table of a gas model and a transport model, built once per pair."""

    # the transport spec holds a dict, so the cache key is its repr
    key = (gas, repr(transport_spec))
    if key not in _GAS_TABLES:
        _GAS_TABLES[key] = build_gas_table(
            gas, transport_model_from_spec(transport_spec)
        )
    table = _GAS_TABLES[key]
    return table


# gas tables built so far, by (gas name, repr of the transport spec)
_GAS_TABLES: dict[tuple[str, str], GasTable] = {}


def _cf_ch_heat_flux(
    s: np.ndarray,
    freestream: FlowState,
    edge: FlowState,
    half_angle: float,
    temp_wall: np.ndarray,
    mode: str,
    method: str,
    cone_m: float | None,
) -> np.ndarray:
    """Heat flux of a cf_ch method (perfect gas), station by station with its wall temperature."""

    # cf_ch takes one wall temperature per call
    visc_model = transport_model_from_spec(freestream.transport_model)
    if cone_m is None:
        cone_m_value = DEFAULT_CONE_M
    else:
        cone_m_value = cone_m
    q_wall = np.empty(s.shape)
    for i in range(s.size):
        result = compute_cf_ch(
            float(s[i]),
            float(edge.re1),
            float(edge.mach),
            float(edge.temp),
            float(temp_wall[i]),
            "isothermal",
            mode=mode,
            method=method,
            gamma=float(edge.gamma),
            pr=float(edge.pr),
            visc_model=visc_model,
            body="cone",
            half_angle=half_angle,
            cone_m=cone_m_value,
            freestream=freestream,
        )
        q_wall[i] = float(result["q_wall"][mode][method][0])

    return q_wall
