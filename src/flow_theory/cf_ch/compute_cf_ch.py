"""Compute cf/ch skin-friction estimates from x and re1 inputs.

compute_cf_ch works on a given edge state (flat plate, or a cone with its edge
state); compute_cf_ch_cone takes a freestream state and a cone half-angle and
computes the edge state with the Taylor-Maccoll solution first.
"""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from gas_models.transport import (
    TransportModel,
    get_transport_model,
    transport_model_from_spec,
)

from .cf_laminar import LAMINAR_METHODS, cf_laminar, ch_laminar_similarity
from .cf_turbulent import TURBULENT_METHODS, cf_turbulent
from .ch import reynolds_analogy_factor
from .cone import (
    CONE_RULES,
    DEFAULT_CONE_M,
    DEFAULT_CONE_RULE,
    MANGLER_FACTOR,
    VALID_BODIES,
    cone_edge_state,
    surface_distance,
    turbulent_cone_factor,
)
from .wall_quantities import (
    edge_dimensional_state,
    freestream_coefficients,
    wall_units,
)
from .wall_temperature import estimate_adiabatic_wall_temperature

if TYPE_CHECKING:
    from flow_state import FlowState

# --------------------------------------------------
# constants
# --------------------------------------------------
VALID_MODES = ("laminar", "turbulent")

# normalizations of the output coefficients
VALID_NORMALIZATIONS = ("edge", "freestream")


# --------------------------------------------------
# public API
# --------------------------------------------------
def compute_cf_ch(
    x: float | np.ndarray,
    re1: float,
    mach: float,
    temp_edge: float,
    temp_wall: float | None,
    wall_type: str,
    mode: str | None = None,
    method: str | None = None,
    gamma: float = 1.4,
    pr: float = 0.72,
    visc_model: TransportModel | None = None,
    *,
    body: str = "plate",
    half_angle: float | None = None,
    x_coordinate: str = "surface",
    x_offset: float = 0.0,
    cone_rule: str = DEFAULT_CONE_RULE,
    cone_m: float = DEFAULT_CONE_M,
    analogy_factor: float | None = None,
    freestream: FlowState | None = None,
    normalization: str = "edge",
    enthalpy_total: float | None = None,
    wall_spacing_plus: float | None = None,
) -> dict[str, object]:
    """Compute cf/ch at one x location or a 1D x array.

    - If method is provided with one mode: computes that method only.
    - If method is omitted: computes every method in the selected mode(s).
    - If neither mode nor method is provided: computes all methods in both modes.

    The keyword-only options are opt-in; their defaults give the flat plate
    based on edge conditions.

    - ``body = "cone"``: the edge state (mach, temp_edge, re1) is the cone's
      surface state. Laminar: c_f,cone = sqrt(3) c_f,plate at the same Re_s
      (Mangler 1948; White 2006, Eq. 7-83a). Turbulent: ``cone_rule =
      "reynolds"`` (default) gives the plate value at Re_s / (2 + m) (White
      2006, Eq. 7-138; m = 0 is van Driest's 1956 Re/2 rule), ``"factor"``
      c_f,cone = (2 + m)^(m/(m+1)) c_f,plate at the same Re_s (White 2006,
      Eq. 7-139).
    - Running length: Re_x = Re1 s, with s the distance along the wall from
      the (virtual) leading edge or sharp tip; see cone.surface_distance for
      x_coordinate and x_offset.
    - ``analogy_factor``: 2 Ch / cf, default Pr^(-2/3). The laminar
      "similarity" method uses the analogy only if a factor is given; by
      default its Ch and q_w come from the similarity solution, with the
      solution's adiabatic wall temperature in place of T_r.
    - ``freestream``: the freestream state. With it, the dimensional wall shear
      stress and heat flux are returned; with ``normalization = "freestream"``
      also c_f and C_h based on the freestream; with ``wall_spacing_plus`` the
      wall units.

    Args:
        x: Streamwise station [m], as a scalar or 1D array.
        re1: Unit Reynolds number [1/m].
        mach: Edge Mach number.
        temp_edge: Edge temperature [K].
        temp_wall: Isothermal wall temperature [K]. Ignored for an adiabatic
            wall.
        wall_type: Wall boundary condition, ``"adiabatic"`` or ``"isothermal"``.
        mode: "laminar", "turbulent", or None.
        method: Skin-friction method when running a single method, as a string.
        gamma: Specific heat ratio.
        pr: Prandtl number.
        visc_model: Optional flow-state transport model.
        body: "plate" (default) or "cone".
        half_angle: Body half-angle [deg]; required for a cone, also used to
            convert axial x to the surface distance.
        x_coordinate: "surface" (default, x along the wall) or "axial".
        x_offset: Offset added to x to reach the virtual origin [m].
        cone_rule: Turbulent cone rule, "reynolds" (default) or "factor".
        cone_m: Exponent m of the turbulent power law c_f ~ theta^(-m),
            default 1/7.
        analogy_factor: Reynolds-analogy factor 2 Ch / cf, or None for
            Pr^(-2/3) (White 2006, Eqs. 7-41c and 7-122); Hopkins and Inouye
            (1971, pp. 1000-1002) recommend 1.0 for cooled hypersonic walls.
        freestream: Freestream state (flow-state FlowState), or None. Its gas
            constant gives the dimensional edge state.
        normalization: "edge" (default) or "freestream"; "freestream" needs
            ``freestream`` and adds ``cf_freestream`` and ``ch_freestream``.
        enthalpy_total: Total enthalpy H_0 [J/kg] of the freestream Stanton
            number q_w / [rho_inf U_inf (H_0 - c_p T_w)], or None for the
            freestream's c_p T_0, the form c_p (T_0 - T_w).
        wall_spacing_plus: Target wall spacing in wall units (Delta+, e.g. 1),
            or None for no wall units; needs ``freestream``.

    Returns:
        ``{"x", "s", "re_x", "modes", "method_names", "cf", "ch", "temp_wall",
        "wall_type", "body", "x_coordinate", "analogy_factor", ...}``

        ``modes`` is always a list of selected mode names.
        ``method_names`` is always a ``mode -> [method_name, ...]`` map.
        ``cf`` and ``ch`` are always nested ``mode -> method -> values`` maps,
        based on the edge state.
        ``temp_wall`` is always a ``mode -> temperature`` map.
        ``temp_adiabatic_similarity`` is the adiabatic wall temperature [K] in
        the Ch of the "similarity" method, or None if it is not used.
        ``s`` is the running length of Re_x (equal to x by default).
        For a cone: ``half_angle``, ``cone_rule``, ``cone_m`` and
        ``cone_factor`` (the turbulent factor; for the "reynolds" rule the
        divisor 2 + m of Re_s).
        With ``freestream``: ``edge_dimensional`` (dens, uvel, pres, mu, cp, gas_constant),
        ``temp_recovery`` (mode -> T_r of the edge C_h), and ``tau_wall`` and
        ``q_wall`` (q_w > 0 into the wall) as mode -> method -> values maps.
        With freestream normalization: ``cf_freestream``, ``ch_freestream``,
        ``enthalpy_total`` and ``enthalpy_difference`` (mode -> H_0 - c_p T_w).
        With wall units: ``wall_spacing_plus``, ``u_tau``,
        ``viscous_length`` and ``wall_spacing`` as mode -> method -> values.

        Result values are always one-dimensional NumPy arrays. Scalar ``x``
        input produces arrays with shape ``(1,)``.

    Raises:
        ValueError: If an option is unknown, inconsistent with the others
            (e.g. freestream normalization without a freestream state), or
            out of range.
    """

    # --------------------------------------------------
    # validate mode selection
    # --------------------------------------------------
    if mode is None:
        mode_names = list(VALID_MODES)
    else:
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}: got {mode!r}")
        mode_names = [mode]

    # --------------------------------------------------
    # reject ambiguous partial selection across both modes
    # --------------------------------------------------
    if len(mode_names) > 1 and method is not None:
        raise ValueError("method cannot be set when mode is None")

    # --------------------------------------------------
    # validate wall inputs needed to resolve the mode-specific temperature
    # --------------------------------------------------
    if wall_type not in ("adiabatic", "isothermal"):
        raise ValueError("wall_type must be 'adiabatic' or 'isothermal'")
    if wall_type == "isothermal" and temp_wall is None:
        raise ValueError("temp_wall is required when wall_type='isothermal'")
    if wall_type == "isothermal" and np.ndim(temp_wall) != 0:
        raise ValueError(
            "temp_wall must be one temperature; for a wall temperature per station "
            "use flow_theory.surface_heating"
        )

    # --------------------------------------------------
    # validate the opt-in body, coordinate, analogy and normalization options
    # --------------------------------------------------
    if body not in VALID_BODIES:
        raise ValueError(f"body must be one of {VALID_BODIES}: got {body!r}")
    if body == "cone" and half_angle is None:
        raise ValueError("half_angle is required when body='cone'")
    if body == "plate" and half_angle not in (None, 0.0):
        raise ValueError("half_angle applies to body='cone' only")
    if cone_rule not in CONE_RULES:
        raise ValueError(f"cone_rule must be one of {CONE_RULES}: got {cone_rule!r}")
    if normalization not in VALID_NORMALIZATIONS:
        raise ValueError(
            f"normalization must be one of {VALID_NORMALIZATIONS}: got {normalization!r}"
        )
    if normalization == "freestream" and freestream is None:
        raise ValueError("normalization='freestream' needs the freestream state")
    if enthalpy_total is not None and normalization != "freestream":
        raise ValueError("enthalpy_total applies to normalization='freestream' only")
    if wall_spacing_plus is not None and freestream is None:
        raise ValueError("wall units (wall_spacing_plus) need the freestream state")
    analogy_value = reynolds_analogy_factor(pr, analogy_factor)
    cone_factor_value = turbulent_cone_factor(cone_m)

    # --------------------------------------------------
    # convert x to array even when a scalar is provided
    # --------------------------------------------------
    x_array = np.asarray(x, dtype=float)

    if x_array.ndim == 0:
        x_values = x_array.reshape(1)
    elif x_array.ndim == 1:
        x_values = x_array
    else:
        raise ValueError("x must be a scalar or a 1D array")

    # --------------------------------------------------
    # running length s along the wall from the (virtual) origin; for the
    # defaults (surface coordinate, no offset) s is x itself
    # --------------------------------------------------
    body_half_angle = 0.0 if half_angle is None else float(half_angle)
    if x_coordinate == "surface" and x_offset == 0.0:
        s_values = x_values
    else:
        s_values = surface_distance(x_values, body_half_angle, x_coordinate, x_offset)

    # --------------------------------------------------
    # compute re_x from s and re1
    # --------------------------------------------------
    re_x_values = s_values * float(re1)

    # --------------------------------------------------
    # turbulent cone rule: the plate is evaluated at s / (2 + m) for the
    # "reynolds" rule, at s for the "factor" rule (and for a plate)
    # --------------------------------------------------
    if body == "cone" and cone_rule == "reynolds":
        s_turbulent = s_values / (2.0 + cone_m)
    else:
        s_turbulent = s_values

    # --------------------------------------------------
    # choose methods per mode
    # --------------------------------------------------
    method_names_by_mode: dict[str, list[str]] = {}
    for mode_name in mode_names:
        use_all = method is None or len(mode_names) > 1
        if use_all:
            if mode_name == "laminar":
                method_names_by_mode[mode_name] = list(LAMINAR_METHODS)
            else:
                method_names_by_mode[mode_name] = list(TURBULENT_METHODS)
        else:
            assert method is not None
            method_names_by_mode[mode_name] = [method]

    # --------------------------------------------------
    # evaluate each selected mode and method over the full x array
    # --------------------------------------------------
    cf_mode_method_arrays: dict[str, dict[str, np.ndarray]] = {}
    temp_wall_by_mode: dict[str, float] = {}
    for mode_name in mode_names:
        # resolve the wall temperature for this boundary-layer mode
        if wall_type == "isothermal":
            mode_temp_wall = float(temp_wall)
        else:
            mode_temp_wall = estimate_adiabatic_wall_temperature(
                temp_edge=temp_edge,
                mach=mach,
                gamma=gamma,
                pr=pr,
                mode=mode_name,
            )

        temp_wall_by_mode[mode_name] = mode_temp_wall

        method_arrays: dict[str, np.ndarray] = {}
        for method_name in method_names_by_mode[mode_name]:
            if mode_name == "laminar":
                method_arrays[method_name] = cf_laminar(
                    s_values,
                    re1,
                    mach,
                    temp_edge,
                    mode_temp_wall,
                    wall_type,
                    gamma=gamma,
                    pr=pr,
                    method=method_name,
                    visc_model=visc_model,
                )
            else:
                method_arrays[method_name] = cf_turbulent(
                    s_turbulent,
                    re1,
                    mach,
                    temp_edge,
                    mode_temp_wall,
                    wall_type,
                    gamma=gamma,
                    pr=pr,
                    method=method_name,
                    visc_model=visc_model,
                )

        # cone: laminar Mangler factor sqrt(3), turbulent factor (2 + m)^(m/(m+1))
        # (the "reynolds" rule is already in s_turbulent)
        if body == "cone":
            if mode_name == "laminar":
                body_factor = MANGLER_FACTOR
            elif cone_rule == "factor":
                body_factor = cone_factor_value
            else:
                body_factor = 1.0
            for method_name in method_arrays:
                method_arrays[method_name] = body_factor * method_arrays[method_name]

        cf_mode_method_arrays[mode_name] = method_arrays

    # derive Ch from cf via the Reynolds analogy, Ch = RA cf / 2
    ch_mode_method_arrays = {}
    for mode_name in mode_names:
        ch_mode_method_arrays[mode_name] = {
            method_name: 0.5 * analogy_value * values
            for method_name, values in cf_mode_method_arrays[mode_name].items()
        }

    # similarity: Ch from the heat flux of the similarity solution, not from the analogy
    temp_adiabatic_similarity = None
    if analogy_factor is None and "similarity" in cf_mode_method_arrays.get("laminar", {}):
        ch_plate, temp_adiabatic_similarity = ch_laminar_similarity(
            re_x_values,
            mach,
            temp_edge,
            temp_wall_by_mode["laminar"],
            wall_type,
            gamma,
            pr,
            get_transport_model("sutherland") if visc_model is None else visc_model,
        )
        body_factor = MANGLER_FACTOR if body == "cone" else 1.0
        ch_mode_method_arrays["laminar"]["similarity"] = body_factor * ch_plate

    # --------------------------------------------------
    # build the result dictionary
    # --------------------------------------------------
    result_dict = {
        "x": x_values,
        "s": s_values,
        "re_x": re_x_values,
        "modes": mode_names,
        "method_names": method_names_by_mode,
        "cf": cf_mode_method_arrays,
        "ch": ch_mode_method_arrays,
        "temp_wall": temp_wall_by_mode,
        "temp_adiabatic_similarity": temp_adiabatic_similarity,
        "wall_type": wall_type,
        "body": body,
        "x_coordinate": x_coordinate,
        "x_offset": float(x_offset),
        "analogy_factor": analogy_value,
        "normalization": normalization,
    }

    # cone options
    if body == "cone":
        result_dict["half_angle"] = body_half_angle
        result_dict["cone_rule"] = cone_rule
        result_dict["cone_m"] = float(cone_m)
        if cone_rule == "factor":
            result_dict["cone_factor"] = cone_factor_value
        else:
            result_dict["cone_factor"] = 2.0 + cone_m

    # --------------------------------------------------
    # dimensional wall quantities, freestream normalization and wall units
    # --------------------------------------------------
    if freestream is not None:
        wall_dict = _wall_quantities(
            cf_mode_method_arrays,
            ch_mode_method_arrays,
            temp_wall_by_mode,
            re1,
            mach,
            temp_edge,
            gamma,
            pr,
            visc_model,
            freestream,
            normalization,
            enthalpy_total,
            wall_spacing_plus,
            temp_adiabatic_similarity if wall_type == "isothermal" else None,
        )
        result_dict.update(wall_dict)

    # return the computed skin-friction and heat-transfer results
    return result_dict


# --------------------------------------------------
# public API: cf/ch on a sharp cone from the freestream state
# --------------------------------------------------
def compute_cf_ch_cone(
    x: float | np.ndarray,
    freestream: FlowState,
    half_angle: float,
    temp_wall: float | None,
    wall_type: str,
    mode: str | None = None,
    method: str | None = None,
    *,
    x_coordinate: str = "surface",
    x_offset: float = 0.0,
    cone_rule: str = DEFAULT_CONE_RULE,
    cone_m: float = DEFAULT_CONE_M,
    analogy_factor: float | None = None,
    normalization: str = "edge",
    enthalpy_total: float | None = None,
    wall_spacing_plus: float | None = None,
) -> dict[str, object]:
    """Compute cf/ch on a sharp cone at zero angle of attack from the freestream.

    The edge state is the inviscid cone-surface state of the Taylor-Maccoll
    solution (see cone.cone_edge_state); the estimates then follow
    compute_cf_ch with ``body = "cone"``.

    Args:
        x: Stations [m]: surface distance from the virtual sharp tip, or axial
            distance (see x_coordinate and x_offset).
        freestream: Freestream state (flow-state FlowState with a transport
            model and a Prandtl number).
        half_angle: Cone half-angle [deg].
        temp_wall: Isothermal wall temperature [K]. Ignored for an adiabatic
            wall.
        wall_type: ``"adiabatic"`` or ``"isothermal"``.
        mode: "laminar", "turbulent", or None for both.
        method: One method of the selected mode, or None for all.
        x_coordinate: "surface" (default) or "axial".
        x_offset: Offset added to x to reach the virtual sharp tip [m].
        cone_rule: Turbulent cone rule, "reynolds" (default) or "factor".
        cone_m: Exponent m of the turbulent power law, default 1/7.
        analogy_factor: Reynolds-analogy factor 2 Ch / cf, or None for
            Pr^(-2/3).
        normalization: "edge" (default) or "freestream".
        enthalpy_total: Total enthalpy H_0 [J/kg] for the freestream Stanton
            number, or None for the freestream's c_p T_0.
        wall_spacing_plus: Target wall spacing in wall units, or None.

    Returns:
        The compute_cf_ch result, plus ``edge`` (the ConeEdgeState with the
        edge FlowState and the shock angle).

    Raises:
        ValueError: If the freestream state is incomplete, the shock detaches,
            or an option is invalid.
    """

    # inviscid edge state of the cone
    cone_state = cone_edge_state(freestream, half_angle)
    edge = cone_state.edge

    # the viscosity law of the freestream state, also used at the edge and wall
    visc_model = transport_model_from_spec(freestream.transport_model)

    # validate the Prandtl number the estimates need
    if edge.pr is None:
        raise ValueError("the freestream state needs a Prandtl number")

    # estimates on the cone with the edge state
    result_dict = compute_cf_ch(
        x,
        edge.re1,
        edge.mach,
        edge.temp,
        temp_wall,
        wall_type,
        mode=mode,
        method=method,
        gamma=edge.gamma,
        pr=edge.pr,
        visc_model=visc_model,
        body="cone",
        half_angle=half_angle,
        x_coordinate=x_coordinate,
        x_offset=x_offset,
        cone_rule=cone_rule,
        cone_m=cone_m,
        analogy_factor=analogy_factor,
        freestream=freestream,
        normalization=normalization,
        enthalpy_total=enthalpy_total,
        wall_spacing_plus=wall_spacing_plus,
    )
    result_dict["edge"] = cone_state

    return result_dict


# --------------------------------------------------
# helper: dimensional wall quantities of every mode and method
# --------------------------------------------------
def _wall_quantities(
    cf_by_mode: dict[str, dict[str, np.ndarray]],
    ch_by_mode: dict[str, dict[str, np.ndarray]],
    temp_wall_by_mode: dict[str, float],
    re1: float,
    mach: float,
    temp_edge: float,
    gamma: float,
    pr: float,
    visc_model: TransportModel | None,
    freestream: FlowState,
    normalization: str,
    enthalpy_total: float | None,
    wall_spacing_plus: float | None,
    temp_adiabatic_similarity: float | None,
) -> dict[str, object]:
    """Wall shear, heat flux, freestream coefficients and wall units per mode and method.

    tau_w = c_f rho_e u_e^2 / 2 and q_w = C_h rho_e u_e c_p (T_r - T_w), with
    the recovery temperature T_r of the mode (r = sqrt(Pr) laminar,
    Pr^(1/3) turbulent), q_w > 0 into the wall. The Ch of the "similarity"
    method is based on temp_adiabatic_similarity instead, if that is given.
    """

    # the viscosity law of the estimates (the default when none is given)
    if visc_model is None:
        visc_model = get_transport_model("sutherland")

    # dimensional edge state from the gas constant of the freestream gas
    gas_constant = float(freestream.r_gas)
    edge = edge_dimensional_state(mach, temp_edge, re1, gamma, gas_constant, visc_model)
    cp = gamma * gas_constant / (gamma - 1.0)

    # allocate the per-mode maps
    temp_recovery_by_mode: dict[str, float] = {}
    tau_by_mode: dict[str, dict[str, np.ndarray]] = {}
    q_by_mode: dict[str, dict[str, np.ndarray]] = {}
    cf_inf_by_mode: dict[str, dict[str, np.ndarray]] = {}
    ch_inf_by_mode: dict[str, dict[str, np.ndarray]] = {}
    enthalpy_difference_by_mode: dict[str, float] = {}
    u_tau_by_mode: dict[str, dict[str, np.ndarray]] = {}
    viscous_length_by_mode: dict[str, dict[str, np.ndarray]] = {}
    spacing_by_mode: dict[str, dict[str, np.ndarray]] = {}

    for mode_name, cf_by_method in cf_by_mode.items():
        # recovery temperature of the edge Stanton number of this mode
        temp_recovery = estimate_adiabatic_wall_temperature(
            temp_edge=temp_edge,
            mach=mach,
            gamma=gamma,
            pr=pr,
            mode=mode_name,
        )
        temp_recovery_by_mode[mode_name] = temp_recovery
        mode_temp_wall = temp_wall_by_mode[mode_name]

        tau_by_mode[mode_name] = {}
        q_by_mode[mode_name] = {}
        cf_inf_by_mode[mode_name] = {}
        ch_inf_by_mode[mode_name] = {}
        u_tau_by_mode[mode_name] = {}
        viscous_length_by_mode[mode_name] = {}
        spacing_by_mode[mode_name] = {}

        for method_name, cf_values in cf_by_method.items():
            # dimensional wall shear stress and heat flux (into the wall)
            ch_values = ch_by_mode[mode_name][method_name]
            tau_wall = 0.5 * edge.dens * edge.uvel**2 * cf_values
            if method_name == "similarity" and temp_adiabatic_similarity is not None:
                temp_driving = temp_adiabatic_similarity
            else:
                temp_driving = temp_recovery
            q_wall = ch_values * edge.dens * edge.uvel * cp * (temp_driving - mode_temp_wall)
            tau_by_mode[mode_name][method_name] = tau_wall
            q_by_mode[mode_name][method_name] = q_wall

            # coefficients based on the freestream state
            if normalization == "freestream":
                cf_inf, ch_inf, enthalpy_difference = freestream_coefficients(
                    tau_wall,
                    q_wall,
                    freestream,
                    mode_temp_wall,
                    enthalpy_total,
                )
                cf_inf_by_mode[mode_name][method_name] = cf_inf
                ch_inf_by_mode[mode_name][method_name] = ch_inf
                enthalpy_difference_by_mode[mode_name] = enthalpy_difference

            # wall units with the wall pressure equal to the edge pressure
            if wall_spacing_plus is not None:
                units = wall_units(
                    tau_wall,
                    edge.pres,
                    mode_temp_wall,
                    gas_constant,
                    visc_model,
                    wall_spacing_plus,
                )
                u_tau_by_mode[mode_name][method_name] = units.u_tau
                viscous_length_by_mode[mode_name][method_name] = units.viscous_length
                spacing_by_mode[mode_name][method_name] = units.wall_spacing

    # collect the results
    wall_dict: dict[str, object] = {
        "edge_dimensional": {
            "dens": edge.dens,
            "uvel": edge.uvel,
            "pres": edge.pres,
            "mu": edge.mu,
            "cp": cp,
            "gas_constant": gas_constant,
        },
        "temp_recovery": temp_recovery_by_mode,
        "tau_wall": tau_by_mode,
        "q_wall": q_by_mode,
    }
    if normalization == "freestream":
        if enthalpy_total is None:
            enthalpy_value = float(freestream.enth_stag)
        else:
            enthalpy_value = float(enthalpy_total)
        wall_dict["cf_freestream"] = cf_inf_by_mode
        wall_dict["ch_freestream"] = ch_inf_by_mode
        wall_dict["enthalpy_total"] = enthalpy_value
        wall_dict["enthalpy_difference"] = enthalpy_difference_by_mode
    if wall_spacing_plus is not None:
        wall_dict["wall_spacing_plus"] = float(wall_spacing_plus)
        wall_dict["u_tau"] = u_tau_by_mode
        wall_dict["viscous_length"] = viscous_length_by_mode
        wall_dict["wall_spacing"] = spacing_by_mode

    return wall_dict
