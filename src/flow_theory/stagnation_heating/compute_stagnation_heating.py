"""Stagnation-point heat flux of a blunt axisymmetric nose against nose radius.

compute_stagnation_heating evaluates the Sutton-Graves and Fay-Riddell estimates
for one freestream state or several (points along a trajectory) and an array of
nose radii, and returns the heat fluxes with the states used and validity notes.
"""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from flow_state import FlowState

from .fay_riddell import (
    FAY_RIDDELL_PRANDTL,
    fay_riddell_heat_flux,
    newtonian_velocity_gradient,
    stagnation_state,
    wall_state,
)
from .sutton_graves import SUTTON_GRAVES_CONSTANT, sutton_graves_heat_flux
from .validity import fay_riddell_notes, sutton_graves_notes

# --------------------------------------------------
# constants
# --------------------------------------------------

# stagnation-point heating methods, in output order
STAGNATION_HEATING_METHODS = ("sutton_graves", "fay_riddell")


# --------------------------------------------------
# public API
# --------------------------------------------------
def compute_stagnation_heating(
    freestream: FlowState | Sequence[FlowState],
    nose_radius: float | np.ndarray,
    temp_wall: float | Sequence[float],
    method: str | None = None,
    *,
    wall_correction: bool = False,
    lewis_number: float = 1.0,
    dissociation_enthalpy: float = 0.0,
    stagnation: FlowState | Sequence[FlowState] | None = None,
) -> dict[str, object]:
    """Stagnation-point heat flux of a blunt axisymmetric nose in air.

    - ``"sutton_graves"``: q = k (rho_inf / R_n)^(1/2) V^3 (cold wall), with
      ``wall_correction`` times (1 - h_w / h_s); see
      sutton_graves.sutton_graves_heat_flux.
    - ``"fay_riddell"``: equilibrium boundary layer, Newtonian velocity
      gradient; the stagnation state is the calorically perfect one behind a
      normal shock unless ``stagnation`` is given; the wall state is the
      stagnation pressure at T_w; see fay_riddell.fay_riddell_heat_flux.

    Enthalpies: h_s is the freestream total enthalpy (c_p T_0, energy is
    conserved across the shock for any gas model) and h_w = c_p T_w with the
    freestream's c_p. Heat flux is positive into the wall.

    Args:
        freestream: Freestream state, or one state per trajectory point
            (flow-state FlowState with velocity, Mach number, total enthalpy,
            transport model and, for Fay-Riddell, a Prandtl number).
        nose_radius: Nose radius R_n [m], scalar or one-dimensional array.
        temp_wall: Wall temperature T_w [K], one value or one per point.
        method: "sutton_graves", "fay_riddell", or None for both.
        wall_correction: Apply (1 - h_w / h_s) to Sutton-Graves.
        lewis_number: Lewis number Le of the Fay-Riddell Lewis-number term.
        dissociation_enthalpy: Dissociation enthalpy h_D [J/kg] of the
            Lewis-number term (default 0: the term is 1, as for Le = 1).
        stagnation: Stagnation state(s) for Fay-Riddell (FlowState at rest
            with pres, dens and mu, e.g. from a better gas model), one per
            point, or None for the calorically perfect state.

    Returns:
        ``{"methods", "nose_radius", "temp_wall", "q_wall", "notes", ...}``

        ``q_wall`` is a ``method -> array`` map of the heat flux [W/m^2] with
        shape (n_points, n_radii); a single state and a scalar radius give
        shape (1, 1). ``notes`` is a ``method -> [[note, ...] per point]`` map
        of validity notes (empty lists when inside the sources' ranges).
        Always: ``freestream`` (list of states), ``enth_stag`` and
        ``enth_wall`` [J/kg] per point, ``wall_correction``.
        Sutton-Graves: ``sutton_graves_constant`` [kg^(1/2)/m].
        Fay-Riddell: ``stagnation`` and ``wall`` (lists of states),
        ``velocity_gradient`` [1/s] (n_points, n_radii), ``pr``,
        ``lewis_number``, ``dissociation_enthalpy`` and
        ``perfect_gas_stagnation`` (False when the caller gave the states).

    Raises:
        ValueError: If a method is unknown, an input is out of range, or the
            per-point inputs have inconsistent lengths.
    """

    # --------------------------------------------------
    # validate the method selection
    # --------------------------------------------------
    if method is None:
        method_names = list(STAGNATION_HEATING_METHODS)
    else:
        if method not in STAGNATION_HEATING_METHODS:
            raise ValueError(
                f"method must be one of {STAGNATION_HEATING_METHODS}: got {method!r}"
            )
        method_names = [method]

    # --------------------------------------------------
    # per-point inputs: freestream states, wall temperatures, stagnation states
    # --------------------------------------------------
    if isinstance(freestream, FlowState):
        freestreams = [freestream]
    else:
        freestreams = list(freestream)
    n_points = len(freestreams)
    if n_points == 0:
        raise ValueError(
            "freestream must be a FlowState or a non-empty sequence of them"
        )

    # wall temperature: one value for all points, or one per point
    temp_wall_values = np.atleast_1d(np.asarray(temp_wall, dtype=float))
    if temp_wall_values.ndim != 1 or temp_wall_values.size not in (1, n_points):
        raise ValueError(
            f"temp_wall must be one value or one per point ({n_points}): "
            f"got {temp_wall_values.size}"
        )
    if temp_wall_values.size == 1:
        temp_wall_values = np.full(n_points, temp_wall_values[0])
    if not np.all(np.isfinite(temp_wall_values)) or np.any(temp_wall_values <= 0.0):
        raise ValueError(f"temp_wall must be finite and positive: {temp_wall_values}")

    # caller-given stagnation states, one per point
    if stagnation is None:
        given_stagnation = None
    elif isinstance(stagnation, FlowState):
        given_stagnation = [stagnation]
    else:
        given_stagnation = list(stagnation)
    if given_stagnation is not None and len(given_stagnation) != n_points:
        raise ValueError(
            f"stagnation needs one state per point ({n_points}): got {len(given_stagnation)}"
        )

    # --------------------------------------------------
    # validate the nose radii and the Fay-Riddell options
    # --------------------------------------------------
    radius_array = np.asarray(nose_radius, dtype=float)
    if radius_array.ndim == 0:
        radius_values = radius_array.reshape(1)
    elif radius_array.ndim == 1 and radius_array.size > 0:
        radius_values = radius_array
    else:
        raise ValueError("nose_radius must be a scalar or a non-empty 1D array")
    if not np.all(np.isfinite(radius_values)) or np.any(radius_values <= 0.0):
        raise ValueError(f"nose_radius must be finite and positive: {radius_values}")
    if not math.isfinite(lewis_number) or lewis_number <= 0.0:
        raise ValueError(f"lewis_number must be finite and positive: {lewis_number}")
    if not math.isfinite(dissociation_enthalpy) or dissociation_enthalpy < 0.0:
        raise ValueError(
            f"dissociation_enthalpy must be finite and non-negative: {dissociation_enthalpy}"
        )

    # check every freestream state for what the estimates need
    for index, state in enumerate(freestreams):
        if state.uvel is None or state.uvel <= 0.0:
            raise ValueError(f"freestream point {index} needs a positive velocity")
        if state.enth_stag is None:
            raise ValueError(f"freestream point {index} needs the total enthalpy")

    # --------------------------------------------------
    # enthalpies: h_s from the freestream, h_w = c_p T_w
    # --------------------------------------------------
    enth_stag_values = np.array([float(state.enth_stag) for state in freestreams])
    enth_wall_values = np.array(
        [float(state.cp) * temp for state, temp in zip(freestreams, temp_wall_values)]
    )

    # allocate the outputs
    n_radii = radius_values.size
    q_by_method: dict[str, np.ndarray] = {}
    notes_by_method: dict[str, list[list[str]]] = {}

    # --------------------------------------------------
    # Sutton-Graves
    # --------------------------------------------------
    if "sutton_graves" in method_names:
        q_values = np.empty((n_points, n_radii))
        point_notes: list[list[str]] = []
        for index, state in enumerate(freestreams):
            # wall-enthalpy ratio of the optional correction
            if wall_correction:
                ratio = enth_wall_values[index] / enth_stag_values[index]
            else:
                ratio = None

            q_values[index] = sutton_graves_heat_flux(
                state.dens, state.uvel, radius_values, wall_enthalpy_ratio=ratio
            )
            point_notes.append(
                sutton_graves_notes(
                    state,
                    float(temp_wall_values[index]),
                    float(enth_wall_values[index]),
                    wall_correction,
                )
            )
        q_by_method["sutton_graves"] = q_values
        notes_by_method["sutton_graves"] = point_notes

    # --------------------------------------------------
    # Fay-Riddell
    # --------------------------------------------------
    stagnation_states: list[FlowState] = []
    wall_states: list[FlowState] = []
    gradient_values = np.empty((n_points, n_radii))
    pr_value = FAY_RIDDELL_PRANDTL
    if "fay_riddell" in method_names:
        q_values = np.empty((n_points, n_radii))
        point_notes = []
        for index, state in enumerate(freestreams):
            # the Prandtl number of the freestream gas
            if state.pr is None:
                raise ValueError(f"freestream point {index} needs a Prandtl number")
            pr_value = float(state.pr)

            # stagnation state: given, or calorically perfect behind a normal shock
            if given_stagnation is None:
                stag = stagnation_state(state)
            else:
                stag = given_stagnation[index]
                if stag.mu is None:
                    raise ValueError(
                        f"stagnation point {index} needs a viscosity (transport model)"
                    )

            # wall state and Newtonian velocity gradient
            temp_wall_point = float(temp_wall_values[index])
            wall = wall_state(state, stag, temp_wall_point)
            gradient = newtonian_velocity_gradient(
                radius_values, stag.pres, state.pres, stag.dens
            )

            q_values[index] = fay_riddell_heat_flux(
                stag.dens,
                stag.mu,
                wall.dens,
                wall.mu,
                enth_stag_values[index],
                enth_wall_values[index],
                gradient,
                pr=pr_value,
                lewis_number=lewis_number,
                dissociation_enthalpy=dissociation_enthalpy,
            )
            point_notes.append(
                fay_riddell_notes(
                    state,
                    temp_wall_point,
                    stag,
                    given_stagnation is None,
                    pr_value,
                    lewis_number,
                )
            )
            stagnation_states.append(stag)
            wall_states.append(wall)
            gradient_values[index] = gradient
        q_by_method["fay_riddell"] = q_values
        notes_by_method["fay_riddell"] = point_notes

    # --------------------------------------------------
    # build the result dictionary
    # --------------------------------------------------
    result_dict: dict[str, object] = {
        "methods": method_names,
        "nose_radius": radius_values,
        "temp_wall": temp_wall_values,
        "q_wall": q_by_method,
        "notes": notes_by_method,
        "freestream": freestreams,
        "enth_stag": enth_stag_values,
        "enth_wall": enth_wall_values,
        "wall_correction": bool(wall_correction),
    }
    if "sutton_graves" in method_names:
        result_dict["sutton_graves_constant"] = SUTTON_GRAVES_CONSTANT
    if "fay_riddell" in method_names:
        result_dict["stagnation"] = stagnation_states
        result_dict["wall"] = wall_states
        result_dict["velocity_gradient"] = gradient_values
        result_dict["pr"] = pr_value
        result_dict["lewis_number"] = float(lewis_number)
        result_dict["dissociation_enthalpy"] = float(dissociation_enthalpy)
        result_dict["perfect_gas_stagnation"] = given_stagnation is None

    return result_dict
