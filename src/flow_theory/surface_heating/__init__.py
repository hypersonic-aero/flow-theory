"""Surface heating along a body: reference-enthalpy heat flux for a wall temperature
that varies along the surface, a gas with vibrational excitation, transition
criteria and intermittency, with validity checks."""

from __future__ import annotations

from .compute_cone_heating import (
    HEATING_METHODS,
    MODEL_SOURCES,
    REFERENCE_METHOD,
    compute_cone_heating,
)
from .gas_table import THERMO_MODELS, GasTable, build_gas_table
from .intermittency import INTERMITTENCY_MODELS, intermittency
from .profile_estimate import LaminarProfile, laminar_profile_estimate, state_at_height
from .reference_enthalpy import (
    TURBULENT_LAWS,
    ReferenceHeating,
    laminar_momentum_thickness,
    reference_enthalpy_heating,
)
from .transition_criteria import CRITERIA, TransitionResult, evaluate_transition
from .validity import RangeCheck, reference_enthalpy_checks

__all__ = [
    "CRITERIA",
    "HEATING_METHODS",
    "MODEL_SOURCES",
    "INTERMITTENCY_MODELS",
    "REFERENCE_METHOD",
    "THERMO_MODELS",
    "TURBULENT_LAWS",
    "GasTable",
    "LaminarProfile",
    "RangeCheck",
    "ReferenceHeating",
    "TransitionResult",
    "build_gas_table",
    "compute_cone_heating",
    "evaluate_transition",
    "intermittency",
    "laminar_momentum_thickness",
    "laminar_profile_estimate",
    "reference_enthalpy_checks",
    "reference_enthalpy_heating",
    "state_at_height",
]
