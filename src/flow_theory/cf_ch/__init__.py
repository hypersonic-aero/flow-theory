"""cf/ch estimates for compressible flat plates and sharp cones."""

from __future__ import annotations

from .cf_laminar import LAMINAR_METHODS, cf_laminar
from .cf_turbulent import TURBULENT_METHODS, cf_turbulent
from .ch import ch_laminar, ch_turbulent, reynolds_analogy_factor
from .compute_cf_ch import (
    VALID_MODES,
    VALID_NORMALIZATIONS,
    compute_cf_ch,
    compute_cf_ch_cone,
)
from .cone import (
    CONE_RULES,
    MANGLER_FACTOR,
    VALID_BODIES,
    X_COORDINATES,
    ConeEdgeState,
    cone_edge_state,
    surface_distance,
    turbulent_cone_factor,
)
from .wall_quantities import (
    EdgeDimensional,
    WallUnits,
    edge_dimensional_state,
    freestream_coefficients,
    wall_units,
)
from .wall_temperature import estimate_adiabatic_wall_temperature

__all__ = [
    "VALID_MODES",
    "VALID_NORMALIZATIONS",
    "VALID_BODIES",
    "CONE_RULES",
    "X_COORDINATES",
    "MANGLER_FACTOR",
    "LAMINAR_METHODS",
    "TURBULENT_METHODS",
    "ConeEdgeState",
    "EdgeDimensional",
    "WallUnits",
    "compute_cf_ch",
    "compute_cf_ch_cone",
    "cone_edge_state",
    "cf_laminar",
    "cf_turbulent",
    "ch_laminar",
    "ch_turbulent",
    "edge_dimensional_state",
    "estimate_adiabatic_wall_temperature",
    "freestream_coefficients",
    "reynolds_analogy_factor",
    "surface_distance",
    "turbulent_cone_factor",
    "wall_units",
]
