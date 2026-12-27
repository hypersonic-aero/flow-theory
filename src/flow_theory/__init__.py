"""
flow_theory: Theoretical estimates for high-speed aerodynamics.
"""

# --------------------------------------------------
# stdlib imports
# --------------------------------------------------
from importlib.metadata import PackageNotFoundError, version

# --------------------------------------------------
# package imports
# --------------------------------------------------
from flow_theory.boundary_layer import (
    BoundaryLayerThicknessResult,
    compute_boundary_layer_thickness,
)
from flow_theory.cf_ch import (
    cf_laminar,
    cf_turbulent,
    ch_laminar,
    ch_turbulent,
    compute_cf_ch,
    compute_cf_ch_cone,
)
from flow_theory.entropy_layer import (
    entropy_layer_thickness,
    is_swallowed,
    swallowing_distance,
)
from flow_theory.shock import (
    ShockShapeResult,
    ShockStandoffResult,
    compute_shock_shape,
    compute_shock_standoff,
)
from flow_theory.stagnation_heating import compute_stagnation_heating
from flow_theory.surface_heating import compute_cone_heating
from flow_theory.transition import (
    intermittency,
    transition_blunt_delta_wing,
)

# --------------------------------------------------
# load version
# --------------------------------------------------
try:
    # installed package: importlib.metadata reads from the egg-info/dist-info
    __version__ = version("flow-theory")
except PackageNotFoundError:
    try:
        # fallback: setuptools-scm writes _version.py at build/install time
        from flow_theory._version import version as _scm_version  # type: ignore[import]
        __version__ = _scm_version
    except ImportError:
        __version__ = "unknown"

# --------------------------------------------------
# public api
# --------------------------------------------------

__all__ = [
    "__version__",
    "BoundaryLayerThicknessResult",
    "cf_laminar",
    "cf_turbulent",
    "compute_cf_ch",
    "compute_cf_ch_cone",
    "compute_cone_heating",
    "compute_boundary_layer_thickness",
    "ch_laminar",
    "ch_turbulent",
    "entropy_layer_thickness",
    "intermittency",
    "is_swallowed",
    "ShockShapeResult",
    "ShockStandoffResult",
    "compute_shock_shape",
    "compute_shock_standoff",
    "compute_stagnation_heating",
    "swallowing_distance",
    "transition_blunt_delta_wing",
]
