"""Transition criteria along a body: does the boundary layer transition, and where.

Each criterion compares a parameter of the laminar boundary layer with a
threshold at every station. The transition front is the first station (from
the tip) where the parameter exceeds the threshold; the boundary layer is
taken as transitional from there on. Criteria are registered by name in
CRITERIA, so a new one needs one function and one registry entry.
"""

# --------------------------------------------------
# References: see SOURCES below (one entry per criterion).
# --------------------------------------------------

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


# --------------------------------------------------
# result type
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class TransitionResult:
    """Outcome of one transition criterion at every station.

    Attributes:
        criterion: Name of the criterion.
        parameter: The criterion parameter per station (NaN where not defined).
        threshold: Threshold the parameter is compared with (NaN for the
            forced "laminar" and "turbulent" criteria).
        exceeded: Parameter above the threshold, per station.
        front_index: Index of the first station where the threshold is
            exceeded, or None if nowhere.
        front_s: Running length of the front [m], or NaN if none.
    """

    criterion: str
    parameter: np.ndarray
    threshold: float
    exceeded: np.ndarray
    front_index: int | None
    front_s: float


# --------------------------------------------------
# criterion functions: (quantities, options) -> (parameter, threshold)
#
# quantities holds per-station arrays of the laminar boundary layer:
# "s", "re_theta", "mach_edge" (scalar), "delta", "re_kk"
# --------------------------------------------------
def _laminar(quantities: dict, options: dict) -> tuple[np.ndarray, float]:
    """Forced laminar flow: the parameter is never above the threshold."""

    parameter = np.full(np.shape(quantities["s"]), -np.inf)
    return parameter, np.nan


def _turbulent(quantities: dict, options: dict) -> tuple[np.ndarray, float]:
    """Forced turbulent flow from the tip: the parameter is always above."""

    parameter = np.full(np.shape(quantities["s"]), np.inf)
    return parameter, np.nan


def _re_theta_me(quantities: dict, options: dict) -> tuple[np.ndarray, float]:
    """Smooth-wall criterion Re_theta / M_e > threshold."""

    parameter = quantities["re_theta"] / quantities["mach_edge"]
    threshold = float(options["threshold"])
    return parameter, threshold


def _roughness_k_delta(quantities: dict, options: dict) -> tuple[np.ndarray, float]:
    """Discrete-roughness criterion (Re_theta / M_e) (k / delta) > threshold."""

    k = float(options["roughness_height"])
    parameter = (
        quantities["re_theta"] / quantities["mach_edge"] * (k / quantities["delta"])
    )
    threshold = float(options["threshold"])
    return parameter, threshold


def _roughness_re_kk(quantities: dict, options: dict) -> tuple[np.ndarray, float]:
    """Distributed-roughness criterion Re_kk = rho_k u_k k / mu_w > threshold."""

    parameter = np.asarray(quantities["re_kk"], dtype=float)
    threshold = float(options["threshold"])
    return parameter, threshold


# --------------------------------------------------
# registry
# --------------------------------------------------

# name -> (function, required option names)
CRITERIA: dict[
    str, tuple[Callable[[dict, dict], tuple[np.ndarray, float]], tuple[str, ...]]
] = {
    "laminar": (_laminar, ()),
    "turbulent": (_turbulent, ()),
    "re_theta_me": (_re_theta_me, ("threshold",)),
    "roughness_k_delta": (_roughness_k_delta, ("threshold", "roughness_height")),
    "roughness_re_kk": (_roughness_re_kk, ("threshold", "roughness_height")),
}


# --------------------------------------------------
# public API
# --------------------------------------------------
def criterion_needs_roughness(criterion: str) -> bool:
    """True if the criterion needs a roughness height (and the profile estimate)."""

    # check: known criterion
    if criterion not in CRITERIA:
        raise ValueError(
            f"criterion must be one of {tuple(CRITERIA)}: got {criterion!r}"
        )

    needs = "roughness_height" in CRITERIA[criterion][1]
    return needs


def evaluate_transition(
    criterion: str, quantities: dict, options: dict
) -> TransitionResult:
    """Evaluate a transition criterion at every station and locate the front.

    Args:
        criterion: Name in CRITERIA.
        quantities: Per-station laminar boundary-layer quantities ("s",
            "re_theta", "mach_edge", and "delta", "re_kk" for the roughness
            criteria).
        options: Criterion options ("threshold", "roughness_height").

    Returns:
        TransitionResult.

    Raises:
        ValueError: If the criterion is unknown or an option is missing.
    """

    # validate the criterion and its options
    if criterion not in CRITERIA:
        raise ValueError(
            f"criterion must be one of {tuple(CRITERIA)}: got {criterion!r}"
        )
    function, required = CRITERIA[criterion]
    missing = [name for name in required if options.get(name) is None]
    if missing:
        raise ValueError(f"criterion {criterion!r} needs the options {missing}")

    # parameter and threshold at every station
    parameter, threshold = function(quantities, options)
    if np.isnan(threshold):
        exceeded = parameter > 0.0
    else:
        exceeded = parameter > threshold

    # front: the first station from the tip where the threshold is exceeded
    s_values = np.asarray(quantities["s"], dtype=float)
    front_index = None
    front_s = np.nan
    if np.any(exceeded):
        front_index = int(np.argmax(exceeded))
        front_s = float(s_values[front_index])

    # forced turbulent flow starts at the tip (s = 0), not at the first
    # station, so that the intermittency is 1 at every station
    if criterion == "turbulent":
        front_s = 0.0

    result = TransitionResult(
        criterion=criterion,
        parameter=np.asarray(parameter, dtype=float),
        threshold=threshold,
        exceeded=exceeded,
        front_index=front_index,
        front_s=front_s,
    )

    return result
