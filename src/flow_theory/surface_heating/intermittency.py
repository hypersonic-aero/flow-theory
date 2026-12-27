"""Intermittency between laminar and turbulent heating downstream of a transition front.

The heat flux in the transition region is the intermittency-weighted mean of
the laminar and the turbulent heat flux,

    q = (1 - gamma) q_laminar + gamma q_turbulent,

with gamma = 0 upstream of the front s_t and gamma -> 1 downstream of it.
The models differ in the shape of gamma(s) and take the length of the
transition region as L = length_ratio * s_t.
"""

# --------------------------------------------------
# References (full citations: docs/theory):
# Zoby et al. (1971), Eq. (15), p. 21, and Fig. 8, p. 22: quadratic, transition length
# Dhawan and Narasimha (1958) (not checked against the paper)
# linear: no source, for comparison only
# --------------------------------------------------

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math

import numpy as np

# --------------------------------------------------
# constants
# --------------------------------------------------

# Dhawan and Narasimha (1958): gamma = 1 - exp(-0.412 xi^2), xi = (x - x_t) / lambda,
# lambda the distance between gamma = 0.25 and gamma = 0.75
DHAWAN_NARASIMHA_A = 0.412

# xi where the Dhawan-Narasimha gamma reaches 0.99: the end of the region of
# length L, so lambda = L / XI_END
XI_END = math.sqrt(-math.log(0.01) / DHAWAN_NARASIMHA_A)

# intermittency models
INTERMITTENCY_MODELS = ("step", "linear", "quadratic", "dhawan_narasimha")


# --------------------------------------------------
# public API
# --------------------------------------------------
def intermittency(
    s: np.ndarray,
    front_s: float,
    model: str = "dhawan_narasimha",
    length_ratio: float = 1.0,
) -> np.ndarray:
    """Intermittency gamma(s) downstream of a transition front.

    - ``"step"``: gamma = 1 for s >= s_t.
    - ``"linear"``: gamma rises linearly from 0 at s_t to 1 at s_t + L.
    - ``"quadratic"``: gamma = xi^2, xi = (s - s_t) / L, up to 1 at s_t + L:
      the weight of Zoby et al. (1971), Eq. (15), applied to the local
      laminar and turbulent heat flux (Zoby blends the laminar value at s_t
      with the turbulent peak at s_t + L).
    - ``"dhawan_narasimha"``: gamma = 1 - exp(-0.412 xi^2),
      xi = (s - s_t) / lambda, with lambda = L / 3.34 so that gamma = 0.99
      at s_t + L.

    Args:
        s: Running length [m], 1D.
        front_s: Transition front s_t [m], or NaN for no transition.
        model: Intermittency model.
        length_ratio: Length of the transition region over s_t, L / s_t.

    Returns:
        gamma per station in [0, 1] (zeros if front_s is NaN).

    Raises:
        ValueError: If the model is unknown or length_ratio is not positive.
    """

    # validate inputs
    if model not in INTERMITTENCY_MODELS:
        raise ValueError(f"model must be one of {INTERMITTENCY_MODELS}: got {model!r}")
    if not math.isfinite(length_ratio) or length_ratio <= 0.0:
        raise ValueError(f"length_ratio must be finite and positive: {length_ratio}")
    s_values = np.asarray(s, dtype=float)

    # no transition: laminar everywhere
    gamma = np.zeros(s_values.shape)
    if math.isfinite(front_s):
        # distance downstream of the front, and the region length
        distance = np.clip(s_values - front_s, 0.0, None)
        length = length_ratio * front_s

        # shape of gamma over the region; a front at the tip (s_t = 0) has
        # no region and is turbulent everywhere
        if model == "step" or length == 0.0:
            gamma = np.where(s_values >= front_s, 1.0, 0.0)
        elif model == "linear":
            gamma = np.clip(distance / length, 0.0, 1.0)
        elif model == "quadratic":
            gamma = np.clip(distance / length, 0.0, 1.0) ** 2
        else:
            xi = distance * XI_END / length
            gamma = 1.0 - np.exp(-DHAWAN_NARASIMHA_A * xi**2)

    return gamma
