"""Wall-temperature estimates for compressible flat plates."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations


# --------------------------------------------------
# public API
# --------------------------------------------------
def estimate_adiabatic_wall_temperature(
    temp_edge: float,
    mach: float,
    gamma: float,
    pr: float,
    mode: str,
) -> float:
    """Estimate adiabatic wall temperature from the recovery relation.

    T_aw = T_e (1 + r (gamma - 1)/2 M_e^2) with the recovery factor
    r = sqrt(Pr) for laminar flow (Eckert 1955, J. Aeronaut. Sci. 22(8),
    Eq. 5, p. 586; White 2006, Viscous Fluid Flow, 3rd ed., Eq. 7-41a, p. 517,
    and p. 521) and r = Pr^(1/3) for turbulent flow (White 2006, Eq. 7-136,
    p. 559, after Dorrance 1962). Hopkins and Inouye (1971) use r = 0.9 for
    their turbulent evaluation.

    Args:
        temp_edge: Edge temperature [K].
        mach: Edge Mach number.
        gamma: Specific heat ratio.
        pr: Prandtl number.
        mode: Boundary-layer mode, either ``"laminar"`` or ``"turbulent"``.

    Returns:
        Estimated adiabatic wall temperature [K].

    Raises:
        ValueError: If mode is not ``"laminar"`` or ``"turbulent"``.
    """

    # estimate the recovery factor for the selected boundary-layer mode
    if mode == "laminar":
        recovery_factor = pr**0.5
    elif mode == "turbulent":
        recovery_factor = pr ** (1.0 / 3.0)
    else:
        raise ValueError("mode must be 'laminar' or 'turbulent'")

    # estimate adiabatic wall temperature from the recovery relation
    temperature_ratio = 1.0 + recovery_factor * 0.5 * (gamma - 1.0) * mach**2
    temp_wall = temp_edge * temperature_ratio

    return temp_wall
