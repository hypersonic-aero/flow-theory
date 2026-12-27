"""Stanton number estimates for compressible flat plates.

The Stanton number follows from the skin friction with the Reynolds analogy,
Ch = RA cf / 2, by default with RA = Pr^(-2/3). Hopkins and Inouye recommend
RA = 1.0 for cooled walls at hypersonic Mach numbers; any positive RA can be given.

The laminar "similarity" method uses its own wall heat flux instead, unless a
factor is given.

References (full citations: docs/theory):
    White (2006), Eqs. (7-41c), p. 517, and (7-122), p. 555
    Hopkins and Inouye (1971), Eq. (45), p. 1000, and pp. 1000-1002
"""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from gas_models.transport import get_transport_model

from .cf_laminar import cf_laminar, ch_laminar_similarity
from .cf_turbulent import cf_turbulent

if TYPE_CHECKING:
    from gas_models.transport import TransportModel


# --------------------------------------------------
# public API: Reynolds-analogy factor
# --------------------------------------------------
def reynolds_analogy_factor(pr: float, analogy_factor: float | None = None) -> float:
    """Reynolds-analogy factor RA = 2 Ch / cf.

    Args:
        pr: Prandtl number.
        analogy_factor: The factor RA, or None for the default Pr^(-2/3)
            (White 2006, Eqs. 7-41c and 7-122; Hopkins and Inouye 1971,
            Eq. 45). Hopkins and Inouye (1971, pp. 1000-1002) recommend 1.0
            for heat transfer at hypersonic Mach numbers.

    Returns:
        The Reynolds-analogy factor RA.

    Raises:
        ValueError: If analogy_factor is given and not finite and positive.
    """

    # default: the Colburn form Pr^(-2/3)
    if analogy_factor is None:
        factor = pr ** (-2.0 / 3.0)
    else:
        # validate a user-given factor
        if not math.isfinite(analogy_factor) or analogy_factor <= 0.0:
            raise ValueError(
                f"analogy_factor must be finite and positive: {analogy_factor}"
            )
        factor = float(analogy_factor)

    return factor


# --------------------------------------------------
# public API: Stanton number estimates
# --------------------------------------------------
def ch_laminar(
    x: float | np.ndarray,
    re1: float,
    mach: float,
    temp_edge: float,
    temp_wall: float,
    wall_type: str,
    gamma: float = 1.4,
    pr: float = 0.72,
    method: str = "blasius",
    visc_model: TransportModel | None = None,
    analogy_factor: float | None = None,
) -> float | np.ndarray:
    """Laminar flat-plate Stanton number of the selected method.

    The Stanton number follows from c_f and the Reynolds analogy. The
    "similarity" method takes it from the similarity solution instead, unless
    analogy_factor is given.

    Args:
        x: Streamwise station [m], as a scalar or one-dimensional array.
        re1: Unit Reynolds number [1/m].
        mach: Edge Mach number.
        temp_edge: Edge temperature [K].
        temp_wall: Wall temperature [K]. Used for an isothermal wall only,
            see flow_theory.cf_ch.cf_laminar.
        wall_type: Wall boundary condition, ``"adiabatic"`` or ``"isothermal"``.
        gamma: Specific heat ratio.
        pr: Prandtl number.
        method: Laminar skin-friction method.
        visc_model: Viscosity model from flow-state. Defaults to Sutherland
            air. See flow_theory.cf_ch.cf_laminar.
        analogy_factor: Reynolds-analogy factor 2 Ch / cf, or None for
            Pr^(-2/3). See reynolds_analogy_factor.

    Returns:
        Stanton number Ch = q_w / (rho_e U_e c_p (T_r - T_w)), based on edge
        conditions like cf, with q_w > 0 into the wall and the laminar
        recovery temperature T_r (r = sqrt(Pr); for "similarity" without
        analogy_factor the solution's adiabatic wall temperature), as a float
        for scalar x input, or as an array with the same shape as array x input.

    References:
        White (2006), Eq. (7-41c), p. 517
    """

    # compute laminar cf (validates the inputs)
    cf = cf_laminar(
        x,
        re1,
        mach,
        temp_edge,
        temp_wall,
        wall_type,
        gamma=gamma,
        pr=pr,
        method=method,
        visc_model=visc_model,
    )

    # similarity: heat flux of the solution itself; otherwise Ch = RA cf / 2
    if method == "similarity" and analogy_factor is None:
        if visc_model is None:
            visc_model = get_transport_model("sutherland")
        ch, _ = ch_laminar_similarity(
            np.asarray(x, dtype=float) * re1,
            mach,
            temp_edge,
            temp_wall,
            wall_type,
            gamma,
            pr,
            visc_model,
        )
        if ch.ndim == 0:
            ch = float(ch)
    else:
        ch = 0.5 * reynolds_analogy_factor(pr, analogy_factor) * cf
    return ch


def ch_turbulent(
    x: float | np.ndarray,
    re1: float,
    mach: float,
    temp_edge: float,
    temp_wall: float,
    wall_type: str,
    gamma: float = 1.4,
    pr: float = 0.72,
    method: str = "white_christoph",
    visc_model: TransportModel | None = None,
    analogy_factor: float | None = None,
) -> float | np.ndarray:
    """Turbulent flat-plate Stanton number from a turbulent cf method and the Reynolds analogy.

    Args:
        x: Streamwise station [m], as a scalar or one-dimensional array.
        re1: Unit Reynolds number [1/m].
        mach: Edge Mach number.
        temp_edge: Edge temperature [K].
        temp_wall: Wall temperature [K]. Used for an isothermal wall only,
            see flow_theory.cf_ch.cf_turbulent.
        wall_type: Wall boundary condition, ``"adiabatic"`` or ``"isothermal"``.
        gamma: Specific heat ratio.
        pr: Prandtl number.
        method: Turbulent skin-friction method (see TURBULENT_METHODS),
            default "white_christoph".
        visc_model: Viscosity model from flow-state.  See cf_laminar.
        analogy_factor: Reynolds-analogy factor 2 Ch / cf, or None for
            Pr^(-2/3). See reynolds_analogy_factor.

    Returns:
        Stanton number Ch = q_w / (rho_e U_e c_p (T_aw - T_w)), based on edge
        conditions like cf, with q_w > 0 into the wall and the turbulent
        recovery temperature T_aw (r = Pr^(1/3)), as a float for scalar x
        input, or as an array with the same shape as array x input.

    References:
        White (2006), Eq. (7-122), p. 555
        Hopkins and Inouye (1971), Eq. (45), p. 1000, and pp. 1000-1002
    """

    # compute turbulent cf, then apply the Reynolds analogy: Ch = RA cf / 2
    cf = cf_turbulent(
        x,
        re1,
        mach,
        temp_edge,
        temp_wall,
        wall_type,
        gamma=gamma,
        pr=pr,
        method=method,
        visc_model=visc_model,
    )
    ch = 0.5 * reynolds_analogy_factor(pr, analogy_factor) * cf
    return ch
