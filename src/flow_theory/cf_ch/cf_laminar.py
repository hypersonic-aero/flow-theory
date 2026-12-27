"""Laminar skin-friction estimates for compressible flat plates."""

# --------------------------------------------------
# References (full citations: docs/theory):
# Blasius (1908): c_f = 0.664 / sqrt(Re_x)
# Eckert (1955), Eqs. (5)-(6), p. 586: reference temperature
# White (2006), Eq. (7-41b), p. 517: c_f based on the edge density
# Falkner and Skan (1931): similarity equations (solved by simbl)
# --------------------------------------------------

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from gas_models.transport import get_transport_model
from simbl import SimilarityInputs, SolverOptions, solve_similarity

from .validate_cf_ch_inputs import validate_cf_ch_inputs
from .wall_temperature import estimate_adiabatic_wall_temperature

if TYPE_CHECKING:
    from gas_models.transport import TransportModel

# --------------------------------------------------
# registered laminar methods
# --------------------------------------------------
LAMINAR_METHODS = (
    "blasius",
    "eckert_reference",
    "similarity",
)

# --------------------------------------------------
# laminar skin-friction estimate: blasius
# --------------------------------------------------
def _cf_laminar_blasius(re_x: np.ndarray) -> np.ndarray:
    """Incompressible Blasius laminar flat-plate estimate."""

    return 0.664 / re_x**0.5

# --------------------------------------------------
# laminar skin-friction estimate: eckert reference temperature
# --------------------------------------------------
def _cf_laminar_eckert_reference(
    re_x: np.ndarray,
    mach: float,
    temp_edge: float,
    temp_wall: float,
    wall_type: str,
    gamma: float,
    pr: float,
    visc_model: TransportModel,
) -> np.ndarray:
    """Eckert reference-temperature laminar estimate, based on edge conditions.

    The Blasius relation evaluated at the reference temperature T* gives the
    skin friction based on the reference density,

        c_f* = tau_w / (rho* U_e^2 / 2) = 0.664 / sqrt(Re*),
        Re*  = rho* U_e x / mu* = Re_x (rho*/rho_e) (mu_e/mu*).

    Converted to the edge density,

        c_f = (rho*/rho_e) c_f* = 0.664 sqrt(C*) / sqrt(Re_x),
        C*  = rho* mu* / (rho_e mu_e),

    with rho*/rho_e = T_e/T* at constant pressure across the boundary layer.
    An adiabatic wall sits at the laminar recovery temperature,
    T_aw = T_e (1 + sqrt(Pr) (gamma - 1)/2 M_e^2), and temp_wall is ignored.

    Args:
        re_x: Local Reynolds number Re_x = rho_e U_e x / mu_e.
        mach: Edge Mach number.
        temp_edge: Edge temperature [K].
        temp_wall: Wall temperature [K], used for an isothermal wall only.
        wall_type: Wall boundary condition, ``"adiabatic"`` or ``"isothermal"``.
        gamma: Specific heat ratio.
        pr: Prandtl number.
        visc_model: Transport model for the viscosity at T_e and T*.

    Returns:
        Local skin-friction coefficient tau_w / (rho_e U_e^2 / 2).

    References:
        Eckert (1955), Eqs. (5)-(6), p. 586
        White (2006), Eqs. (7-41a) and (7-41b), p. 517
    """

    # an adiabatic wall sits at the laminar recovery temperature, r = sqrt(Pr)
    if wall_type == "adiabatic":
        temp_wall_eckert = estimate_adiabatic_wall_temperature(
            temp_edge=temp_edge,
            mach=mach,
            gamma=gamma,
            pr=pr,
            mode="laminar",
        )
    else:
        temp_wall_eckert = temp_wall

    # reference temperature, Eckert (1955) Eq. (6)
    temp_recovery = estimate_adiabatic_wall_temperature(
        temp_edge=temp_edge, mach=mach, gamma=gamma, pr=pr, mode="laminar"
    )
    t_star = (
        temp_edge
        + 0.5 * (temp_wall_eckert - temp_edge)
        + 0.22 * (temp_recovery - temp_edge)
    )

    # Reynolds number at the reference conditions, Re* = rho* U_e x / mu*
    rho_star_rho_e = temp_edge / t_star
    mu_e_mu_star = visc_model.mu(temp_edge) / visc_model.mu(t_star)
    re_star = re_x * rho_star_rho_e * mu_e_mu_star

    # Blasius at the reference conditions gives c_f* based on rho*;
    # rho*/rho_e converts it to c_f based on the edge density
    cf_star = 0.664 / re_star**0.5
    cf = rho_star_rho_e * cf_star

    return cf

# --------------------------------------------------
# laminar skin-friction estimate: similarity solution
# --------------------------------------------------
def _cf_laminar_similarity(
    re_x: np.ndarray,
    mach: float,
    temp_edge: float,
    temp_wall: float,
    wall_type: str,
    gamma: float,
    pr: float,
    visc_model: TransportModel,
) -> np.ndarray:
    """Laminar skin friction from a Falkner-Skan similarity solve."""

    solution = _solve_flat_plate(
        mach, temp_edge, temp_wall, wall_type, gamma, pr, visc_model
    )
    fpp_wall = float(solution.fpp[0])

    # use the wall temperature solved by simbl for an adiabatic wall
    if wall_type == "adiabatic":
        temp_wall_similarity = temp_edge * float(solution.theta[0])
    else:
        temp_wall_similarity = temp_wall

    # simbl returns f''(0) for the normalized velocity f' = u / u_e.
    # Converting back to engineering local skin friction keeps the explicit
    # wall-to-edge property ratio from the Levy-Lees similarity derivation.
    wall_edge_ratio = _wall_edge_ratio(temp_edge, temp_wall_similarity, visc_model)
    return (2.0**0.5) * wall_edge_ratio * fpp_wall / re_x**0.5

# --------------------------------------------------
# laminar Stanton number: similarity solution
# --------------------------------------------------
def ch_laminar_similarity(
    re_x: np.ndarray,
    mach: float,
    temp_edge: float,
    temp_wall: float,
    wall_type: str,
    gamma: float,
    pr: float,
    visc_model: TransportModel,
) -> tuple[np.ndarray, float]:
    """Laminar flat-plate Stanton number from the similarity solution's own wall heat flux.

    q_w = k_w dT/dy at the wall with the Levy-Lees variable eta gives

        C_h sqrt(Re_x) = C_w theta'(0) / [sqrt(2) Pr (theta_aw - theta_w)],

    with theta = T/T_e, C_w = rho_w mu_w / (rho_e mu_e) and theta_aw from an
    adiabatic solve of the same case. Within 1 % of T_aw, and for an adiabatic
    wall, the ratio is evaluated at T_w = 0.99 T_aw, because heat flux and
    temperature difference both vanish at T_aw.

    Args:
        re_x: Running-length Reynolds numbers.
        mach: Edge Mach number.
        temp_edge: Edge temperature [K].
        temp_wall: Wall temperature [K], used for an isothermal wall only.
        wall_type: ``"adiabatic"`` or ``"isothermal"``.
        gamma: Specific heat ratio.
        pr: Prandtl number.
        visc_model: Viscosity model.

    Returns:
        ch: Stanton number q_w / (rho_e U_e c_p (T_aw - T_w)) at every re_x
        temp_adiabatic: Adiabatic wall temperature T_aw of the solution [K]
    """

    # adiabatic wall temperature of the similarity solution
    adiabatic = _solve_flat_plate(
        mach,
        temp_edge,
        temp_wall,
        "adiabatic",
        gamma,
        pr,
        visc_model,
        guess=_similarity_guess(mach, temp_edge, None, gamma, pr, visc_model),
    )
    temp_adiabatic = temp_edge * float(adiabatic.theta[0])

    # wall temperature at which the ratio of heat flux and temperature difference is taken
    if wall_type == "adiabatic" or abs(temp_wall / temp_adiabatic - 1.0) < 0.01:
        temp_wall_solve = 0.99 * temp_adiabatic
    else:
        temp_wall_solve = temp_wall

    # wall heat flux of the isothermal solution
    solution = _solve_flat_plate(
        mach,
        temp_edge,
        temp_wall_solve,
        "isothermal",
        gamma,
        pr,
        visc_model,
        guess=_similarity_guess(mach, temp_edge, temp_wall_solve, gamma, pr, visc_model),
    )
    wall_edge_ratio = _wall_edge_ratio(temp_edge, temp_wall_solve, visc_model)
    theta_difference = (temp_adiabatic - temp_wall_solve) / temp_edge
    ch_sqrt_re = (
        wall_edge_ratio
        * float(solution.thetap[0])
        / (2.0**0.5 * pr * theta_difference)
    )

    return ch_sqrt_re / re_x**0.5, temp_adiabatic

# --------------------------------------------------
# helpers of the similarity method
# --------------------------------------------------
def _solve_flat_plate(
    mach: float,
    temp_edge: float,
    temp_wall: float,
    wall_type: str,
    gamma: float,
    pr: float,
    visc_model: TransportModel,
    guess: dict[str, float] | None = None,
):
    """Converged simbl solution of the flat plate, optionally from a guess of the wall values."""

    # pass wall temperature only for an isothermal boundary condition
    simbl_temp_wall = temp_wall if wall_type == "isothermal" else None

    # build the flat-plate similarity problem
    inputs = SimilarityInputs(
        mach_edge=mach,
        temp_edge=temp_edge,
        wall_bc=wall_type,
        temp_wall=simbl_temp_wall,
        prandtl=pr,
        gamma=gamma,
        beta=0.0,
        psi_p=0.0,
    )
    options = SolverOptions(bvp_fallback=True)

    # solve the similarity profile once for all streamwise stations
    solution, result = solve_similarity(
        inputs, options, visc_model=visc_model, **(guess or {})
    )
    if not result.converged:
        raise RuntimeError("simbl similarity solve did not converge")

    return solution


def _similarity_guess(
    mach: float,
    temp_edge: float,
    temp_wall: float | None,
    gamma: float,
    pr: float,
    visc_model: TransportModel,
) -> dict[str, float]:
    """Starting wall values for simbl from the reference-temperature method.

    They only save iterations (a cold start can take seconds at high Mach
    numbers); the converged solution does not depend on them. temp_wall = None
    is an adiabatic wall.
    """

    # wall temperature: given, or the recovery temperature for an adiabatic wall
    temp_recovery = estimate_adiabatic_wall_temperature(
        temp_edge=temp_edge, mach=mach, gamma=gamma, pr=pr, mode="laminar"
    )
    temp_wall_guess = temp_recovery if temp_wall is None else temp_wall

    # f''(0) from c_f = sqrt(2) C_w f''(0) / sqrt(Re_x)
    cf_sqrt_re = _cf_laminar_eckert_reference(
        np.ones(1), mach, temp_edge, temp_wall_guess, "isothermal", gamma, pr, visc_model
    )[0]
    wall_edge_ratio = _wall_edge_ratio(temp_edge, temp_wall_guess, visc_model)
    guess = {"initial_fpp": float(cf_sqrt_re / (2.0**0.5 * wall_edge_ratio))}

    # theta(0) of an adiabatic wall, or theta'(0) from the Reynolds analogy
    if temp_wall is None:
        guess["initial_theta_wall"] = temp_wall_guess / temp_edge
    else:
        theta_difference = (temp_recovery - temp_wall) / temp_edge
        guess["initial_thetap_wall"] = float(
            pr ** (1.0 / 3.0) * theta_difference * guess["initial_fpp"]
        )

    return guess


def _wall_edge_ratio(
    temp_edge: float, temp_wall: float, visc_model: TransportModel
) -> float:
    """Wall-to-edge ratio rho_w mu_w / (rho_e mu_e) at constant pressure."""

    rho_w_rho_e = temp_edge / temp_wall
    mu_w_mu_e = visc_model.mu(temp_wall) / visc_model.mu(temp_edge)
    return rho_w_rho_e * mu_w_mu_e

# --------------------------------------------------
# public API: laminar skin-friction coefficient estimate computation
# --------------------------------------------------
def cf_laminar(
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
) -> float | np.ndarray:
    """Compute laminar flat-plate skin friction coefficient

    Args:
        x: Streamwise station [m], as a scalar or one-dimensional array.
        re1: Unit Reynolds number [1/m].
        mach: Edge Mach number.
        temp_edge: Edge temperature [K].
        temp_wall: Wall temperature [K]. Used for an isothermal wall only:
            for an adiabatic wall, ``eckert_reference`` uses the laminar
            recovery temperature (r = sqrt(Pr)) and ``similarity`` the wall
            temperature it solves for.
        wall_type: Wall boundary condition, ``"adiabatic"`` or ``"isothermal"``.
        gamma: Specific heat ratio.
        pr: Prandtl number.
        method: Laminar skin-friction method.
        visc_model: Optional flow-state transport model.

    Returns:
        Local laminar skin-friction coefficient tau_w / (rho_e U_e^2 / 2),
        based on edge conditions for every method, as a float for scalar x
        input, or as an array with the same shape as array x input.

    Raises:
        ValueError: If x is not a scalar or one-dimensional array, or if an
            option is not supported.
    """

    # --------------------------------------------------
    # validate inputs, raise error on common mistakes
    # --------------------------------------------------
    validate_cf_ch_inputs(
        x,
        re1,
        mach,
        temp_edge,
        temp_wall,
        wall_type,
        gamma,
        pr,
    )

    # --------------------------------------------------
    # check if x is a scalar or one-dimensional array
    # --------------------------------------------------
    x_array = np.asarray(x, dtype=float)
    if x_array.ndim == 0:
        # x is scalar -> reshape to one-dimensional array
        scalar_input = True
        x_values = x_array.reshape(1)
    elif x_array.ndim == 1:
        # x is already a one-dimensional array
        scalar_input = False
        x_values = x_array
    else:
        # x is not a scalar or one-dimensional array -> raise an error
        raise ValueError("x must be a scalar or one-dimensional array")

    # --------------------------------------------------
    # ensure a transport model is available for the viscosity calculation
    # --------------------------------------------------
    if visc_model is None:
        visc_model = get_transport_model("sutherland")

    # --------------------------------------------------
    # compute re_x from x and re1
    # --------------------------------------------------
    re_x = x_values * re1

    # --------------------------------------------------
    # validate the selected laminar correlation
    # --------------------------------------------------
    if method not in LAMINAR_METHODS:
        raise ValueError(f"method must be one of {LAMINAR_METHODS}: got {method!r}")

    # --------------------------------------------------
    # dispatch to the selected laminar skin-friction method
    # --------------------------------------------------
    if method == "blasius":
        cf = _cf_laminar_blasius(re_x)
    elif method == "eckert_reference":
        cf = _cf_laminar_eckert_reference(
            re_x,
            mach,
            temp_edge,
            temp_wall,
            wall_type,
            gamma,
            pr,
            visc_model,
        )
    elif method == "similarity":
        cf = _cf_laminar_similarity(
            re_x,
            mach,
            temp_edge,
            temp_wall,
            wall_type,
            gamma,
            pr,
            visc_model,
        )

    # --------------------------------------------------
    # preserve scalar or array behavior from the x input
    # --------------------------------------------------
    if scalar_input:
        cf_out = float(cf[0])
    else:
        cf_out = cf

    # return skin-friction coefficient
    return cf_out
