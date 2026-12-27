"""Turbulent skin-friction estimates for compressible flat plates."""

# --------------------------------------------------
# References (full citations: docs/theory):
# van Driest (1956), as in White (2006), Eqs. (7-107), (7-119), (7-121): van Driest II
# Spalding and Chi (1964), Eqs. (25) and (52), pp. 131, 135
# Sommer and Short (1955), as in Hopkins and Inouye (1971), Eqs. (15)-(18), p. 995
# White and Christoph (1972), Eqs. (3), (19), (25), pp. 637-640: factors
# White (2006), Eqs. (6-78) and (7-132), p. 558: White-Christoph friction law
# Schoenherr (1932), Eq. (19), p. 291: average friction of the other methods
# Hopkins and Inouye (1971), Eq. (2), p. 995: average to local friction
# --------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from gas_models.transport import get_transport_model
from scipy.optimize import brentq

from .validate_cf_ch_inputs import validate_cf_ch_inputs
from .wall_temperature import estimate_adiabatic_wall_temperature

if TYPE_CHECKING:
    from gas_models.transport import TransportModel

# --------------------------------------------------
# registered turbulent methods
# --------------------------------------------------
TURBULENT_METHODS = (
    "van_driest_ii",
    "spalding_chi",
    "sommer_short",
    "white_christoph",
)


# --------------------------------------------------
# turbulent compressibility transformation factors
# --------------------------------------------------
@dataclass(frozen=True, slots=True)
class TransformFactors:
    """Compressibility transformation factors evaluated at each station."""

    f_c: np.ndarray
    f_theta: np.ndarray
    f_x: np.ndarray


# --------------------------------------------------
# incompressible relation of the White-Christoph method
# --------------------------------------------------

# White (2006) Eq. (6-78): c_f = 0.455 / ln^2(0.06 Re_x)
WHITE_CF_A = 0.455
WHITE_CF_B = 0.06

# lowest Re_x of the relation: at 0.06 Re_x = e^2 its local slope
# 2 / ln(0.06 Re_x) reaches 1 and it has no meaning below
WHITE_RE_MIN = np.exp(2.0) / WHITE_CF_B


def _cf_inc_white(rex_inc: np.ndarray) -> np.ndarray:
    """Local incompressible skin friction of White (2006), Eq. (6-78)."""

    if np.any(rex_inc <= WHITE_RE_MIN):
        raise ValueError(
            f"white_christoph: transformed Reynolds number {np.min(rex_inc):.3g} is below "
            f"{WHITE_RE_MIN:.0f}: the station is too close to the leading edge"
        )

    return WHITE_CF_A / np.log(WHITE_CF_B * rex_inc) ** 2


# --------------------------------------------------
# helper: arcsin arguments of the van Driest type transformations
# --------------------------------------------------
def _arcsin_arguments(
    a: float,
    b: float,
    method: str,
    mach: float,
    cap_f: float,
    stations: np.ndarray | None,
) -> tuple[float, float]:
    """Return alpha = (2a^2 - b)/D and beta = b/D, D = sqrt(4a^2 + b^2), checked.

    The arguments are never clipped: outside [-1, 1] the transformation is not
    defined for the given state, and an error names the method, the argument
    and the stations.

    Args:
        a: Parameter a of the transformation.
        b: Parameter b of the transformation.
        method: Method name, for the error message.
        mach: Edge Mach number, for the error message.
        cap_f: Wall-to-edge temperature ratio T_w / T_e, for the error message.
        stations: Streamwise stations [m], for the error message, or None.

    Returns:
        (alpha, beta).

    Raises:
        ValueError: If alpha or beta lies outside [-1, 1].
    """

    # compute both arguments
    denom = np.sqrt(4.0 * a**2 + b**2)
    alpha = float((2.0 * a**2 - b) / denom)
    beta = float(b / denom)

    # describe the stations: the arguments depend on the edge state only, so a
    # violation holds at every station
    if stations is None or np.size(stations) == 0:
        station_text = "every station"
    else:
        station_text = (
            f"every station, x = {float(np.min(stations)):.6g} to "
            f"{float(np.max(stations)):.6g} m"
        )

    # check the domain of arcsin, no clipping
    for name, value in (("alpha", alpha), ("beta", beta)):
        if not -1.0 <= value <= 1.0:
            raise ValueError(
                f"{method}: arcsin argument {name} = {value:.6g} is outside [-1, 1] "
                f"at {station_text} (M_e = {mach:.6g}, T_w/T_e = {cap_f:.6g}); "
                "the transformation is not defined for this state"
            )

    return alpha, beta


# --------------------------------------------------
# turbulent skin-friction estimate: incompressible Karman-Schoenherr
# note: this is an average skin-friction coefficient, not a local coefficient
# --------------------------------------------------
def _cf_inc_ave_karman_schoenherr(rex_inc: np.ndarray) -> np.ndarray:
    """Evaluate the averaged incompressible skin-friction relation for a flat plate according to Karman & Schoenherr."""

    # below Re_x = 10^0.242 = 1.75 the relation has no solution C_F < 1
    if np.any(rex_inc <= 10.0**0.242):
        raise ValueError(
            f"transformed Reynolds number {np.min(rex_inc):.3g} is too low for the "
            "Karman-Schoenherr relation: the station is too close to the leading edge"
        )

    # allocate one average skin-friction coefficient per Reynolds number
    cf_inc_ave = np.empty_like(rex_inc, dtype=float)

    # solve the implicit Karman-Schoenherr relation at each Reynolds number
    for idx, rex in np.ndenumerate(rex_inc):
        # define residual function for the implicit Karman-Schoenherr relation
        def residual(cf_value: float) -> float:

            # compute the left-hand side and right-hand side
            lhs = 0.242 / np.sqrt(cf_value)
            # comptue the right-hand side as log10(re_x * cf_value)
            rhs = np.log10(rex * cf_value)

            # residual is the difference between the left-hand side and right-hand side
            res = lhs - rhs

            # return residual
            return res

        # define search bounds for the root-finding method
        cf_inc_ave_lo = 1.0e-12
        cf_inc_ave_hi = 1.0

        # solve for the average skin-friction coefficient using a root-finding method (here brentq)
        cf_inc_ave[idx] = brentq(residual, cf_inc_ave_lo, cf_inc_ave_hi)

    # return the array of average skin-friction coefficients
    return np.asarray(cf_inc_ave, dtype=float)

# --------------------------------------------------
# turbulent compressibility transform: van Driest II
# --------------------------------------------------
def _van_driest_ii_transform_factors(
    re_x: np.ndarray,
    mach: float,
    temp_wall: float,
    temp_edge: float,
    gamma: float,
    pr: float,
    visc_model: TransportModel,
    stations: np.ndarray | None = None,
) -> TransformFactors:
    """Return van Driest II compressibility transformation factors."""

    # return the exact incompressible limit before evaluating the singular transform
    if mach == 0.0:
        ones = np.ones_like(re_x, dtype=float)
        return TransformFactors(f_c=ones, f_theta=ones, f_x=ones)

    # compute the transformation inputs from the physical flow conditions
    m = 0.5 * (gamma - 1.0) * mach**2
    r = pr ** (1.0 / 3.0)
    cap_f = temp_wall / temp_edge

    a = np.sqrt(m * r / cap_f)
    b = (1.0 + r * m - cap_f) / cap_f
    alpha, beta = _arcsin_arguments(a, b, "van_driest_ii", mach, cap_f, stations)

    f_c = r * m / (np.arcsin(alpha) + np.arcsin(beta)) ** 2
    f_theta = visc_model.mu(temp_edge) / visc_model.mu(temp_wall)
    f_x = f_theta / f_c

    factors = TransformFactors(
        f_c=np.full_like(re_x, f_c, dtype=float),
        f_theta=np.full_like(re_x, f_theta, dtype=float),
        f_x=np.full_like(re_x, f_x, dtype=float),
    )

    return factors

# --------------------------------------------------
# turbulent compressibility transform: Spalding-Chi
# --------------------------------------------------
def _spalding_chi_transform_factors(
    re_x: np.ndarray,
    mach: float,
    temp_wall: float,
    temp_edge: float,
    gamma: float,
    pr: float,
    stations: np.ndarray | None = None,
) -> TransformFactors:
    """Return Spalding-Chi compressibility transformation factors."""

    # return the exact incompressible limit before evaluating the singular transform
    if mach == 0.0:
        ones = np.ones_like(re_x, dtype=float)
        return TransformFactors(f_c=ones, f_theta=ones, f_x=ones)

    # compute the transformation inputs from the physical flow conditions
    m = 0.5 * (gamma - 1.0) * mach**2
    r = pr ** (1.0 / 3.0)
    cap_f = temp_wall / temp_edge

    taw_te = 1.0 + r * m
    cap_f_aw = cap_f / taw_te

    a = np.sqrt(m * r / cap_f)
    b = (1.0 + r * m - cap_f) / cap_f
    alpha, beta = _arcsin_arguments(a, b, "spalding_chi", mach, cap_f, stations)

    f_c = r * m / (np.arcsin(alpha) + np.arcsin(beta)) ** 2
    f_theta = 1.0 / (cap_f**0.702 * cap_f_aw**0.772)
    f_x = f_theta / f_c

    factors = TransformFactors(
        f_c=np.full_like(re_x, f_c, dtype=float),
        f_theta=np.full_like(re_x, f_theta, dtype=float),
        f_x=np.full_like(re_x, f_x, dtype=float),
    )

    return factors

# --------------------------------------------------
# turbulent compressibility transform: Sommer-Short
# --------------------------------------------------
def _sommer_short_transform_factors(
    re_x: np.ndarray,
    mach: float,
    temp_wall: float,
    temp_edge: float,
    gamma: float,
    pr: float,
    visc_model: TransportModel,
) -> TransformFactors:
    """Return Sommer-Short compressibility transformation factors."""

    # mark shared interface parameters that are not used by this method
    del gamma, pr

    # return the exact incompressible limit
    if mach == 0.0:
        ones = np.ones_like(re_x, dtype=float)
        return TransformFactors(f_c=ones, f_theta=ones, f_x=ones)

    # compute the empirical Sommer-Short reference temperature
    wall_edge_temp_ratio = temp_wall / temp_edge
    reference_temp_ratio = 1.0 + 0.035 * mach**2 + 0.45 * (wall_edge_temp_ratio - 1.0)
    reference_temp = reference_temp_ratio * temp_edge

    # compute the compressibility transformation factors
    f_c = reference_temp_ratio
    f_theta = visc_model.mu(temp_edge) / visc_model.mu(reference_temp)
    f_x = f_theta / f_c

    factors = TransformFactors(
        f_c=np.full_like(re_x, f_c, dtype=float),
        f_theta=np.full_like(re_x, f_theta, dtype=float),
        f_x=np.full_like(re_x, f_x, dtype=float),
    )

    return factors

# --------------------------------------------------
# turbulent compressibility transform: White-Christoph
# --------------------------------------------------
def _white_christoph_transform_factors(
    re_x: np.ndarray,
    mach: float,
    temp_wall: float,
    temp_edge: float,
    gamma: float,
    pr: float,
    visc_model: TransportModel,
    stations: np.ndarray | None = None,
) -> TransformFactors:
    """Return White-Christoph compressibility transformation factors.

    The compressibility parameter contains the recovery factor r, as in
    White and Christoph (1972), Eq. (3), p. 637: a = sqrt(r m / F). With r in
    a, the arcsin arguments lie inside [-1, 1] for every T_w/T_e > 0.
    """

    # return the exact incompressible limit before evaluating the singular transform
    if mach == 0.0:
        ones = np.ones_like(re_x, dtype=float)
        return TransformFactors(f_c=ones, f_theta=ones, f_x=ones)

    # compute the transformation inputs from the physical flow conditions
    m = 0.5 * (gamma - 1.0) * mach**2
    r = pr ** (1.0 / 3.0)
    cap_f = temp_wall / temp_edge

    taw_te = 1.0 + r * m
    cap_f_aw = cap_f / taw_te

    # compressibility parameter with the recovery factor (White & Christoph
    # 1972, Eq. 3: r u*^2 / (2 c_p T_w)), and the heat-transfer parameter
    a = np.sqrt(r * m / cap_f)
    b = (1.0 - cap_f_aw) / cap_f_aw
    alpha, beta = _arcsin_arguments(a, b, "white_christoph", mach, cap_f, stations)

    cap_s = np.sqrt(cap_f / cap_f_aw - 1.0) / (np.arcsin(alpha) + np.arcsin(beta))
    f_c = cap_s**2
    viscosity_ratio = visc_model.mu(temp_edge) / visc_model.mu(temp_wall)
    f_x = viscosity_ratio * np.sqrt(1.0 / cap_f) / cap_s
    f_theta = f_x * f_c

    factors = TransformFactors(
        f_c=np.full_like(re_x, f_c, dtype=float),
        f_theta=np.full_like(re_x, f_theta, dtype=float),
        f_x=np.full_like(re_x, f_x, dtype=float),
    )

    return factors

# --------------------------------------------------
# turbulent compressibility transform dispatcher
# --------------------------------------------------
def _compressible_transform_factors(
    re_x: np.ndarray,
    mach: float,
    temp_wall: float,
    temp_edge: float,
    gamma: float,
    pr: float,
    method: str,
    visc_model: TransportModel,
    stations: np.ndarray | None = None,
) -> TransformFactors:
    """Return compressible-to-incompressible transform factors."""

    if method == "van_driest_ii":
        factors = _van_driest_ii_transform_factors(
            re_x,
            mach,
            temp_wall,
            temp_edge,
            gamma,
            pr,
            visc_model,
            stations=stations,
        )
    elif method == "spalding_chi":
        factors = _spalding_chi_transform_factors(
            re_x,
            mach,
            temp_wall,
            temp_edge,
            gamma,
            pr,
            stations=stations,
        )
    elif method == "sommer_short":
        factors = _sommer_short_transform_factors(
            re_x,
            mach,
            temp_wall,
            temp_edge,
            gamma,
            pr,
            visc_model,
        )
    elif method == "white_christoph":
        factors = _white_christoph_transform_factors(
            re_x,
            mach,
            temp_wall,
            temp_edge,
            gamma,
            pr,
            visc_model,
            stations=stations,
        )
    else:
        raise ValueError(f"Unknown turbulent method: {method!r}")

    return factors


# --------------------------------------------------
# public API: turbulent skin-friction coefficient estimate computation
# --------------------------------------------------
def cf_turbulent(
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
) -> float | np.ndarray:
    """Compute turbulent flat-plate skin friction.

    Args:
        x: Streamwise station [m], as a scalar or one-dimensional array.
        re1: Unit Reynolds number [1/m].
        mach: Edge Mach number.
        temp_edge: Edge temperature [K].
        temp_wall: Wall temperature [K]. Used for an isothermal wall only:
            an adiabatic wall uses the turbulent recovery temperature
            (r = Pr^(1/3)).
        wall_type: Wall boundary condition, ``"adiabatic"`` or ``"isothermal"``.
        gamma: Specific heat ratio.
        pr: Prandtl number.
        method: Turbulent skin-friction method.
        visc_model: Optional flow-state transport model.

    Returns:
        Local turbulent skin-friction coefficient as a float for scalar x input,
        or as an array with the same shape as array x input.

    Raises:
        ValueError: If x is not a scalar or one-dimensional array, if an
            option is not supported, or if an arcsin argument of the
            transformation lies outside [-1, 1] (the error names the method,
            the argument and the stations).
    """

    # --------------------------------------------------
    # validate physical inputs, raise error on common mistakes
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
        scalar_input = True
        x_values = x_array.reshape(1)
    elif x_array.ndim == 1:
        scalar_input = False
        x_values = x_array
    else:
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
    # validate the selected turbulent correlation
    # --------------------------------------------------
    if method not in TURBULENT_METHODS:
        raise ValueError(f"method must be one of {TURBULENT_METHODS}: got {method!r}")

    # --------------------------------------------------
    # resolve the wall temperature: an adiabatic wall sits at the turbulent
    # recovery temperature (r = Pr^(1/3), the recovery factor the transforms
    # use), whatever temp_wall says
    # --------------------------------------------------
    if wall_type == "adiabatic":
        temp_wall_turbulent = estimate_adiabatic_wall_temperature(
            temp_edge=temp_edge,
            mach=mach,
            gamma=gamma,
            pr=pr,
            mode="turbulent",
        )
    else:
        temp_wall_turbulent = temp_wall

    # --------------------------------------------------
    # compute the compressible transformation factors
    # --------------------------------------------------
    factors = _compressible_transform_factors(
        re_x,
        mach,
        temp_wall_turbulent,
        temp_edge,
        gamma,
        pr,
        method,
        visc_model,
        stations=x_values,
    )

    # --------------------------------------------------
    # convert the reynolds number to the incompressible equivalent using the transformation factor f_x
    # --------------------------------------------------
    re_x_inc = factors.f_x * re_x

    # --------------------------------------------------
    # compute the incompressible local skin-friction coefficient
    # --------------------------------------------------
    if method == "white_christoph":
        # White's own relation: together with the factors this is White (2006) Eq. (7-132)
        cf_local_inc = _cf_inc_white(re_x_inc)
    else:
        # average Karman-Schoenherr coefficient, converted to local skin friction with
        # the derivative of the average relation (Hopkins & Inouye 1971, Eq. 2, p. 995)
        cf_inc_ave = _cf_inc_ave_karman_schoenherr(re_x_inc)
        num = 0.242 * cf_inc_ave
        den = 0.242 + 0.8686 * np.sqrt(cf_inc_ave)
        cf_local_inc = num / den

    # --------------------------------------------------
    # convert the incompressible local skin-friction coefficient to the compressible local skin-friction coefficient using the transformation factor f_c
    # --------------------------------------------------
    cf = np.asarray(cf_local_inc / factors.f_c, dtype=float)

    # --------------------------------------------------
    # preserve scalar or array behavior from the x input
    # --------------------------------------------------
    if scalar_input:
        cf_out = float(cf[0])
    else:
        cf_out = cf

    # return skin-friction coefficient
    return cf_out
