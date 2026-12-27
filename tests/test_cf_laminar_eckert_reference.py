"""Regression tests for the Eckert reference-temperature laminar cf and Ch."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math

import pytest
from gas_models.transport import get_transport_model

from flow_theory.cf_ch.cf_laminar import cf_laminar
from flow_theory.cf_ch.ch import ch_laminar
from flow_theory.cf_ch.wall_temperature import estimate_adiabatic_wall_temperature

# --------------------------------------------------
# test case: the edge state of simbl's wall_quantities example, Re_x = 1e6
# --------------------------------------------------
X = 0.1
RE1 = 1.0e7
MACH = 4.82
TEMP_EDGE = 79.6957
TEMP_WALL = 300.0
GAMMA = 1.4
PR = 0.72

# largest relative difference of the reference-temperature method to the
# similarity solution for this case (observed: isothermal -0.17 %, adiabatic
# -0.20 %), pinned with a small margin
SIMILARITY_REL_TOL = 3.0e-3

# Ch compares the Reynolds analogy with the heat flux of the similarity solution
# (observed: isothermal -0.21 %, adiabatic -0.40 %)
SIMILARITY_CH_REL_TOL = 5.0e-3


# --------------------------------------------------
# reference-temperature tests
# --------------------------------------------------
def test_eckert_reference_cf_is_based_on_edge_density() -> None:
    """cf should equal 0.664 sqrt(C*) / sqrt(Re_x) at the reference temperature of Eckert (1955), Eq. (6)."""

    # build the reference state of Eckert's relation with r = sqrt(Pr)
    re_x = X * RE1
    visc_model = get_transport_model("sutherland")
    temp_recovery = TEMP_EDGE * (1.0 + math.sqrt(PR) * 0.5 * (GAMMA - 1.0) * MACH**2)
    t_star = TEMP_EDGE + 0.5 * (TEMP_WALL - TEMP_EDGE) + 0.22 * (temp_recovery - TEMP_EDGE)

    # Chapman-Rubesin parameter at the reference temperature, rho* mu* / (rho_e mu_e)
    c_star = (TEMP_EDGE / t_star) * visc_model.mu(t_star) / visc_model.mu(TEMP_EDGE)
    expected_cf = 0.664 * math.sqrt(c_star) / math.sqrt(re_x)

    # evaluate through the public laminar API
    cf_value = cf_laminar(
        x=X,
        re1=RE1,
        mach=MACH,
        temp_edge=TEMP_EDGE,
        temp_wall=TEMP_WALL,
        wall_type="isothermal",
        gamma=GAMMA,
        pr=PR,
        method="eckert_reference",
        visc_model=visc_model,
    )

    # check
    assert cf_value == pytest.approx(expected_cf, rel=1.0e-12)


def test_eckert_reference_follows_gamma_and_pr() -> None:
    """The recovery term of T* uses the given gamma and Pr, here a monatomic gas."""
    gamma, pr, mach = 5.0 / 3.0, 0.67, 10.0
    visc_model = get_transport_model("sutherland")
    temp_recovery = TEMP_EDGE * (1.0 + math.sqrt(pr) * 0.5 * (gamma - 1.0) * mach**2)
    t_star = TEMP_EDGE + 0.5 * (TEMP_WALL - TEMP_EDGE) + 0.22 * (temp_recovery - TEMP_EDGE)
    c_star = (TEMP_EDGE / t_star) * visc_model.mu(t_star) / visc_model.mu(TEMP_EDGE)
    cf_value = cf_laminar(
        X,
        RE1,
        mach,
        TEMP_EDGE,
        TEMP_WALL,
        "isothermal",
        gamma=gamma,
        pr=pr,
        method="eckert_reference",
        visc_model=visc_model,
    )

    # check
    assert cf_value == pytest.approx(0.664 * math.sqrt(c_star / (X * RE1)), rel=1.0e-12)


@pytest.mark.parametrize("wall_type", ["isothermal", "adiabatic"])
def test_eckert_reference_matches_similarity(wall_type: str) -> None:
    """cf and Ch of the reference-temperature method should match the similarity solution."""

    # evaluate cf and Ch with both methods, the similarity one an unmocked simbl solve
    values = {}
    for method in ("eckert_reference", "similarity"):
        inputs = {
            "x": X,
            "re1": RE1,
            "mach": MACH,
            "temp_edge": TEMP_EDGE,
            "temp_wall": TEMP_WALL,
            "wall_type": wall_type,
            "gamma": GAMMA,
            "pr": PR,
            "method": method,
        }
        cf_value = cf_laminar(**inputs)
        ch_value = ch_laminar(**inputs)
        values[method] = (cf_value, ch_value)

    # check
    cf_reference, ch_reference = values["eckert_reference"]
    cf_similarity, ch_similarity = values["similarity"]
    assert cf_reference == pytest.approx(cf_similarity, rel=SIMILARITY_REL_TOL)
    assert ch_reference == pytest.approx(ch_similarity, rel=SIMILARITY_CH_REL_TOL)


def test_eckert_reference_adiabatic_ignores_temp_wall() -> None:
    """An adiabatic wall should use the laminar recovery temperature, not temp_wall."""

    # evaluate the adiabatic wall with two very different wall temperatures
    cf_by_temp_wall = []
    for temp_wall in (150.0, 900.0):
        cf_value = cf_laminar(
            x=X,
            re1=RE1,
            mach=MACH,
            temp_edge=TEMP_EDGE,
            temp_wall=temp_wall,
            wall_type="adiabatic",
            gamma=GAMMA,
            pr=PR,
            method="eckert_reference",
        )
        cf_by_temp_wall.append(cf_value)

    # an isothermal wall at the laminar recovery temperature, r = sqrt(Pr)
    temp_wall_adiabatic = estimate_adiabatic_wall_temperature(
        temp_edge=TEMP_EDGE,
        mach=MACH,
        gamma=GAMMA,
        pr=PR,
        mode="laminar",
    )
    cf_isothermal_at_taw = cf_laminar(
        x=X,
        re1=RE1,
        mach=MACH,
        temp_edge=TEMP_EDGE,
        temp_wall=temp_wall_adiabatic,
        wall_type="isothermal",
        gamma=GAMMA,
        pr=PR,
        method="eckert_reference",
    )

    # check
    assert cf_by_temp_wall[0] == cf_by_temp_wall[1]
    assert cf_by_temp_wall[0] == pytest.approx(cf_isothermal_at_taw, rel=1.0e-12)
