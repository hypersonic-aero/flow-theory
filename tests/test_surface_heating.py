"""Tests for surface_heating: reference-enthalpy heat flux with a wall temperature that
varies along x, gas tables, profile estimate, transition criteria, intermittency and
validity checks."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import math

import numpy as np
import pytest
from flow_state import from_mach_pres_temp
from gas_models.thermo import ParkAir, PerfectGas
from gas_models.transport import Sutherland

from flow_theory.cf_ch import compute_cf_ch_cone
from flow_theory.surface_heating import (
    build_gas_table,
    compute_cone_heating,
    evaluate_transition,
    intermittency,
    laminar_momentum_thickness,
    laminar_profile_estimate,
    reference_enthalpy_heating,
)

# stations of the tests [m]
S = np.linspace(0.05, 3.0, 60)


@pytest.fixture(scope="module")
def perfect_table():
    """Gas table of perfect air with Sutherland viscosity."""
    return build_gas_table("perfect_air", Sutherland.air())


@pytest.fixture(scope="module")
def park_table():
    """Gas table of ParkAir with Sutherland viscosity."""
    return build_gas_table("park_air", Sutherland.air())


def freestream(mach: float, pres: float = 500.0, temp: float = 230.0):
    """Freestream state of perfect air with Sutherland viscosity and Pr = 0.71."""
    return from_mach_pres_temp(
        mach, pres, temp, PerfectGas.air(), transport=Sutherland.air(), pr=0.71
    )


# --------------------------------------------------
# gas tables
# --------------------------------------------------
def test_gas_table_matches_gas_models(park_table) -> None:
    """Table enthalpy and its inverse agree with gas-models to 1e-6."""
    gas = ParkAir.air()
    for temp in (250.0, 1234.5, 4321.0):
        assert park_table.enthalpy(temp) == pytest.approx(
            gas.enthalpy(temp, 1e5), rel=1e-6
        )
        enth = gas.enthalpy(temp, 1e5)
        assert park_table.temperature(enth) == pytest.approx(temp, rel=1e-6)


def test_gas_table_refuses_extrapolation(perfect_table) -> None:
    """Values outside the table raise ValueError."""
    with pytest.raises(ValueError, match="outside the gas table"):
        perfect_table.enthalpy(1.0)


# --------------------------------------------------
# reference-enthalpy heat flux
# --------------------------------------------------
def test_laminar_matches_cf_ch_eckert_reference(perfect_table) -> None:
    """Perfect gas, laminar cone: within 2 percent of cf_ch's eckert_reference (White's T* form)."""
    state = freestream(8.0)
    cone = compute_cf_ch_cone(
        S, state, 7.0, 600.0, "isothermal", mode="laminar", method="eckert_reference"
    )
    edge = cone["edge"].edge
    heating = reference_enthalpy_heating(
        S, edge.pres, edge.temp, edge.uvel, 600.0, perfect_table, 0.71, "laminar"
    )
    ratio = heating.q_wall / cone["q_wall"]["laminar"]["eckert_reference"]
    assert np.allclose(ratio, 1.0, atol=0.02)


def test_array_wall_temperature_equals_station_by_station(park_table) -> None:
    """A wall-temperature array gives the same heat flux as one call per station."""
    temp_wall = np.linspace(1500.0, 600.0, S.size)
    together = reference_enthalpy_heating(
        S, 200.0, 600.0, 4000.0, temp_wall, park_table, 0.71, "turbulent"
    )
    for i in (0, 17, S.size - 1):
        alone = reference_enthalpy_heating(
            S[i : i + 1],
            200.0,
            600.0,
            4000.0,
            temp_wall[i],
            park_table,
            0.71,
            "turbulent",
        )
        assert together.q_wall[i] == pytest.approx(alone.q_wall[0], rel=1e-12)


def test_vibration_changes_nothing_when_cold(perfect_table, park_table) -> None:
    """At 220 to 300 K ParkAir and perfect air agree to 1e-3 (O2 vibration adds about 1e-4)."""
    args = (S, 3000.0, 220.0, 300.0, 230.0)
    q_perfect = reference_enthalpy_heating(*args, perfect_table, 0.71, "laminar").q_wall
    q_park = reference_enthalpy_heating(*args, park_table, 0.71, "laminar").q_wall
    assert np.allclose(q_park, q_perfect, rtol=1e-3)


def test_heat_flux_vanishes_at_recovery(park_table) -> None:
    """A wall at the recovery enthalpy gets no heat flux."""
    lam = reference_enthalpy_heating(
        S, 200.0, 500.0, 3000.0, 400.0, park_table, 0.71, "laminar"
    )
    temp_r = float(park_table.temperature(lam.enth_recovery))
    at_recovery = reference_enthalpy_heating(
        S, 200.0, 500.0, 3000.0, temp_r, park_table, 0.71, "laminar"
    )
    assert np.max(np.abs(at_recovery.q_wall)) < 1e-6 * np.max(lam.q_wall)


def test_turbulent_cone_factor_of_power_law(park_table) -> None:
    """The local slope of the 1/5 power law gives m = 1/4, factor 1.176 (White Eq. 7-139)."""
    tur = reference_enthalpy_heating(
        S,
        200.0,
        500.0,
        3000.0,
        400.0,
        park_table,
        0.71,
        "turbulent",
        turbulent_law="power_law",
    )
    assert tur.body_factor[0] == pytest.approx(2.25 ** (0.25 / 1.25), rel=1e-12)


def test_turbulent_cone_factor_stays_in_turbulent_range(park_table) -> None:
    """The local slope is limited to 1/8 <= m <= 1/4 (White p. 560), and Re* <= 13.2 gives NaN."""
    s = np.array([1.0e-7, 1.0e-3, 1.0e-2, 1.0, 100.0, 1.0e6])
    tur = reference_enthalpy_heating(
        s, 2000.0, 300.0, 3000.0, 400.0, park_table, 0.71, "turbulent"
    )

    # check
    low = tur.re_ref <= math.exp(2.584)
    assert low[0] and not np.any(low[1:])
    assert np.array_equal(np.isnan(tur.q_wall), low)
    assert np.all(tur.body_factor[1:] <= 2.25**0.2 + 1e-12)
    assert np.all(tur.body_factor[1:] >= 2.125 ** (1.0 / 9.0) - 1e-12)
    assert tur.body_factor[1] == pytest.approx(1.17608, rel=1e-5)

    # in between, the factor follows the local slope n = 2.584 / ln Re*
    slope = 2.584 / math.log(tur.re_ref[4])
    m_local = slope / (1.0 - slope)
    assert 0.125 < m_local < 0.25
    assert tur.body_factor[4] == pytest.approx((2.0 + m_local) ** slope, rel=1e-12)


@pytest.mark.parametrize(
    ("temp_wall", "message"),
    [
        (-10.0, "finite and positive"),
        (np.array([300.0, np.nan, 300.0]), "finite and positive"),
        (np.array([300.0, 400.0]), "one per station"),
    ],
)
def test_cone_heating_rejects_a_bad_wall_temperature(temp_wall, message: str) -> None:
    """A bad wall temperature gives an error that names it."""
    s = np.array([0.1, 0.5, 1.0])
    with pytest.raises(ValueError, match=f"temp_wall.*{message}"):
        compute_cone_heating(s, freestream(10.0), 7.0, temp_wall, criterion="laminar")


def test_station_at_the_tip() -> None:
    """A station at the tip is fine for a laminar layer and a clear error for a turbulent one."""
    s = np.array([1.0e-6, 0.1, 1.0])
    laminar = compute_cone_heating(
        s, freestream(10.0), 7.0, 300.0, criterion="laminar"
    )
    assert np.all(np.isfinite(laminar["q_wall"]))
    with pytest.raises(ValueError, match="too close to the tip"):
        compute_cone_heating(s, freestream(10.0), 7.0, 300.0, criterion="turbulent")


def test_blasius_limit_of_momentum_thickness_and_delta(perfect_table) -> None:
    """Low speed, T_w = T_e: theta = 0.664 s / sqrt(Re) and delta_99 = 4.91 s / sqrt(Re), over sqrt(3)."""
    temp_edge, uvel, pres = 300.0, 1.0, 1.0e5
    lam = reference_enthalpy_heating(
        S, pres, temp_edge, uvel, temp_edge, perfect_table, 0.71, "laminar"
    )
    dens = pres / (perfect_table.r_gas * temp_edge)
    theta = laminar_momentum_thickness(S, lam, dens)
    re_s = dens * uvel * S / float(perfect_table.viscosity(temp_edge))
    assert np.allclose(theta, 0.664 * S / np.sqrt(re_s) / math.sqrt(3.0), rtol=1e-6)
    profile = laminar_profile_estimate(
        theta, temp_edge, lam.enth_wall, lam.enth_recovery, perfect_table
    )
    assert np.allclose(
        profile.delta, 4.91 * S / np.sqrt(re_s) / math.sqrt(3.0), rtol=0.01
    )


# --------------------------------------------------
# transition criteria and intermittency
# --------------------------------------------------
def test_front_is_first_station_above_threshold() -> None:
    """Re_theta/M_e criterion: the front is the first station above the threshold."""
    quantities = {"s": S, "re_theta": 100.0 * np.sqrt(S / S[0]), "mach_edge": 2.0}
    result = evaluate_transition("re_theta_me", quantities, {"threshold": 150.0})
    expected = int(np.argmax(quantities["re_theta"] / 2.0 > 150.0))
    assert result.front_index == expected
    assert result.front_s == S[expected]


def test_forced_criteria_and_missing_options() -> None:
    """laminar: no front; turbulent: front at the tip, gamma = 1; missing threshold raises."""
    quantities = {"s": S, "re_theta": np.ones(S.size), "mach_edge": 2.0}
    assert evaluate_transition("laminar", quantities, {}).front_index is None
    turbulent = evaluate_transition("turbulent", quantities, {})
    assert turbulent.front_index == 0
    assert turbulent.front_s == 0.0

    # every intermittency model is fully turbulent at every station
    for model in ("step", "linear", "quadratic", "dhawan_narasimha"):
        gamma = intermittency(S, turbulent.front_s, model, 0.75)
        assert np.all(gamma == 1.0)
    with pytest.raises(ValueError, match="needs the options"):
        evaluate_transition("re_theta_me", quantities, {})


@pytest.mark.parametrize(
    "model, end_value",
    [("linear", 1.0), ("quadratic", 1.0), ("dhawan_narasimha", 0.99)],
)
def test_intermittency_shapes(model: str, end_value: float) -> None:
    """gamma is 0 upstream of the front and reaches its end value at s_t (1 + L/s_t)."""
    s = np.array([0.5, 1.0, 1.5, 2.0])
    gamma = intermittency(s, 1.0, model, length_ratio=1.0)
    assert gamma[0] == 0.0 and gamma[1] == 0.0
    assert gamma[3] == pytest.approx(end_value, rel=1e-9)
    assert np.all(intermittency(s, np.nan, model) == 0.0)


# --------------------------------------------------
# compute_cone_heating
# --------------------------------------------------
def test_compute_cone_heating_blends_with_gamma() -> None:
    """q = (1 - gamma) q_lam + gamma q_tur, the front from the criterion, validity flags present."""
    result = compute_cone_heating(
        S,
        freestream(6.0, pres=3000.0),
        7.0,
        np.linspace(500.0, 400.0, S.size),
        criterion="re_theta_me",
        threshold=150.0,
        intermittency_model="quadratic",
        transition_length_ratio=0.75,
    )
    gamma = result["gamma"]
    expected = (1.0 - gamma) * result["q_laminar"] + gamma * result["q_turbulent"]
    assert np.allclose(result["q_wall"], expected)
    assert result["transition"].front_index is not None
    names = [check.name for check in result["validity"]]
    assert "gas_model" in names and "re_theta_me_range" in names


def test_roughness_criteria_need_a_height() -> None:
    """Roughness criteria without a roughness height raise; with one they give Re_kk and delta."""
    with pytest.raises(ValueError, match="roughness_height"):
        compute_cone_heating(
            S, freestream(6.0), 7.0, 400.0, criterion="roughness_re_kk", threshold=250.0
        )
    result = compute_cone_heating(
        S,
        freestream(6.0),
        7.0,
        400.0,
        criterion="roughness_re_kk",
        threshold=250.0,
        roughness_height=1e-3,
    )
    assert np.all(np.isfinite(result["re_kk"])) and np.all(result["delta"] > 0.0)


def test_no_attached_shock() -> None:
    """Subsonic flight: raise by default, zero heat flux and a False flag on request."""
    with pytest.raises(ValueError, match="no attached conical shock"):
        compute_cone_heating(S, freestream(0.8), 7.0, 300.0)
    result = compute_cone_heating(
        S, freestream(0.8), 7.0, 300.0, no_attached_shock="zero_heating"
    )
    assert np.all(result["q_wall"] == 0.0)
    assert not result["validity"][0].inside.any()


def test_cf_ch_method_station_by_station() -> None:
    """A cf_ch method with an array wall temperature equals compute_cf_ch_cone per station."""
    state = freestream(6.0)
    temp_wall = np.array([700.0, 500.0, 350.0])
    s = np.array([0.1, 0.5, 1.0])
    result = compute_cone_heating(
        s,
        state,
        7.0,
        temp_wall,
        turbulent_method="van_driest_ii",
        criterion="turbulent",
        intermittency_model="step",
    )
    for i in range(s.size):
        single = compute_cf_ch_cone(
            s[i],
            state,
            7.0,
            temp_wall[i],
            "isothermal",
            mode="turbulent",
            method="van_driest_ii",
        )
        assert result["q_turbulent"][i] == pytest.approx(
            single["q_wall"]["turbulent"]["van_driest_ii"][0], rel=1e-12
        )


def test_unknown_options_raise() -> None:
    """Unknown methods and gas models raise ValueError."""
    with pytest.raises(ValueError, match="laminar_method"):
        compute_cone_heating(S, freestream(6.0), 7.0, 400.0, laminar_method="nope")
    with pytest.raises(ValueError, match="gas must be"):
        compute_cone_heating(S, freestream(6.0), 7.0, 400.0, gas="nope")
