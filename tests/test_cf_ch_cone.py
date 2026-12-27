"""Tests for the sharp-cone cf/ch options: edge state, cone rules, coordinate,
Reynolds-analogy factor, freestream normalization and wall units."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import dataclasses
import importlib
import math

import numpy as np
import pytest
from flow_state import from_mach_pres_temp
from flow_state.io import write_json
from gas_models.thermo import PerfectGas
from gas_models.transport import Sutherland
from typer.testing import CliRunner

from flow_theory.cf_ch import (
    compute_cf_ch,
    compute_cf_ch_cone,
    cone_edge_state,
    surface_distance,
    turbulent_cone_factor,
)
from flow_theory.cli.app import app

# the module, not the function of the same name re-exported by the package
cf_turbulent_module = importlib.import_module("flow_theory.cf_ch.cf_turbulent")

# --------------------------------------------------
# shared test case: nitrogen at Mach 14.4 on a 7 deg sharp cone
# --------------------------------------------------
MACH_INF = 14.4
PRES_INF = 238.659
TEMP_INF = 45.7
HALF_ANGLE = 7.0
TEMP_WALL = 300.0
PRANDTL = 0.72


@pytest.fixture(scope="module")
def freestream():
    """Freestream state: N2 as a perfect gas (gamma 1.4, R = 296.8) with a Sutherland law."""

    # build the perfect gas and the viscosity law
    gas = PerfectGas.custom(gamma=1.4, r_gas=296.8, name="nitrogen")
    visc_model = Sutherland(mu_ref=1.656e-5, T_ref=273.11, S=104.7)

    # freestream from Mach number, pressure and temperature
    state = from_mach_pres_temp(
        MACH_INF, PRES_INF, TEMP_INF, gas, transport=visc_model, pr=PRANDTL
    )

    return state


# --------------------------------------------------
# item 1: cone edge state from the Taylor-Maccoll solution
# --------------------------------------------------
def test_cone_edge_state_matches_taylor_maccoll_reference(freestream) -> None:
    """M = 14.4, 7 deg, gamma 1.4, R = 296.8: the inviscid cone-surface state."""

    # solve the cone
    cone_state = cone_edge_state(freestream, HALF_ANGLE)
    edge = cone_state.edge

    # check against the reference surface state
    assert edge.mach == pytest.approx(10.43879, rel=1e-6)
    assert edge.temp == pytest.approx(85.154, rel=1e-5)
    assert edge.pres == pytest.approx(1374.85, rel=1e-5)
    assert edge.uvel == pytest.approx(1963.58, rel=1e-6)
    assert cone_state.shock_angle == pytest.approx(8.576, abs=5e-4)

    # the inviscid surface flow keeps the freestream total temperature
    assert edge.temp_stag == pytest.approx(freestream.temp_stag, rel=1e-12)


def test_cone_edge_state_needs_a_transport_model(freestream) -> None:
    """Without a viscosity law the edge Reynolds number is undefined."""

    # drop the transport model
    state = dataclasses.replace(freestream, transport_model=None)

    # check
    with pytest.raises(ValueError, match="transport"):
        cone_edge_state(state, HALF_ANGLE)


# --------------------------------------------------
# item 2: laminar Mangler factor and turbulent cone rules
# --------------------------------------------------
def test_laminar_cone_is_sqrt3_times_plate_at_the_same_reynolds_number() -> None:
    """Mangler: c_f,cone = sqrt(3) c_f,plate at the same Re_s, for every laminar method."""

    # shared edge state
    inputs = dict(
        x=np.array([0.1, 0.5]),
        re1=1.0e7,
        mach=6.0,
        temp_edge=60.0,
        temp_wall=300.0,
        wall_type="isothermal",
        mode="laminar",
        method="eckert_reference",
    )

    # plate and cone
    plate = compute_cf_ch(**inputs)
    cone = compute_cf_ch(**inputs, body="cone", half_angle=7.0)

    # check: sqrt(3) on cf, and through the analogy on ch
    cf_ratio = cone["cf"]["laminar"]["eckert_reference"] / plate["cf"]["laminar"]["eckert_reference"]
    ch_ratio = cone["ch"]["laminar"]["eckert_reference"] / plate["ch"]["laminar"]["eckert_reference"]
    assert cf_ratio == pytest.approx(np.full(2, math.sqrt(3.0)), rel=1e-12)
    assert ch_ratio == pytest.approx(np.full(2, math.sqrt(3.0)), rel=1e-12)


@pytest.mark.parametrize(
    ("cone_m", "expected"),
    [(1.0 / 8.0, 1.08736), (1.0 / 7.0, 1.09995), (1.0 / 4.0, 1.17608), (0.0, 1.0)],
)
def test_turbulent_cone_factor_arithmetic(cone_m: float, expected: float) -> None:
    """(2 + m)^(m/(m+1)): 1.087 (m = 1/8), 1.100 (m = 1/7), 1.176 (m = 1/4)."""
    assert turbulent_cone_factor(cone_m) == pytest.approx(expected, abs=5e-6)


@pytest.mark.parametrize("cone_rule", ["factor", "reynolds"])
def test_turbulent_cone_rules(cone_rule: str) -> None:
    """'factor' scales the plate at the same Re_s; 'reynolds' is the plate at Re_s/(2+m)."""

    # shared edge state
    s_values = np.array([0.2, 1.0])
    inputs = dict(
        re1=1.86e7,
        mach=10.44,
        temp_edge=85.15,
        temp_wall=300.0,
        wall_type="isothermal",
        mode="turbulent",
        method="van_driest_ii",
    )
    cone_m = 1.0 / 7.0

    # cone estimate with the selected rule
    cone = compute_cf_ch(
        s_values, **inputs, body="cone", half_angle=7.0, cone_rule=cone_rule, cone_m=cone_m
    )

    # independent plate evaluation of the rule
    if cone_rule == "factor":
        plate = compute_cf_ch(s_values, **inputs)
        expected = turbulent_cone_factor(cone_m) * plate["cf"]["turbulent"]["van_driest_ii"]
    else:
        plate = compute_cf_ch(s_values / (2.0 + cone_m), **inputs)
        expected = plate["cf"]["turbulent"]["van_driest_ii"]

    # check: the cone value, and Re_x of the cone's own running length
    assert cone["cf"]["turbulent"]["van_driest_ii"] == pytest.approx(expected, rel=1e-12)
    assert cone["re_x"] == pytest.approx(s_values * inputs["re1"])


@pytest.mark.parametrize("method", ["van_driest_ii", "white_christoph"])
def test_default_cone_rule_hardly_depends_on_the_exponent(method: str) -> None:
    """Default: the plate at Re_s/(2+m), 5 to 20 % above the plate and within 2 % for m = 1/8 to 1/4."""

    # plate and default cone at the same edge state
    inputs = dict(
        x=np.array([0.2, 1.0, 5.0]),
        re1=1.86e7,
        mach=6.0,
        temp_edge=85.15,
        temp_wall=300.0,
        wall_type="isothermal",
        mode="turbulent",
        method=method,
    )
    plate = compute_cf_ch(**inputs)["cf"]["turbulent"][method]
    cone = compute_cf_ch(**inputs, body="cone", half_angle=7.0)
    ratio = cone["cf"]["turbulent"][method] / plate

    # check: rule, size of the cone effect, and its decrease with the Reynolds number
    assert cone["cone_rule"] == "reynolds"
    assert np.all((ratio > 1.05) & (ratio < 1.20))
    assert np.all(np.diff(ratio) < 0.0)

    # check: weak dependence on m over White's turbulent range
    low, high = (
        compute_cf_ch(**inputs, body="cone", half_angle=7.0, cone_m=m)["cf"]["turbulent"][method]
        for m in (1.0 / 8.0, 1.0 / 4.0)
    )
    assert np.all(high / low - 1.0 < 0.02)


def test_plate_rejects_cone_options() -> None:
    """A cone half-angle with body='plate' is a mistake, not ignored."""
    with pytest.raises(ValueError, match="half_angle"):
        compute_cf_ch(0.5, 1.0e7, 6.0, 60.0, 300.0, "isothermal", half_angle=7.0)


# --------------------------------------------------
# item 3: White-Christoph with the recovery factor, no clipping
# --------------------------------------------------
def test_white_christoph_uses_the_recovery_factor_in_the_compressibility_parameter() -> None:
    """a = sqrt(r m / F): the arcsin terms equal van Driest II's (same a and b)."""

    # edge and wall state of a strongly cooled hypersonic wall
    mach, temp_edge, temp_wall, gamma, pr = 10.44, 85.15, 300.0, 1.4, 0.72
    visc_model = Sutherland(mu_ref=1.656e-5, T_ref=273.11, S=104.7)

    # implemented transform
    factors = cf_turbulent_module._white_christoph_transform_factors(
        np.array([1.0e6]), mach, temp_wall, temp_edge, gamma, pr, visc_model
    )

    # independent evaluation, White & Christoph (1972) Eq. (3) with r = Pr^(1/3)
    m = 0.5 * (gamma - 1.0) * mach**2
    r = pr ** (1.0 / 3.0)
    cap_f = temp_wall / temp_edge
    cap_f_aw = cap_f / (1.0 + r * m)
    a = math.sqrt(r * m / cap_f)
    b = (1.0 - cap_f_aw) / cap_f_aw
    denom = math.sqrt(4.0 * a**2 + b**2)
    angle_sum = math.asin((2.0 * a**2 - b) / denom) + math.asin(b / denom)
    cap_s = math.sqrt(cap_f / cap_f_aw - 1.0) / angle_sum

    # van Driest II has the same angle sum: F_c,vdII = r m / angle_sum^2
    vd_factors = cf_turbulent_module._van_driest_ii_transform_factors(
        np.array([1.0e6]), mach, temp_wall, temp_edge, gamma, pr, visc_model
    )

    # check
    assert factors.f_c[0] == pytest.approx(cap_s**2, rel=1e-12)
    assert vd_factors.f_c[0] == pytest.approx(r * m / angle_sum**2, rel=1e-12)


@pytest.mark.parametrize(("mach", "temp_wall"), [(5.0, 300.0), (10.0, 300.0), (10.0, 3000.0)])
def test_white_christoph_is_the_closed_form(mach: float, temp_wall: float) -> None:
    """c_f = 0.455 / {S^2 ln^2[0.06/S Re_x (mu_e/mu_w) sqrt(T_e/T_w)]}, White (2006) Eq. (7-132)."""

    # implemented method
    temp_edge, pr, re_x = 220.0, 0.72, 1.0e7
    visc_model = Sutherland.air()
    cf_value = cf_turbulent_module.cf_turbulent(
        1.0,
        re_x,
        mach,
        temp_edge,
        temp_wall,
        "isothermal",
        pr=pr,
        method="white_christoph",
        visc_model=visc_model,
    )

    # independent evaluation, with S in the A and B form of Hopkins and Inouye (1971)
    taw_te = 1.0 + pr ** (1.0 / 3.0) * 0.2 * mach**2
    cap_f = temp_wall / temp_edge
    denom = math.sqrt((taw_te + cap_f) ** 2 - 4.0 * cap_f)
    cap_s = math.sqrt(taw_te - 1.0) / (
        math.asin((taw_te + cap_f - 2.0) / denom) + math.asin((taw_te - cap_f) / denom)
    )
    mu_ratio = visc_model.mu(temp_edge) / visc_model.mu(temp_wall)
    argument = 0.06 / cap_s * re_x * mu_ratio * math.sqrt(temp_edge / temp_wall)

    # check
    assert cf_value == pytest.approx(0.455 / (cap_s * math.log(argument)) ** 2, rel=1e-12)


def test_white_christoph_too_close_to_the_leading_edge_raises() -> None:
    """Below 0.06 Re_x = e^2 the relation has no meaning: a clear error."""
    with pytest.raises(ValueError, match="too close to the leading edge"):
        cf_turbulent_module.cf_turbulent(
            1.0e-6, 1.0e7, 5.0, 220.0, 300.0, "isothermal", method="white_christoph"
        )


def test_arcsin_argument_outside_its_domain_raises_with_method_argument_and_station() -> None:
    """Without r in a (White 2006 Eq. 7-107), alpha = 1.09 here: an error, never a clip."""

    # parameters of the form without r for M_e = 10.44, T_w/T_e = 3.52
    m = 0.2 * 10.44**2
    r = 0.72 ** (1.0 / 3.0)
    cap_f = 300.0 / 85.15
    a = math.sqrt(m / cap_f)
    b = (1.0 + r * m - cap_f) / cap_f
    stations = np.array([0.1, 1.35])

    # check: the message names method, argument and stations
    with pytest.raises(ValueError, match=r"white_christoph: arcsin argument alpha = 1\.08") as error:
        cf_turbulent_module._arcsin_arguments(a, b, "white_christoph", 10.44, cap_f, stations)
    assert "x = 0.1 to 1.35 m" in str(error.value)


# --------------------------------------------------
# item 4: freestream normalization
# --------------------------------------------------
def test_freestream_normalization_factors(freestream) -> None:
    """c_f,inf / c_f,e = rho_e u_e^2/(rho_inf U_inf^2); C_h,inf / C_h,e with c_p (T_0 - T_w)."""

    # turbulent cone estimate with freestream normalization (form a)
    result = compute_cf_ch_cone(
        np.array([0.2, 1.0]),
        freestream,
        HALF_ANGLE,
        TEMP_WALL,
        "isothermal",
        mode="turbulent",
        method="van_driest_ii",
        normalization="freestream",
    )

    # check the conversion factors of this state
    cf_ratio = result["cf_freestream"]["turbulent"]["van_driest_ii"] / result["cf"]["turbulent"]["van_driest_ii"]
    ch_ratio = result["ch_freestream"]["turbulent"]["van_driest_ii"] / result["ch"]["turbulent"]["van_driest_ii"]
    assert cf_ratio == pytest.approx(np.full(2, 3.02727), rel=2e-6)
    assert ch_ratio == pytest.approx(np.full(2, 2.70043), rel=2e-6)

    # sign convention: a cooled wall takes heat from the gas, q_w > 0 and C_h > 0
    assert np.all(result["q_wall"]["turbulent"]["van_driest_ii"] > 0.0)
    assert np.all(result["ch_freestream"]["turbulent"]["van_driest_ii"] > 0.0)


def test_freestream_normalization_with_total_enthalpy(freestream) -> None:
    """Form (b): q_w / [rho_inf U_inf (H_0 - c_p T_w)] with a given H_0."""

    # the same estimate in both forms
    common = dict(mode="turbulent", method="spalding_chi", normalization="freestream")
    form_a = compute_cf_ch_cone(0.5, freestream, HALF_ANGLE, TEMP_WALL, "isothermal", **common)
    form_b = compute_cf_ch_cone(
        0.5, freestream, HALF_ANGLE, TEMP_WALL, "isothermal", **common, enthalpy_total=2.0e6
    )

    # check: the ratio is the ratio of the driving enthalpy differences
    cp = freestream.cp
    expected_ratio = (cp * freestream.temp_stag - cp * TEMP_WALL) / (2.0e6 - cp * TEMP_WALL)
    ratio = form_b["ch_freestream"]["turbulent"]["spalding_chi"] / form_a["ch_freestream"]["turbulent"]["spalding_chi"]
    assert ratio[0] == pytest.approx(expected_ratio, rel=1e-12)
    assert expected_ratio == pytest.approx(1.00964, abs=1e-5)


def test_freestream_normalization_needs_the_freestream_state() -> None:
    """normalization='freestream' without a freestream state is an error."""
    with pytest.raises(ValueError, match="freestream state"):
        compute_cf_ch(0.5, 1.0e7, 6.0, 60.0, 300.0, "isothermal", normalization="freestream")


# --------------------------------------------------
# item 5: Reynolds-analogy factor
# --------------------------------------------------
def test_reynolds_analogy_factor_default_and_unity() -> None:
    """Default 2 Ch/cf = Pr^(-2/3); analogy_factor = 1.0 gives Ch = cf/2."""

    # shared inputs
    inputs = (np.array([0.3]), 1.0e7, 6.0, 60.0, 300.0, "isothermal")
    default = compute_cf_ch(*inputs, mode="turbulent", method="white_christoph")
    unity = compute_cf_ch(*inputs, mode="turbulent", method="white_christoph", analogy_factor=1.0)

    # check
    cf_values = default["cf"]["turbulent"]["white_christoph"]
    assert default["ch"]["turbulent"]["white_christoph"] == pytest.approx(0.5 * PRANDTL ** (-2.0 / 3.0) * cf_values)
    assert unity["ch"]["turbulent"]["white_christoph"] == pytest.approx(0.5 * cf_values)
    assert unity["cf"]["turbulent"]["white_christoph"] == pytest.approx(cf_values)


def test_reynolds_analogy_factor_must_be_positive() -> None:
    """A zero or negative analogy factor is an error."""
    with pytest.raises(ValueError, match="analogy_factor"):
        compute_cf_ch(0.3, 1.0e7, 6.0, 60.0, 300.0, "isothermal", analogy_factor=0.0)


# --------------------------------------------------
# item 6: wall units
# --------------------------------------------------
def test_wall_units_from_wall_shear_and_wall_density(freestream) -> None:
    """u_tau = (tau_w/rho_w)^(1/2), rho_w = p_e/(R T_w), spacing = Delta+ nu_w/u_tau."""

    # estimate with wall units for a target of 2 wall units
    result = compute_cf_ch_cone(
        np.array([0.359]),
        freestream,
        HALF_ANGLE,
        TEMP_WALL,
        "isothermal",
        mode="turbulent",
        method="van_driest_ii",
        wall_spacing_plus=2.0,
    )

    # independent evaluation from the edge state
    edge = result["edge"].edge
    tau_wall = result["cf"]["turbulent"]["van_driest_ii"] * 0.5 * edge.dens * edge.uvel**2
    dens_wall = edge.pres / (296.8 * TEMP_WALL)
    mu_wall = Sutherland(mu_ref=1.656e-5, T_ref=273.11, S=104.7).mu(TEMP_WALL)
    u_tau = np.sqrt(tau_wall / dens_wall)
    viscous_length = mu_wall / dens_wall / u_tau

    # check
    assert result["tau_wall"]["turbulent"]["van_driest_ii"] == pytest.approx(tau_wall, rel=1e-9)
    assert result["u_tau"]["turbulent"]["van_driest_ii"] == pytest.approx(u_tau, rel=1e-9)
    assert result["viscous_length"]["turbulent"]["van_driest_ii"] == pytest.approx(viscous_length, rel=1e-9)
    assert result["wall_spacing"]["turbulent"]["van_driest_ii"] == pytest.approx(2.0 * viscous_length, rel=1e-9)


# --------------------------------------------------
# item 7: surface coordinate
# --------------------------------------------------
def test_axial_coordinate_with_virtual_origin_offset() -> None:
    """s = (x + x_offset)/cos(half_angle); Re_x is formed with s."""

    # axial stations measured from a blunt nose, 1.09524 mm behind the virtual tip
    x_axial = np.array([0.2, 0.359])
    s_values = surface_distance(x_axial, 7.0, "axial", 1.09524e-3)

    # check the conversion
    expected = (x_axial + 1.09524e-3) / math.cos(math.radians(7.0))
    assert s_values == pytest.approx(expected, rel=1e-14)

    # check: the axial input gives the surface-coordinate result at s
    inputs = (1.86e7, 10.44, 85.15, 300.0, "isothermal")
    axial = compute_cf_ch(
        x_axial, *inputs, mode="laminar", method="blasius", body="cone", half_angle=7.0,
        x_coordinate="axial", x_offset=1.09524e-3,
    )
    surface = compute_cf_ch(
        s_values, *inputs, mode="laminar", method="blasius", body="cone", half_angle=7.0
    )
    assert axial["re_x"] == pytest.approx(surface["re_x"], rel=1e-14)
    assert axial["cf"]["laminar"]["blasius"] == pytest.approx(surface["cf"]["laminar"]["blasius"], rel=1e-14)
    assert axial["x"] == pytest.approx(x_axial)
    assert axial["s"] == pytest.approx(s_values)


def test_running_length_must_be_positive() -> None:
    """An offset that puts a station upstream of the virtual origin is an error."""
    with pytest.raises(ValueError, match="running length"):
        surface_distance(np.array([0.001]), 7.0, "axial", -0.002)


# --------------------------------------------------
# CLI: a cone case from a config file
# --------------------------------------------------
def test_cli_cone_run_writes_freestream_and_wall_unit_columns(tmp_path, freestream) -> None:
    """flow-theory cf-ch run -c case/cf_ch.toml with body = "cone" end to end."""

    # the case: freestream state and config
    case_folder = tmp_path / "case"
    case_folder.mkdir()
    write_json(freestream, case_folder / "freestream.json")
    (case_folder / "cf_ch.toml").write_text(
        "\n".join(
            [
                "[cf_ch]",
                'flow_conditions = "freestream.json"',
                "x = [0.2, 1.35, 5]",
                'mode = "turbulent"',
                'wall_type = "isothermal"',
                "temp_wall = 300.0",
                'body = "cone"',
                "half_angle = 7.0",
                'x_coordinate = "axial"',
                "x_offset = 1.09524e-3",
                'normalization = "freestream"',
                "wall_spacing_plus = 1.0",
                'output = "cone.dat"',
            ]
        ),
        encoding="utf-8",
    )

    # run from the case folder's parent
    result = CliRunner().invoke(app, ["cf-ch", "run", "-c", str(case_folder / "cf_ch.toml")])

    # check: the file has the opt-in columns and one zone per turbulent method
    assert result.exit_code == 0, result.output
    text = (case_folder / "cone.dat").read_text(encoding="utf-8")
    for name in ("s", "tau_wall", "q_wall", "cf_inf", "ch_inf", "u_tau", "wall_spacing"):
        assert f'"{name}"' in text
    assert text.count("ZONE") == 4


def test_cli_plate_with_a_cone_key_is_an_error(tmp_path, freestream) -> None:
    """half_angle without body = "cone" is reported as one error line, exit code 1."""

    # a plate config with a cone key
    write_json(freestream, tmp_path / "freestream.json")
    (tmp_path / "cf_ch.toml").write_text(
        '[cf_ch]\nflow_conditions = "freestream.json"\nx = 0.5\nhalf_angle = 7.0\n',
        encoding="utf-8",
    )

    # run
    result = CliRunner().invoke(app, ["cf-ch", "run", "-c", str(tmp_path / "cf_ch.toml")])

    # check
    assert result.exit_code == 1
    assert "error:" in result.output
    assert "only for body='cone'" in result.output
