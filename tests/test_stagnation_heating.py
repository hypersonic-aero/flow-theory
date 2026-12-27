"""Tests for the stagnation-point heat flux (Sutton-Graves, Fay-Riddell)."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from flow_state import (
    from_pres_temp,
    from_uvel_altitude_atmosphere,
    from_uvel_pres_temp,
)
from flow_state.io import write_json
from gas_models.thermo import PerfectGas
from gas_models.transport import get_transport_model
from typer.testing import CliRunner

from flow_theory.cli.app import app
from flow_theory.config import StagnationHeatingConfig
from flow_theory.io.examples import list_examples
from flow_theory.stagnation_heating import (
    SUTTON_GRAVES_CONSTANT,
    compute_stagnation_heating,
    fay_riddell_heat_flux,
    stagnation_state,
    sutton_graves_heat_flux,
)
from flow_theory.stagnation_heating.sutton_graves import (
    SUTTON_GRAVES_ERROR_MAXIMUM,
    SUTTON_GRAVES_K_AIR,
)

runner = CliRunner()

# --------------------------------------------------
# published case: Bertin (1994), Hypersonic Aerothermodynamics, Exercise 5.2,
# pp. 251-255: sphere R_N = 1 ft at 24,000 ft/s and 240,000 ft, T_w = 2500 R,
# Pr = 0.7, Sutherland viscosity, Lewis-number term 1
# --------------------------------------------------

# 1 ft = 0.3048 m exactly (U.S. Standard Atmosphere 1976, table 1, p. 2)
FOOT = 0.3048

# freestream (Bertin p. 251): p1 = 3.1608e-5 p_SL, T1 = 381.62 R, U1 = 24,000 ft/s;
# p_SL = 101325 Pa (U.S. Standard Atmosphere 1976, table 2, p. 2); R = K * 1.8
BERTIN_PRES = 3.1608e-5 * 101325.0
BERTIN_TEMP = 381.62 / 1.8
BERTIN_UVEL = 24000.0 * FOOT
BERTIN_RADIUS = 1.0 * FOOT
BERTIN_TEMP_WALL = 2500.0 / 1.8

# Bertin's results as the dimensionless q / (rho_1 U_1^3), all in his units:
# q [Btu/(ft^2 s)] times 778.2 ft lbf/Btu (p. 253), rho_1 = 1.021e-7 lbf s^2/ft^4
# (p. 253), U_1 = 24,000 ft/s
BERTIN_RHO_U3 = 1.021e-7 * 24000.0**3
# perfect air, p. 253: 78.782 Btu/(ft^2 s)
BERTIN_PERFECT = 78.782 * 778.2 / BERTIN_RHO_U3
# equilibrium air, p. 255: 70.91 Btu/(ft^2 s)
BERTIN_EQUILIBRIUM = 70.91 * 778.2 / BERTIN_RHO_U3


# --------------------------------------------------
# helpers
# --------------------------------------------------
def _bertin_freestream():
    """Freestream of Bertin's Exercise 5.2 (perfect air, Sutherland, Pr = 0.7)."""
    state = from_uvel_pres_temp(
        BERTIN_UVEL,
        BERTIN_PRES,
        BERTIN_TEMP,
        PerfectGas.air(),
        transport=get_transport_model("sutherland"),
        pr=0.7,
    )
    return state


def _flight_freestream(altitude: float, uvel: float):
    """Freestream in the 1976 standard atmosphere, perfect air, Pr = 0.71."""
    state = from_uvel_altitude_atmosphere(
        altitude,
        uvel,
        PerfectGas.air(),
        transport=get_transport_model("sutherland"),
        pr=0.71,
    )
    return state


# --------------------------------------------------
# published values
# --------------------------------------------------
def test_fay_riddell_matches_bertin_perfect_air() -> None:
    """Fay-Riddell with perfect air reproduces Bertin's Exercise 5.2 (78.782 Btu/ft^2 s).

    Tolerance 1 %: the coefficient is 0.76 Pr^-0.6 here, 0.763 Pr^-0.6 in
    Bertin's Eq. (5-36) (0.4 %), and Bertin rounds c_p, R and the Sutherland
    constants in English units.
    """
    freestream = _bertin_freestream()

    result = compute_stagnation_heating(
        freestream, BERTIN_RADIUS, BERTIN_TEMP_WALL, method="fay_riddell"
    )
    q_wall = float(result["q_wall"]["fay_riddell"][0, 0])
    q_nondim = q_wall / (freestream.dens * BERTIN_UVEL**3)

    # Bertin p. 252: T_t2 = 48,319.5 R and (du_e/dx)_t2 = 12,867.2 1/s
    stag = result["stagnation"][0]
    assert stag.temp * 1.8 == pytest.approx(48319.5, rel=1e-3)
    assert float(result["velocity_gradient"][0, 0]) == pytest.approx(12867.2, rel=2e-3)
    assert q_nondim == pytest.approx(BERTIN_PERFECT, rel=0.01)


def test_sutton_graves_matches_bertin_equilibrium_air() -> None:
    """Sutton-Graves (equilibrium air) is within its correlation error of Bertin's
    equilibrium-air Fay-Riddell value (70.91 Btu/ft^2 s).

    Tolerance: the maximum error of the air correlation, 9.8 % (Sutton and
    Graves 1971, Table II, p. 39). The wall correction keeps h_s - h_w of
    Eq. (33), as Bertin's value does.
    """
    freestream = _bertin_freestream()

    result = compute_stagnation_heating(
        freestream,
        BERTIN_RADIUS,
        BERTIN_TEMP_WALL,
        method="sutton_graves",
        wall_correction=True,
    )
    q_wall = float(result["q_wall"]["sutton_graves"][0, 0])
    q_nondim = q_wall / (freestream.dens * BERTIN_UVEL**3)

    assert q_nondim == pytest.approx(
        BERTIN_EQUILIBRIUM, rel=SUTTON_GRAVES_ERROR_MAXIMUM
    )


def test_sutton_graves_constant_from_table_ii() -> None:
    """k = K / (2 sqrt(atm)) with K = 0.1113 kg/(s m^1.5 atm^0.5) of air (Table II, p. 39)."""
    expected = 0.1113 / (2.0 * math.sqrt(101325.0))

    assert SUTTON_GRAVES_K_AIR == 0.1113
    assert SUTTON_GRAVES_CONSTANT == pytest.approx(expected, rel=1e-12)
    assert SUTTON_GRAVES_CONSTANT == pytest.approx(1.7483e-4, rel=1e-4)

    # the quick form is Eq. (33) with p_s = rho V^2 and h_s - h_w = V^2 / 2
    dens, uvel, radius = 1.0e-3, 5000.0, 0.02
    eq33 = (
        (0.1113 / math.sqrt(101325.0))
        * math.sqrt(dens * uvel**2 / radius)
        * 0.5
        * uvel**2
    )
    assert float(sutton_graves_heat_flux(dens, uvel, radius)) == pytest.approx(
        eq33, rel=1e-12
    )


def test_fay_riddell_coefficient_at_pr_071() -> None:
    """0.76 Pr^-0.6 at Pr = 0.71 is within 1 % of the 0.94 printed in Eq. (63), p. 81."""
    # unit properties: q = coefficient (h_s - h_w) sqrt(du/dx)
    q_wall = float(fay_riddell_heat_flux(1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, pr=0.71))

    assert q_wall == pytest.approx(0.76 * 0.71**-0.6, rel=1e-12)
    assert q_wall == pytest.approx(0.94, rel=0.01)


# --------------------------------------------------
# scaling and consistency
# --------------------------------------------------
def test_heat_flux_scales_with_inverse_square_root_of_nose_radius() -> None:
    """q R_n^(1/2) is constant for both methods (Anderson 2006, Eq. 6.122)."""
    freestream = _flight_freestream(30.0e3, 4000.0)
    radii = np.array([0.005, 0.01, 0.02, 0.05, 0.1])

    result = compute_stagnation_heating(freestream, radii, 300.0)

    for method in ("sutton_graves", "fay_riddell"):
        scaled = result["q_wall"][method][0] * np.sqrt(radii)
        np.testing.assert_allclose(scaled, scaled[0], rtol=1e-12)


@pytest.mark.parametrize("altitude", [25.0e3, 30.0e3, 35.0e3])
@pytest.mark.parametrize("uvel", [2500.0, 3500.0, 4500.0])
def test_methods_agree_where_both_apply(altitude: float, uvel: float) -> None:
    """Inside both computed ranges and below the gas-model limit the two agree.

    Tolerance: 9.8 %, the maximum error of the Sutton-Graves air correlation
    against the equilibrium boundary-layer solutions (Table II, p. 39).
    """
    freestream = _flight_freestream(altitude, uvel)

    result = compute_stagnation_heating(freestream, 0.01, 300.0, wall_correction=True)
    q_sg = result["q_wall"]["sutton_graves"][0, 0]
    q_fr = result["q_wall"]["fay_riddell"][0, 0]

    assert result["notes"] == {"sutton_graves": [[]], "fay_riddell": [[]]}
    assert q_fr / q_sg == pytest.approx(1.0, abs=SUTTON_GRAVES_ERROR_MAXIMUM)


def test_trajectory_points_give_one_row_per_point() -> None:
    """A list of states gives (n_points, n_radii) arrays, row by row equal to single runs."""
    points = [_flight_freestream(30.0e3, 3000.0), _flight_freestream(40.0e3, 5000.0)]
    radii = np.array([0.01, 0.1])

    together = compute_stagnation_heating(points, radii, [300.0, 600.0])

    assert together["q_wall"]["fay_riddell"].shape == (2, 2)
    for index, (state, temp_wall) in enumerate(zip(points, [300.0, 600.0])):
        single = compute_stagnation_heating(state, radii, temp_wall)
        for method in ("sutton_graves", "fay_riddell"):
            np.testing.assert_allclose(
                together["q_wall"][method][index],
                single["q_wall"][method][0],
                rtol=1e-14,
            )


# --------------------------------------------------
# options
# --------------------------------------------------
def test_wall_correction_is_the_factor_one_minus_enthalpy_ratio() -> None:
    """Sutton-Graves with the correction is the cold-wall value times (1 - h_w/h_s)."""
    freestream = _flight_freestream(30.0e3, 4000.0)

    cold = compute_stagnation_heating(freestream, 0.01, 1000.0, method="sutton_graves")
    corrected = compute_stagnation_heating(
        freestream, 0.01, 1000.0, method="sutton_graves", wall_correction=True
    )
    ratio = freestream.cp * 1000.0 / freestream.enth_stag

    assert corrected["q_wall"]["sutton_graves"][0, 0] == pytest.approx(
        cold["q_wall"]["sutton_graves"][0, 0] * (1.0 - ratio), rel=1e-12
    )
    assert any("cold-wall form" in note for note in cold["notes"]["sutton_graves"][0])


def test_lewis_number_term() -> None:
    """Le = 1 leaves q unchanged for any h_D; Le = 1.4 multiplies by 1 + (Le^0.52 - 1) h_D/h_s."""
    freestream = _flight_freestream(30.0e3, 5000.0)
    dissociation_enthalpy = 0.3 * freestream.enth_stag

    base = compute_stagnation_heating(freestream, 0.01, 300.0, method="fay_riddell")
    unity = compute_stagnation_heating(
        freestream,
        0.01,
        300.0,
        method="fay_riddell",
        dissociation_enthalpy=dissociation_enthalpy,
    )
    lewis = compute_stagnation_heating(
        freestream,
        0.01,
        300.0,
        method="fay_riddell",
        lewis_number=1.4,
        dissociation_enthalpy=dissociation_enthalpy,
    )
    q_base = base["q_wall"]["fay_riddell"][0, 0]

    assert unity["q_wall"]["fay_riddell"][0, 0] == pytest.approx(q_base, rel=1e-14)
    assert lewis["q_wall"]["fay_riddell"][0, 0] == pytest.approx(
        q_base * (1.0 + (1.4**0.52 - 1.0) * 0.3), rel=1e-12
    )


def test_given_stagnation_state_is_used() -> None:
    """The caller's stagnation state replaces the perfect-gas one and silences the gas-model note."""
    freestream = _flight_freestream(30.0e3, 6000.0)
    perfect = stagnation_state(freestream)

    # the perfect state passed back gives the same heat flux
    same = compute_stagnation_heating(freestream, 0.01, 300.0, stagnation=perfect)
    default = compute_stagnation_heating(freestream, 0.01, 300.0)
    assert same["q_wall"]["fay_riddell"][0, 0] == pytest.approx(
        default["q_wall"]["fay_riddell"][0, 0], rel=1e-14
    )
    assert any("constant-cp" in note for note in default["notes"]["fay_riddell"][0])
    assert not any("constant-cp" in note for note in same["notes"]["fay_riddell"][0])

    # a cooler, denser stagnation state at the same pressure changes it
    cooler = from_pres_temp(
        perfect.pres,
        0.5 * perfect.temp,
        PerfectGas.air(),
        transport=get_transport_model("sutherland"),
        pr=0.71,
    )
    changed = compute_stagnation_heating(freestream, 0.01, 300.0, stagnation=cooler)
    assert changed["q_wall"]["fay_riddell"][0, 0] != pytest.approx(
        default["q_wall"]["fay_riddell"][0, 0], rel=1e-3
    )
    assert changed["perfect_gas_stagnation"] is False


def test_validity_notes_outside_the_ranges() -> None:
    """Out-of-range velocity, wall temperature and enthalpy are reported, not hidden."""
    # 1.2 km/s: below both computed ranges
    slow = _flight_freestream(20.0e3, 1200.0)
    result = compute_stagnation_heating(slow, 0.01, 3500.0)

    sg_notes = " ".join(result["notes"]["sutton_graves"][0])
    fr_notes = " ".join(result["notes"]["fay_riddell"][0])
    assert "h_s =" in sg_notes and "T_w =" in sg_notes
    assert "V = 1200 m/s" in fr_notes and "T_w = 3500 K" in fr_notes

    # altitude of the freestream outside 7.6 to 36.6 km
    high = _flight_freestream(60.0e3, 4000.0)
    high_notes = compute_stagnation_heating(high, 0.01, 300.0)["notes"]["fay_riddell"][
        0
    ]
    assert any("altitude 60 km" in note for note in high_notes)


# --------------------------------------------------
# input errors
# --------------------------------------------------
def test_input_errors() -> None:
    """Invalid inputs raise ValueError with a message naming the input."""
    freestream = _flight_freestream(30.0e3, 4000.0)

    with pytest.raises(ValueError, match="method"):
        compute_stagnation_heating(freestream, 0.01, 300.0, method="detra")
    with pytest.raises(ValueError, match="nose_radius"):
        compute_stagnation_heating(freestream, [0.01, -0.01], 300.0)
    with pytest.raises(ValueError, match="temp_wall"):
        compute_stagnation_heating(
            [freestream, freestream], 0.01, [300.0, 400.0, 500.0]
        )
    with pytest.raises(ValueError, match="temp_wall"):
        compute_stagnation_heating(freestream, 0.01, 0.0)
    with pytest.raises(ValueError, match="lewis_number"):
        compute_stagnation_heating(freestream, 0.01, 300.0, lewis_number=0.0)
    with pytest.raises(ValueError, match="dissociation_enthalpy"):
        compute_stagnation_heating(freestream, 0.01, 300.0, dissociation_enthalpy=-1.0)
    with pytest.raises(ValueError, match="stagnation"):
        compute_stagnation_heating(
            [freestream, freestream],
            0.01,
            300.0,
            stagnation=stagnation_state(freestream),
        )
    with pytest.raises(ValueError, match="freestream"):
        compute_stagnation_heating([], 0.01, 300.0)

    # subsonic freestream: no normal shock
    subsonic = _flight_freestream(30.0e3, 200.0)
    with pytest.raises(ValueError, match="supersonic"):
        compute_stagnation_heating(subsonic, 0.01, 300.0, method="fay_riddell")

    # Fay-Riddell needs the Prandtl number and the viscosity law
    no_pr = dataclasses.replace(freestream, pr=None)
    with pytest.raises(ValueError, match="Prandtl"):
        compute_stagnation_heating(no_pr, 0.01, 300.0, method="fay_riddell")
    no_transport = from_uvel_pres_temp(4000.0, 1000.0, 230.0, PerfectGas.air(), pr=0.71)
    with pytest.raises(ValueError, match="transport"):
        compute_stagnation_heating(no_transport, 0.01, 300.0, method="fay_riddell")

    # Sutton-Graves inputs
    with pytest.raises(ValueError, match="dens"):
        sutton_graves_heat_flux(0.0, 4000.0, 0.01)


def test_config_errors() -> None:
    """Trajectory points need altitude and uvel; unknown keys are rejected."""
    with pytest.raises(ValueError, match="altitude and uvel"):
        StagnationHeatingConfig.from_dict(
            {
                "flow_conditions": "fc.json",
                "nose_radius": 0.01,
                "temp_wall": 300.0,
                "altitude": [30.0e3],
            }
        )
    with pytest.raises(ValueError, match="nose_radiu"):
        StagnationHeatingConfig.from_dict(
            {"flow_conditions": "fc.json", "nose_radiu": 0.01, "temp_wall": 300.0}
        )


# --------------------------------------------------
# CLI
# --------------------------------------------------
def test_cli_init_and_run_trajectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """init writes the template; run reads trajectory points and writes one zone per point."""
    monkeypatch.chdir(tmp_path)
    write_json(_flight_freestream(30.0e3, 4000.0), tmp_path / "flow_conditions.json")

    # init: the documented template
    init_result = runner.invoke(app, ["stagnation-heating", "init"])
    assert init_result.exit_code == 0
    template = (tmp_path / "stagnation_heating.toml").read_text(encoding="utf-8")
    assert "[stagnation_heating]" in template

    # run: two trajectory points from a case folder
    case = tmp_path / "case"
    case.mkdir()
    write_json(_flight_freestream(30.0e3, 4000.0), case / "flow_conditions.json")
    (case / "stagnation_heating.toml").write_text(
        "[stagnation_heating]\n"
        'flow_conditions = "flow_conditions.json"\n'
        "nose_radius = [0.005, 0.05]\n"
        "temp_wall = 300.0\n"
        "altitude = [30.0e3, 40.0e3]\n"
        "uvel = [3000.0, 4000.0]\n"
        'output = "q.dat"\n',
        encoding="utf-8",
    )
    run_result = runner.invoke(
        app, ["stagnation-heating", "run", "-c", "case/stagnation_heating.toml"]
    )
    assert run_result.exit_code == 0, run_result.output
    output_text = (case / "q.dat").read_text(encoding="utf-8")
    assert output_text.count("ZONE") == 2
    assert '"q_sutton_graves" "q_fay_riddell" "dudx_s"' in output_text


def test_cli_direct_options_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct options run one condition; bad input is one error line with exit code 1."""
    monkeypatch.chdir(tmp_path)
    write_json(_flight_freestream(30.0e3, 4000.0), tmp_path / "fc.json")

    good = runner.invoke(
        app,
        [
            "stagnation-heating",
            "run",
            "--flow-conditions",
            "fc.json",
            "--nose-radius",
            "0.01",
            "--nose-radius",
            "0.02",
            "--temp-wall",
            "300",
            "--method",
            "fay_riddell",
            "--output",
            "q.dat",
        ],
    )
    assert good.exit_code == 0, good.output
    assert (tmp_path / "q.dat").exists()

    bad = runner.invoke(
        app,
        [
            "stagnation-heating",
            "run",
            "--flow-conditions",
            "fc.json",
            "--nose-radius",
            "0.01",
        ],
    )
    assert bad.exit_code == 1
    assert "error:" in bad.output


def test_example_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The bundled example copies and runs; its Fay-Riddell value is Bertin's (1 %)."""
    monkeypatch.chdir(tmp_path)
    assert "bertin_1994_ex5_2" in list_examples("stagnation_heating")

    copy_result = runner.invoke(
        app, ["stagnation-heating", "examples", "bertin_1994_ex5_2"]
    )
    run_result = runner.invoke(app, ["stagnation-heating", "run"])

    assert copy_result.exit_code == 0
    assert run_result.exit_code == 0, run_result.output
    rows = np.loadtxt(tmp_path / "stagnation_heating.dat", skiprows=3, ndmin=2)
    freestream = _bertin_freestream()
    q_fay_riddell = rows[0, 2] / (freestream.dens * BERTIN_UVEL**3)
    assert q_fay_riddell == pytest.approx(BERTIN_PERFECT, rel=0.01)
