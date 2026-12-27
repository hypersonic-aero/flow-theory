"""Regression tests for the similarity-based laminar skin-friction formula."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import importlib
import math
from types import SimpleNamespace

import numpy as np
import pytest
from flow_state import from_mach_pres_temp
from gas_models.thermo import PerfectGas
from gas_models.transport import get_transport_model

from flow_theory.cf_ch import compute_cf_ch_cone

cf_laminar_module = importlib.import_module("flow_theory.cf_ch.cf_laminar")
ch_module = importlib.import_module("flow_theory.cf_ch.ch")


# --------------------------------------------------
# similarity regression tests
# --------------------------------------------------
def test_adiabatic_similarity_cf_uses_solved_wall_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adiabatic similarity cf should use the wall temperature solved by simbl."""

    # build representative flat-plate state
    re_x = 1.0e6
    mach = 4.0
    temp_edge = 300.0
    temp_wall = 180.0
    gamma = 1.4
    pr = 0.72
    fpp_wall = 0.61
    temp_wall_solved = 720.0
    visc_model = get_transport_model("keyes")

    # force a known similarity solution so the formula can be checked directly
    wall_types: list[str] = []
    viscosity_models = []

    def _known_solve(inputs, options, *, visc_model):
        wall_types.append(inputs.wall_bc)
        viscosity_models.append(visc_model)
        assert options.bvp_fallback is True

        solution = SimpleNamespace(
            fpp=np.array([fpp_wall]),
            theta=np.array([temp_wall_solved / temp_edge]),
        )
        result = SimpleNamespace(converged=True)
        return solution, result

    monkeypatch.setattr(cf_laminar_module, "solve_similarity", _known_solve)

    # compute expected wall-to-edge property ratio from the derivation
    rho_w_rho_e = temp_edge / temp_wall_solved
    mu_w_mu_e = visc_model.mu(temp_wall_solved) / visc_model.mu(temp_edge)
    wall_edge_ratio = rho_w_rho_e * mu_w_mu_e
    expected_cf = math.sqrt(2.0) * wall_edge_ratio * fpp_wall / math.sqrt(re_x)

    # evaluate similarity cf through the public laminar API
    cf_value = cf_laminar_module.cf_laminar(
        x=np.array([0.1]),
        re1=1.0e7,
        mach=mach,
        temp_edge=temp_edge,
        temp_wall=temp_wall,
        wall_type="adiabatic",
        gamma=gamma,
        pr=pr,
        method="similarity",
        visc_model=visc_model,
    )

    # check
    assert wall_types == ["adiabatic"]
    assert viscosity_models == [visc_model]
    assert cf_value == pytest.approx(np.array([expected_cf]))


@pytest.mark.parametrize("wall_type", ["isothermal", "adiabatic"])
@pytest.mark.parametrize("mach", [0.5, 5.0, 10.0])
def test_similarity_ch_is_exact_for_unit_prandtl_number(mach: float, wall_type: str) -> None:
    """Pr = 1 (Crocco's integral): T_aw = T_0 and Ch = cf / 2, for any viscosity law."""

    visc_model = get_transport_model("sutherland")
    ch_value, temp_adiabatic = cf_laminar_module.ch_laminar_similarity(
        np.array([1.0e6]), mach, 220.0, 300.0, wall_type, 1.4, 1.0, visc_model
    )

    # cf at the wall temperature of the Ch evaluation (0.99 T_aw for an adiabatic wall)
    temp_wall = 300.0 if wall_type == "isothermal" else 0.99 * temp_adiabatic
    cf_value = cf_laminar_module.cf_laminar(
        0.1, 1.0e7, mach, 220.0, temp_wall, "isothermal", pr=1.0, method="similarity"
    )

    # check
    assert temp_adiabatic == pytest.approx(220.0 * (1.0 + 0.2 * mach**2), rel=1.0e-6)
    assert ch_value[0] == pytest.approx(0.5 * cf_value, rel=1.0e-6)


def test_similarity_heat_flux_changes_sign_at_its_adiabatic_wall() -> None:
    """q_w of the cone should follow the similarity solution's T_aw, not sqrt(Pr) recovery."""

    gas = PerfectGas.custom(gamma=1.4, r_gas=287.0531, name="air")
    freestream = from_mach_pres_temp(
        6.0, 1200.0, 225.0, gas, transport=get_transport_model("sutherland"), pr=0.72
    )

    def _heat_flux(temp_wall: float) -> dict[str, object]:
        return compute_cf_ch_cone(
            0.5, freestream, 7.0, temp_wall, "isothermal", mode="laminar", method="similarity"
        )

    # below, at and above the adiabatic wall temperature of the solution
    result = _heat_flux(300.0)
    temp_adiabatic = result["temp_adiabatic_similarity"]
    q_cold = result["q_wall"]["laminar"]["similarity"][0]
    q_adiabatic = _heat_flux(temp_adiabatic)["q_wall"]["laminar"]["similarity"][0]
    q_hot = _heat_flux(1.1 * temp_adiabatic)["q_wall"]["laminar"]["similarity"][0]

    # check
    assert temp_adiabatic < result["temp_recovery"]["laminar"]
    assert abs(q_adiabatic) < 1.0e-6 * q_cold
    assert q_cold > 0.0 > q_hot


def test_similarity_ch_uses_given_analogy_factor(monkeypatch: pytest.MonkeyPatch) -> None:
    """With an explicit analogy factor, similarity Ch should be RA cf / 2."""

    # build known skin-friction output
    cf_value = 2.5e-3
    pr = 0.72
    calls: list[str] = []

    def _known_cf(*args, method: str, **kwargs) -> np.ndarray:
        calls.append(method)
        return np.array([cf_value])

    # replace the skin-friction calculation so method forwarding is observable
    monkeypatch.setattr(ch_module, "cf_laminar", _known_cf)

    # evaluate Stanton number through the public laminar API
    ch_value = ch_module.ch_laminar(
        x=np.array([0.1]),
        re1=1.0e7,
        mach=4.0,
        temp_edge=300.0,
        temp_wall=180.0,
        wall_type="isothermal",
        pr=pr,
        method="similarity",
        analogy_factor=1.2,
    )

    # check
    expected_ch = 0.5 * 1.2 * cf_value
    assert calls == ["similarity"]
    assert ch_value == pytest.approx(np.array([expected_ch]))


def test_laminar_ch_defaults_to_blasius(monkeypatch: pytest.MonkeyPatch) -> None:
    """Laminar Ch should share the Blasius default used by laminar cf."""

    # track the method forwarded to the skin-friction API
    methods = []

    def _known_cf(*args, method: str, **kwargs) -> float:
        methods.append(method)
        return 2.5e-3

    monkeypatch.setattr(ch_module, "cf_laminar", _known_cf)

    # evaluate Stanton number without selecting a method
    ch_module.ch_laminar(
        x=0.1,
        re1=1.0e7,
        mach=4.0,
        temp_edge=300.0,
        temp_wall=180.0,
        wall_type="isothermal",
    )

    # check
    assert methods == ["blasius"]


def test_laminar_cf_rejects_method_aliases() -> None:
    """Laminar methods should require an exact registered method name."""

    # check
    with pytest.raises(
        ValueError,
        match="method must be one of.*eckert_reference_temperature",
    ):
        cf_laminar_module.cf_laminar(
            x=np.array([0.1]),
            re1=1.0e7,
            mach=4.0,
            temp_edge=300.0,
            temp_wall=180.0,
            wall_type="isothermal",
            method="eckert_reference_temperature",
        )
