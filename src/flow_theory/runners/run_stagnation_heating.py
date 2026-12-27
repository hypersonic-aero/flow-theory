"""Runner for the [stagnation_heating] section."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import logging

from flow_state import from_uvel_altitude_atmosphere
from flow_state.io import read_json
from gas_models.thermo import PerfectGas
from gas_models.transport import transport_model_from_spec

from flow_theory.config import StagnationHeatingConfig
from flow_theory.io import write_stagnation_heating
from flow_theory.runners.common import as_float_list, broadcast_sweep
from flow_theory.stagnation_heating import compute_stagnation_heating

logger = logging.getLogger("flow-theory")


# --------------------------------------------------
# runner for stagnation-point heating calculations
# --------------------------------------------------
def run_stagnation_heating(config: StagnationHeatingConfig) -> None:
    """Execute a stagnation-point heating calculation."""

    # validate runner input type at the boundary
    if not isinstance(config, StagnationHeatingConfig):
        raise TypeError(
            "wrong input: run_stagnation_heating expects a StagnationHeatingConfig instance"
        )

    # read the freestream state (condition, gas, viscosity law, Prandtl number)
    flow_state = read_json(config.flow_conditions)

    # freestream states: the file's condition, or one per trajectory point
    if config.altitude is None:
        freestreams = [flow_state]
    else:
        # broadcast altitude and velocity to a common number of points
        swept = broadcast_sweep(
            altitude=as_float_list(config.altitude, "stagnation_heating.altitude"),
            uvel=as_float_list(config.uvel, "stagnation_heating.uvel"),
        )

        # the gas and viscosity law of the flow-conditions file at every point
        gas = PerfectGas.custom(
            gamma=flow_state.gamma,
            r_gas=flow_state.r_gas,
            name=flow_state.gas_model,
        )
        visc_model = transport_model_from_spec(flow_state.transport_model)
        freestreams = []
        for altitude, uvel in zip(swept["altitude"], swept["uvel"]):
            point = from_uvel_altitude_atmosphere(
                float(altitude),
                float(uvel),
                gas,
                transport=visc_model,
                atm=config.atmosphere,
                pr=flow_state.pr,
            )
            freestreams.append(point)
        logger.debug("built %d trajectory points", len(freestreams))

    # compute the heat fluxes
    result = compute_stagnation_heating(
        freestreams,
        as_float_list(config.nose_radius, "stagnation_heating.nose_radius"),
        as_float_list(config.temp_wall, "stagnation_heating.temp_wall"),
        method=config.method,
        wall_correction=config.wall_correction,
        lewis_number=config.lewis_number,
        dissociation_enthalpy=config.dissociation_enthalpy,
    )

    # report and optionally write the results
    write_stagnation_heating(result, config.output)
