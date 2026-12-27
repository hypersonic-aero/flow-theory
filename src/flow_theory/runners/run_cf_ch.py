"""Runner for the [cf_ch] section."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import logging

from flow_state.io import read_json
from gas_models.transport import transport_model_from_spec

from flow_theory.cf_ch import compute_cf_ch, compute_cf_ch_cone
from flow_theory.cf_ch.cone import DEFAULT_CONE_M, DEFAULT_CONE_RULE
from flow_theory.config import CfChConfig
from flow_theory.io import write_cf_ch

logger = logging.getLogger("flow-theory")


# --------------------------------------------------
# runner for cf/ch calculations
#
# orchestrates the cf/ch calculation and output for a given config
# --------------------------------------------------
def run_cf_ch(config: CfChConfig) -> None:
    """Execute a cf/ch calculation."""

    # --------------------------------------------------
    # validate runner input type at the boundary
    # --------------------------------------------------
    if not isinstance(config, CfChConfig):
        raise TypeError("wrong input: run_cf_ch expects a CfChConfig instance")

    # --------------------------------------------------
    # get the complete flow state from the input JSON file
    # note: read_json is from flow-state, transport_model_from_spec from gas-models
    # --------------------------------------------------
    flow_state = read_json(config.flow_conditions)

    # --------------------------------------------------
    # compute cf/ch estimates
    # --------------------------------------------------
    if config.body == "cone":
        # cone: the flow conditions are the freestream, the edge state follows
        # from the Taylor-Maccoll solution
        cone_rule = DEFAULT_CONE_RULE if config.cone_rule is None else config.cone_rule
        cone_m = DEFAULT_CONE_M if config.cone_m is None else config.cone_m
        cf_ch_data = compute_cf_ch_cone(
            config.x,
            flow_state,
            config.half_angle,
            config.temp_wall,
            config.wall_type,
            mode=config.mode,
            method=config.method,
            x_coordinate=config.x_coordinate,
            x_offset=config.x_offset,
            cone_rule=cone_rule,
            cone_m=cone_m,
            analogy_factor=config.analogy_factor,
            normalization=config.normalization,
            enthalpy_total=config.enthalpy_total,
            wall_spacing_plus=config.wall_spacing_plus,
        )

        # report the edge state
        cone_state = cf_ch_data["edge"]
        edge = cone_state.edge
        logger.info(
            "cone edge state (Taylor-Maccoll, half-angle %g deg): M_e = %.6g, "
            "T_e = %.6g K, p_e = %.6g Pa, u_e = %.6g m/s, Re1_e = %.6g 1/m, "
            "shock angle %.6g deg",
            cone_state.half_angle,
            edge.mach,
            edge.temp,
            edge.pres,
            edge.uvel,
            edge.re1,
            cone_state.shock_angle,
        )
    else:
        # plate: the flow conditions are the edge state; they are also the
        # freestream reference when dimensional output is requested
        needs_freestream = (
            config.normalization == "freestream" or config.wall_spacing_plus is not None
        )
        freestream = flow_state if needs_freestream else None

        # reconstruct the exact viscosity law from the flow-state specification
        visc_model = transport_model_from_spec(flow_state.transport_model)

        cf_ch_data = compute_cf_ch(
            config.x,
            flow_state.re1,
            flow_state.mach,
            flow_state.temp,
            config.temp_wall,
            config.wall_type,
            mode=config.mode,
            method=config.method,
            gamma=flow_state.gamma,
            pr=flow_state.pr,
            visc_model=visc_model,
            x_coordinate=config.x_coordinate,
            x_offset=config.x_offset,
            analogy_factor=config.analogy_factor,
            freestream=freestream,
            normalization=config.normalization,
            enthalpy_total=config.enthalpy_total,
            wall_spacing_plus=config.wall_spacing_plus,
        )

    # print and optionally write results
    write_cf_ch(cf_ch_data, config.output)
