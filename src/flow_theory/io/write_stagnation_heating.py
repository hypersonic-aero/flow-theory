"""Terminal and Tecplot output for stagnation-point heating calculations."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .tecplot_ascii import TecplotFile

logger = logging.getLogger("flow-theory")


# --------------------------------------------------
# stagnation-point heating output
# --------------------------------------------------
def write_stagnation_heating(
    data: dict[str, object],
    fpath: Path | None,
) -> None:
    """Report and optionally write a stagnation-point heating result.

    The terminal report lists q_w [W/m^2] per freestream point and nose radius,
    and every validity note as a warning. The Tecplot file has one zone per
    freestream point; the columns are R_nose [m], q_<method> [W/m^2, positive
    into the wall] for each method, and dudx_s [1/s] (Fay-Riddell velocity
    gradient) when Fay-Riddell ran.
    """

    # get the shared data
    methods = list(data["methods"])
    radius_values = data["nose_radius"]
    q_by_method = data["q_wall"]
    notes_by_method = data["notes"]
    freestreams = data["freestream"]
    temp_wall_values = data["temp_wall"]

    # report every point: the condition, the heat flux per radius, the notes
    for index, state in enumerate(freestreams):
        logger.info(
            "point %d: V = %.6g m/s, M = %.6g, rho = %.6g kg/m^3, h_s = %.6g MJ/kg, "
            "T_w = %.6g K",
            index,
            state.uvel,
            state.mach,
            state.dens,
            float(data["enth_stag"][index]) / 1e6,
            float(temp_wall_values[index]),
        )
        for radius_index, radius in enumerate(radius_values):
            values = ", ".join(
                f"{method} = {q_by_method[method][index, radius_index]:.6e}"
                for method in methods
            )
            logger.info("  R_nose = %.6g m: q_w [W/m^2]: %s", radius, values)
        for method in methods:
            for note in notes_by_method[method][index]:
                logger.warning("point %d: %s", index, note)

    # skip file output when no path is configured
    if fpath is None:
        logger.info(
            "stagnation-heating output file is not configured; skipping file write"
        )
        return

    # one column per method, plus the Fay-Riddell velocity gradient
    variables = ["R_nose"]
    for method in methods:
        variables.append(f"q_{method}")
    write_gradient = "fay_riddell" in methods
    if write_gradient:
        variables.append("dudx_s")

    # one zone per freestream point
    with TecplotFile(
        fpath,
        title="flow_theory stagnation-point heating",
        variables=variables,
    ) as tecplot_file:
        for index, state in enumerate(freestreams):
            columns = [radius_values]
            for method in methods:
                columns.append(q_by_method[method][index])
            if write_gradient:
                columns.append(data["velocity_gradient"][index])
            values = np.column_stack(columns)
            zone_name = (
                f"point {index} V={state.uvel:.6g} M={state.mach:.6g} "
                f"Tw={float(temp_wall_values[index]):.6g}"
            )
            tecplot_file.write_zone(zone_name, values)
            logger.debug("wrote zone %s with %d rows", zone_name, values.shape[0])

    logger.info("wrote %s", fpath)
