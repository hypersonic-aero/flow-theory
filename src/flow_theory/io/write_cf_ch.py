"""Terminal and Tecplot output for cf/ch calculations."""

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
# write out cf/ch data
# --------------------------------------------------
def write_cf_ch(
    data: dict[str, object],
    fpath: Path | None,
) -> None:
    """Write all cf/ch data sets in the output dictionary to file.

    One file per mode, one zone per method. The columns are x, re_x, temp_wall,
    cf and ch (edge-based), followed by the columns of the opt-in options:
    s (running length of Re_x, for a cone or a converted/offset coordinate),
    tau_wall [Pa] and q_wall [W/m^2, positive into the wall] (when a freestream
    state was given), cf_inf and ch_inf (freestream normalization), and u_tau
    [m/s], viscous_length [m] and wall_spacing [m] (wall units).
    """

    # skip output when no file path is configured
    if fpath is None:
        logger.info("cf/ch output file is not configured; skipping file write")
        return

    # get x data (shared for all modes and methods)
    x = data["x"]
    # get re_x data (shared for all modes and methods)
    re_x = data["re_x"]

    # get modes (laminar/turbulent)
    modes = list(data["modes"])
    logger.debug("cf/ch output modes: %s", ", ".join(modes))

    # get method names for each mode
    methods = data["method_names"]
    logger.debug("cf/ch output methods by mode: %s", methods)

    # get skin-friction data (all modes and methods)
    cf_data = data["cf"]
    # get stanton number data (all modes and methods)
    ch_data = data["ch"]
    temp_wall_by_mode = data["temp_wall"]
    wall_type = str(data["wall_type"])

    # optional columns of the opt-in options: (column name, result key)
    is_default_coordinate = (
        data.get("body", "plate") == "plate"
        and data.get("x_coordinate", "surface") == "surface"
        and data.get("x_offset", 0.0) == 0.0
    )
    write_s = "s" in data and not is_default_coordinate
    optional_columns = []
    for column_name, result_key in (
        ("tau_wall", "tau_wall"),
        ("q_wall", "q_wall"),
        ("cf_inf", "cf_freestream"),
        ("ch_inf", "ch_freestream"),
        ("u_tau", "u_tau"),
        ("viscous_length", "viscous_length"),
        ("wall_spacing", "wall_spacing"),
    ):
        if result_key in data:
            optional_columns.append((column_name, result_key))

    # loop over modes (laminar/turbulent) and write each to a separate file
    for mode in modes:
        # get wall temperature
        temp_wall = float(temp_wall_by_mode[mode])

        # select the mode-specific output filename
        output_path = fpath
        if len(modes) > 1:
            output_path = output_path.with_name(
                f"{output_path.stem}_{mode}{output_path.suffix}"
            )

        mode_method_names = list(methods[mode])
        logger.debug(
            "preparing %s output with methods: %s",
            mode,
            ", ".join(mode_method_names),
        )
        logger.debug("%s output file: %s", mode, output_path)

        cf_method_values = cf_data[mode]
        ch_method_values = ch_data[mode]

        variables = ["x", "re_x", "temp_wall", "cf", "ch"]
        if write_s:
            variables.append("s")
        for column_name, _ in optional_columns:
            variables.append(column_name)
        with TecplotFile(
            output_path,
            title="flow_theory cf sweep",
            variables=variables,
        ) as tecplot_file:
            for method_name in mode_method_names:
                columns = [
                    x,
                    re_x,
                    np.full(x.size, temp_wall, dtype=float),
                    cf_method_values[method_name],
                    ch_method_values[method_name],
                ]
                if write_s:
                    columns.append(data["s"])
                for _, result_key in optional_columns:
                    columns.append(data[result_key][mode][method_name])
                values = np.column_stack(columns)
                zone_name = f"cf_ch {mode} {method_name} {wall_type}"
                tecplot_file.write_zone(zone_name, values)
                logger.debug(
                    "wrote zone %s with %d rows",
                    zone_name,
                    values.shape[0],
                )

        logger.info("wrote %s", output_path)
