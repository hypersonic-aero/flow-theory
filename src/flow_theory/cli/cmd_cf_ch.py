"""CLI handler for ``flow-theory cf-ch``.

The commands read flow conditions from a flow-state JSON file and sweep
``x`` from ``xs`` to ``xe``. For a plate the flow conditions are the edge
state; for a cone (``--body cone``) they are the freestream state, and the
edge state follows from the Taylor-Maccoll solution.
"""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from flow_theory.config import CfChConfig
from flow_theory.runners import run_cf_ch

from .focused_config import write_focused_config

cf_ch_app = typer.Typer(
    name="cf-ch",
    help="Flat-plate and sharp-cone skin-friction and heat-transfer calculations.",
    no_args_is_help=True,
)


@cf_ch_app.command(name="init")
def cmd_init_cf_ch(
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output TOML path."),
    ] = Path("cf_ch.toml"),
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Overwrite existing output file."),
    ] = False,
) -> None:
    """Write a focused cf/ch configuration."""
    try:
        write_focused_config("cf_ch", output, force, "flow-theory cf-ch run")
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from None


# --------------------------------------------------
# main function for the 'cf' cli command
# --------------------------------------------------
@cf_ch_app.command(name="run")
def cmd_cf_ch(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Config TOML path."),
    ] = None,
    xs: Annotated[
        float | None,
        typer.Option("--xs", help="Start x location \\[m]."),
    ] = None,
    xe: Annotated[
        float | None,
        typer.Option("--xe", help="End x location \\[m]."),
    ] = None,
    nx: Annotated[
        int | None,
        typer.Option("--nx", help="Number of x stations."),
    ] = None,
    flow_conditions: Annotated[
        Path | None,
        typer.Option(
            "--flow-conditions",
            help="Required flow-state JSON file with edge conditions.",
        ),
    ] = None,
    temp_wall: Annotated[
        float | None,
        typer.Option(
            "--temp-wall",
            help="Wall temperature [K]. Omit for adiabatic wall temperature.",
        ),
    ] = None,
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="'laminar', 'turbulent', or omit for both."),
    ] = None,
    method: Annotated[
        str | None,
        typer.Option(
            "--method",
            help=(
                "Method name. Omit to evaluate all methods for the selected mode(s). "
                "Laminar: blasius, eckert_reference, similarity. "
                "Turbulent: van_driest_ii, spalding_chi, sommer_short, "
                "white_christoph."
            ),
        ),
    ] = None,
    body: Annotated[
        str | None,
        typer.Option("--body", help="'plate' (default) or 'cone'."),
    ] = None,
    half_angle: Annotated[
        float | None,
        typer.Option("--half-angle", help="Cone half-angle \\[deg] (cone only)."),
    ] = None,
    x_coordinate: Annotated[
        str | None,
        typer.Option(
            "--x-coordinate",
            help="'surface' (default, along the wall) or 'axial' (along the axis).",
        ),
    ] = None,
    x_offset: Annotated[
        float | None,
        typer.Option(
            "--x-offset", help="Offset \\[m] added to x to reach the virtual origin."
        ),
    ] = None,
    cone_rule: Annotated[
        str | None,
        typer.Option(
            "--cone-rule",
            help="Turbulent cone rule: 'reynolds' (default) or 'factor' (cone only).",
        ),
    ] = None,
    cone_m: Annotated[
        float | None,
        typer.Option(
            "--cone-m",
            help="Exponent m of c_f ~ theta^(-m) for the cone rule (default 1/7).",
        ),
    ] = None,
    analogy_factor: Annotated[
        float | None,
        typer.Option(
            "--analogy-factor",
            help="Reynolds-analogy factor 2 Ch/cf (default Pr^(-2/3)).",
        ),
    ] = None,
    normalization: Annotated[
        str | None,
        typer.Option(
            "--normalization",
            help="'edge' (default) or 'freestream' (adds cf_inf, ch_inf).",
        ),
    ] = None,
    enthalpy_total: Annotated[
        float | None,
        typer.Option(
            "--enthalpy-total",
            help="Total enthalpy H_0 \\[J/kg] of the freestream Stanton number.",
        ),
    ] = None,
    wall_spacing_plus: Annotated[
        float | None,
        typer.Option(
            "--wall-spacing-plus",
            help="Target wall spacing in wall units for the wall-unit columns.",
        ),
    ] = None,
    output: Annotated[
        Path | None, typer.Option("--output", help="Optional Tecplot .dat output path.")
    ] = None,
) -> None:
    """Compute flat-plate or sharp-cone cf and Ch along an x sweep."""

    try:
        # select direct-option mode when any required direct input is supplied
        use_direct_options = any(
            value is not None for value in (xs, xe, nx, flow_conditions)
        )

        # the opt-in options are direct inputs too: refuse them next to --config
        # instead of ignoring them
        option_values = (
            body,
            half_angle,
            x_coordinate,
            x_offset,
            cone_rule,
            cone_m,
            analogy_factor,
            normalization,
            enthalpy_total,
            wall_spacing_plus,
        )
        has_optional_options = any(value is not None for value in option_values)
        if has_optional_options and not use_direct_options:
            raise ValueError(
                "the cone, analogy, normalization and wall-unit options need the "
                "direct inputs (--xs, --xe, --nx, --flow-conditions); with --config, "
                "set them in the config file"
            )

        if use_direct_options:
            if config is not None:
                raise ValueError("--config cannot be combined with direct inputs")
            if xs is None or xe is None or nx is None or flow_conditions is None:
                raise ValueError(
                    "xs, xe, nx, and flow_conditions are required unless --config is provided"
                )

            # build the shared runner configuration from direct options
            wall_type = "isothermal" if temp_wall is not None else "adiabatic"
            config_dict = {
                "flow_conditions": flow_conditions,
                "x": [xs, xe, nx],
                "mode": mode,
                "method": method,
                "wall_type": wall_type,
                "temp_wall": temp_wall,
                "output": output,
            }

            # the opt-in options: only those given, so the config defaults apply
            optional_options = {
                "body": body,
                "half_angle": half_angle,
                "x_coordinate": x_coordinate,
                "x_offset": x_offset,
                "cone_rule": cone_rule,
                "cone_m": cone_m,
                "analogy_factor": analogy_factor,
                "normalization": normalization,
                "enthalpy_total": enthalpy_total,
                "wall_spacing_plus": wall_spacing_plus,
            }
            for key, value in optional_options.items():
                if value is not None:
                    config_dict[key] = value

            runner_config = CfChConfig.from_dict(config_dict)
        else:
            # load the focused default configuration when no direct inputs are given
            config_path = Path("cf_ch.toml") if config is None else config
            runner_config = CfChConfig.from_file(config_path)

        # run the shared cf/ch implementation
        run_cf_ch(runner_config)

    except typer.Exit:
        raise
    except Exception as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from None
