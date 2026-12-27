"""CLI handler for ``flow-theory stagnation-heating``."""

# --------------------------------------------------
# load necessary modules
# --------------------------------------------------
from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from flow_theory.config import StagnationHeatingConfig
from flow_theory.runners import run_stagnation_heating

from .examples_command import build_examples_command
from .focused_config import write_focused_config

stagnation_heating_app = typer.Typer(
    name="stagnation-heating",
    help="Stagnation-point heat flux of a blunt nose (Sutton-Graves, Fay-Riddell).",
    no_args_is_help=True,
)


@stagnation_heating_app.command(name="init")
def cmd_init_stagnation_heating(
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output TOML path."),
    ] = Path("stagnation_heating.toml"),
    force: Annotated[
        bool,
        typer.Option("--force", "-f", help="Overwrite existing output file."),
    ] = False,
) -> None:
    """Write a focused stagnation-heating configuration."""
    try:
        write_focused_config(
            "stagnation_heating",
            output,
            force,
            "flow-theory stagnation-heating run",
        )
    except (OSError, ValueError) as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from None


# --------------------------------------------------
# main function for the stagnation-heating command
# --------------------------------------------------
@stagnation_heating_app.command(name="run")
def cmd_stagnation_heating(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Config TOML path."),
    ] = None,
    flow_conditions: Annotated[
        Path | None,
        typer.Option(
            "--flow-conditions",
            help="Flow-state JSON file with the freestream conditions.",
        ),
    ] = None,
    nose_radius: Annotated[
        list[float] | None,
        typer.Option("--nose-radius", help="Nose radius \\[m]; repeat for several."),
    ] = None,
    temp_wall: Annotated[
        float | None,
        typer.Option("--temp-wall", help="Wall temperature \\[K]."),
    ] = None,
    method: Annotated[
        str | None,
        typer.Option("--method", help="sutton_graves or fay_riddell (default: both)."),
    ] = None,
    wall_correction: Annotated[
        bool,
        typer.Option(
            "--wall-correction",
            help="Apply the wall-enthalpy correction (1 - h_w/h_s) to Sutton-Graves.",
        ),
    ] = False,
    lewis_number: Annotated[
        float | None,
        typer.Option("--lewis-number", help="Lewis number of the Fay-Riddell term."),
    ] = None,
    dissociation_enthalpy: Annotated[
        float | None,
        typer.Option(
            "--dissociation-enthalpy",
            help="Dissociation enthalpy h_D \\[J/kg] of the Fay-Riddell term.",
        ),
    ] = None,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Optional Tecplot output path."),
    ] = None,
) -> None:
    """Compute the stagnation-point heat flux against nose radius."""

    try:
        # select direct-option mode when a required input is supplied
        use_direct_options = (
            flow_conditions is not None
            or nose_radius is not None
            or temp_wall is not None
        )

        if use_direct_options:
            if config is not None:
                raise ValueError("--config cannot be combined with direct inputs")
            if flow_conditions is None or not nose_radius or temp_wall is None:
                raise ValueError(
                    "--flow-conditions, --nose-radius and --temp-wall are required "
                    "unless --config is provided"
                )

            # build the shared runner configuration from direct options
            config_dict = {
                "flow_conditions": flow_conditions,
                "nose_radius": list(nose_radius),
                "temp_wall": temp_wall,
                "method": method,
                "wall_correction": wall_correction,
                "output": output,
            }

            # the opt-in options: only those given, so the config defaults apply
            for key, value in (
                ("lewis_number", lewis_number),
                ("dissociation_enthalpy", dissociation_enthalpy),
            ):
                if value is not None:
                    config_dict[key] = value

            runner_config = StagnationHeatingConfig.from_dict(config_dict)
        else:
            # the options of the direct mode mean nothing with a config file
            has_direct_extras = (
                method is not None
                or wall_correction
                or lewis_number is not None
                or dissociation_enthalpy is not None
                or output is not None
            )
            if has_direct_extras:
                raise ValueError(
                    "the method and model options need the direct inputs "
                    "(--flow-conditions, --nose-radius, --temp-wall); with --config, "
                    "set them in the config file"
                )

            # load the focused default configuration when no direct inputs are given
            config_path = Path("stagnation_heating.toml") if config is None else config
            runner_config = StagnationHeatingConfig.from_file(config_path)

        # run the shared stagnation-heating implementation
        run_stagnation_heating(runner_config)

    except typer.Exit:
        raise
    except Exception as error:
        typer.echo(f"error: {error}", err=True)
        raise typer.Exit(1) from None


# --------------------------------------------------
# examples: bundled cases, copied into the current folder to run
# --------------------------------------------------
stagnation_heating_app.command(name="examples")(
    build_examples_command("stagnation_heating", "stagnation-heating")
)
