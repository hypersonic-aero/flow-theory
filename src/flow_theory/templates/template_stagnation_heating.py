"""Starter [stagnation_heating] section template."""


# --------------------------------------------------
# public API
# --------------------------------------------------
def render_stagnation_heating_section() -> str:
    """Build a starter [stagnation_heating] section."""

    lines = [
        "# --------------------------------------------------",
        "# stagnation-point heat flux of a blunt axisymmetric nose",
        "# --------------------------------------------------",
        "[stagnation_heating]",
        "# flow conditions (flow-state JSON with the freestream), relative to this file;",
        "# with trajectory points it gives the gas, viscosity law and Prandtl number",
        'flow_conditions = "flow_conditions.json"',
        "# nose radius [m]: one value or a list",
        "nose_radius = [0.005, 0.01, 0.02, 0.05, 0.1]",
        "# wall temperature [K]: one value, or one per trajectory point",
        "temp_wall = 300.0",
        "# trajectory points (optional): altitude [m] and velocity [m/s], one value",
        "# or a list each; the freestream follows from the atmosphere model and",
        "# replaces the condition of flow_conditions",
        "# altitude = [30.0e3, 40.0e3]",
        "# uvel = [3000.0, 5000.0]",
        '# atmosphere model of the trajectory points: "ussa76" or "cira86"',
        '# atmosphere = "ussa76"',
        '# method: "sutton_graves" or "fay_riddell" -> compute both if unset',
        'method = ""',
        "# Sutton-Graves wall-enthalpy correction (1 - h_w/h_s); false is the",
        "# original cold-wall relation",
        "wall_correction = false",
        "# Fay-Riddell Lewis-number term 1 + (Le^0.52 - 1) h_D/h_s: Lewis number and",
        "# dissociation enthalpy h_D [J/kg]; the defaults switch it off",
        "lewis_number = 1.0",
        "dissociation_enthalpy = 0.0",
        "# output file (Tecplot ASCII), relative to this file",
        'output = "stagnation_heating.dat"',
    ]

    return "\n".join(lines)
