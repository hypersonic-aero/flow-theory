"""Starter [cf_ch] section template."""


# --------------------------------------------------
# public API
# --------------------------------------------------
def render_cf_ch_section() -> str:
    """Build a starter [cf_ch] section."""

    lines = [
        "# --------------------------------------------------",
        "# skin-friction/stanton number estimates",
        "# --------------------------------------------------",
        "[cf_ch]",
        "# toggle to enable/disable this section when running flow-theory",
        "# flow conditions file path (JSON) for this section",
        "# (relative to this file): the freestream state; for a plate it is also",
        "# the edge state, for a cone the edge state follows from Taylor-Maccoll",
        'flow_conditions = "flow_conditions.json"',
        "# x input options:",
        "# - single location             : x = 1.0",
        "# - start, end, number of points: x = [0.001, 1.0, 100]",
        "# - start, end, increment       : x = [0.001, 1.0, 0.002]",
        "x = [1.0e-3, 1.0, 100]",
        '# mode: "laminar" or "turbulent" -> compute both if unset',
        'mode = ""',
        "# method: what methods are used to compute -> compute all if unset",
        '# laminar methods: "blasius", "eckert_reference", "similarity"',
        '# turbulent methods: "van_driest_ii", "spalding_chi", "sommer_short", "white_christoph"',
        'method = ""',
        '# wall type: "adiabatic" or "isothermal"',
        'wall_type = "adiabatic"',
        "# wall temperature (K) for isothermal wall condition; ignored for adiabatic wall",
        "temp_wall = 300.0",
        '# body: "plate" or "cone" (sharp cone at zero angle of attack)',
        'body = "plate"',
        "# cone half-angle (deg), cone only",
        "# half_angle = 7.0",
        '# x coordinate: "surface" (along the wall from the virtual origin) or',
        '# "axial" (along the axis, converted to the surface with the half-angle)',
        'x_coordinate = "surface"',
        "# offset (m) added to x to reach the virtual origin (sharp tip or leading",
        "# edge); Re_x is formed with s = x + x_offset (over cos(half_angle) for axial x)",
        "x_offset = 0.0",
        '# turbulent cone rule, cone only: "reynolds" -> plate value at Re_x/(2+m),',
        '# "factor" -> c_f x (2+m)^(m/(m+1)); default "reynolds"',
        '# cone_rule = "reynolds"',
        "# exponent m of the turbulent power law c_f ~ theta^(-m), cone only (default 1/7)",
        "# cone_m = 0.142857142857",
        "# Reynolds-analogy factor 2 Ch/cf; omit for Pr^(-2/3)",
        "# analogy_factor = 1.0",
        '# normalization: "edge" or "freestream" (adds cf_inf, ch_inf columns)',
        'normalization = "edge"',
        "# total enthalpy H_0 (J/kg) of the freestream Stanton number",
        "# q_w/(rho_inf U_inf (H_0 - c_p T_w)); omit for c_p T_0 of the freestream",
        "# enthalpy_total = 2.0e6",
        "# target wall spacing in wall units for the u_tau, viscous_length and",
        "# wall_spacing columns; omit for none",
        "# wall_spacing_plus = 1.0",
        "# output base filename; if both modes run, writes *_laminar and *_turbulent",
        "# (relative to this file)",
        'output = "cf_vs_x.dat"',
    ]
    return "\n".join(lines)
