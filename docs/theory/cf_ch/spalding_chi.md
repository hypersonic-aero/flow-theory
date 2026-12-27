# Spalding-Chi Method

This turbulent method uses the same incompressible Karman-Schoenherr relation as
van Driest II and Sommer-Short, with the compressibility transformation of Spalding and
Chi[^spalding_chi_1964], as summarized by Hopkins and Inouye (Eqs. 27-28, p. 996)[^hopkins_inouye_1971].

The shared turbulent mapping structure is documented in
[Turbulent Estimates](turbulent.md).

The Spalding-Chi correction factors are

$$
F_c = \frac{rm}{\left[\sin^{-1}(\alpha) + \sin^{-1}(\beta)\right]^2},
$$

$$
F_x = \frac{F_\theta}{F_c},
$$

where (Spalding and Chi, Eq. 52, p. 135, with \(F_x = F_\theta/F_c\) from their Eq. 25, p. 131)

$$
F_\theta = \frac{1}{F^{0.702}F_{aw}^{0.772}}.
$$

The temperature ratios are

$$
F = \frac{T_w}{T_e},
\qquad
F_{aw} = \frac{T_w}{T_{aw}},
\qquad
\frac{T_{aw}}{T_e} = 1 + rm.
$$

The remaining factors match the van Driest II transformation:

$$
m = \frac{\gamma-1}{2}M_e^2,
\qquad
r = \mathrm{Pr}^{1/3},
$$

$$
a = \sqrt{\frac{mr}{F}},
\qquad
b = \frac{1 + rm - F}{F},
\qquad
D = \sqrt{4a^2+b^2},
$$

$$
\alpha = \frac{2a^2-b}{D},
\qquad
\beta = \frac{b}{D}.
$$

## References

[^spalding_chi_1964]: Spalding, D.B. and Chi, S.W. (1964). The drag of a compressible turbulent boundary layer on a smooth flat plate with and without heat transfer. *Journal of Fluid Mechanics*, 18(1), 117-143. DOI: [10.1017/S0022112064000088](https://doi.org/10.1017/S0022112064000088). Eq. (25), p. 131; Eq. (52), p. 135.
[^hopkins_inouye_1971]: Hopkins, E.J. and Inouye, M. (1971). An evaluation of theories for predicting turbulent skin friction and heat transfer on flat plates at supersonic and hypersonic Mach numbers. *AIAA Journal*, 9(6), 993-1003. DOI: [10.2514/3.6323](https://doi.org/10.2514/3.6323). Eqs. (27)-(28), p. 996.
