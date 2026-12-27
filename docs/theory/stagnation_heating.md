# Stagnation-Point Heating

Estimates of the convective heat flux $q_w$ (positive into the wall) at the stagnation point of a blunt
axisymmetric nose of radius $R_n$ in air. Both methods assume a laminar boundary layer, a catalytic wall and no
radiation. The subscript $s$ is the stagnation point behind the bow shock.

## Sutton-Graves

The relation for a gas in chemical equilibrium is[^sutton_graves_1971_33]

$$
q_w = K\,\sqrt{\frac{p_s}{R_n}}\,(h_s - h_w),
\qquad
K = 0.1113\ \frac{\mathrm{kg}}{\mathrm{s\,m^{3/2}\,atm^{1/2}}}
$$

with $K$ for air[^sutton_graves_1971_table2]. With the hypersonic approximations
$h_s - h_w \approx V_\infty^2/2$ and $p_s \approx \rho_\infty V_\infty^2$ it becomes[^bertin_1994_541]

$$
q_w = k\,\sqrt{\frac{\rho_\infty}{R_n}}\,V_\infty^3,
\qquad
k = \frac{K}{2\sqrt{101325\ \mathrm{Pa}}} = 1.7483\times10^{-4}\ \mathrm{kg^{1/2}/m},
$$

which is the form used here. It neglects the wall enthalpy (cold wall). With `wall_correction` it is multiplied by
$(1 - h_w/h_s)$[^tauber_1989_40], with $h_s = c_p T_0$ and $h_w = c_p T_w$.

**Range:** $h_s$ = 2.3 to 116.2 MJ/kg, $p_s$ = 0.001 to 100 atm, $T_w$ = 300 and
1111 K[^sutton_graves_1971_range].

## Fay-Riddell

The equilibrium boundary-layer relation is[^fay_riddell_1958_63]

$$
q_w = 0.76\,\mathrm{Pr}^{-0.6}\,(\rho_w\mu_w)^{0.1}(\rho_s\mu_s)^{0.4}
\left[1 + \left(\mathrm{Le}^{0.52} - 1\right)\frac{h_D}{h_s}\right]
(h_s - h_w)\sqrt{\left(\frac{du_e}{dx}\right)_s},
$$

with the Newtonian velocity gradient[^fay_riddell_1958_64]

$$
\left(\frac{du_e}{dx}\right)_s = \frac{1}{R_n}\sqrt{\frac{2\,(p_s - p_\infty)}{\rho_s}} .
$$

- **Stagnation state** ($p_s$, $\rho_s$, $\mu_s$): normal shock and isentropic compression to rest, for a
  calorically perfect gas. Another state can be given with `stagnation`.
- **Wall state** ($\rho_w$, $\mu_w$): stagnation pressure at the wall temperature.
- **Enthalpies**: $h_s = c_p T_\infty + V_\infty^2/2$ and $h_w = c_p T_w$.
- **Dissociation**: the Lewis number $\mathrm{Le}$ and the dissociation enthalpy $h_D$ are inputs. The defaults,
  $\mathrm{Le} = 1$ and $h_D = 0$, switch the term off.

**Range:** $V_\infty$ = 1.77 to 6.95 km/s, altitude 7.6 to 36.6 km, $T_w$ = 300 to 3000 K,
$\mathrm{Le}$ = 1 to 2, $\mathrm{Pr}$ = 0.71[^fay_riddell_1958_range].

## References

[^sutton_graves_1971_33]: Sutton, K. and Graves, R.A., Jr. (1971). A general stagnation-point convective-heating equation for arbitrary gas mixtures. NASA TR R-376. Eq. (33), p. 13.
[^sutton_graves_1971_table2]: Sutton and Graves (1971), Table II, p. 39; Eqs. (41)-(42), p. 15, and Table I, p. 38.
[^bertin_1994_541]: Bertin, J.J. (1994). *Hypersonic Aerothermodynamics*. AIAA. Eqs. (5-40)-(5-42), p. 256.
[^tauber_1989_40]: Tauber, M.E. (1989). A review of high-speed, convective, heat-transfer computation methods. NASA TP-2914. Eqs. (38)-(40), p. 6; p. 7 (velocity gradient of a sphere 7.7 % above Newtonian, constant 1.90).
[^sutton_graves_1971_range]: Sutton and Graves (1971), p. 7.
[^fay_riddell_1958_63]: Fay, J.A. and Riddell, F.R. (1958). Theory of stagnation point heat transfer in dissociated air. *Journal of the Aeronautical Sciences*, 25(2), 73-85. DOI: [10.2514/8.7517](https://doi.org/10.2514/8.7517). Eq. (63) and its footnote, p. 81; Eqs. (45) and (58), pp. 78 and 80; Eq. (61), p. 81.
[^fay_riddell_1958_64]: Fay and Riddell (1958), Eq. (64), p. 82.
[^fay_riddell_1958_range]: Fay and Riddell (1958), p. 80, items (a)-(e); p. 79 (Lewis number about 1.4).
