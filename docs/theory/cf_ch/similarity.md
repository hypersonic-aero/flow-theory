# Similarity Method

This method estimates skin friction directly from a Falkner-Skan similarity
solution[^falkner_skan_1931].

It uses the simbl similarity solver[^simbl_software] to obtain the wall-shear
quantity \(f''(0)\), where the normalized streamwise velocity is
\(\overline{u} = u/u_e\). Thus,

$$
f''(0) = \left.\frac{\partial \overline{u}}{\partial \eta}\right|_w,
$$

$$
\left.\frac{\partial u}{\partial \eta}\right|_w = u_e f''(0).
$$

Convert to physical wall-normal gradient using the Falkner-Skan coordinate
transformation (see
[Falkner-Skan Derivation](https://hypersonic-aero.github.io/similarity-bl/theory/falkner_skan/derivation/)):

$$
\left.\frac{\partial \eta}{\partial y}\right|_w
=
\left.\frac{\rho u_e}{\sqrt{2\xi}}\right|_w
=
\frac{\rho_w u_e}{\sqrt{2\xi}}.
$$

Here \(\xi\) is the transformed streamwise coordinate,

$$
\xi = \int_0^x \rho_e\mu_e u_e\,dx',
$$

so

$$
\left.\frac{\partial u}{\partial y}\right|_w
=
\left.\frac{\partial u}{\partial \eta}\right|_w
\left.\frac{\partial \eta}{\partial y}\right|_w
=
 f''(0)\frac{\rho_w u_e^2}{\sqrt{2\xi}}.
$$

Substitute into the skin-friction definition from the
[Skin Friction and Stanton Number overview](../cf_ch.md) to get

$$
c_f(\xi)
=
\frac{2\mu_w}{\rho_e u_e^2}\overbrace{\left.\frac{\partial u}{\partial y}\right|_w}^{f''(0)\frac{\rho_w u_e^2}{\sqrt{2\xi}}}
=
\frac{\mu_w\rho_w}{\rho_e}\,\frac{\sqrt{2}}{\sqrt{\xi}}\,f''(0).
$$

The Stanton number comes from the similarity solution's own wall heat flux, not from the Reynolds
analogy. With \(\theta = T/T_e\) and \(q_w = k_w\,\partial T/\partial y|_w\) (positive into the wall), the same
substitution gives

$$
C_h = \frac{q_w}{\rho_e u_e c_p (T_{aw} - T_w)}
=
\frac{\mu_w\rho_w}{\rho_e}\,\frac{1}{\sqrt{2\xi}}\,
\frac{\theta'(0)}{\mathrm{Pr}\,(\theta_{aw} - \theta_w)},
$$

where \(T_{aw}\) is the adiabatic wall temperature of the similarity solution (a second solve with an
adiabatic wall), not the estimate \(r = \sqrt{\mathrm{Pr}}\) of the other laminar methods. At
\(T_w = T_{aw}\) the heat flux and the temperature difference both vanish; within 1 % of \(T_{aw}\), and
for an adiabatic wall, the ratio is evaluated at \(T_w = 0.99\,T_{aw}\).

If `analogy_factor` is given, the method uses the Reynolds analogy
with that factor instead.

## Limits

### Zero Pressure Gradient Flat Plate

For a zero-pressure-gradient flat plate,

$$
\xi = \rho_e\mu_e u_e x.
$$

The edge quantities (subscript e) are freestream quantities (subscript
\(\infty\)). Therefore,

$$
\xi = \rho_\infty u_\infty \mu_\infty x.
$$

Using the unit Reynolds number,

$$
Re_1 = \frac{\rho_\infty u_\infty}{\mu_\infty},
$$

and the Reynolds number based on the streamwise coordinate,

$$
Re_x = Re_1 x,
$$

so

$$
\xi = Re_1 \mu_\infty^2 x = Re_x \mu_\infty^2.
$$

Substituting this into the expression above and recognizing
\(\rho_e = \rho_\infty\) results in

$$
c_f = \frac{\mu_w\rho_w}{\rho_\infty} \frac{\sqrt{2}}{\sqrt{Re_x \mu_\infty^2}} f''(0)
=
\frac{\mu_w\rho_w}{\mu_\infty \rho_\infty} \sqrt{\frac{2}{Re_x}} f''(0).
$$

### Circular Cone

For axisymmetric flow over a sharp circular cone at zero angle of attack, the Mangler
transformation maps the laminar boundary layer to a flat-plate one with the same Falkner-Skan
structure[^mangler_1948]. The edge quantities do not reduce to freestream values: they are the
cone-surface quantities of the Taylor-Maccoll solution, constant along the cone,

$$
\begin{aligned}
\rho_e &= \rho_{e,\mathrm{TM}} = \text{const.}, \\
u_e &= u_{e,\mathrm{TM}} = \text{const.}, \\
\mu_e &= \mu_{e,\mathrm{TM}} = \text{const.}
\end{aligned}
$$

With \(s\) the distance along the cone surface from the virtual sharp tip and

$$
\mathrm{Re}_s = \frac{\rho_{e,\mathrm{TM}}\,u_{e,\mathrm{TM}}\,s}{\mu_{e,\mathrm{TM}}},
$$

the cone's skin friction is \(\sqrt{3}\) times the flat-plate value at the same \(\mathrm{Re}_s\)
(Mangler 1948, Eq. 18; White 2006, Eq. 7-83a)[^mangler_1948][^white_2006_783]:

$$
c_{f,\mathrm{cone}}
=
\sqrt{3}\,\frac{\mu_w\rho_w}{\rho_{e,\mathrm{TM}}\,\mu_{e,\mathrm{TM}}}
\sqrt{\frac{2}{\mathrm{Re}_s}}\,f''(0).
$$

The transformation enters **once**. The Mangler-equivalent plate length is
\(\tilde{s} = \frac{1}{L^2}\int_0^{s} r_0^2\,ds' = \frac{\sin^2\theta}{3L^2}\,s^3\) (with
\(r_0 = s\sin\theta\)); it belongs to the transformed variables, in which the wall shear and the
wall-normal coordinate are scaled with \(r_0/L\) as well. Transformed back, the result is the factor
\(\sqrt{3}\) at the physical \(\mathrm{Re}_s\). Combining the factor \(\sqrt{3}\) with a Reynolds
number formed from \(\tilde{s}\) counts the transformation twice and gives the wrong dependence on
\(s\).

## References

[^falkner_skan_1931]: Falkner, V.M. and Skan, S.W. (1931). Solutions of the boundary-layer equations. *Philosophical Magazine*, 12(80), 865-896. DOI: [10.1080/14786443109461870](https://doi.org/10.1080/14786443109461870).
[^simbl_software]: Hader, C. (2026). *simbl: Similarity boundary layer solver* (Version 0.7.0) [Software]. DOI: [10.5281/zenodo.20648456](https://doi.org/10.5281/zenodo.20648456). Repository: [hypersonic-aero/similarity-bl](https://github.com/hypersonic-aero/similarity-bl).
[^mangler_1948]: Mangler, W. (1948). Zusammenhang zwischen ebenen und rotationssymmetrischen Grenzschichten in kompressiblen Flüssigkeiten. *Zeitschrift für Angewandte Mathematik und Mechanik*, 28(4), 97-103. DOI: [10.1002/zamm.19480280401](https://doi.org/10.1002/zamm.19480280401). Section III, Eq. (18), p. 100.
[^white_2006_783]: White, F.M. (2006). *Viscous Fluid Flow*, 3rd ed. McGraw-Hill, New York. Eqs. (7-79) to (7-83), pp. 539-540.
