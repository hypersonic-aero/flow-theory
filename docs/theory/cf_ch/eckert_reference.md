# Eckert Reference-Temperature Method

This method is a compressible correction of the Blasius laminar estimate,
applied through a reference temperature \(T^*\).

It keeps the same [Blasius](blasius.md) skin-friction form and replaces
\(\mathrm{Re}_x\) with a corrected local Reynolds number \(\mathrm{Re}_x^*\).

The reference temperature is Eckert's correlation (Eq. 6, p. 586)[^1], written with the recovery
temperature (his longer Trans. ASME paper[^2] covers laminar and turbulent boundary layers):

$$
T^* = T_e + 0.5\,(T_w - T_e) + 0.22\,(T_r - T_e),
\qquad
T_r = T_e\left(1 + \sqrt{\mathrm{Pr}}\,\frac{\gamma-1}{2}M_e^2\right).
$$

??? note "White's form for air"
	White (Eq. 7-42, p. 517)[^3] gives the relation with a fixed coefficient,

	$$
	\frac{T^*}{T_e} = 0.5 + 0.039 M_e^2 + 0.5\frac{T_w}{T_e} .
	$$

	In Eckert's relation, inserting

	$$
	T_r - T_e = r\,\frac{\gamma-1}{2}\,M_e^2\,T_e
	$$

	gives

	$$
	\frac{T^*}{T_e} = 0.5 + 0.5\frac{T_w}{T_e} + 0.22\,r\,\frac{\gamma-1}{2}\,M_e^2
	$$

	For air (\(\gamma=1.4\) and \(r\approx \mathrm{Pr}^{1/3}\approx0.89\)),
	the coefficient is

	$$
	0.22\,r\,\frac{\gamma-1}{2} \approx 0.22\times0.89\times0.2 \approx 0.039
	$$

	The method uses Eckert's relation with the laminar recovery factor
	\(r=\sqrt{\mathrm{Pr}}\approx0.85\), where the coefficient is \(\approx 0.037\), because it holds for
	any \(\gamma\) and \(\mathrm{Pr}\). For air, \(c_f\) is less than 1 % higher than with 0.039 up to
	\(M_e = 15\).


The local Reynolds number is then corrected as follows:

$$
\mathrm{Re}_x^* = \mathrm{Re}_x\left(\frac{\rho^*}{\rho_e}\right)\left(\frac{\mu_e}{\mu^*}\right)
$$

with \(\mathrm{Re}_x^* = \rho^* U_e x/\mu^*\). The Blasius relation at the reference conditions
gives the skin friction based on the reference density,

$$
c_f^* = \frac{\tau_w}{\tfrac{1}{2}\rho^* U_e^2} = \frac{0.664}{\sqrt{\mathrm{Re}_x^*}}.
$$

With \(\rho^*/\rho_e = T_e/T^*\) (constant pressure across the boundary layer), the skin-friction
estimate based on the edge density, as in the definition of \(c_f\), is[^3]

$$
c_f = \frac{\rho^*}{\rho_e}\,c_f^* = \frac{0.664\sqrt{C^*}}{\sqrt{\mathrm{Re}_x}},
\qquad
C^* = \frac{\rho^*\mu^*}{\rho_e\mu_e}.
$$

For an adiabatic wall, \(T_w\) is the laminar recovery temperature (\(r = \sqrt{\mathrm{Pr}}\),
Eckert's Eq. 5[^1], White's Eq. 7-41a[^3])

$$
T_{aw} = T_e\left(1 + \sqrt{\mathrm{Pr}}\,\frac{\gamma-1}{2}M_e^2\right),
$$

and the given wall temperature is not used.


The Stanton number is computed with the Reynolds analogy (default factor \(\mathrm{Pr}^{-2/3}\));
with the edge-based \(c_f\) above it is based on the
edge density, as in its definition:

$$
C_h = \frac{c_f}{2\,\mathrm{Pr}^{2/3}}
$$

## References

[^1]: Eckert, E.R.G. (1955). Engineering relations for friction and heat transfer to surfaces in high velocity flow. *Journal of the Aeronautical Sciences*, 22(8), 585-587. Eqs. (5), (6) and (8), p. 586.
[^2]: Eckert, E.R.G. (1956). Engineering relations for heat transfer and friction in high-velocity laminar and turbulent boundary-layer flow over surfaces with constant pressure and temperature. *Transactions of the ASME*, 78(6), 1273-1283. DOI: [10.1115/1.4014011](https://doi.org/10.1115/1.4014011).
[^3]: White, F.M. (2006). *Viscous Fluid Flow*, 3rd ed. McGraw-Hill, New York. Eqs. (7-41a), (7-41b) and (7-42), p. 517.
