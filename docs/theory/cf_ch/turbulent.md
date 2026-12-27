# Turbulent Estimates

The turbulent skin-friction estimates map an incompressible relation, for every method but
[White-Christoph](white_christoph.md) the
Karman-Schoenherr relation[^schoenherr_1932] to the compressible case using the
correction factors \(F_x\) and \(F_c\). The factor \(F_x\) maps the Reynolds
number to an equivalent incompressible Reynolds number.

The incompressible turbulent average skin-friction relation by Karman-Schoenherr (Schoenherr's
Eq. 19, p. 291)[^schoenherr_1932] is:

$$
\frac{0.242}{\sqrt{C_{f,\mathrm{inc}}}}
=
\log_{10}\!\left(\mathrm{Re}_{x,\mathrm{inc}}\,C_{f,\mathrm{inc}}\right).
$$

The average coefficient is converted to the local incompressible coefficient
with the relation of Hopkins and Inouye (their Eq. 2, p. 995), the derivative of the
average relation[^hopkins_inouye_1971]:

$$
c_{f,\mathrm{inc}}
=
\frac{0.242\,C_{f,\mathrm{inc}}}
{0.242 + 0.8686\sqrt{C_{f,\mathrm{inc}}}}.
$$

The mapping is done with the correction factors \(F_x\) and \(F_c\):

$$
\mathrm{Re}_{x,\mathrm{inc}} = F_x\,\mathrm{Re}_x
$$

$$
c_f = \frac{c_{f,\mathrm{inc}}}{F_c}.
$$

Hopkins and Inouye credit this relation to Schoenherr; Schoenherr's own local-mean relation
(p. 291) has a different constant, \(c_f = 0.558\,C_F/(0.558 + \sqrt{C_F})\)[^schoenherr_1932].

For all turbulent methods, the Stanton number is then computed from the Reynolds analogy, by default

$$
C_h = \frac{c_f}{2\,\mathrm{Pr}^{2/3}},
$$

with the factor \(2C_h/c_f\) as an option.
The recovery temperature of the turbulent \(C_h\) uses \(r = \mathrm{Pr}^{1/3}\).

Viscosity: Hopkins and Inouye computed the viscosity of every theory with Keyes' formula (their
Eq. 19, p. 996)[^hopkins_inouye_1971]; flow-theory uses the viscosity law of the flow state
(e.g. a Sutherland law), so its values can differ slightly from their tabulated evaluation.

The method-specific part is how \(F_x\) and \(F_c\) are computed, and for White-Christoph also the
incompressible relation:

- [van Driest II](van_driest_ii.md)
- [Spalding-Chi](spalding_chi.md)
- [Sommer-Short](sommer_short.md)
- [White-Christoph](white_christoph.md)

## References

[^schoenherr_1932]: Schoenherr, K.E. (1932). *Resistance of flat surfaces moving through a fluid*. Trans. SNAME, 40, 279-313. Eq. (19), p. 291.
[^hopkins_inouye_1971]: Hopkins, E.J. and Inouye, M. (1971). An evaluation of theories for predicting turbulent skin friction and heat transfer on flat plates at supersonic and hypersonic Mach numbers. *AIAA Journal*, 9(6), 993-1003. DOI: [10.2514/3.6323](https://doi.org/10.2514/3.6323). Eqs. (1)-(2), p. 995; Eq. (19), p. 996.
