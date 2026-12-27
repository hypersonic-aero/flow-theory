# van Driest II Method

The van Driest II method maps a compressible turbulent boundary layer to an
equivalent incompressible one, evaluates the incompressible turbulent skin
friction law, then maps back to compressible form[^van_driest_1956]. It is the flat-plate theory of
van Driest (1956), in the form given by White (Eqs. 7-119 and 7-121, p. 555, with \(a\) and \(b\) of
Eq. 7-107, p. 549)[^white_2006] and by Hopkins and Inouye (Eqs. 20-26, p. 996)[^hopkins_inouye_1971].
Hopkins and Inouye use the recovery factor \(r = 0.9\); flow-theory uses \(r = \mathrm{Pr}^{1/3}\).

The turbulent mapping structure is documented in
[Turbulent Estimates](turbulent.md).


The van Driest II correction factors are

$$
F_c = \frac{rm}{\left[\sin^{-1}(\alpha) + \sin^{-1}(\beta)\right]^2},
$$

$$
F_x = \frac{\mu_e/\mu_w}{F_c}.
$$

where \(\mu_e = \mu(T_e)\) and \(\mu_w = \mu(T_w)\).

$\alpha$ and $\beta$ are defined as


$$
\alpha = \frac{2a^2 - b}{D},
\quad
\beta = \frac{b}{D}.
$$

$a$, $b$, and $D$ are

$$
a = \sqrt{\frac{mr}{F}},
\quad
b = \frac{1 + rm - F}{F},
\quad
D = \sqrt{4a^2 + b^2},
$$

with $m$, $r$, and $F$ as

$$
m = \frac{\gamma-1}{2}M_e^2,
\quad
r = \mathrm{Pr}^{1/3},
\quad
F = \frac{T_w}{T_e}.
$$

The arcsin arguments are never clipped. With \(a^2 = rm/F\) and \(b = (1 + rm - F)/F\),
\(a^2 - b = (F - 1)/F < 1\), which gives \(|\alpha| \le 1\) and \(|\beta| \le 1\) for every
\(F > 0\); an argument outside \([-1, 1]\) (only possible through invalid input) raises an error
that names the method, the argument and the stations.






## References

[^van_driest_1956]: van Driest, E.R. (1956). The problem of aerodynamic heating. *Aeronautical Engineering Review*, 15(10), 26-41.
[^white_2006]: White, F.M. (2006). *Viscous Fluid Flow*, 3rd ed. McGraw-Hill, New York. Eqs. (7-107), p. 549, and (7-119), (7-121), p. 555.
[^hopkins_inouye_1971]: Hopkins, E.J. and Inouye, M. (1971). An evaluation of theories for predicting turbulent skin friction and heat transfer on flat plates at supersonic and hypersonic Mach numbers. *AIAA Journal*, 9(6), 993-1003. DOI: [10.2514/3.6323](https://doi.org/10.2514/3.6323). Eqs. (20)-(26), p. 996.
