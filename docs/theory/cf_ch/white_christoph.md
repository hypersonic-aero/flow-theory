# White-Christoph Method

The White-Christoph method is a simplified closed-form approximation to
van Driest II-style turbulent compressibility transformation[^white_christoph_1972].

The shared turbulent mapping structure is documented in
[Turbulent Estimates](turbulent.md).

The skin friction is White's closed form (White 2006, Eq. 7-132, p. 558; White and Christoph, Eq. 24,
p. 640)[^white_2006][^white_christoph_1972]

$$
c_f = \frac{0.455}{S^2\,\ln^2\!\left(\dfrac{0.06}{S}\,\mathrm{Re}_x\,\dfrac{\mu_e}{\mu_w}\sqrt{\dfrac{T_e}{T_w}}\right)} .
$$

It is a compressibility transformation, \(c_f = c_{f,\mathrm{inc}}(F_x\,\mathrm{Re}_x)/F_c\), of White's
incompressible local relation (his Eq. 6-78)

$$
c_{f,\mathrm{inc}} = \frac{0.455}{\ln^2(0.06\,\mathrm{Re}_x)},
$$

while the other turbulent methods transform the Karman-Schoenherr relation. White's relation lies about
5 % above Karman-Schoenherr for \(F_x\mathrm{Re}_x = 10^6\) to \(10^8\) and 13 % above it at \(3\times10^4\).
It has no meaning below \(0.06\,F_x\mathrm{Re}_x = e^2\), where its local slope reaches 1; such a station,
very close to the leading edge, is an error.

The correction factors are (White and Christoph, Eqs. 19 and 25, pp. 639-640;
White 2006, Eqs. 7-130 to 7-133, pp. 557-558)[^white_christoph_1972][^white_2006]

$$
F_c = S^2,
$$

$$
F_x = \frac{\mu_e}{\mu_w}\,\frac{1}{\sqrt{F}\,S},
$$

where \(\mu_e = \mu(T_e)\) and \(\mu_w = \mu(T_w)\).

The required factors are defined as

$$
m = \frac{\gamma-1}{2}M_e^2,
\qquad
r = \mathrm{Pr}^{1/3},
$$

and

$$
F = \frac{T_w}{T_e},
\qquad
\frac{T_{aw}}{T_e} = 1 + rm,
\qquad
F_{aw} = \frac{T_w}{T_{aw}} = \frac{F}{T_{aw}/T_e}.
$$

With those the following values can be computed

$$
a = \sqrt{\frac{r\,m}{F}},
\qquad
b = \frac{1 - F_{aw}}{F_{aw}},
\qquad
D = \sqrt{4a^2 + b^2},
$$

$$
\alpha = \frac{2a^2 - b}{D},
\qquad
\beta = \frac{b}{D},
$$

$$
S = \frac{\sqrt{F/F_{aw} - 1}}{\sin^{-1}(\alpha) + \sin^{-1}(\beta)}.
$$

## The Recovery Factor in the Compressibility Parameter

The compressibility parameter \(a\) contains the recovery factor \(r\). This is the definition of
White and Christoph, whose temperature profile is \(\rho_w/\rho = T/T_w = 1 + \beta u^+ - \gamma u^{+2}\)
with \(\gamma = r\,v^{*2}/(2c_pT_w)\) (their Eq. 3, p. 637)[^white_christoph_1972]. White's textbook
form (Eq. 7-107, p. 549)[^white_2006] leaves \(r\) out of \(a\), \(a = \sqrt{m/F}\); flow-theory 0.7.0
used that form. The two differ most for a strongly cooled wall at high Mach number: for
\(M_e = 10.4\) and \(T_w/T_e = 3.5\) the form without \(r\) has \(\alpha = 1.09\), outside the domain
of \(\sin^{-1}\) (0.7.0 clipped it to 1 without a warning), and the form with \(r\) has
\(\alpha = 0.93\) and gives a \(c_f\) about 26 % lower.

With \(r\) in \(a\), \(b = (1 + rm - F)/F\) is the same as in van Driest II, so the two methods share
\(\alpha\), \(\beta\) and the sum of the arcsin terms; they differ in \(F_x\) and in how \(S\) enters.
As for van Driest II, \(a^2 - b = (F - 1)/F < 1\), so \(|\alpha| \le 1\) and \(|\beta| \le 1\) for every
\(F > 0\). The arguments are never clipped: an argument outside \([-1, 1]\) raises an error that
names the method, the argument and the stations.

In the incompressible limit (\(m \to 0\)) \(S \to 1\) and \(F_c \to 1\).

## References

[^white_christoph_1972]: White, F.M. and Christoph, G.H. (1972). A simple theory for the two-dimensional compressible turbulent boundary layer. *Journal of Basic Engineering*, 94(3), 636-642. DOI: [10.1115/1.3425519](https://doi.org/10.1115/1.3425519). Eq. (3), p. 637; Eq. (19), p. 639; Eqs. (24)-(25), p. 640.
[^white_2006]: White, F.M. (2006). *Viscous Fluid Flow*, 3rd ed. McGraw-Hill, New York. Eq. (7-107), p. 549; Eqs. (7-130) to (7-133), pp. 557-558.
