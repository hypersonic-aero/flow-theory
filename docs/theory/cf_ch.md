# Skin Friction and Stanton Number

Estimates of the skin-friction coefficient $c_f$ and the Stanton number $C_h$ of compressible laminar and
turbulent flat-plate boundary layers.

## Definitions

$$
c_f = \frac{\tau_w}{\tfrac{1}{2}\rho_e U_e^2},
\qquad
C_h = \frac{q_w}{\rho_e U_e c_p\,(T_r - T_w)}
$$

with the wall shear stress $\tau_w$, the wall heat flux $q_w$ (positive into the wall), the wall
temperature $T_w$ and the recovery temperature $T_r$[^white_2006_739][^white_2006_744]. The subscript $e$
is the boundary-layer edge. The recovery temperature is

$$
T_r = T_e\left(1 + r\,\frac{\gamma-1}{2}M_e^2\right),
$$

with $r = \sqrt{\mathrm{Pr}}$ for laminar[^eckert_1955] and $r = \mathrm{Pr}^{1/3}$ for turbulent
flow[^white_2006_7136].

## How an Estimate Works

1. The edge state is given.
2. One of the methods below gives $c_f$ at the local Reynolds number.
3. $C_h$ follows from the Reynolds analogy, by default $C_h = c_f/(2\,\mathrm{Pr}^{2/3})$[^white_2006_741], except for
   `similarity`, which solves for it directly.

## Methods

| Laminar | |
| --- | --- |
| `blasius` | [Blasius](cf_ch/blasius.md), incompressible |
| `eckert_reference` | [Eckert](cf_ch/eckert_reference.md), reference temperature |
| `similarity` | [Similarity](cf_ch/similarity.md), solution of the boundary-layer equations |

The turbulent methods [map the flow to an incompressible one](cf_ch/turbulent.md):

| Turbulent | |
| --- | --- |
| `van_driest_ii` | [van Driest II](cf_ch/van_driest_ii.md) |
| `spalding_chi` | [Spalding-Chi](cf_ch/spalding_chi.md) |
| `sommer_short` | [Sommer-Short](cf_ch/sommer_short.md) |
| `white_christoph` | [White-Christoph](cf_ch/white_christoph.md) |

If no method is chosen, all of them are computed.

## References

[^white_2006_739]: White, F.M. (2006). *Viscous Fluid Flow*, 3rd ed. McGraw-Hill, New York. Eq. (7-39), p. 517.
[^white_2006_744]: White, F.M. (2006). *Viscous Fluid Flow*, 3rd ed. McGraw-Hill, New York. Eq. (7-44), p. 521.
[^eckert_1955]: Eckert, E.R.G. (1955). Engineering relations for friction and heat transfer to surfaces in high velocity flow. *Journal of the Aeronautical Sciences*, 22(8), 585-587. Eq. (5), p. 586 ($r = \sqrt{\mathrm{Pr}^*}$).
[^white_2006_7136]: White, F.M. (2006). *Viscous Fluid Flow*, 3rd ed. McGraw-Hill, New York. Eq. (7-136), p. 559, after Dorrance (1962).
[^white_2006_741]: White, F.M. (2006). *Viscous Fluid Flow*, 3rd ed. McGraw-Hill, New York. Eqs. (7-41a) and (7-41c), p. 517; $r \approx \mathrm{Pr}^{1/2}$ also on p. 521.
