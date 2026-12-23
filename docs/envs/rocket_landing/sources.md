# Sources of `rocket-landing-v1`

**public**: value from an open source. **secondary**: seen only in a secondary source. **chosen**: no source found, or an engineering assumption.
"Record checked" means that title, authors and identifier were compared with Crossref, the NASA Technical Reports Server or a library catalogue.
The texts themselves were not opened, so formulas and coefficients attributed to them are unchecked unless stated.

## Vehicle and ship

| Quantity | Value | Tag | Remark |
|---|---|---|---|
| Stage diameter | 3.66 m | secondary | an encyclopedia gives 3.7 m (12 ft) |
| Stage length with interstage | 47.7 m | chosen | |
| Thrust, sea level / vacuum | 845 / 914 kN | chosen | no source found; secondary sources give other pairs, such as 654/716 and 854/981 kN |
| Specific impulse, vacuum | 311 s | secondary | |
| Chamber pressure | 9.7 MPa | chosen | |
| Throttle floor | 40 % | chosen | the operator publishes no current value |
| Landing-leg span | 18 m | chosen | |
| Dry mass | 25.6 t | chosen | not published; common estimates are 22–27 t |
| Oxygen to kerosene mass ratio | 2.36 | chosen | |
| Liquid oxygen density | 1141 kg/m³ | public | NIST Chemistry WebBook, normal boiling point; subcooling not modelled |
| Kerosene density | 810 kg/m³ | chosen | typical value |
| Ship deck | 91 m × 52 m | chosen | |

Chosen: distribution of the dry mass, all stations along the body, tank bottoms, actuator limits and time constants, cold-gas
thrust, slosh damping ratio, natural periods and damping of the ship, instrument noise, initial state and its scatter, sea and wind ranges.

## Atmosphere, wind, sea

- U.S. Standard Atmosphere 1976, NOAA-S/T 76-1562, NASA-TM-X-74335 (NTRS 19770009539). Record checked.
- Gusts: first-order Dryden-type filters after MIL-HDBK-1797 / MIL-F-8785C. Scales and intensities chosen.
- Mean wind: 1/7 power law near the surface plus a Gaussian jet. Chosen.
- Waves: Hasselmann et al., "Measurements of wind-wave growth and swell decay during the Joint North Sea Wave Project (JONSWAP)",
  *Ergänzungsheft zur Deutschen Hydrographischen Zeitschrift* A8(12), 1973. Record checked; γ = 3.3 and σ = 0.07/0.09 are the usual mean values, not checked in the text.
- Heave, roll and pitch of the ship: second-order systems with one degree of freedom. Chosen.

## Aerodynamics

- Form of the normal force (slender body plus cross-flow): H. J. Allen and E. W. Perkins, NACA Report 1048; L. H. Jorgensen, NASA TR R-474,
  1977 (NTRS 19770026166). Records checked, except the NTRS number of Report 1048, which was not found. Cross-flow drag coefficient 1.2 and finite-length factor 0.71 chosen.
- Axial-force table: chosen, with the magnitude usual for blunt cylinders; no point was read from a figure.
- Grid fins: W. D. Washington and M. S. Miller, AIAA Paper 93-0035, 1993, doi:10.2514/6.1993-35. Record checked. Used for the qualitative
  loss of normal force near Mach 1; every point of the slope table is chosen.

## Slosh

- H. N. Abramson (ed.), *The Dynamic Behavior of Liquids in Moving Containers*, NASA SP-106, 1966 (NTRS 19670006555). Record checked. The formulas for the first lateral
  mode were not compared with the book, but its frequency and mass ratio agree within 5e-5 with an independent finite-element solution (`validation_slosh.json`).
- F. T. Dodge, *The New "Dynamic Behavior of Liquids in Moving Containers"*, Southwest Research Institute, 2000. Record not checked.
- Height at which the slosh mass is attached: chosen. It affects only the lever arm of the slosh force.

## Guidance, reference programs, estimation

- B. Açıkmeşe and S. R. Ploen, *J. Guidance, Control, and Dynamics* 30(5), 1353–1366, 2007, doi:10.2514/1.27553. Record checked.
- L. Blackmore, B. Açıkmeşe and D. P. Scharf, *J. Guidance, Control, and Dynamics* 33(4), 1161–1171, 2010, doi:10.2514/1.47202. Record checked.
- G. H. Ceotto et al., "RocketPy: Six Degree-of-Freedom Rocket Trajectory Simulator", *J. Aerospace Engineering* 34(6), 2021,
  doi:10.1061/(ASCE)AS.1943-5525.0001331. Record checked. Version 1.14.0 was run.
- G. Evensen, *J. Geophys. Res.* 99(C5), 10143–10162, 1994, doi:10.1029/94JC00572 (ensemble Kalman filter). Record checked.
- cvxpy 1.10 with the Clarabel solver was run.

No data set is used or redistributed.
