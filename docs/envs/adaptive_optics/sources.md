# Adaptive optics: sources

Code names are files of `physical_gym/envs/adaptive_optics/`; *original* marks the slower simulator and identification this
environment was made from, which are not part of this package.

Checked one by one on 2026-12-22 against pages that open without a login (arXiv, ar5iv, ESO). Equation numbers follow the ar5iv HTML version and may differ from the
journal. All formulas were implemented here; no code was copied. "Same" means that expression and constants equal those in the code.

## Data, instrument, reference program

| Used for | Source |
|---|---|
| Interaction matrix of the mirror; telemetry behind the fitted values | Gomes, Garcia, Correia, Morujao, <https://zenodo.org/records/8192742> (CC BY 4.0) |
| File format of the telemetry | Gomes et al. 2024, <https://arxiv.org/abs/2312.08300> |
| 68 subapertures of 0.9 m on the primary mirror, 0.5 arcsec pixels, loop at 100-500 Hz, bimorph mirror with 60 electrodes | GRAVITY Collaboration 2017, sections 2.3.1-2.3.3, <https://ar5iv.labs.arxiv.org/html/1705.02345> |
| 9 x 9 lenslets | Kendrew et al. 2012, sections 2.1 and 3, <https://ar5iv.labs.arxiv.org/html/1207.2945>. How the 68 are spread over the rows (5, 7, 9, 9, 8, 9, 9, 7, 5; `layout.py: ROWS`) was **not found in the literature** |
| Outer diameter of the secondary mirror, 1116 mm (1.12 m in the code) | ESO, <https://eso.org/sci/facilities/paranal/telescopes/ut/m2unit.html> |
| Reference program | HCIPy 0.7.1 (MIT), Por et al. 2018, Proc. SPIE 10703, 1070342 |

## Formulas

| Formula | Code | Source | Check |
|---|---|---|---|
| von Karman phase spectrum 0.0229 r0^(-5/3) (f^2 + L0^(-2))^(-11/6), f in cycles per metre | `turb.py: var_modes`, `optsim.py: screen_filter` | Jolissaint 2010 eq. (32), <https://ar5iv.labs.arxiv.org/html/1009.1581>; Tokovinin et al. 2007 eq. (A1), <https://ar5iv.labs.arxiv.org/html/0704.0470> | same, 0.0229 in both; the analytic value is 0.02290. See the note below |
| Strengths of layers add: r0^(-5/3) = sum r0,l^(-5/3) | `turb.py: slope_cov`, `env.py` | Jolissaint 2010 eq. (34) | same |
| Frozen flow W(r, t + tau) = W(r - v tau, t) | `turb.py: slope_cov`, `env.py` | Doelman 2019 section 2.1, <https://ar5iv.labs.arxiv.org/html/1906.03128> | same |
| Slope = mean gradient over a subaperture; 2 pi i f sinc(d fx) sinc(d fy) in frequency | `turb.py: slope_matrix`, `optsim.py: slopes_of` | Ono et al. 2018 eq. (41), <https://ar5iv.labs.arxiv.org/html/1806.07938>; Jolissaint 2010 eq. (45) | same; the code uses optical path and divides by 0.5 arcsec to get pixels |
| Slope covariance = Fourier transform of spectrum times slope filter | `turb.py: slope_cov` | Ono et al. 2018 eqs. (43)-(44) | same; the integral is a sum over 348 waves, with the phase rotation of the frozen flow |
| Minimum-variance reconstruction R = S_ps (S_ss + S_nn)^(-1) | `control.py: polc_reconstructor`, `estimator.py: gain` | Ono et al. 2018 eq. (5) | same; `estimator.py` stacks several frames |
| Whittle likelihood, several channels | original | Liu et al. 2023 eqs. (2), (4), <https://ar5iv.labs.arxiv.org/html/2306.04966> | same up to a constant |
| Expected windowed periodogram in place of the spectrum | original | Sykulski et al., debiased Whittle, eq. (13) and the following one, <https://ar5iv.labs.arxiv.org/html/1605.06718> | same; one channel there, several here |
| Kalman gain and discrete Riccati equation | original | Gray et al. 2014 eqs. (9)-(12), <https://ar5iv.labs.arxiv.org/html/1408.7069> | same |
| Structure-preserving doubling | original | Guo, Chu, Liang, Lin 2020 eqs. (3)-(4), <https://ar5iv.labs.arxiv.org/html/2005.08288> | same |
| Transition matrix of a Matern-3/2 state; process noise Q = I - A A^T | original | Jordan et al. 2021 eq. (20), <https://ar5iv.labs.arxiv.org/html/2109.10685> | transition matrix the same in normalised units; Q follows from stationarity |
| Pseudo-open-loop control | `policies.py: polc` | van Dam et al. 2022 eq. (4), <https://ar5iv.labs.arxiv.org/html/2201.05913>; Helin and Yudytskiy 2013 algorithm 4.1, <https://ar5iv.labs.arxiv.org/html/1302.3734>; the method is due to Gilles 2005, <https://digitalcommons.mtu.edu/michigantech-p/13246> (abstract page only) | same up to the sign convention of this telemetry |
| Fit of the mirror, argmin of the norm of H a - phi | `control.py: polc_reconstructor` | Helin and Yudytskiy 2013 eq. (15) | same, plus a tuned penalty |
| Leaky integrator | `policies.py: integrator` | van Dam et al. 2022 eq. (3) | same |
| Correction = sum of command times influence function | `optsim.py`, `env.py` | Berdeu et al. 2023 eq. (9), <https://ar5iv.labs.arxiv.org/html/2306.10803> | same |
| Shape of the influence functions | `env.py: _bench` | **no source: our own construction**. Each column of the recorded interaction matrix is read as slopes and turned into a shape by minimum variance | what the sensor cannot see is missing, see the [page](../adaptive_optics.md) |
| Image and Strehl ratio, h(0) / h_tel(0) | `optsim.py: psf`, `strehl` | Berdeu et al. 2023 eqs. (1), (44) | same; no Marechal approximation |
| Fit of a bank of winds to lagged slope covariances; delay from prediction errors | `estimator.py` | **no source: our own construction** from the covariance above, non-negative least squares and least squares | see the [page](../adaptive_optics.md) |

**A constant that differs between papers.** Ono et al. 2018 eq. (45) prints 0.029, Berdeu et al. 2023 eq. (39) 0.023 (rounded). We keep 0.0229: two papers and the analytic value
support it. With 0.029 every identified r0 would be 15 % larger, (0.029 / 0.0229)^(3/5). This was derived, not run.

## Values without a source

| Item | Value | Used in |
|---|---|---|
| Loss of memory of the drifting pattern, gamma k^p | centre p = 2/3 from a dimensional argument; fits to three telescopes give 1.18, 0.93, 1.18 and **do not support 2/3** | twin |
| Slow error of a lenslet | about 0.06 px, 17 /s, centred on UT1 | twin |
| Centres r0 0.14 m and outer scale 22 m | chosen | twin, estimator |
| Gusts up to 8 %, electrode gain errors 5 %, read noise 0.03-0.09 px, wind ranges of the three layers | chosen, fixed before the original experiment | plant |
| Extra delay 0-1 frame, mirror shift 0.05 subaperture | chosen; reasons in `env.py: MISMATCH` | plant |
| Stroke limit 1 | chosen; the largest recorded command is 0.81 | plant, twin |

## Not modelled

Diffraction spots and detector noise, mirror dynamics and resonance, non-common-path errors, the tip-tilt loop, scintillation, layer heights (not in the telemetry).
