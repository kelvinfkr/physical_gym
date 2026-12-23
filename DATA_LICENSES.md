# Data licences

"This repository" in the third column means that we computed the file ourselves and that it is under the
[Physical Gym Academic and Research License 1.0](LICENSE), like the code. Everything else keeps the licence of its source, and our licence adds no restriction to it. Every data file in this repository has a row
here. We take in outside data only if its licence allows redistribution (CC BY 4.0, CC0, US-government public domain, or a permissive software
licence such as BSD for parameter sets).

| File | Source | Licence | Changes made |
|---|---|---|---|
| `physical_gym/envs/battery_fastcharge/data/params_base.json` | Parameter sets Prada2013, Chen2020 and OKane2022 as shipped with PyBaMM, plus our own starting values; each entry names its source | BSD-3-Clause (notice in THIRD_PARTY_NOTICES.md) | selected values, units added |
| `docs/envs/battery_fastcharge/pybamm_prada2013_params.json` | Prada2013 parameter set printed by PyBaMM 26.12 | BSD-3-Clause | printed values and samples of the functions |
| `docs/envs/battery_fastcharge/v2_pybamm.json` | our comparison with PyBaMM | this repository | own computation |
| `physical_gym/envs/battery_fastcharge/data/params_env.json` | K. A. Severson, P. M. Attia et al., Nature Energy 4, 383-391 (2019), doi:10.1038/s41560-019-0356-8, https://data.matr.io/1/ | CC BY 4.0 | parameters fitted by us to a subset of the cycles, resampled to 4 s; no measured series included |
| `physical_gym/envs/battery_fastcharge/data/env_rule_twin_tuning.json` | our simulations | this repository | own computation |
| `physical_gym/envs/battery_fastcharge/data/env_rule_36_tuning.json` | our simulations | this repository | own computation |
| `physical_gym/envs/battery_fastcharge/data/env_mpc_v1_tuning.json` | our simulations | this repository | own computation |
| `physical_gym/envs/battery_fastcharge/data/env_error_levels.json` | our simulations | this repository | own computation |
| `physical_gym/envs/battery_fastcharge/data/twin_tuning.json` | same data set | CC BY 4.0 | filter settings and error statistics computed by us |
| `docs/envs/battery_fastcharge/calibration.json` | same data set | CC BY 4.0 | error statistics computed by us |
| `docs/envs/battery_fastcharge/twin_eval.json` | same data set | CC BY 4.0 | error statistics per cell computed by us |
| `docs/envs/battery_fastcharge/ageing_eval.json` | same data set | CC BY 4.0 | error statistics computed by us |
| `physical_gym/envs/battery_fastcharge/data/control_config.json` | our simulations | this repository | own computation |
| `physical_gym/envs/battery_fastcharge/data/control_tuning.json` | our simulations | this repository | own computation |
| `physical_gym/envs/battery_fastcharge/data/env_rule_tuning.json` | our simulations | this repository | own computation |
| `physical_gym/envs/battery_fastcharge/data/env_mpc_tuning.json` | our simulations | this repository | own computation |
| `physical_gym/envs/battery_fastcharge/data/env_profile_plant.json` | our simulations | this repository | own computation |
| `physical_gym/envs/battery_fastcharge/data/env_profile_twin_v1.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/control_eval.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_port_check.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_baselines_dev.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_ppo_smoke.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_v1_confirmation.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_v1_confirmation_plan.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_parameter_sensitivity.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_graphite_rate_plan.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_calibration.json` | same data set | CC BY 4.0 | fitted parameters and error statistics computed by us |
| `docs/envs/battery_fastcharge/env_graphite_rate.json` | same data set | CC BY 4.0 | error statistics per cell computed by us |
| `docs/envs/battery_fastcharge/env_speed.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_discount.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_float32.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_float64_charge.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_error_levels_open_loop.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_error_levels_open_loop_twin.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_headroom.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_margin_as_input.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_dfn_margin.json` | our simulations | this repository | own computation |
| `docs/envs/battery_fastcharge/env_smooth_gradient.json` | our simulations | this repository | own computation |
| `physical_gym/envs/pinn/data/battery_fastcharge.npz` | weights of our network, trained on the equations of the battery twin; no measured data. The constants in these equations come from `params_base.json` and `params_env.json` above | this repository | own computation |
| `physical_gym/envs/pinn/data/optics.npz` | weights of our network, trained on the transport equation of the turbulence in the adaptive optics twin; no measured data | this repository | own computation |
| `physical_gym/envs/pinn/data/rocket.npz` | weights of our network, trained on the equations of motion of the booster twin; no measured data, no simulated flight | this repository | own computation |
| `physical_gym/envs/pinn/data/tokamak_basis.npz` | singular directions of the Green's matrix of our tokamak model, in which the network takes its inputs | this repository | own computation |
| `physical_gym/envs/pinn/data/tokamak_limited.npz` | weights of our network, trained on the Grad-Shafranov equation at conditions taken from simulated discharges of the tokamak twin; no measured data | this repository | own computation |
| `physical_gym/envs/pinn/data/loon.npz` | weights of our network, trained on the equations of the balloon twin; no flight data. The constants in these equations and the ranges of the starts come from `frozen.json` and `wind_climate.json` of the balloon | this repository | own computation |
| `physical_gym/envs/adaptive_optics/data/interaction_matrix_ut1.npz` | T. Gomes, P. J. V. Garcia, C. Correia, N. Morujão, "Proof-of-concept AO telemetry data using the AOT standard format", doi:10.5281/zenodo.8192742, https://zenodo.org/records/8192742 | CC BY 4.0 | the interaction matrix of telescope UT1 only, values unchanged |
| `docs/envs/adaptive_optics/twin_eval.json` | same data set | CC BY 4.0 | fitted parameters and error statistics computed by us |
| `docs/envs/adaptive_optics/loop_identification.json` | same data set | CC BY 4.0 | variances computed by us |
| `docs/envs/adaptive_optics/v2_cases.json` | cases of our comparison with HCIPy | this repository | own computation |
| `docs/envs/adaptive_optics/v2_hcipy.json` | our comparison with HCIPy 0.7.1 | this repository | own computation |
| `docs/envs/adaptive_optics/v2_hcipy_r2.json` | our comparison with HCIPy 0.7.1 | this repository | own computation |
| `docs/envs/adaptive_optics/env_baselines.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_baseline_tuning.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_tuning36.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_linear_predictors.json` | our simulations | this repository | own computation |
| `physical_gym/envs/adaptive_optics/data/lqg_tuning_full.json` | our simulations | this repository | own computation |
| `physical_gym/envs/adaptive_optics/data/lqg_tuning_modal14.json` | our simulations | this repository | own computation |
| `physical_gym/envs/adaptive_optics/data/wiener_tuning_full.json` | our simulations | this repository | own computation |
| `physical_gym/envs/adaptive_optics/data/wiener_tuning_modal14.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_estimator.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_estimator_choice.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_estimator_sensitivity.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_gradient.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_vs_plant.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_throughput_h100.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_throughput_l40s.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_throughput_rtx4090.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/wavefront_coverage_raw.json` | our simulations | this repository | own computation |
| `tests/data/adaptive_optics_reference.json` | our simulations | this repository | own computation |
| `physical_gym/envs/tokamak/data/drive_limited_33x65.npz` | our simulations: coil combination for the loop voltage | this repository | own computation |
| `physical_gym/envs/tokamak/data/drive_lsn_33x65.npz` | our simulations: coil combination for the loop voltage | this repository | own computation |
| `physical_gym/envs/tokamak/data/linear_limited_33x65.npz` | our simulations: linearised twin | this repository | own computation |
| `physical_gym/envs/tokamak/data/linear_lsn_33x65.npz` | our simulations: linearised twin | this repository | own computation |
| `physical_gym/envs/tokamak/data/observer_limited_33x65.npz` | our simulations: observer gains, fitted on twin discharges | this repository | own computation |
| `physical_gym/envs/tokamak/data/observer_lsn_33x65.npz` | our simulations: observer gains, fitted on twin discharges | this repository | own computation |
| `physical_gym/envs/tokamak/data/realtime_limited_33x65.npz` | our simulations: calibration of the equilibrium reconstruction, fitted on twin discharges | this repository | own computation |
| `physical_gym/envs/tokamak/data/realtime_lsn_33x65.npz` | our simulations: calibration of the equilibrium reconstruction, fitted on twin discharges | this repository | own computation |
| `physical_gym/envs/tokamak/data/reference_limited_33x65.npz` | our simulations: reference equilibrium | this repository | own computation |
| `physical_gym/envs/tokamak/data/reference_lsn_33x65.npz` | our simulations: reference equilibrium | this repository | own computation |
| `physical_gym/envs/tokamak/data/uncertainty_limited_33x65.npz` | our simulations: estimator statistics from twin discharges | this repository | own computation |
| `physical_gym/envs/tokamak/data/uncertainty_lsn_33x65.npz` | our simulations: estimator statistics from twin discharges | this repository | own computation |
| `docs/envs/tokamak/baselines_development.json` | our simulations | this repository | own computation |
| `docs/envs/tokamak/compare_freegs.json` | our comparison with FreeGS 0.8.2 | this repository | own computation |
| `docs/envs/tokamak/compare_freegsnke.json` | our comparison with FreeGSNKE 4.0.0 | this repository | own computation |
| `docs/envs/tokamak/compare_freegsnke_4.json` | our fourth comparison with FreeGSNKE 4.0.0 | this repository | own computation |
| `docs/envs/tokamak/estimator_development.json` | our simulations | this repository | own computation |
| `docs/envs/tokamak/gradient.json` | our simulations | this repository | own computation |
| `docs/media/rocket_landing.gif` | our simulation, `scripts/render_rocket_landing.py` | this repository | own computation |
| `docs/envs/rocket_landing/validation_rocketpy.json` | our comparison with RocketPy 1.14.0 | this repository | own computation |
| `docs/envs/rocket_landing/validation_powered_descent.json` | our comparison with cvxpy 1.10 and Clarabel | this repository | own computation |
| `docs/envs/rocket_landing/validation_slosh.json` | our finite-element solution | this repository | own computation |
| `docs/envs/rocket_landing/second_implementation.json` | our simulations | this repository | own computation |
| `docs/envs/rocket_landing/reconstruction.json` | our simulations | this repository | own computation |
| `docs/envs/rocket_landing/reconstruction_causes.json` | our simulations | this repository | own computation |
| `docs/envs/rocket_landing/reverse_gradient.json` | our simulations | this repository | own computation |
| `docs/envs/rocket_landing/rules_on_the_twin.json` | our simulations | this repository | own computation |
| `docs/envs/rocket_landing/baselines_dev.json` | our simulations | this repository | own computation |
| `physical_gym/envs/loon_balloon/data/frozen.json` | B. Rhodes, S. Candido, Loon Stratospheric Sensor Data (2021), doi:10.5281/zenodo.5119968, https://zenodo.org/records/5119968; ERA5, H. Hersbach et al. 2020, doi:10.1002/qj.3803 (contains modified Copernicus Climate Change Service information 2020; neither the European Commission nor ECMWF is responsible for any use of it); NOAA Global Ensemble Forecast System, NOAA Open Data Dissemination (no endorsement by NOAA) | CC BY 4.0 (Loon, ERA5); US government, public domain (GEFS) | parameters fitted by us; no recorded series included |
| `physical_gym/envs/loon_balloon/data/wind_climate.json` | ERA5 and GEFS as above | CC BY 4.0 (ERA5); US government, public domain (GEFS) | spectra, spreads and station list computed by us |
| `physical_gym/envs/loon_balloon/data/real_winds.npz` | ERA5 and GEFS as above | CC BY 4.0 (ERA5); US government, public domain (GEFS) | 8 boxes of 24 by 24 degrees in November 2020, thinned to 2 degrees, ensemble averaged, rounded to 0.05 m/s |
| `physical_gym/envs/loon_balloon/data/real_temperature.npz` | GEFS as above | US government, public domain | mean temperature at four levels for the 8 boxes and two days of issue |
| `docs/envs/loon_balloon/flight_data_december.json` | Loon, ERA5 and GEFS as above | CC BY 4.0 (Loon, ERA5); US government, public domain (GEFS) | error statistics computed by us |
| `docs/envs/loon_balloon/flight_data_january.json` | Loon, ERA5 and GEFS as above | CC BY 4.0 (Loon, ERA5); US government, public domain (GEFS) | error statistics computed by us |
| `docs/envs/loon_balloon/flight_data_pooled.json` | Loon, ERA5 and GEFS as above | CC BY 4.0 (Loon, ERA5); US government, public domain (GEFS) | error statistics computed by us, some per balloon |
| `docs/envs/loon_balloon/fleet_spread.json` | Loon, ERA5 and GEFS as above | CC BY 4.0 (Loon, ERA5); US government, public domain (GEFS) | spread of fitted parameters between flights, computed by us |
| `docs/envs/loon_balloon/env_synthetic_wind.json` | Loon, ERA5 and GEFS as above | CC BY 4.0 (Loon, ERA5); US government, public domain (GEFS) | statistics computed by us, our synthetic winds beside them |
| `docs/envs/loon_balloon/env_command_interval.json` | Loon, ERA5 and GEFS as above | CC BY 4.0 (Loon, ERA5); US government, public domain (GEFS) | error statistics computed by us and our simulations |
| `docs/envs/loon_balloon/env_wind_sample.json` | ERA5 and GEFS as above | CC BY 4.0 (ERA5); US government, public domain (GEFS) | list of the boxes and error of the thinning |
| `docs/envs/loon_balloon/env_baselines.json` | our simulations | this repository | own computation |
| `docs/envs/loon_balloon/env_baselines_real_winds.json` | our simulations | this repository | own computation |
| `docs/envs/loon_balloon/env_estimator.json` | our simulations | this repository | own computation |
| `docs/envs/loon_balloon/env_estimator_real_winds.json` | our simulations | this repository | own computation |
| `docs/envs/loon_balloon/env_gradient.json` | our simulations | this repository | own computation |
| `docs/envs/loon_balloon/env_planner_seeds.json` | our simulations | this repository | own computation |
| `docs/envs/loon_balloon/env_planners.json` | our simulations | this repository | own computation |
| `docs/envs/loon_balloon/env_ppo.json` | our simulations | this repository | own computation |
| `docs/envs/loon_balloon/env_tuning_planner.json` | our simulations | this repository | own computation |
| `docs/envs/loon_balloon/env_tuning_reconstruction.json` | our simulations | this repository | own computation |
| `docs/envs/loon_balloon/env_tuning_rule.json` | our simulations | this repository | own computation |
| `docs/envs/loon_balloon/env_tuning_sampling.json` | our simulations | this repository | own computation |
| `tests/data/loon_balloon_reference.json` | our simulations | this repository | own computation |
| `docs/envs/toy_tank/baselines.json` | our simulations | this repository | own computation |
| `docs/envs/toy_tank/baselines_learners.json` | our simulations | this repository | own computation |
| `docs/envs/toy_tank/readme_table.json` | our simulations | this repository | own computation |
| `docs/media/adaptive_optics.gif` | our simulation, `scripts/render_adaptive_optics.py`; mirror shapes from the interaction matrix above | CC BY 4.0 | own computation |
| `leaderboard/evaluation_set.json` | our evaluation | this repository | own computation |
| `leaderboard/LEADERBOARD.json`, everything in `reproduce/rows/` | our evaluation | this repository | own computation |
| `leaderboard/planned_rows.json`, `leaderboard/registered_rows.json`, `leaderboard/opponents.json`, `leaderboard/headroom.json`, everything in `leaderboard/results/` | our evaluation | this repository | own computation |
| `docs/envs/classic/parity.json` | our comparison with Gymnasium 1.4.0 | this repository | own computation |

The balloon environment contains modified Copernicus Climate Change Service information (2020). Neither the European Commission nor ECMWF is responsible
for any use of it. Use of NOAA data does not imply endorsement by NOAA.

The recordings behind the fitted parameters are not included. For CC BY 4.0 rows, what we changed is in the last column; you may use, change and share these files, commercially too, if you
name the authors, link the source and the licence, and say what was changed. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
