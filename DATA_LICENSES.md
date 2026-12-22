# Data licences

"This repository" in the third column means that we computed the file ourselves and that it is under the
[Physical Gym Academic and Research License 1.0](LICENSE), like the code. Everything else keeps the licence of its source, and our licence adds no restriction to it. Every data file in this repository has a row
here. We take in outside data only if its licence allows redistribution (CC BY 4.0, CC0, US-government public domain, or a permissive software
licence such as BSD for parameter sets).

| File | Source | Licence | Changes made |
|---|---|---|---|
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
| `docs/envs/adaptive_optics/env_ppo_tuned.json` | our simulations | this repository | own computation |
| `physical_gym/envs/adaptive_optics/data/lqg_tuning_full.json` | our simulations | this repository | own computation |
| `physical_gym/envs/adaptive_optics/data/lqg_tuning_modal14.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_estimator.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_estimator_choice.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_estimator_sensitivity.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_gradient.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/env_vs_plant.json` | our simulations | this repository | own computation |
| `docs/envs/adaptive_optics/wavefront_coverage_raw.json` | our simulations | this repository | own computation |
| `docs/envs/toy_tank/baselines.json` | our simulations | this repository | own computation |
| `docs/envs/toy_tank/baselines_ppo.json` | our simulations | this repository | own computation |
| `docs/envs/toy_tank/readme_table.json` | our simulations | this repository | own computation |
| `docs/media/adaptive_optics.gif` | our simulation, `scripts/render_adaptive_optics.py`; mirror shapes from the interaction matrix above | CC BY 4.0 | own computation |
| `docs/envs/classic/parity.json` | our comparison with Gymnasium 1.4.0 | this repository | own computation |

The recordings behind the fitted parameters are not included. For CC BY 4.0 rows, what we changed is in the last column; you may use, change and share these files, commercially too, if you
name the authors, link the source and the licence, and say what was changed. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
