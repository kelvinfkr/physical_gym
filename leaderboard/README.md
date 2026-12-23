# Leaderboard

Mean episode return on the plant with a 95% interval, for policies that see raw sensors only and train on at most 100,000 plant steps. Rows with
1,000,000 plant steps are scored later. Higher is better. Returns of different environments cannot be compared. The rules below are version 4 of the
evaluation protocol.

Two trained methods score above every version of the tuned rule. On the battery it is `sysid_mpc`, a planner in the twin that first calibrates the twin on 996 plant steps (−19.9 against −21.0).
One policy trained by reinforcement learning does so: on the tokamak, recurrent PPO that corrects the LQG. Nearly all of that gain comes from the LQG itself (−557.3 with PPO, −559.9 without, −1160.8 for the best rule), and MPC on the twin still scores higher.
On the battery, iCEM planning in the twin around the rule comes first.

<!-- leaderboard:begin -->
## Battery fast charging (`battery-fastcharge-v1`)

### At most 100,000 plant steps of training

| Method | Return | Minus MPC on the twin | Episodes with a violation | Worst 5% | Seeds that finish fewer than half of the episodes | Charging time, 22 min if the target is missed, min | Time with the graphite potential below 0 V, min | Return on the reconstructed state | Plant steps: training | Plant steps: tuning | Twin steps: training |
|---|---|---|---|---|---|---|---|---|---|---|---|
| *References* | | | | | | | | | | | |
| Tuned rule, tuned beyond the ceiling ‡ | −21.02 [−21.23, −20.81] | −0.98 [−1.11, −0.88] | 3.5% | −30.51 [−32.61, −28.74] |  | 11.13 [11.13, 11.13] | 0.0533 [0.0309, 0.0804] |  | 0 | 192,299,210 | 0 |
| Tapered charging rule, tuned beyond the ceiling ‡ | −21.94 [−22.14, −21.73] | −1.90 [−2.00, −1.82] | 6.5% † | −31.24 [−32.52, −29.97] |  | 11.85 [11.84, 11.87] | 0.0625 [0.0436, 0.0840] |  | 0 | 180,011,210 | 0 |
| Tuned rule | −24.44 [−24.68, −24.21] | −4.40 [−4.51, −4.30] | 34.2% † | −34.22 [−35.20, −33.19] |  | 13.20 [13.20, 13.20] | 0.2651 [0.2394, 0.2914] |  | 0 | 1,458,434 | 0 |
| Random | −40.89 [−41.12, −40.67] | −20.86 [−20.93, −20.79] | 100.0% † | −50.04 [−51.06, −49.02] |  | 12.16 [12.14, 12.18] | 3.61 [3.59, 3.63] |  | 0 | 0 | 0 |
| Do nothing | −52.00 [−52.00, −52.00] | −31.97 [−32.15, −31.79] | 100.0% † | −52.00 [−52.00, −52.00] |  | 22.00 [22.00, 22.00] | 0.0000 [0.0000, 0.0000] |  | 0 | 0 | 0 |
| Rule tuned on the twin only | not run |  |  |  |  |  |  |  |  |  |  |
| *Classical control* | | | | | | | | | | | |
| MPC on the calibrated twin ‡ | −19.90 [−20.08, −19.72] | 0.1354 [0.1139, 0.1578] | 1.5% | −27.30 [−28.18, −26.42] | 0 of 10 | 10.37 [10.33, 10.41] | 0.0037 [0.0019, 0.0058] |  | 996 | 5,152,499 | 893,970 |
| MPC on the twin ‡ | −20.03 [−20.21, −19.85] |  | 2.3% | −27.50 [−28.39, −26.61] |  | 10.48 [10.44, 10.51] | 0.0051 [0.0034, 0.0072] |  | 0 | 0 | 0 |
| MPC on the twin with a safety margin ‡ | −20.27 [−20.46, −20.09] | −0.2403 [−0.2484, −0.2314] | 0.8% | −27.76 [−28.64, −26.87] |  | 10.70 [10.67, 10.74] | 0.0015 [0.0007, 0.0025] |  | 0 | 158,362 | 0 |
| Gradient MPC in the twin ‡ | −20.39 [−20.57, −20.21] | −0.3522 [−0.3718, −0.3330] | 3.2% | −27.79 [−28.68, −26.93] |  | 10.73 [10.70, 10.76] | 0.0099 [0.0071, 0.0131] |  | 0 | 2,642,464 | 0 |
| iLQR ‡ | −20.41 [−20.60, −20.23] | −0.3790 [−0.3930, −0.3655] | 3.7% † | −27.94 [−28.83, −27.06] |  | 10.78 [10.75, 10.82] | 0.0094 [0.0067, 0.0124] |  | 0 | 2,731,669 | 0 |
| iCEM planning in the twin ‡ | −20.58 [−20.76, −20.40] | −0.5450 [−0.5622, −0.5287] | 4.1% † | −28.14 [−29.04, −27.28] |  | 10.83 [10.80, 10.87] | 0.0111 [0.0084, 0.0142] |  | 0 | 7,665,670 | 0 |
| MPPI planning in the twin ‡ | −21.89 [−22.07, −21.70] | −1.85 [−1.87, −1.83] | <0.05% | −29.53 [−30.44, −28.63] |  | 11.96 [11.93, 12.00] | 0.0001 [0.0000, 0.0002] |  | 0 | 9,773,755 | 0 |
| LQG | not run |  |  |  |  |  |  |  |  |  |  |
| *Model-free learning* | | | | | | | | | | | |
| TD3 | −21.57 [−21.78, −21.36] | −1.53 [−1.64, −1.43] | 10.1% † | −29.35 [−30.32, −28.41] | 0 of 10 | 11.72 [11.62, 11.83] | 0.0297 [0.0154, 0.0478] |  | 100,000 | 20,020,871 | 0 |
| SAC | −22.11 [−22.69, −21.61] | −2.07 [−2.64, −1.61] | 4.2% † | −30.22 [−31.47, −29.03] | 0 of 10 | 12.16 [11.77, 12.63] | 0.0201 [0.0070, 0.0395] |  | 100,000 | 20,703,862 | 0 |
| PPO in the randomised twin, 20 million twin steps ‡ | −23.19 [−23.65, −22.79] | −3.16 [−3.58, −2.81] | <0.05% | −30.85 [−31.88, −29.86] | 0 of 10 | 13.07 [12.80, 13.41] | 0.0002 [0.0000, 0.0007] |  | 0 | 0 | 19,999,040 |
| PPO in the randomised twin, 4 million twin steps ‡ | −24.33 [−24.68, −23.99] | −4.30 [−4.60, −4.01] | 0.0% | −32.17 [−33.19, −31.18] | 0 of 10 | 14.01 [13.78, 14.25] | 0.0000 [0.0000, 0.0000] |  | 0 | 0 | 3,975,488 |
| PPO | −38.64 [−43.19, −34.81] | −18.61 [−23.15, −14.78] | 62.0% † | −54.09 [−61.33, −47.18] | 1 of 10 | 18.27 [16.83, 19.72] | 0.88 [0.36, 1.44] |  | 100,000 | 21,132,768 | 0 |
| Recurrent PPO | −42.76 [−48.73, −37.61] | −22.73 [−28.74, −17.57] | 90.4% † | −57.07 [−64.39, −50.40] | 2 of 10 | 18.18 [16.73, 19.70] | 1.66 [1.17, 2.09] |  | 98,304 | 20,571,985 | 0 |
| DQN | not run |  |  |  |  |  |  |  |  |  |  |
| PQN | not run |  |  |  |  |  |  |  |  |  |  |
| *Model-based learning* | | | | | | | | | | | |
| SHAC in the twin, 20 million twin steps ‡ | −22.59 [−22.78, −22.40] | −2.56 [−2.61, −2.50] | 0.4% | −30.29 [−31.24, −29.35] | 0 of 10 | 12.73 [12.68, 12.78] | 0.0016 [0.0001, 0.0042] |  | 0 | 0 | 19,999,040 |
| SHAC in the twin, 4 million twin steps ‡ | −24.14 [−24.35, −23.95] | −4.11 [−4.18, −4.04] | 0.1% | −32.41 [−33.42, −31.37] | 0 of 10 | 14.05 [13.98, 14.12] | 0.0001 [0.0000, 0.0005] |  | 0 | 0 | 3,995,968 |
| MBPO | −24.54 [−27.02, −22.52] | −4.51 [−6.99, −2.48] | 43.9% † | −32.91 [−36.50, −30.11] | 0 of 10 | 11.31 [10.48, 12.03] | 0.68 [0.16, 1.33] |  | 100,000 | 20,032,152 | 0 |
| DreamerV3 (small) ‡ | −24.66 [−26.47, −23.02] | −4.63 [−6.43, −3.01] | 50.8% † | −35.32 [−38.23, −32.48] | 0 of 10 | 11.87 [11.37, 12.40] | 0.5755 [0.2171, 0.9879] |  | 100,000 | ≥ 44,909,196 | 0 |
| TD-MPC2 ‡ | −32.06 [−41.84, −24.77] | −12.03 [−21.81, −4.75] | 81.7% † | −41.96 [−50.91, −34.88] | 2 of 10 | 14.84 [12.52, 17.48] | 0.3690 [0.2625, 0.4915] |  | 100,000 | 30,747,516 | 0 |
| PETS | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |  |  |
| *Trained or planned in a physics-informed network, scored on the plant* | | | | | | | | | | | |
| PPO in a physics-informed network | −21.83 [−22.04, −21.62] | −1.80 [−1.91, −1.68] | 1.0% | −29.36 [−30.31, −28.44] | 0 of 10 | 12.02 [11.92, 12.12] | 0.0029 [0.0000, 0.0080] |  | 0 | 0 | 0 |
| SAC in the twin | −22.10 [−22.41, −21.81] | −2.07 [−2.32, −1.83] | 0.4% | −29.73 [−30.73, −28.74] | 0 of 10 | 12.28 [12.07, 12.51] | 0.0016 [0.0001, 0.0044] |  | 0 | 0 | 1,000,000 |
| SHAC in a physics-informed network | −23.23 [−23.43, −23.03] | −3.20 [−3.27, −3.12] | <0.05% | −31.08 [−32.06, −30.11] | 0 of 10 | 13.26 [13.19, 13.33] | 0.0001 [0.0000, 0.0002] |  | 0 | 0 | 0 |
| PPO in the twin | −23.33 [−23.59, −23.07] | −3.29 [−3.47, −3.11] | <0.05% | −31.21 [−32.21, −30.23] | 0 of 10 | 13.19 [13.04, 13.33] | 0.0001 [0.0000, 0.0004] |  | 0 | 0 | 3,997,696 |
| SAC in a physics-informed network | not run: scored later: the search is done; the training of the ten final seeds was interrupted four times when low-priority cards were taken back and was not complete when the list was closed |  |  |  |  |  |  |  |  |  |  |
| MPPI planning in a physics-informed network | not run: scored later: planning in the network, with the setting chosen for the twin; the development score was interrupted three times when cards were taken back, the longest try after 44 minutes, and was not complete when the list was closed |  |  |  |  |  |  |  |  |  |  |
| MPPI in a physics-informed network around the rule | not run |  |  |  |  |  |  |  |  |  |  |
| MPPI in a physics-informed network around the rule tuned on the twin | not run |  |  |  |  |  |  |  |  |  |  |
| *Corrections on top of a tuned controller, whose own tuning is counted apart* | | | | | | | | | | | |
| **iCEM in the twin around the rule** ‡ | **−19.87 [−20.05, −19.69]** | 0.1642 [0.1541, 0.1742] | 3.1% | −27.28 [−28.17, −26.40] |  | 10.35 [10.32, 10.38] | 0.0063 [0.0043, 0.0086] |  | 0 | 6,125,707 | 0 |
| iCEM in the twin around the rule tuned on the twin ‡ | −19.93 [−20.11, −19.76] | 0.0999 [0.0849, 0.1150] | 2.3% | −27.31 [−28.20, −26.42] |  | 10.41 [10.38, 10.43] | 0.0060 [0.0038, 0.0086] |  | 0 | 5,260,845 | 0 |
| MPPI in the twin around the rule ‡ | −20.43 [−20.61, −20.26] | −0.3993 [−0.4129, −0.3853] | 1.5% | −27.78 [−28.66, −26.92] |  | 10.85 [10.82, 10.87] | 0.0014 [0.0009, 0.0020] |  | 0 | 7,259,707 | 0 |
| PPO on the rule tuned beyond the ceiling ‡ | −21.02 [−21.23, −20.81] | −0.98 [−1.11, −0.88] | 3.4% | −30.34 [−32.39, −28.63] | 0 of 10 | 11.15 [11.13, 11.16] | 0.0508 [0.0291, 0.0772] |  | 98,304 | 19,094,196 | 0 |
| SAC on the rule tuned beyond the ceiling ‡ | −21.03 [−21.25, −20.81] | −0.99 [−1.14, −0.88] | 3.7% † | −31.36 [−33.91, −29.29] | 0 of 10 | 11.08 [11.05, 11.12] | 0.0645 [0.0378, 0.0986] |  | 100,000 | 42,822,070 | 0 |
| PPO on the rule in the twin corrected by plant data ‡ | −21.63 [−21.91, −21.35] | −1.59 [−1.81, −1.38] | 0.9% | −29.01 [−29.94, −28.08] | 0 of 10 | 11.87 [11.67, 12.06] | 0.0045 [0.0011, 0.0095] |  | 100,000 | 32,330,527 | 12,793,088 |
| PPO in the randomised twin on the rule, 20 million twin steps ‡ | −22.10 [−22.33, −21.88] | −2.07 [−2.21, −1.94] | 8.2% † | −32.32 [−33.83, −30.82] | 0 of 10 | 11.86 [11.79, 11.94] | 0.0878 [0.0594, 0.1199] |  | 0 | 0 | 19,999,040 |
| PPO in the randomised twin on the rule, 4 million twin steps ‡ | −22.14 [−22.36, −21.92] | −2.10 [−2.23, −1.98] | 6.1% † | −31.26 [−32.57, −29.98] | 0 of 10 | 12.00 [11.89, 12.09] | 0.0660 [0.0391, 0.1013] |  | 0 | 0 | 3,975,488 |
| SAC on the rule | −22.65 [−22.86, −22.44] | −2.62 [−2.74, −2.50] | 3.2% | −30.19 [−31.12, −29.27] | 0 of 10 | 12.71 [12.61, 12.82] | 0.0061 [0.0036, 0.0090] |  | 100,000 | 20,074,316 | 0 |
| Residual TD3 on the rule | −22.72 [−22.98, −22.46] | −2.68 [−2.87, −2.51] | 4.9% † | −30.77 [−31.80, −29.76] | 0 of 10 | 12.66 [12.53, 12.79] | 0.0302 [0.0194, 0.0437] |  | 100,000 | 20,069,583 | 0 |
| PPO on the rule | −23.10 [−23.35, −22.84] | −3.06 [−3.25, −2.87] | 3.7% † | −30.96 [−31.94, −30.02] | 0 of 10 | 13.05 [12.86, 13.23] | 0.0227 [0.0115, 0.0360] |  | 99,200 | 20,174,567 | 0 |
| SHAC in the twin on the rule, 4 million twin steps | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |  |  |
| SHAC in the twin on the rule, 20 million twin steps | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |  |  |
| MBPO on the rule | not run |  |  |  |  |  |  |  |  |  |  |
| TD-MPC2 on the rule | not run |  |  |  |  |  |  |  |  |  |  |
| PPO on the MPC | not run: not finished |  |  |  |  |  |  |  |  |  |  |
| SAC on the MPC | not run: not tuned: no compute was spent on this combination; its base controller solves a planning problem at every training step |  |  |  |  |  |  |  |  |  |  |
| Recurrent PPO on the rule | not run |  |  |  |  |  |  |  |  |  |  |
| Residual TD3 on the rule tuned beyond the ceiling | not run |  |  |  |  |  |  |  |  |  |  |
| MPPI in the twin around the rule tuned on the twin | not run: scored later: the setting has been chosen, but each plan takes 500 candidates and 8 iterations, and its development score, 512 episodes with 10 seeds, was not complete when the list was closed |  |  |  |  |  |  |  |  |  |  |
| *Shown for the reader, not ranked* | | | | | | | | | | | |
| Rule within 36 settings that keeps to the same limit on violations | −24.73 [−24.91, −24.56] | −4.70 [−4.74, −4.66] | 0.6% | −32.06 [−32.96, −31.18] |  | 14.47 [14.47, 14.47] | 0.0026 [0.0006, 0.0052] |  | 0 | 1,458,434 | 0 |
| *References with hidden information, not ranked* | | | | | | | | | | | |
| MPC that knows the true state and parameters ‡ | −19.08 [−19.26, −18.90] | 0.9508 [0.9364, 0.9653] | 2.3% | −26.43 [−27.31, −25.55] |  | 9.68 [9.65, 9.71] | 0.0016 [0.0010, 0.0022] |  | 0 | 2,435,042 | 0 |
| Best charging profile of each cell, true cell known ‡ | −19.57 [−19.76, −19.39] | 0.4594 [0.4466, 0.4726] | 0.0% | −26.99 [−27.87, −26.10] |  | 10.11 [10.07, 10.14] | 0.0000 [0.0000, 0.0000] |  | 0 | 192,299,210 | 0 |

- `python -m reproduce.score --env battery-fastcharge-v1 --row ROW` (`ROW` = `rule_over_cap`, `rule_taper_over_cap`, `rule`, `random`, `idle`, `twin_mpc`, `twin_mpc_cautious`, `grad_mpc`, `ilqr`, `cem`, `mppi`, `cem_on_rule`, `cem_on_twin_rule`, `mppi_on_rule`, `rule_within_limit`, `oracle_mpc`, `oracle`)
- `python -m reproduce.train --env battery-fastcharge-v1 --row ROW --out runs/` (`ROW` = `sysid_mpc`, `td3`, `sac`, `ppo_dr_20m`, `ppo_dr`, `ppo`, `ppo_recurrent`, `shac_20m`, `shac`, `mbpo`, `dreamer`, `tdmpc2`, `ppo_in_pinn`, `sac_in_twin`, `shac_in_pinn`, `ppo_in_twin`, `ppo_on_rule_over_cap`, `sac_on_rule_over_cap`, `twin_residual`, `ppo_dr_on_rule_20m`, `ppo_dr_on_rule`, `sac_on_rule`, `residual`, `ppo_on_rule`)

Mean with 95% interval over 10 training seeds and 1024 evaluation episodes, the same for every method. **Bold**: shares the first place. †: violates in more episodes than the version of the rule that violates least, so it cannot take the first place. `cem` is iCEM: it applies the first action of the best candidate of its last iteration, MPPI the first action of the weighted mean of its plans. Around a controller, that action is scaled and added to the controller's own. ‡: this method, or the controller it builds on, was tuned with more than the ceiling allows. ≥: the steps of some runs of the search were not recorded.

## Stratospheric balloon (`loon-balloon-v2`)

Input of the neural policies: all learners of this table used the same 170 numbers (`learner_view`). They leave out the wind that the balloon measures at its own height (`wind`) and the horizontal wind gradients (`column_gradient`), and they give the wind across the direction to the station without its sign. The rules and the planners read the complete observation.

### At most 100,000 plant steps of training

| Method | Return | Minus MPC on the twin | Episodes with a violation | Worst 5% | Seeds that finish fewer than half of the episodes | Return on the reconstructed state | Plant steps: training | Plant steps: tuning | Twin steps: training |
|---|---|---|---|---|---|---|---|---|---|
| *References* | | | | | | | | | |
| Tuned rule | 31.47 [30.12, 32.83] | −2.44 [−3.06, −1.82] | 0.0% | 2.60 [2.26, 3.01] | — |  | 0 | 10,248,192 | 0 |
| Tuned rule, tuned beyond the ceiling ‡ | 31.45 [30.09, 32.81] | −2.47 [−3.10, −1.83] | 0.0% | 2.51 [2.20, 2.90] | — |  | 0 | 5,652,480 | 0 |
| Rule on the published forecast, tuned on its own ‡ | 22.88 [21.87, 23.88] | −11.03 [−11.90, −10.17] | 0.0% | 2.14 [1.91, 2.49] | — |  | 0 | 5,652,480 | 0 |
| Published station-seeking rule, tuned ‡ | 20.46 [19.50, 21.42] | −13.45 [−14.36, −12.54] | 0.0% | 1.89 [1.67, 2.18] | — |  | 0 | 32,240,000 | 0 |
| Random | 8.10 [7.68, 8.52] | −25.82 [−27.03, −24.60] | 0.3% † | 0.5923 [0.4892, 0.7185] | — |  | 0 | 0 | 0 |
| Do nothing | 7.56 [7.16, 7.98] | −26.35 [−27.66, −25.03] | 0.0% | 1.18 [1.09, 1.28] | — |  | 0 | 0 | 0 |
| Rule tuned on the twin only | not run |  |  |  |  |  |  |  |  |
| *Classical control* | | | | | | | | | |
| **MPC on the twin** | **33.92 [32.53, 35.31]** |  | 0.0% | 2.64 [2.32, 3.08] | — |  | 0 | 3,981,312 | 0 |
| **iCEM planning in the twin** | **33.83 [32.44, 35.21]** | −0.0881 [−0.4860, 0.3256] | 0.0% | 2.69 [2.34, 3.14] | — |  | 0 | 1,425,408 | 0 |
| MPPI planning in the twin | 31.86 [30.52, 33.20] | −2.06 [−2.52, −1.59] | 0.0% | 2.52 [2.22, 2.90] | — |  | 0 | 1,425,397 | 0 |
| LQG | not run |  |  |  |  |  |  |  |  |
| iLQR | not run: not connected: no program of this method exists for this environment |  |  |  |  |  |  |  |  |
| Gradient MPC in the twin | not run: not connected: no program of this method exists for this environment |  |  |  |  |  |  |  |  |
| MPC on the calibrated twin | not run: there is no program that calibrates the twin of this environment from plant data |  |  |  |  |  |  |  |  |
| *Model-free learning* | | | | | | | | | |
| PPO in the randomised twin, 20 million twin steps ‡ | 18.17 [17.24, 19.09] | −15.75 [−16.78, −14.74] | 0.0% | 1.70 [1.50, 1.96] | — |  | 0 | 0 | 19,991,552 |
| PPO in the randomised twin, 4 million twin steps ‡ | 18.08 [17.18, 18.99] | −15.84 [−16.83, −14.85] | <0.05% † | 1.63 [1.43, 1.88] | — |  | 0 | 0 | 3,984,384 |
| SAC ‡ | 17.66 [16.83, 18.48] | −16.25 [−17.29, −15.24] | 0.0% | 2.02 [1.81, 2.27] | — |  | 100,000 | ≥ 19,591,232 | 0 |
| TD3 ‡ | 17.48 [16.69, 18.29] | −16.43 [−17.42, −15.47] | 0.0% | 1.95 [1.74, 2.18] | — |  | 100,000 | ≥ 28,868,413 | 0 |
| Recurrent PPO ‡ | 17.05 [16.22, 17.89] | −16.87 [−17.89, −15.84] | 0.0% | 1.74 [1.55, 1.96] | — |  | 98,304 | 16,613,376 | 0 |
| PPO ‡ | 16.27 [15.48, 17.08] | −17.65 [−18.67, −16.60] | 0.0% | 1.68 [1.50, 1.88] | — |  | 98,304 | ≥ 17,133,561 | 0 |
| DQN | not run |  |  |  |  |  |  |  |  |
| PQN | not run |  |  |  |  |  |  |  |  |
| *Model-based learning* | | | | | | | | | |
| TD-MPC2 ‡ | 19.33 [18.45, 20.21] | −14.59 [−15.50, −13.69] | 0.0% | 2.11 [1.88, 2.37] | — |  | 100,000 | ≥ 16,844,032 | 0 |
| DreamerV3 (small) ‡ | 17.31 [16.46, 18.18] | −16.61 [−17.65, −15.57] | 0.0% | 1.76 [1.54, 2.03] | — |  | 100,000 | ≥ 16,843,776 | 0 |
| SHAC in the twin, 4 million twin steps ‡ | 14.96 [14.10, 15.82] | −18.96 [−20.13, −17.78] | 0.0% | 1.70 [1.54, 1.90] | — |  | 0 | ≥ 0 | 3,999,744 |
| MBPO ‡ | 12.83 [11.38, 14.10] | −21.09 [−22.84, −19.53] | <0.05% † | 1.22 [1.07, 1.41] | — |  | 100,000 | ≥ 16,842,999 | 0 |
| SHAC in the twin, 20 million twin steps ‡ | 11.36 [9.43, 13.19] | −22.56 [−24.78, −20.45] | 0.1% † | 1.30 [1.03, 1.59] | — |  | 0 | ≥ 0 | 19,999,744 |
| PETS | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |
| *Trained or planned in a physics-informed network, scored on the plant* | | | | | | | | | |
| PPO in a physics-informed network | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |
| PPO in the twin | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |
| *Corrections on top of a tuned controller, whose own tuning is counted apart* | | | | | | | | | |
| iCEM in the twin around the rule ‡ | 32.64 [31.26, 34.02] | −1.28 [−1.77, −0.78] | 0.0% | 2.50 [2.18, 2.93] | — |  | 0 | 1,425,408 | 0 |
| MPPI in the twin around the rule | 32.27 [30.93, 33.62] | −1.64 [−2.15, −1.14] | 0.0% | 2.57 [2.25, 3.00] | — |  | 0 | 1,425,408 | 0 |
| PPO on the rule ‡ | 31.47 [30.15, 32.79] | −2.45 [−3.04, −1.85] | 0.0% | 2.60 [2.26, 3.02] | — |  | 100,000 | ≥ 18,052,128 | 0 |
| SAC on the rule ‡ | 30.90 [29.61, 32.19] | −3.02 [−3.57, −2.46] | 0.0% | 2.57 [2.23, 3.00] | — |  | 99,968 | ≥ 17,042,880 | 0 |
| Residual TD3 on the rule ‡ | 30.20 [28.95, 31.47] | −3.71 [−4.27, −3.15] | 0.0% | 2.49 [2.17, 2.90] | — |  | 100,000 | ≥ 17,468,352 | 0 |
| SHAC in the twin on the rule, 4 million twin steps | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| SHAC in the twin on the rule, 20 million twin steps | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| MBPO on the rule | not run |  |  |  |  |  |  |  |  |
| TD-MPC2 on the rule | not run |  |  |  |  |  |  |  |  |
| Recurrent PPO on the rule | not run |  |  |  |  |  |  |  |  |
| PPO in the randomised twin on the rule, 4 million twin steps | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| PPO in the randomised twin on the rule, 20 million twin steps | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| Residual TD3 on the rule tuned beyond the ceiling | not run |  |  |  |  |  |  |  |  |
| PPO on the rule tuned beyond the ceiling | not run: on the development flights the rule tuned beyond the limit scores the same as the rule (32.91 against 32.81), so a correction of it was not trained |  |  |  |  |  |  |  |  |
| SAC on the rule tuned beyond the ceiling | not run |  |  |  |  |  |  |  |  |
| iCEM in the twin around the rule tuned on the twin | not run |  |  |  |  |  |  |  |  |
| MPPI in the twin around the rule tuned on the twin | not run |  |  |  |  |  |  |  |  |
| PPO on the rule in the twin corrected by plant data | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| *References with hidden information, not ranked* | | | | | | | | | |
| MPC that knows the true state and parameters | not run: not connected: no program of this method exists for this environment |  |  |  |  |  |  |  |  |

- `python -m reproduce.score --env loon-balloon-v2 --row ROW` (`ROW` = `rule`, `rule_over_cap`, `rule_forecast_only`, `station_seeker`, `random`, `idle`, `twin_mpc`, `cem`, `mppi`, `cem_on_rule`, `mppi_on_rule`)
- `python -m reproduce.train --env loon-balloon-v2 --row ROW --out runs/` (`ROW` = `ppo_dr_20m`, `ppo_dr`, `sac`, `td3`, `ppo_recurrent`, `ppo`, `tdmpc2`, `dreamer`, `shac`, `mbpo`, `shac_20m`, `ppo_on_rule`, `sac_on_rule`, `residual`)

Mean with 95% interval over 10 training seeds and 1024 evaluation episodes, the same for every method. **Bold**: shares the first place. †: violates in more episodes than the version of the rule that violates least, so it cannot take the first place. `cem` is iCEM: it applies the first action of the best candidate of its last iteration, MPPI the first action of the weighted mean of its plans. Around a controller, that action is scaled and added to the controller's own. ‡: this method, or the controller it builds on, was tuned with more than the ceiling allows. ≥: the steps of some runs of the search were not recorded.

## Rocket landing (`rocket-landing-v1`)

Input of the neural policies: of the balloon sounding they see the wind at the present height only (`learner_view`). The rule uses the whole profile to predict the way down. Episodes with a violation: the gimbal angle counts as asked for, before it is cut at its limit.

### At most 100,000 plant steps of training

| Method | Return | Minus Tuned rule, tuned beyond the ceiling | Episodes with a violation | Worst 5% | Seeds that finish fewer than half of the episodes | Return on the reconstructed state | Plant steps: training | Plant steps: tuning | Twin steps: training |
|---|---|---|---|---|---|---|---|---|---|
| *References* | | | | | | | | | |
| **Tuned rule, tuned beyond the ceiling** ‡ | **−7.78 [−7.98, −7.60]** |  | 26.3% | −19.37 [−19.71, −18.87] |  |  | 0 | 70,000,000 | 0 |
| Rule tuned with more settings than allowed ‡ | −7.88 [−8.08, −7.69] | −0.0997 [−0.1852, −0.0176] | 26.6% † | −19.54 [−19.89, −19.10] |  |  | 0 | 27,889,411 | 0 |
| Rule tuned on the twin only, with more settings than allowed ‡ | −8.34 [−8.56, −8.13] | −0.5629 [−0.6977, −0.4344] | 70.6% † | −19.60 [−19.84, −19.34] |  |  | 0 | 0 | 0 |
| Rule tuned on the twin only, tuned beyond the ceiling ‡ | −8.38 [−8.59, −8.18] | −0.6000 [−0.7532, −0.4577] | 87.0% † | −19.48 [−19.74, −19.16] |  |  | 0 | 0 | 0 |
| Tuned rule | −9.23 [−9.51, −8.96] | −1.45 [−1.68, −1.23] | 33.0% † | −19.87 [−20.12, −19.61] |  |  | 0 | 24,664,168 | 0 |
| Rule tuned on the twin only | −9.39 [−9.66, −9.12] | −1.61 [−1.82, −1.41] | 43.6% † | −20.88 [−21.32, −20.45] |  |  | 0 | 0 | 0 |
| Do nothing | −29.29 [−29.38, −29.20] | −21.52 [−21.71, −21.31] | 100.0% † | −31.80 [−31.93, −31.67] |  |  | 0 | 0 | 0 |
| Random | −36.15 [−36.39, −35.90] | −28.37 [−28.69, −28.04] | 100.0% † | −42.47 [−42.72, −42.22] |  |  | 0 | 0 | 0 |
| *Classical control* | | | | | | | | | |
| MPC on the twin | −8.73 [−8.92, −8.54] | −0.95 [−1.20, −0.70] | 57.5% † | −27.84 [−28.93, −26.64] |  |  | 0 | 350,000 | 0 |
| LQG | not run |  |  |  |  |  |  |  |  |
| iLQR | not run: not connected: no program of this method exists for this environment |  |  |  |  |  |  |  |  |
| Gradient MPC in the twin | not run: not connected: no program of this method exists for this environment |  |  |  |  |  |  |  |  |
| iCEM planning in the twin | not run: the general sampling planners are not connected to this environment, whose estimator does not yet offer samples of the full twin state; not tried |  |  |  |  |  |  |  |  |
| MPPI planning in the twin | not run: the general sampling planners are not connected to this environment, whose estimator does not yet offer samples of the full twin state; not tried |  |  |  |  |  |  |  |  |
| MPC on the calibrated twin | not run: there is no program that calibrates the twin of this environment from plant data |  |  |  |  |  |  |  |  |
| *Model-free learning* | | | | | | | | | |
| PPO | −28.85 [−29.13, −28.61] | −21.07 [−21.40, −20.78] | 100.0% † | −32.08 [−32.40, −31.79] | 10 of 10 |  | 99,200 | 31,942,572 | 0 |
| Recurrent PPO | −29.00 [−29.24, −28.79] | −21.22 [−21.52, −20.94] | 100.0% † | −32.07 [−32.37, −31.77] | 10 of 10 |  | 99,200 | 33,011,910 | 0 |
| SAC | −29.30 [−30.17, −28.46] | −21.52 [−22.41, −20.66] | 100.0% † | −41.92 [−43.51, −39.72] | 10 of 10 |  | 100,000 | 35,645,141 | 0 |
| TD3 | −30.60 [−31.86, −29.57] | −22.83 [−24.11, −21.78] | 100.0% † | −35.60 [−38.17, −33.70] | 10 of 10 |  | 100,000 | 34,173,826 | 0 |
| PPO in the randomised twin, 4 million twin steps ‡ | −30.68 [−31.26, −30.12] | −22.91 [−23.51, −22.31] | 100.0% † | −33.07 [−33.64, −32.45] | 10 of 10 |  | 0 | ≥ 0 | 3,980,160 |
| PPO in the randomised twin, 20 million twin steps ‡ | −31.26 [−31.97, −30.56] | −23.49 [−24.22, −22.76] | 100.0% † | −33.49 [−34.24, −32.73] | 10 of 10 |  | 0 | ≥ 0 | 19,970,944 |
| DQN | not run |  |  |  |  |  |  |  |  |
| PQN | not run |  |  |  |  |  |  |  |  |
| *Model-based learning* | | | | | | | | | |
| SHAC in the twin, 20 million twin steps ‡ | −29.07 [−29.27, −28.89] | −21.29 [−21.55, −21.03] | 100.0% † | −30.45 [−30.75, −30.20] | 10 of 10 |  | 0 | ≥ 0 | 19,999,616 |
| DreamerV3 (small) ‡ | −29.73 [−30.44, −29.08] | −21.95 [−22.69, −21.28] | 100.0% † | −32.92 [−33.63, −32.23] | 10 of 10 |  | 100,000 | ≥ 36,124,954 | 0 |
| SHAC in the twin, 4 million twin steps ‡ | −30.57 [−32.00, −28.95] | −22.80 [−24.23, −21.16] | 100.0% † | −32.76 [−33.93, −31.42] | 10 of 10 |  | 0 | ≥ 0 | 3,998,592 |
| TD-MPC2 ‡ | −32.26 [−34.88, −30.41] | −24.48 [−27.09, −22.62] | 100.0% † | −44.22 [−45.88, −41.90] | 10 of 10 |  | 100,000 | 40,357,914 | 0 |
| MBPO | −33.25 [−34.83, −31.95] | −25.47 [−27.08, −24.16] | 100.0% † | −36.98 [−39.38, −35.42] | 10 of 10 |  | 100,000 | ≥ 35,711,848 | 0 |
| PETS | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |
| *Trained or planned in a physics-informed network, scored on the plant* | | | | | | | | | |
| PPO in a physics-informed network | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |
| PPO in the twin | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |
| *Corrections on top of a tuned controller, whose own tuning is counted apart* | | | | | | | | | |
| PPO on the rule | −9.18 [−9.45, −8.91] | −1.40 [−1.62, −1.20] | 32.9% † | −19.87 [−20.13, −19.61] | 0 of 10 |  | 99,200 | 35,899,380 | 0 |
| SAC on the rule ‡ | −9.19 [−9.47, −8.92] | −1.42 [−1.64, −1.20] | 37.1% † | −19.95 [−20.22, −19.67] | 0 of 10 |  | 100,000 | ≥ 37,973,399 | 0 |
| Residual TD3 on the rule | −10.54 [−10.87, −10.22] | −2.77 [−3.07, −2.47] | 46.4% † | −20.40 [−20.71, −20.09] | 0 of 10 |  | 100,000 | 36,346,521 | 0 |
| SHAC in the twin on the rule, 4 million twin steps | not run: not finished |  |  |  |  |  |  |  |  |
| SHAC in the twin on the rule, 20 million twin steps | not run: not finished |  |  |  |  |  |  |  |  |
| MBPO on the rule | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| TD-MPC2 on the rule | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| Recurrent PPO on the rule | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| iCEM in the twin around the rule | not run: the general sampling planners are not connected to this environment, whose estimator does not yet offer samples of the full twin state; not tried |  |  |  |  |  |  |  |  |
| MPPI in the twin around the rule | not run: the general sampling planners are not connected to this environment, whose estimator does not yet offer samples of the full twin state; not tried |  |  |  |  |  |  |  |  |
| DreamerV3 (small) on the rule | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| PETS on the rule | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| PPO in the randomised twin on the rule, 4 million twin steps | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| PPO in the randomised twin on the rule, 20 million twin steps | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| PPO on the rule in the twin corrected by plant data | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| *References with hidden information, not ranked* | | | | | | | | | |
| MPC that knows the true state and parameters | not run: not connected: no program of this method exists for this environment |  |  |  |  |  |  |  |  |

- `python -m reproduce.score --env rocket-landing-v1 --row ROW` (`ROW` = `rule_over_cap`, `rule_cem`, `rule_twin_cem`, `rule_twin_over_cap`, `rule`, `rule_twin`, `idle`, `random`, `twin_mpc`)
- `python -m reproduce.train --env rocket-landing-v1 --row ppo --obs sensors --budget 100000 --out runs/`
- `python -m reproduce.train --env rocket-landing-v1 --row ROW --out runs/` (`ROW` = `ppo_recurrent`, `sac`, `td3`, `ppo_dr`, `ppo_dr_20m`, `shac_20m`, `dreamer`, `shac`, `tdmpc2`, `mbpo`, `ppo_on_rule`, `sac_on_rule`, `residual`)

### Long runs, not ranked

| Row | Method | Steps per seed | Seeds | Return | Episodes with a violation |
|---|---|---|---|---|---|
| `ppo+falling_rate` | ppo+falling_rate | 796,917,760 | 10 | −9.00 [−13.38, −6.77] | 59.8% † |
| `ppo` | PPO | 1,992,294,400 | 9 | −38.60 [−42.17, −34.91] | 100.0% † |

`ppo+falling_rate`: This run of 800 million steps, over which the learning rate falls to 1/16 of its first value, was added to the official scoring after its development scores had been seen. The falling rate means that its curve says nothing about a plateau. Seed 202 did not learn to land and is counted.

`ppo`: This run of 2 billion steps with a constant learning rate was the one planned for registration. 9 of 10 seeds had finished when the list was closed: 201, 202, 203, 204, 205, 206, 207, 208, 210. Not finished: 209 (946 million steps). Counted on tuning episodes at the checkpoints of the training, 6 seeds learned to land (more than half of the episodes) and lost it again, 3 never learned, 0 kept it. The score is that of the last policy.

`python -m reproduce.train --env rocket-landing-v1 --row ROW --obs sensors --budget long --out runs/` trains one of them.

Mean with 95% interval over 10 training seeds and 1024 evaluation episodes, the same for every method. **Bold**: shares the first place. †: violates in more episodes than the version of the rule that violates least, so it cannot take the first place. ‡: this method, or the controller it builds on, was tuned with more than the ceiling allows. ≥: the steps of some runs of the search were not recorded.

## Adaptive optics, full mirror with 60 electrodes (`adaptive-optics-v1`)

Episodes with a violation: the stroke of an electrode counts as asked for, before it is cut at its limit.

### At most 100,000 plant steps of training

| Method | Return | Minus MPC on the twin | Episodes with a violation | Worst 5% | Seeds that finish fewer than half of the episodes | Return on the reconstructed state | Plant steps: training | Plant steps: tuning | Twin steps: training |
|---|---|---|---|---|---|---|---|---|---|
| *References* | | | | | | | | | |
| Tuned rule, tuned beyond the ceiling ‡ | −404.7 [−416.3, −393.3] | −27.21 [−28.34, −26.11] | 14.3% † | −694.3 [−707.3, −677.2] | — |  | 0 | 23,040,000 | 0 |
| Tuned rule | −412.2 [−424.0, −400.7] | −34.76 [−35.98, −33.59] | 1.8% | −704.5 [−717.7, −687.9] | — |  | 0 | 4,608,000 | 0 |
| Leaky integrator | −450.0 [−463.1, −437.3] | −72.57 [−75.01, −70.19] | 23.6% † | −775.4 [−791.4, −754.4] | — |  | 0 | 4,608,000 | 0 |
| Do nothing | −4256 [−4408, −4109] | −3878 [−4022, −3740] | 0.0% | −8689 [−9684, −7839] | — |  | 0 | 0 | 0 |
| Random | −103950 [−104523, −103351] | −103572 [−104141, −102975] | 100.0% † | −135371 [−137623, −132992] | — |  | 0 | 0 | 0 |
| Rule tuned on the twin only | not run |  |  |  |  |  |  |  |  |
| *Classical control* | | | | | | | | | |
| **MPC on the twin** | **−377.5 [−388.1, −367.0]** |  | 0.0% | −645.6 [−660.6, −628.9] | — |  | 0 | 0 | 0 |
| Fixed Wiener predictor | −387.8 [−398.6, −377.1] | −10.29 [−10.97, −9.61] | 0.0% | −662.1 [−676.2, −644.3] | — |  | 0 | 4,608,000 | 0 |
| LQG | −398.1 [−409.2, −387.3] | −20.68 [−21.83, −19.52] | 0.0% | −683.0 [−699.6, −662.0] | — |  | 0 | 0 | 0 |
| iLQR | not run: not connected: no program of this method exists for this environment |  |  |  |  |  |  |  |  |
| Gradient MPC in the twin | not run: not connected: no program of this method exists for this environment |  |  |  |  |  |  |  |  |
| iCEM planning in the twin | not run: no row of its own: the search could choose a version with or without the rule underneath, and chose the one with it |  |  |  |  |  |  |  |  |
| MPPI planning in the twin | not run: no row of its own: the search could choose a version with or without the rule underneath, and chose the one with it |  |  |  |  |  |  |  |  |
| MPC on the calibrated twin | not run: there is no program that calibrates the twin of this environment from plant data |  |  |  |  |  |  |  |  |
| *Model-free learning* | | | | | | | | | |
| PPO in the randomised twin, 20 million twin steps ‡ | −586.7 [−603.3, −570.4] | −209.2 [−216.0, −202.5] | 54.9% † | −1002 [−1023, −976] | — |  | 0 | ≥ 54,848,000 | 19,988,480 |
| PPO in the randomised twin, 4 million twin steps | −925.2 [−947.9, −903.1] | −547.7 [−562.6, −532.9] | 0.2% | −1514 [−1568, −1450] | — |  | 0 | 25,152,000 | 3,997,696 |
| Recurrent PPO ‡ | −2211 [−2286, −2137] | −1833 [−1900, −1768] | 0.0% | −4076 [−4272, −3880] | — |  | 99,328 | 136,316,928 | 0 |
| PPO ‡ | −2222 [−2308, −2130] | −1844 [−1927, −1756] | 0.2% | −3558 [−3698, −3402] | — |  | 99,328 | 819,617,792 | 0 |
| TD3 | −12855 [−14590, −11252] | −12477 [−14212, −10869] | 100.0% † | −16221 [−18215, −14359] | — |  | 100,000 | 45,596,000 | 0 |
| SAC | −19375 [−20481, −18325] | −18997 [−20101, −17949] | 100.0% † | −28416 [−29561, −27135] | — |  | 100,000 | 57,836,000 | 0 |
| DQN | not run |  |  |  |  |  |  |  |  |
| PQN | not run |  |  |  |  |  |  |  |  |
| *Model-based learning* | | | | | | | | | |
| SHAC in the twin, 20 million twin steps ‡ | −450.8 [−463.5, −438.3] | −73.29 [−75.86, −70.74] | 4.6% † | −775.0 [−794.8, −752.1] | — |  | 0 | ≥ 30,656,000 | 19,988,480 |
| SHAC in the twin, 4 million twin steps | −471.1 [−484.9, −457.6] | −93.61 [−97.22, −90.10] | 0.5% | −822.7 [−840.1, −801.3] | — |  | 0 | 25,152,000 | 3,997,696 |
| TD-MPC2 ‡ | −4337 [−5206, −3734] | −3959 [−4828, −3357] | 98.0% † | −6171 [−7264, −5368] | — |  | 100,000 | ≥ 53,776,000 | 0 |
| MBPO ‡ | −5648 [−6441, −4923] | −5270 [−6062, −4547] | 100.0% † | −10790 [−12204, −9397] | — |  | 100,000 | ≥ 124,696,000 | 0 |
| DreamerV3 (small) ‡ | −14731 [−15859, −13570] | −14354 [−15481, −13198] | 100.0% † | −17649 [−18911, −16318] | — |  | 100,000 | 68,704,000 | 0 |
| PETS | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |
| *Trained or planned in a physics-informed network, scored on the plant* | | | | | | | | | |
| PPO in a physics-informed network | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |
| PPO in the twin | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |
| *Corrections on top of a tuned controller, whose own tuning is counted apart* | | | | | | | | | |
| MPPI in the twin around the rule | −408.3 [−419.9, −397.0] | −30.84 [−31.81, −29.89] | 1.9% † | −696.3 [−710.5, −679.6] | — |  | 0 | ≥ 16,064,000 | 0 |
| iCEM in the twin around the rule | −408.4 [−420.0, −397.1] | −30.93 [−31.89, −30.00] | 1.8% † | −696.3 [−710.9, −679.6] | — |  | 0 | ≥ 16,656,000 | 0 |
| SHAC in the twin on the rule, 20 million twin steps ‡ | −411.9 [−423.6, −400.5] | −34.45 [−35.60, −33.35] | 1.8% | −703.6 [−717.3, −686.7] | — |  | 0 | ≥ 46,912,000 | 19,988,480 |
| SHAC in the twin on the rule, 4 million twin steps ‡ | −412.0 [−423.7, −400.5] | −34.50 [−35.68, −33.37] | 1.8% | −703.8 [−717.3, −687.0] | — |  | 0 | ≥ 25,152,000 | 3,997,696 |
| Recurrent PPO on the rule | −412.2 [−424.0, −400.7] | −34.76 [−35.98, −33.59] | 1.8% | −704.5 [−717.7, −687.9] | — |  | 99,328 | 63,839,744 | 0 |
| PPO on the rule | −412.2 [−424.0, −400.7] | −34.76 [−35.98, −33.59] | 1.8% | −704.5 [−717.7, −687.9] | — |  | 99,328 | 57,399,808 | 0 |
| PPO in the randomised twin on the rule, 20 million twin steps ‡ | −412.2 [−424.0, −400.7] | −34.76 [−35.99, −33.59] | 1.8% | −704.5 [−717.7, −687.9] | — |  | 0 | ≥ 26,688,000 | 19,988,480 |
| PPO in the randomised twin on the rule, 4 million twin steps | −412.2 [−424.0, −400.7] | −34.76 [−35.99, −33.59] | 1.8% | −704.5 [−717.7, −687.9] | — |  | 0 | 25,152,000 | 3,997,696 |
| MBPO on the rule ‡ | −422.0 [−434.1, −410.1] | −44.50 [−47.77, −41.47] | 1.8% | −716.4 [−729.8, −699.2] | — |  | 100,000 | ≥ 81,448,000 | 0 |
| DreamerV3 (small) on the rule ‡ | −425.4 [−437.7, −413.4] | −47.95 [−52.07, −44.39] | 1.8% † | −717.7 [−731.1, −700.6] | — |  | 100,000 | ≥ 39,304,000 | 0 |
| SAC on the rule | −429.5 [−441.5, −417.8] | −52.03 [−53.42, −50.67] | 1.8% † | −724.4 [−737.8, −707.5] | — |  | 100,000 | 51,716,000 | 0 |
| Residual TD3 on the rule | −434.2 [−447.1, −421.7] | −56.70 [−62.42, −51.84] | 1.9% † | −726.7 [−741.0, −709.2] | — |  | 100,000 | 66,144,000 | 0 |
| TD-MPC2 on the rule | not run: not finished |  |  |  |  |  |  |  |  |
| Residual TD3 on the MPC | not run |  |  |  |  |  |  |  |  |
| PPO on the MPC | not run |  |  |  |  |  |  |  |  |
| SAC on the MPC | not run |  |  |  |  |  |  |  |  |
| SHAC in the twin on the MPC, 4 million twin steps | not run |  |  |  |  |  |  |  |  |
| SHAC in the twin on the MPC, 20 million twin steps | not run |  |  |  |  |  |  |  |  |
| SHAC in the twin on LQG, 4 million twin steps | not run |  |  |  |  |  |  |  |  |
| SHAC in the twin on LQG, 20 million twin steps | not run: not tuned for this version, no compute time was spent on it |  |  |  |  |  |  |  |  |
| PETS on the rule | not run: not finished |  |  |  |  |  |  |  |  |
| iCEM in the twin around the rule tuned on the twin | not run |  |  |  |  |  |  |  |  |
| MPPI in the twin around the rule tuned on the twin | not run |  |  |  |  |  |  |  |  |
| PPO on the rule in the twin corrected by plant data | not run: plant and twin draw their turbulence independently, so the difference between their readings, which this method learns, would be almost entirely turbulence; this is an argument, it was not tried |  |  |  |  |  |  |  |  |
| *References with hidden information, not ranked* | | | | | | | | | |
| MPC that knows the true state and parameters | not run: not connected: no program of this method exists for this environment |  |  |  |  |  |  |  |  |

- `python -m reproduce.score --env adaptive-optics-v1 --row ROW` (`ROW` = `rule_more_tuning`, `rule`, `integrator`, `idle`, `random`, `twin_mpc`, `wiener`, `lqg`, `mppi_on_rule`, `cem_on_rule`)
- `python -m reproduce.train --env adaptive-optics-v1 --row ROW --out runs/` (`ROW` = `ppo_dr_20m`, `ppo_dr`, `ppo_recurrent`, `ppo`, `td3`, `sac`, `shac_20m`, `shac`, `tdmpc2`, `mbpo`, `dreamer`, `shac_on_rule_20m`, `shac_on_rule`, `ppo_recurrent_on_rule`, `ppo_on_rule`, `ppo_dr_on_rule_20m`, `ppo_dr_on_rule`, `mbpo_on_rule`, `dreamer_on_rule`, `sac_on_rule`, `residual`)

Mean with 95% interval over 10 training seeds and 512 evaluation episodes, the same for every method. **Bold**: shares the first place. †: violates in more episodes than the version of the rule that violates least, so it cannot take the first place. `cem` is iCEM: it applies the first action of the best candidate of its last iteration, MPPI the first action of the weighted mean of its plans. Around a controller, that action is scaled and added to the controller's own. ‡: this method, or the controller it builds on, was tuned with more than the ceiling allows. ≥: the steps of some runs of the search were not recorded.

## Tokamak shape control (`tokamak-v2`)

The training setting `price` subtracts its value once for every step and every limit that is broken: a lost plasma costs `price` once, not `price` times the charge for the remaining steps.

### At most 100,000 plant steps of training

| Method | Return | Minus MPC on the twin | Episodes with a violation | Worst 5% | Seeds that finish fewer than half of the episodes | Return on the reconstructed state | Plant steps: training | Plant steps: tuning | Twin steps: training |
|---|---|---|---|---|---|---|---|---|---|
| *References* | | | | | | | | | |
| Tuned rule, tuned beyond the ceiling ‡ | −1161 [−1169, −1153] | −604.7 [−612.3, −597.0] | 0.0% | −1314 [−1340, −1282] |  |  | 0 | 0 | 0 |
| Tuned rule | −1343 [−1355, −1331] | −786.8 [−798.2, −775.3] | 0.0% | −1562 [−1585, −1530] |  |  | 0 | 0 | 0 |
| Do nothing | −37506 [−37712, −37298] | −36950 [−37158, −36740] | 91.4% † | −39997 [−40340, −39638] |  |  | 0 | 0 | 0 |
| Random | −40766 [−40963, −40610] | −40210 [−40406, −40055] | 100.0% † | −49591 [−52123, −47517] |  |  | 0 | 0 | 0 |
| Rule tuned on the twin only | not run |  |  |  |  |  |  |  |  |
| *Classical control* | | | | | | | | | |
| **MPC on the twin** ‡ | **−556.1 [−559.6, −552.8]** |  | 0.0% | −612.0 [−617.1, −605.9] |  |  | 0 | 1,000,000 | 0 |
| LQG ‡ | −559.9 [−563.5, −556.4] | −3.80 [−4.38, −3.21] | 0.0% | −617.1 [−622.3, −610.2] |  |  | 0 | 1,100,000 | 0 |
| iLQR | not run: not connected: no program of this method exists for this environment |  |  |  |  |  |  |  |  |
| Gradient MPC in the twin | not run: Planning the bare coil voltages lost the plasma in both settings tried on short episodes; no search was made. |  |  |  |  |  |  |  |  |
| iCEM planning in the twin | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| MPPI planning in the twin | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| MPC on the calibrated twin | not run: there is no program that calibrates the twin of this environment from plant data |  |  |  |  |  |  |  |  |
| *Model-free learning* | | | | | | | | | |
| PPO in the randomised twin, 4 million twin steps | −29756 [−34047, −25604] | −29200 [−33490, −25046] | 100.0% † | −34426 [−37639, −31140] | 8 of 10 |  | 0 | 0 | 3,996,160 |
| PPO in the randomised twin, 20 million twin steps | −31709 [−36035, −27471] | −31153 [−35481, −26914] | 100.0% † | −35536 [−40396, −30952] | 10 of 10 |  | 0 | 0 | 19,986,944 |
| SAC ‡ | −37242 [−38124, −36057] | −36686 [−37569, −35501] | 100.0% † | −39560 [−40759, −38119] | 10 of 10 |  | 100,000 | ≥ 23,823,567 | 0 |
| TD3 ‡ | −38822 [−39000, −38649] | −38266 [−38445, −38092] | 100.0% † | −39976 [−40905, −39253] | 10 of 10 |  | 100,000 | ≥ 28,484,586 | 0 |
| Recurrent PPO ‡ | −39070 [−40028, −38105] | −38514 [−39473, −37550] | 99.5% † | −43738 [−45498, −42087] | 10 of 10 |  | 100,000 | ≥ 39,761,305 | 0 |
| PPO ‡ | −39828 [−41309, −38238] | −39272 [−40752, −37682] | 100.0% † | −43844 [−45931, −41642] | 10 of 10 |  | 81,920 | ≥ 57,040,988 | 0 |
| DQN | not run |  |  |  |  |  |  |  |  |
| PQN | not run |  |  |  |  |  |  |  |  |
| *Model-based learning* | | | | | | | | | |
| TD-MPC2 ‡ | −31116 [−33007, −29016] | −30560 [−32453, −28460] | 100.0% † | −37700 [−39006, −36567] | 10 of 10 |  | 100,000 | 31,454,382 | 0 |
| SHAC in the twin, 4 million twin steps ‡ | −32340 [−37452, −26959] | −31784 [−36892, −26401] | 98.6% † | −38736 [−44169, −32745] | 5 of 10 |  | 0 | ≥ 0 | 3,996,160 |
| MBPO | −39958 [−40060, −39883] | −39402 [−39505, −39327] | 100.0% † | −40079 [−40202, −39971] | 10 of 10 |  | 100,000 | 20,043,544 | 0 |
| DreamerV3 (small) ‡ | −40673 [−43580, −38208] | −40117 [−43024, −37651] | 100.0% † | −42488 [−46087, −39611] | 10 of 10 |  | 100,000 | ≥ 25,252,042 | 0 |
| SHAC in the twin, 20 million twin steps | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |
| PETS | not run: scored later: not finished when the list was closed |  |  |  |  |  |  |  |  |
| *Trained or planned in a physics-informed network, scored on the plant* | | | | | | | | | |
| PPO in the twin | −18232 [−19772, −16612] | −17676 [−19218, −16055] | 78.5% † | −27291 [−29324, −24769] | 6 of 10 |  | 0 | 0 | 3,997,696 |
| PPO in a physics-informed network | −34271 [−35164, −33377] | −33715 [−34609, −32819] | 73.8% † | −38394 [−39320, −37531] | 10 of 10 |  | 0 | 0 | 0 |
| SAC in a physics-informed network | not run: not finished |  |  |  |  |  |  |  |  |
| SHAC in a physics-informed network | not run: not finished |  |  |  |  |  |  |  |  |
| MPPI in a physics-informed network around LQG | not run: not finished |  |  |  |  |  |  |  |  |
| SAC in the twin | not run: not finished |  |  |  |  |  |  |  |  |
| *Corrections on top of a tuned controller, whose own tuning is counted apart* | | | | | | | | | |
| Recurrent PPO on LQG ‡ | −557.3 [−560.8, −553.8] | −1.16 [−1.95, −0.34] | 0.0% | −614.3 [−619.8, −607.3] | 0 of 10 |  | 99,840 | 80,787,410 | 0 |
| PPO on the rule ‡ | −1345 [−1357, −1333] | −788.6 [−800.2, −777.0] | 1.7% † | −1565 [−1588, −1534] | 0 of 10 |  | 100,000 | ≥ 95,865,698 | 0 |
| Residual TD3 on the rule ‡ | −1358 [−1398, −1323] | −802.1 [−841.3, −766.2] | 14.7% † | −1769 [−2253, −1579] | 0 of 10 |  | 100,000 | ≥ 88,149,182 | 0 |
| SAC on the rule ‡ | −1864 [−2943, −1336] | −1308 [−2387, −780] | 14.4% † | −3642 [−8049, −1562] | 0 of 10 |  | 100,000 | ≥ 90,679,996 | 0 |
| SHAC in the twin on the rule, 4 million twin steps | not run: not tuned: on this environment the same method was tuned as a correction of the LQG controller (shac_on_lqg) |  |  |  |  |  |  |  |  |
| SHAC in the twin on the rule, 20 million twin steps | not run: not tuned: on this environment the same method was tuned as a correction of the LQG controller (shac_on_lqg) |  |  |  |  |  |  |  |  |
| MBPO on the rule | not run |  |  |  |  |  |  |  |  |
| TD-MPC2 on the rule | not run |  |  |  |  |  |  |  |  |
| Residual TD3 on LQG | not run: not finished |  |  |  |  |  |  |  |  |
| PPO on LQG | not run: not finished |  |  |  |  |  |  |  |  |
| SAC on LQG | not run: not finished |  |  |  |  |  |  |  |  |
| Recurrent PPO on the rule | not run: not finished |  |  |  |  |  |  |  |  |
| iCEM in the twin around the rule | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| MPPI in the twin around the rule | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| iCEM in the twin around LQG | not run |  |  |  |  |  |  |  |  |
| MPPI in the twin around LQG | not run |  |  |  |  |  |  |  |  |
| SHAC in the twin on LQG, 4 million twin steps | not run: not finished |  |  |  |  |  |  |  |  |
| SHAC in the twin on LQG, 20 million twin steps | not run: not finished |  |  |  |  |  |  |  |  |
| PPO in the randomised twin on the rule, 4 million twin steps | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| PPO in the randomised twin on the rule, 20 million twin steps | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| iCEM in the twin around the rule tuned on the twin | not run |  |  |  |  |  |  |  |  |
| MPPI in the twin around the rule tuned on the twin | not run |  |  |  |  |  |  |  |  |
| PPO on the rule in the twin corrected by plant data | not run: not tuned: no compute was spent on this combination |  |  |  |  |  |  |  |  |
| *References with hidden information, not ranked* | | | | | | | | | |
| MPC that knows the true state and parameters | not run: not connected: no program of this method exists for this environment |  |  |  |  |  |  |  |  |

- `python -m reproduce.score --env tokamak-v2 --row ROW` (`ROW` = `rule_over_cap`, `rule`, `idle`, `random`, `twin_mpc`, `lqg`)
- `python -m reproduce.train --env tokamak-v2 --row ROW --out runs/` (`ROW` = `ppo_dr`, `ppo_dr_20m`, `sac`, `td3`, `ppo_recurrent`, `ppo`, `tdmpc2`, `shac`, `mbpo`, `dreamer`, `ppo_in_twin`, `ppo_in_pinn`, `ppo_recurrent_on_lqg`, `ppo_on_rule`, `residual`, `sac_on_rule`)

Mean with 95% interval over 10 training seeds and 256 evaluation episodes, the same for every method. **Bold**: shares the first place. †: violates in more episodes than the version of the rule that violates least, so it cannot take the first place. ‡: this method, or the controller it builds on, was tuned with more than the ceiling allows. ≥: the steps of some runs of the search were not recorded.

## Tokamak shape control, diverted plasma (`tokamak-lsn-v2`)

The plasma of this version has a lower null and is about four times more unstable than that of `tokamak-v2`. Only controllers without learning have been scored here; no learner has been tuned for it.

### At most 100,000 plant steps of training

| Method | Return | Minus LQG | Episodes with a violation | Worst 5% | Seeds that finish fewer than half of the episodes | Return on the reconstructed state | Plant steps: training | Plant steps: tuning | Twin steps: training |
|---|---|---|---|---|---|---|---|---|---|
| *References* | | | | | | | | | |
| Tuned rule, tuned beyond the ceiling ‡ | −2117 [−2144, −2091] | −1678 [−1703, −1656] | 100.0% | −2582 [−2668, −2499] |  |  | 0 | 0 | 0 |
| Tuned rule | −6449 [−6607, −6293] | −6011 [−6168, −5854] | 100.0% | −9337 [−9786, −8850] |  |  | 0 | 0 | 0 |
| Do nothing | −37917 [−37991, −37840] | −37478 [−37552, −37402] | 100.0% | −38952 [−39098, −38788] |  |  | 0 | 0 | 0 |
| Random | −40036 [−40082, −39997] | −39598 [−39644, −39558] | 100.0% | −42307 [−42786, −41826] |  |  | 0 | 0 | 0 |
| Rule tuned on the twin only | not run |  |  |  |  |  |  |  |  |
| *Classical control* | | | | | | | | | |
| **LQG** ‡ | **−438.4 [−443.1, −434.2]** |  | 100.0% | −531.0 [−580.2, −491.6] |  |  | 0 | 0 | 0 |
| MPC on the twin ‡ | −441.7 [−445.5, −438.2] | −3.33 [−5.41, −0.67] | 0.0% | −503.2 [−509.9, −496.5] |  |  | 0 | 0 | 0 |
| iLQR | not run |  |  |  |  |  |  |  |  |
| Gradient MPC in the twin | not run |  |  |  |  |  |  |  |  |
| iCEM planning in the twin | not run |  |  |  |  |  |  |  |  |
| MPPI planning in the twin | not run |  |  |  |  |  |  |  |  |
| MPC on the calibrated twin | not run |  |  |  |  |  |  |  |  |
| *Model-free learning* | | | | | | | | | |
| PPO | not run |  |  |  |  |  |  |  |  |
| Recurrent PPO | not run |  |  |  |  |  |  |  |  |
| SAC | not run |  |  |  |  |  |  |  |  |
| TD3 | not run |  |  |  |  |  |  |  |  |
| DQN | not run |  |  |  |  |  |  |  |  |
| PQN | not run |  |  |  |  |  |  |  |  |
| PPO in the randomised twin, 4 million twin steps | not run |  |  |  |  |  |  |  |  |
| PPO in the randomised twin, 20 million twin steps | not run |  |  |  |  |  |  |  |  |
| *Model-based learning* | | | | | | | | | |
| SHAC in the twin, 4 million twin steps | not run |  |  |  |  |  |  |  |  |
| SHAC in the twin, 20 million twin steps | not run |  |  |  |  |  |  |  |  |
| MBPO | not run |  |  |  |  |  |  |  |  |
| PETS | not run |  |  |  |  |  |  |  |  |
| TD-MPC2 | not run |  |  |  |  |  |  |  |  |
| DreamerV3 (small) | not run |  |  |  |  |  |  |  |  |
| *Corrections on top of a tuned controller, whose own tuning is counted apart* | | | | | | | | | |
| Residual TD3 on the rule | not run |  |  |  |  |  |  |  |  |
| PPO on the rule | not run |  |  |  |  |  |  |  |  |
| SAC on the rule | not run |  |  |  |  |  |  |  |  |
| SHAC in the twin on the rule, 4 million twin steps | not run |  |  |  |  |  |  |  |  |
| SHAC in the twin on the rule, 20 million twin steps | not run |  |  |  |  |  |  |  |  |
| MBPO on the rule | not run |  |  |  |  |  |  |  |  |
| TD-MPC2 on the rule | not run |  |  |  |  |  |  |  |  |
| Recurrent PPO on the rule | not run |  |  |  |  |  |  |  |  |
| iCEM in the twin around the rule | not run |  |  |  |  |  |  |  |  |
| MPPI in the twin around the rule | not run |  |  |  |  |  |  |  |  |
| iCEM in the twin around the rule tuned on the twin | not run |  |  |  |  |  |  |  |  |
| MPPI in the twin around the rule tuned on the twin | not run |  |  |  |  |  |  |  |  |
| PPO on the rule in the twin corrected by plant data | not run |  |  |  |  |  |  |  |  |
| *References with hidden information, not ranked* | | | | | | | | | |
| MPC that knows the true state and parameters | not run |  |  |  |  |  |  |  |  |

- `python -m reproduce.score --env tokamak-lsn-v2 --row ROW` (`ROW` = `rule_over_cap`, `rule`, `idle`, `random`, `lqg`, `twin_mpc`)

Mean with 95% interval over 10 training seeds and 256 evaluation episodes, the same for every method. **Bold**: shares the first place. †: violates in more episodes than the version of the rule that violates least, so it cannot take the first place. ‡: this method, or the controller it builds on, was tuned with more than the ceiling allows.
<!-- leaderboard:end -->

## Rules

1. **Plant steps are the budget, twin steps are listed.** Every plant step of a training counts towards its budget, the random warm-up included; the steps used for tuning stand
   beside the result (rule 3). The policy at the end of the training is scored, not the best one on the way. Steps in the twin have a column of their own; steps in learned models are in the file of each result; those of the searches were not recorded. The budgets of a training run are 1,000, 10,000, 100,000 and 1,000,000 plant steps;
   the main table is the one at 100,000. Methods that train in the twin alone get up to 4,000,000 or up to 20,000,000 twin steps, as the row says, and
   appear at every budget.
2. **Nothing hidden reaches a policy or a learner.** A policy gets the observation and is told when a new episode begins. While it learns, a learner also gets the reward, the end
   of the episode, the cost terms and the constraint flags. `state`, `params` and `privileged()` of the plant are off limits. The twin may be used in any way.
3. **The same ceiling on tuning for all.** Settings are searched before the official run, on tuning seeds: at most 36 settings and 96 training
   runs per method, kind of observation and table, each no longer than the budget of the table (100,000 steps are always allowed) and scored on
   128 episodes. The dedicated adaptive optics search used 64 per learner run and battery `sysid_mpc` used 256.
   The best 8 are trained again with 5 new seeds and scored on 512 fresh instances, only to choose the setting. Among those that violate the constraints no more
   often than the version of the rule that violates least, the one with the highest return is taken.
   The rules and controllers designed in the twin were chosen without this violation limit.
   All plant steps of this, failed searches included, are listed beside the
   result and are not part of the budget. A method that used more than the ceiling is marked. Rules that come with an environment declare their
   cost in the same column.
4. **Tuning, training and evaluation use different seeds.** All policies of an environment are scored on the same evaluation instances. Their number is chosen so
   that a small part of the room above the opponent can be resolved: 1,024 for balloon, battery and rocket landing; 512 for adaptive optics; 256 for tokamak and tokamak with a lower null; 128 for any other.
   An instance is the hidden parameters, the initial state and all noise. The instances were drawn at random and sealed before the evaluation; [evaluation_set.json](evaluation_set.json)
   has their SHA-256. Each row is scored on them once. A repeated run needs a reason, and the reason stays in the result file.
5. **The discount belongs to the task.** The environment declares it with one alternative and a reason. The balloon searches also tried 0.9, 0.94 and 0.97.
   Adaptive optics PPO, recurrent PPO and PPO in the randomised twin also tried 0.5, 0.8 and 0.9.
6. **Ten training seeds.** The result in the table comes from ten further training runs with the chosen setting, whose seeds were not used in rule 3. The 95% intervals resample training seeds and instances independently (Owen, arXiv:0712.1111). Differences are paired
   on instances and refer to the opponent: the controller without learning that did best on development episodes, fixed before the evaluation set is opened. Methods whose paired difference to the best one has an interval that contains zero share the first place. Of methods with exactly the same highest mean, the first registered is the one the others are compared with. The
   tables count the seeds that finish fewer than half of the episodes; none is left out. Adaptive optics and the balloon have no sign that tells when the task is done, so this column shows "—" there.
7. **The mean return is not enough.** The mean of the worst 5% of episodes, the share of episodes with a constraint violation and the
   success rate stand next to it.
8. **Failing must not pay.** Before each run, the constant action that ends episodes soonest is compared with random actions. If the quick
   failure scores higher, the environment is refused. An exception was added for `tokamak-v2` after this check failed.
   Random actions must fail in most episodes and later than the fastest failure. The tuned rule must finish most episodes
   and its worst return must beat the fastest failure.
9. **One column ranks.** The order and the comparison with the rule use the policy on `sensors`. The policy on `belief` has columns of its own.
   A method with violations in more episodes than the version of the rule that violates least keeps its place in the
   order, but cannot take the first place. Policies on `full` are listed as reference (sees the true state) and are not ranked.
10. **Losing to the rule or to the MPC stays in the table.** A cell that has not been run reads "not run", with the reason where there is one. A row that was
    added after the others had been scored carries its date; its settings were registered before its own score, and no official score was used to change anything.

## Reproduce a row

Use the commands under each table. Replace `ROW` with one of the names beside the command.
`reproduce.train` trains a learner with the settings and seeds in `reproduce/rows/<environment id>.json`.
`reproduce.score` scores a saved policy, planner or controller on development instances.
See [Reproduce a leaderboard row](../reproduce/README.md) to check the policy file, compare returns or repeat the search.

**The evaluation instances are not public yet.** The rows with 1,000,000 plant steps and more long trainings are scored on the same instances later; whoever knew them could tune on them.
The file follows after the last of these scores. Its SHA-256 must match [evaluation_set.json](evaluation_set.json).
The program that queued our jobs is also outside the repository.

## Check the tables

This command computes every table again from the episode scores, without training.
It also checks the results against the rows registered before evaluation.

```bash
python -m physical_gym.leaderboard.recompute
```

| File | Content |
|---|---|
| `leaderboard/results/` | one result per row and, in the `.npz` beside it, return, length and violations of every episode of every training seed |
| `leaderboard/planned_rows.json` | the rows that were fixed first |
| `leaderboard/registered_rows.json` | settings, seeds, steps and hashes of the policies of every row, and a reason for every row that was not run |
| `leaderboard/opponents.json` | the controller that each environment is compared with |
| `leaderboard/evaluation_set.json` | SHA-256 of the file with the evaluation instances, and when it is opened. `loon-balloon-v2` and `rocket-landing-v1` use the instances listed there under the names of their earlier versions |
| `physical_gym/leaderboard/protocol.py` | the rules as numbers, and every change of them with its date and reason |

The evaluation writes one result per environment, method, observation and budget. Each result records the episode scores, intervals,
step counts, settings, seeds, device, JAX version and hashes of the protocol and evaluation set.
`python leaderboard/render.py` reads `leaderboard/LEADERBOARD.json` for the tables and `reproduce/rows/` for the commands.
Do not edit the tables by hand.

## Compare your own method

This command prints a table of your own measurements. It marks the table "Unofficial".

```bash
python -m physical_gym.compare toy-tank-v1 --algo ppo --algo my_method --steps 100000 --seeds 10 --import my_package
```

`pg.compare` does the same in Python and takes settings and finished policies too, see [adding_an_algorithm.md](../docs/adding_an_algorithm.md#4-compare-it).
