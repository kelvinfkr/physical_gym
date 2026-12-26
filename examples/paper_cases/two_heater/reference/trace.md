# 双加热器建模与校准 | TCLab model audit

## 1. 读图与配对 / Component mapping

| 输入 / Input | 依据 / Evidence |
|---|---|
| 标签 / Labels | 留存的多模态标签 / Cached tags |
| 几何 / Geometry | 留存的焊盘坐标 / Cached geometry |
| 从左到右 / Left to right | Q2, Q1 / T2, T1 |
| 最近测点 / Nearest sensor | Q2 → T2 · Q1 → T1 |
| 两排节距 / Row pitches | 12.688 / 12.583 px |
| 假设节距 2.54 mm / Assumed pitch 2.54 mm | 0.201 mm/px |
| 加热器中心距 / Heater spacing | 15.28 mm |

间距在预设的 25 mm 范围内，程序将相互换热列为候选路径。换热强度需要用测温数据估计。
A spacing within 25 mm makes heat exchange a candidate. Its strength must be estimated from temperature records.

## 2. 选择结构并校准 / Structure selection and calibration

在前 420 行拟合，随后连续预测 179 行。误差单位为 °C。
Fit rows 1–420 and predict rows 421–599 without a reset. All RMSE values are in °C.

| 模型 / Model | T1 RMSE | T2 RMSE | 合并 / Pooled RMSE |
|---|---:|---:|---:|
| 独立散热 / Independent | 0.755 | 4.731 | 3.388 |
| 相互换热 / Coupled | 0.472 | 2.719 | 1.951 |

采用换热模型的条件是合并误差降幅超过 5%。本次降幅为 42.4%。
Coupling requires a reduction greater than 5%. Measured reduction was 42.4%.

**选定结构 / Selected model**   相互换热 / Coupled

用全部 599 行重新拟合，随后固定参数。增益按每个加热指令百分点计。
Refit on all 599 rows and freeze parameters. Gains are per percentage point of heater input.

| 参数 / Parameter | 估计值 / Estimate | 单位 / Unit |
|---|---:|---|
| Q1 增益 / Gain 1 | 6.957 | mW/% |
| Q2 增益 / Gain 2 | 3.561 | mW/% |
| 传感器滞后 / Sensor lag | 17.747 | s |
| 换热系数 / Exchange coefficient | 9.250 | W/(m² K) |

## 3. 独立记录检验 / Independent replays

首行温度仅用于初始化。任一路 RMSE 超过该路计分段实测极差的 10% 时，暂缓迁移。
Only the first temperatures initialise the simulation. Withhold transfer if either RMSE exceeds 10% of the observed range on that channel over scored rows.

| 记录 / Record | 行数 / Scored | T1 RMSE (°C) | T1 % | T2 RMSE (°C) | T2 % |
|---|---:|---:|---:|---:|---:|
| APMonitor 名义 / Nominal | 200 | 18.02 | 54.68% | 12.96 | 68.05% |
| APMonitor 固定 / Frozen | 200 | 0.85 | 2.57% | 0.56 | 2.92% |
| Notre Dame 名义 / Nominal | 900 | 4.16 | 10.58% | 3.63 | 30.44% |
| Notre Dame 固定 / Frozen | 900 | 10.65 | 27.07% | 4.34 | 36.44% |

- APMonitor · WITHIN_REPLAY_TOLERANCE
- Notre Dame · WITHHOLD_AND_REIDENTIFY

## 4. 跨实验室偏差诊断 / Transfer diagnostic

第二路加热指令一直为零，数据无法辨识第二路增益。仅用前 151 行重估第一路增益，固定其余参数。两组预测均在随后 750 行上计分。
Q2 stayed off, so its gain is unidentifiable. Refit only the first gain on rows 1–151. Score both predictions on rows 152–901.

**第一路增益 / Refit gain 1**   10.695 mW/%

| 模型 / Model | 行数 / Scored | T1 RMSE (°C) | T1 % | T2 RMSE (°C) | T2 % |
|---|---:|---:|---:|---:|---:|
| 固定 / Frozen | 750 | 11.45 | 72.54% | 4.74 | 52.60% |
| 重估 / Refit | 750 | 0.79 | 5.02% | 2.12 | 23.49% |

**事后检验 / Retrospective check**   WITHHOLD_AND_REIDENTIFY

保留原始跨实验室检验结果。下一步需要第二路加热量独立变化、同步记录两路指令和两路温度的数据，再留出一次完整实验检验新模型。
The original transfer result stands. Seek a record with independent variation in Q2, both commands and synchronised temperature readings. Reserve another complete run for testing.

本记录仅检验已知指令下的温度预测。新控制策略仍需单独进行闭环评测。
This audit tests prediction under logged commands. New policies require separate closed-loop evaluation.
