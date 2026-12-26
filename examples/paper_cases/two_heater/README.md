# Two heaters, one temperature reading

Can the controller deliver **40 ± 0.2 °C at 60 s** when three candidate models agree during calibration but disagree away from the tested inputs?

![Two-heater simulation and feedback trajectories](../figures/heater.jpg)

## A complete offline test

Run from this folder. A CPU is sufficient. The supplied fits and initial state are enough for this experiment.

```sh
python3 -m pip install -r requirements.txt
python3 feedback40.py
python3 verify_board.py
```

The first heater stays at 5%. The second accepts integer settings from 0 to 100%. We test the same initial state, time limit, target and three driver laws throughout. No instructions are sent to hardware.

| Policy | Choice for heater 2 | Largest final error | Models in tolerance |
|---|---|---:|---:|
| Best single setting | 75% for 60 s | 1.438 °C | 0/3 |
| Best preset pair over all switch times | 76% for 7 s, then 75% | 1.428 °C | 0/3 |
| Matched preset pair | 80% for 20 s, then 72% | 1.449 °C | 0/3 |
| One sensor reading | 80% for 20 s, then select from the reading | **0.138 °C** | **3/3** |

The sweep checks all 59 integer switch times and all 101 × 101 input pairs. These 601,859 combinations include repeated constant inputs. None meets the specification in all three models. Compare the last two rows to isolate the use of the reading at a fixed initial command and switch time.

| Simulated response | T2 at 20 s | Next command | T2 at 60 s |
|---|---:|---:|---:|
| Linear | 36.322 °C | 100% | 39.862 °C |
| Quadratic | 37.126 °C | 60% | 39.991 °C |
| Phase angle | 36.575 °C | 78% | 40.016 °C |

The policy chooses the model predicting the nearest reading and minimises predicted terminal error. The policy cannot see which model generated the measurement. At a tie it minimises the largest error over the tied models. With measurement error bounded by 0.1 °C, an 80% initial command and this decision rule, the switch succeeds across all three candidates at integer times **18 through 22 s**. We chose 20 s after inspecting the sweep. The bound is an assumption. The experiment does not establish the response of a real device outside these models.

Browse the [scores](reference/feedback40_scores.csv), [trajectories](reference/feedback40_trajectories.csv) and [timing sweep](reference/feedback40_sweep.csv).

## Refit from the experimental records

```sh
python3 get_data.py
python3 verify.py
python3 run.py
python3 power_laws.py
python3 common_command.py --check
python3 feedback40.py --inputs run-output --out refit
```

[Data provenance](PROVENANCE.md) lists the original records, checksums, paper and terms. The first command downloads three public laboratory records. The model-selection experiment uses a 420/179 split. The three-law experiment fits 300 intervals of the same record, ending before the first 80% command. The modelling agent uses stored labels and measured pad coordinates by default. It pairs sensors with heaters, proposes energy balances with and without coupling, fits parameters, checks held-out temperatures and exports a state update. [The audit](reference/trace.md) documents the decisions. The original drawing and raw records are not redistributed.

[Detailed protocol · 中英文](PROTOCOL.md) covers the optional drawing reader, alternative measurement records, state estimation, PI/PID tuning and C99 export. The geometry parser targets one published board layout. [Blender rendering](RENDER.md) describes the layout and the model temperatures used to colour the components.

## 中文速览

进入本目录，安装依赖后直接运行 `python3 feedback40.py`。无需下载测温记录即可复算 40°C 的一次反馈试验。要从布板坐标和实测数据重新拟合，请按上面的复现顺序先运行 `python3 get_data.py`。一次测温的作用可以直接对照表中最后两行，两者的前段输入、切换时间和目标完全相同。板上器件颜色只表示仿真中四个位置的温度，装饰性走线不用于实际接线。
