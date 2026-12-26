# Physical Gym

Physical Gym 是 GPU 原生的控制训练场：状态看不全，孪生也不准。五个物理环境都用 JAX 写成，供有模型和无模型强化学习使用。[English](README.md)

[论文实验与渲染图](examples/paper_cases/) · [双加热器读图、校准与一次测温](examples/paper_cases/two_heater/) · [五项物理实验](examples/paper_cases/FIVE.md)

**装置**是用来计分的仿真器。`pg.learn` 封装了装置的内部状态。要查看状态，用 `pg.make`。
**孪生**是第二个仿真器，物理或参数和装置不同，可以用来估计状态、做规划或训练策略。

**谁可以用。** 源码公开，大学、学校以及公立或非营利的研究机构，可免费用于非商业的科研和教学。其他人要先取得书面许可，请在仓库里提 issue。0.1.1 及以前的版本仍按 MIT 许可。见[许可](#许可与引用)。

在物理任务中，策略默认只看仪表读数。加上 `obs="belief"`，滤波器会再给出状态的估计和不确定度。

```
装置 → 仪表 → 用孪生的滤波器（可选） → 策略
 ↑                                     │
 └──────────────── 动作 ───────────────┘
```

![湍流波前、变形镜加上的波前、剩余波前、恒星的像](docs/media/adaptive_optics.gif)

*仿真的镜面先保持平直 160 毫秒，之后由基线控制器接管。*

## 上手

需要 Python 3.10 或更新的版本。已有本地副本时，在仓库根目录运行安装命令。

```bash
git clone https://github.com/kelvinfkr/physical_gym && cd physical_gym
python -m pip install -e .
```

用 NVIDIA 显卡（CUDA 12）再装 `python -m pip install "jax[cuda12]"`。下面的 Python 代码在同一个会话里依次运行。

```python
import jax, physical_gym as pg

env, params = pg.make("toy-tank-v1")
obs, state = env.reset(jax.random.PRNGKey(0), params)
action = {"valve": 0.5, "measure": 0}
obs, state, reward, terminated, truncated, info = env.step(
    jax.random.PRNGKey(1), state, action, params
)
print(obs, reward)
```

`state` 只交还给仿真器，下一个动作由 `obs` 决定。`level_valid` 为真之前，液位计还没有读数。
任一结束标志为真，就要重置。[快速上手](docs/quickstart.md)（英文，下同）里有一次较短的训练。

下面训练得久一些：PPO 在装置上学，SHAC 在孪生里学，再用装置上的同一批回合计分。回报越高越好。

```python
policy, log = pg.learn("toy-tank-v1", "ppo", steps=500_000)
twin_policy, twin_log = pg.learn("toy-tank-v1", "shac", steps=1_000_000)
for agent, run in ((policy, log), (twin_policy, twin_log)):
    score = pg.evaluate("toy-tank-v1", agent, episodes=256)
    print(run["algo"], run["plant_steps"], run["twin_steps"], score["return_mean"])
```

## 环境

| 名称 | 任务 | 说明页 |
|---|---|---|
| `tokamak-v2`、`tokamak-lsn-v2` | 用 18 组磁体稳住高温等离子体的形状，每秒控制一万次 | [托卡马克](docs/envs/tokamak.md) |
| `rocket-landing-v1` | 让火箭一级降落在随浪起伏的船上，发动机只能点火一次 | [火箭回收](docs/envs/rocket_landing.md) |
| `loon-balloon-v2` | 只靠风，让平流层气球留在站点附近，而风只有所在高度测得到 | [气球](docs/envs/loon_balloon.md) |
| `adaptive-optics-v1`、`adaptive-optics-modal14-v1` | 用变形镜抵消大气湍流，压平星光的波前，每秒 500 次 | [自适应光学](docs/envs/adaptive_optics.md) |
| `battery-fastcharge-v1` | 锂电池快充，又不能析锂，而析锂没有传感器能看到 | [电池](docs/envs/battery_fastcharge.md) |
| `battery-fastcharge-pinn-v1` | 同一块电池，仿真器换成按物理方程训练的神经网络，用来训练和规划；实验性，登记测试没过 | [网络环境](docs/envs/pinn.md) |
| `adaptive-optics-pinn-v1` | 自适应光学，湍流的运动换成按物理方程训练的神经网络，用来训练和规划；实验性 | [网络环境](docs/envs/pinn.md#adaptive-optics) |
| `rocket-landing-pinn-v1` | 同一枚火箭，飞行积分换成按运动方程训练的神经网络，用来训练和规划；实验性，登记测试没过 | [网络环境](docs/envs/pinn.md#rocket) |
| `tokamak-pinn-v2` | 托卡马克，力平衡换成按物理方程训练的神经网络求解，用来训练和规划；实验性，登记测试没过 | [网络环境](docs/envs/pinn.md#tokamak) |
| `loon-balloon-pinn-v2` | 同一只气球，时间步换成按物理方程训练的神经网络，用来训练和规划；实验性，登记测试没有一项超限，漏报的事件太少，没法判 | [网络环境](docs/envs/pinn.md#balloon) |
| `toy-tank-v1` | 用反应迟缓的液位计控制水箱液位；教学用，没有做物理验证 | [水箱](docs/envs/toy_tank.md) |
| `CartPole-v1`、`Pendulum-v1`、`Acrobot-v1`、`MountainCar-v0`、`MountainCarContinuous-v0` | Gymnasium 的同名任务，逐步核对过；前两个有孪生 | [接口](docs/api.md#practice-tasks) |

每页写明物理、读数、动作、奖励，仿真器和什么比过、差多少，以及没有考虑什么。
练习任务给出与 Gymnasium 相同的观测。`pg.learn` 的所有方法（包括 SAC）都需要配对的装置和孪生，练习任务中只有 Pendulum 支持。用 `pg.compare` 比较时加上 `against="random"`。
电池的 `lithium_loss` 这一项代价不能用来比较哪种充电方式更耐用。

## 方法

| 类别 | 方法或调用 |
|---|---|
| 无模型，在装置上学 | `"ppo"`、`"ppo_recurrent"`、`"sac"`、`"td3"` |
| 有模型，用装置数据学一个模型 | `"mbpo"`、`"pets"`、`"tdmpc2"`、`"dreamer"` |
| 有模型，在孪生里学 | `"shac"`（对物理方程求梯度）、`"ppo_twin"` |
| 在孪生里规划，不训练 | `"cem"`（即 iCEM）、`"mppi"` |
| 无模型方法、SHAC、CEM 和 MPPI 也可以在神经网络里做 | `model=pg.fit_surrogate(env)[0]`，或 `model="battery-fastcharge-pinn-v1"`；实验性，见[神经网络代理](docs/surrogates.md) |
| 在现成控制器上学修正量 | 任务里有 `rule` 时，给学习算法加 `on="rule", scale=0.2` |
| 现成控制器 | `pg.baselines(env)` 列出这个任务有哪些；练习任务只有 `random` |

把装置的名称和方法名交给 `pg.learn`。在物理任务上，训练和评测要用同样的 `obs`。
`"cem"` 和 `"mppi"` 不要给 `obs` 和 `steps`：它们自己估计起始状态，或者直接用完整的观测。

训练用的装置步数计入预算。SHAC 和孪生里的 PPO 另有孪生步数的预算。规划在每次决策时也要计算。
设置、文献和先试哪一种，见[算法](docs/algorithms.md)；重建的原理见[状态重建](docs/state_reconstruction.md)。

## 成绩表

有两种训练过的方法胜过规则的所有版本。电池上是 `sysid_mpc`：先用 996 步装置数据校准孪生，再在孪生里规划（−19.9 对 −21.0）。
强化学习训练出来的策略只有一个：托卡马克上，叠在 LQG 上的循环 PPO。增益几乎全来自 LQG（加 PPO 为 −557.3，不加为 −559.9，最好的规则为 −1160.8），而且仍不如孪生 MPC。
电池快充的第一名是叠在规则上、在孪生里规划的 iCEM。

<!-- leaderboard words: Method = 方法; Return = 回报; Minus = 减去; Episodes with a violation = 有违规的回合; References = 参照; Classical control = 经典控制; Model-free learning = 无模型学习; Model-based learning = 有模型学习; Trained or planned in a physics-informed network, scored on the plant = 在物理信息网络里训练或规划，在装置上评分; Corrections on top of a tuned controller, whose own tuning is counted apart = 在调好的控制器上学修正量，控制器自己的调参另计; Shown for the reader, not ranked = 仅供对照，不排名; still being scored, comes with the next version = 还在打，下一版补; Some rows are still being scored and come with the next version. First places and marks count the rows that have a score. = 有几行还在打，下一版补。并列第一和标记只按已有成绩的行计算。; References with hidden information, not ranked = 看得见隐藏信息的参照，不排名; Battery fast charging = 电池快充; Stratospheric balloon = 平流层气球; Rocket landing = 火箭着陆; Adaptive optics, full mirror with 60 electrodes = 自适应光学，60 电极整镜; Tokamak shape control = 托卡马克形状控制; Return on the reconstructed state = 用重建状态时的回报; Plant steps: training = 训练用的装置步数; added = 补于 -->
<!-- leaderboard:begin -->
<details><summary><b>电池快充</b> (<code>battery-fastcharge-v1</code>)</summary>

| 方法 | 回报 | 减去 MPC on the twin | 有违规的回合 | 用重建状态时的回报 | 训练用的装置步数 |
|---|---|---|---|---|---|
| *参照* | | | | | |
| Tuned rule, tuned beyond the ceiling ‡ | −21.02 [−21.23, −20.81] | −0.98 [−1.11, −0.88] | 3.5% |  | 0 |
| Tapered charging rule, tuned beyond the ceiling ‡ | −21.94 [−22.14, −21.73] | −1.90 [−2.00, −1.82] | 6.5% † |  | 0 |
| Tuned rule | −24.44 [−24.68, −24.21] | −4.40 [−4.51, −4.30] | 34.2% † |  | 0 |
| Random | −40.89 [−41.12, −40.67] | −20.86 [−20.93, −20.79] | 100.0% † |  | 0 |
| Do nothing | −52.00 [−52.00, −52.00] | −31.97 [−32.15, −31.79] | 100.0% † |  | 0 |
| *经典控制* | | | | | |
| MPC on the calibrated twin ‡ | −19.90 [−20.08, −19.72] | 0.1354 [0.1139, 0.1578] | 1.5% |  | 996 |
| MPC on the twin ‡ | −20.03 [−20.21, −19.85] |  | 2.3% |  | 0 |
| MPC on the twin with a safety margin ‡ | −20.27 [−20.46, −20.09] | −0.2403 [−0.2484, −0.2314] | 0.8% |  | 0 |
| Gradient MPC in the twin ‡ | −20.39 [−20.57, −20.21] | −0.3522 [−0.3718, −0.3330] | 3.2% |  | 0 |
| iLQR ‡ | −20.41 [−20.60, −20.23] | −0.3790 [−0.3930, −0.3655] | 3.7% † |  | 0 |
| iCEM planning in the twin ‡ | −20.58 [−20.76, −20.40] | −0.5450 [−0.5622, −0.5287] | 4.1% † |  | 0 |
| MPPI planning in the twin ‡ | −21.89 [−22.07, −21.70] | −1.85 [−1.87, −1.83] | <0.05% |  | 0 |
| *无模型学习* | | | | | |
| TD3 | −21.57 [−21.78, −21.36] | −1.53 [−1.64, −1.43] | 10.1% † |  | 100,000 |
| SAC | −22.11 [−22.69, −21.61] | −2.07 [−2.64, −1.61] | 4.2% † |  | 100,000 |
| PPO in the randomised twin, 20 million twin steps ‡ | −23.19 [−23.65, −22.79] | −3.16 [−3.58, −2.81] | <0.05% |  | 0 |
| PPO in the randomised twin, 4 million twin steps ‡ | −24.33 [−24.68, −23.99] | −4.30 [−4.60, −4.01] | 0.0% |  | 0 |
| PPO | −38.64 [−43.19, −34.81] | −18.61 [−23.15, −14.78] | 62.0% † |  | 100,000 |
| Recurrent PPO | −42.76 [−48.73, −37.61] | −22.73 [−28.74, −17.57] | 90.4% † |  | 98,304 |
| *有模型学习* | | | | | |
| SHAC in the twin, 20 million twin steps ‡ | −22.59 [−22.78, −22.40] | −2.56 [−2.61, −2.50] | 0.4% |  | 0 |
| SHAC in the twin, 4 million twin steps ‡ | −24.14 [−24.35, −23.95] | −4.11 [−4.18, −4.04] | 0.1% |  | 0 |
| MBPO | −24.54 [−27.02, −22.52] | −4.51 [−6.99, −2.48] | 43.9% † |  | 100,000 |
| DreamerV3 (small) ‡ | −24.66 [−26.47, −23.02] | −4.63 [−6.43, −3.01] | 50.8% † |  | 100,000 |
| TD-MPC2 ‡ | −32.06 [−41.84, −24.77] | −12.03 [−21.81, −4.75] | 81.7% † |  | 100,000 |
| *在物理信息网络里训练或规划，在装置上评分* | | | | | |
| PPO in a physics-informed network | −21.83 [−22.04, −21.62] | −1.80 [−1.91, −1.68] | 1.0% |  | 0 |
| SAC in the twin | −22.10 [−22.41, −21.81] | −2.07 [−2.32, −1.83] | 0.4% |  | 0 |
| SHAC in a physics-informed network | −23.23 [−23.43, −23.03] | −3.20 [−3.27, −3.12] | <0.05% |  | 0 |
| PPO in the twin | −23.33 [−23.59, −23.07] | −3.29 [−3.47, −3.11] | <0.05% |  | 0 |
| *在调好的控制器上学修正量，控制器自己的调参另计* | | | | | |
| **iCEM in the twin around the rule** ‡ | **−19.87 [−20.05, −19.69]** | 0.1642 [0.1541, 0.1742] | 3.1% |  | 0 |
| iCEM in the twin around the rule tuned on the twin ‡ | −19.93 [−20.11, −19.76] | 0.0999 [0.0849, 0.1150] | 2.3% |  | 0 |
| MPPI in the twin around the rule ‡ | −20.43 [−20.61, −20.26] | −0.3993 [−0.4129, −0.3853] | 1.5% |  | 0 |
| PPO on the rule tuned beyond the ceiling ‡ | −21.02 [−21.23, −20.81] | −0.98 [−1.11, −0.88] | 3.4% |  | 98,304 |
| SAC on the rule tuned beyond the ceiling ‡ | −21.03 [−21.25, −20.81] | −0.99 [−1.14, −0.88] | 3.7% † |  | 100,000 |
| PPO on the rule in the twin corrected by plant data ‡ | −21.63 [−21.91, −21.35] | −1.59 [−1.81, −1.38] | 0.9% |  | 100,000 |
| PPO in the randomised twin on the rule, 20 million twin steps ‡ | −22.10 [−22.33, −21.88] | −2.07 [−2.21, −1.94] | 8.2% † |  | 0 |
| PPO in the randomised twin on the rule, 4 million twin steps ‡ | −22.14 [−22.36, −21.92] | −2.10 [−2.23, −1.98] | 6.1% † |  | 0 |
| SAC on the rule | −22.65 [−22.86, −22.44] | −2.62 [−2.74, −2.50] | 3.2% |  | 100,000 |
| Residual TD3 on the rule | −22.72 [−22.98, −22.46] | −2.68 [−2.87, −2.51] | 4.9% † |  | 100,000 |
| PPO on the rule | −23.10 [−23.35, −22.84] | −3.06 [−3.25, −2.87] | 3.7% † |  | 99,200 |
| *仅供对照，不排名* | | | | | |
| Rule within 36 settings that keeps to the same limit on violations | −24.73 [−24.91, −24.56] | −4.70 [−4.74, −4.66] | 0.6% |  | 0 |
| *看得见隐藏信息的参照，不排名* | | | | | |
| MPC that knows the true state and parameters ‡ | −19.08 [−19.26, −18.90] | 0.9508 [0.9364, 0.9653] | 2.3% |  | 0 |
| Best charging profile of each cell, true cell known ‡ | −19.57 [−19.76, −19.39] | 0.4594 [0.4466, 0.4726] | 0.0% |  | 0 |

- `python -m reproduce.score --env battery-fastcharge-v1 --row ROW` (`ROW` = `rule_over_cap`, `rule_taper_over_cap`, `rule`, `random`, `idle`, `twin_mpc`, `twin_mpc_cautious`, `grad_mpc`, `ilqr`, `cem`, `mppi`, `cem_on_rule`, `cem_on_twin_rule`, `mppi_on_rule`, `rule_within_limit`, `oracle_mpc`, `oracle`)
- `python -m reproduce.train --env battery-fastcharge-v1 --row ROW --out runs/` (`ROW` = `sysid_mpc`, `td3`, `sac`, `ppo_dr_20m`, `ppo_dr`, `ppo`, `ppo_recurrent`, `shac_20m`, `shac`, `mbpo`, `dreamer`, `tdmpc2`, `ppo_in_pinn`, `sac_in_twin`, `shac_in_pinn`, `ppo_in_twin`, `ppo_on_rule_over_cap`, `sac_on_rule_over_cap`, `twin_residual`, `ppo_dr_on_rule_20m`, `ppo_dr_on_rule`, `sac_on_rule`, `residual`, `ppo_on_rule`)

</details>

<details><summary><b>平流层气球</b> (<code>loon-balloon-v2</code>)</summary>

| 方法 | 回报 | 减去 MPC on the twin | 有违规的回合 | 用重建状态时的回报 | 训练用的装置步数 |
|---|---|---|---|---|---|
| *参照* | | | | | |
| Tuned rule | 31.47 [30.12, 32.83] | −2.44 [−3.06, −1.82] | 0.0% |  | 0 |
| Tuned rule, tuned beyond the ceiling ‡ | 31.45 [30.09, 32.81] | −2.47 [−3.10, −1.83] | 0.0% |  | 0 |
| Rule on the published forecast, tuned on its own ‡ | 22.88 [21.87, 23.88] | −11.03 [−11.90, −10.17] | 0.0% |  | 0 |
| Published station-seeking rule, tuned ‡ | 20.46 [19.50, 21.42] | −13.45 [−14.36, −12.54] | 0.0% |  | 0 |
| Random | 8.10 [7.68, 8.52] | −25.82 [−27.03, −24.60] | 0.3% † |  | 0 |
| Do nothing | 7.56 [7.16, 7.98] | −26.35 [−27.66, −25.03] | 0.0% |  | 0 |
| *经典控制* | | | | | |
| **MPC on the twin** | **33.92 [32.53, 35.31]** |  | 0.0% |  | 0 |
| **iCEM planning in the twin** | **33.83 [32.44, 35.21]** | −0.0881 [−0.4860, 0.3256] | 0.0% |  | 0 |
| MPPI planning in the twin | 31.86 [30.52, 33.20] | −2.06 [−2.52, −1.59] | 0.0% |  | 0 |
| *无模型学习* | | | | | |
| PPO in the randomised twin, 20 million twin steps ‡ | 18.17 [17.24, 19.09] | −15.75 [−16.78, −14.74] | 0.0% |  | 0 |
| PPO in the randomised twin, 4 million twin steps ‡ | 18.08 [17.18, 18.99] | −15.84 [−16.83, −14.85] | <0.05% † |  | 0 |
| SAC ‡ | 17.66 [16.83, 18.48] | −16.25 [−17.29, −15.24] | 0.0% |  | 100,000 |
| TD3 ‡ | 17.48 [16.69, 18.29] | −16.43 [−17.42, −15.47] | 0.0% |  | 100,000 |
| Recurrent PPO ‡ | 17.05 [16.22, 17.89] | −16.87 [−17.89, −15.84] | 0.0% |  | 98,304 |
| PPO ‡ | 16.27 [15.48, 17.08] | −17.65 [−18.67, −16.60] | 0.0% |  | 98,304 |
| *有模型学习* | | | | | |
| TD-MPC2 ‡ | 19.33 [18.45, 20.21] | −14.59 [−15.50, −13.69] | 0.0% |  | 100,000 |
| DreamerV3 (small) ‡ | 17.31 [16.46, 18.18] | −16.61 [−17.65, −15.57] | 0.0% |  | 100,000 |
| SHAC in the twin, 4 million twin steps ‡ | 14.96 [14.10, 15.82] | −18.96 [−20.13, −17.78] | 0.0% |  | 0 |
| MBPO ‡ | 12.83 [11.38, 14.10] | −21.09 [−22.84, −19.53] | <0.05% † |  | 100,000 |
| SHAC in the twin, 20 million twin steps ‡ | 11.36 [9.43, 13.19] | −22.56 [−24.78, −20.45] | 0.1% † |  | 0 |
| *在调好的控制器上学修正量，控制器自己的调参另计* | | | | | |
| iCEM in the twin around the rule ‡ | 32.64 [31.26, 34.02] | −1.28 [−1.77, −0.78] | 0.0% |  | 0 |
| MPPI in the twin around the rule | 32.27 [30.93, 33.62] | −1.64 [−2.15, −1.14] | 0.0% |  | 0 |
| PPO on the rule ‡ | 31.47 [30.15, 32.79] | −2.45 [−3.04, −1.85] | 0.0% |  | 100,000 |
| SAC on the rule ‡ | 30.90 [29.61, 32.19] | −3.02 [−3.57, −2.46] | 0.0% |  | 99,968 |
| Residual TD3 on the rule ‡ | 30.20 [28.95, 31.47] | −3.71 [−4.27, −3.15] | 0.0% |  | 100,000 |

神经网络策略的输入：本表所有学习方法都用同样的 170 个数（`learner_view`）。其中没有气球在自身高度测到的风（`wind`），没有水平风梯度（`column_gradient`），相对站点方向的侧风只有大小，没有方向。规则和规划器读的是完整观测。

- `python -m reproduce.score --env loon-balloon-v2 --row ROW` (`ROW` = `rule`, `rule_over_cap`, `rule_forecast_only`, `station_seeker`, `random`, `idle`, `twin_mpc`, `cem`, `mppi`, `cem_on_rule`, `mppi_on_rule`)
- `python -m reproduce.train --env loon-balloon-v2 --row ROW --out runs/` (`ROW` = `ppo_dr_20m`, `ppo_dr`, `sac`, `td3`, `ppo_recurrent`, `ppo`, `tdmpc2`, `dreamer`, `shac`, `mbpo`, `shac_20m`, `ppo_on_rule`, `sac_on_rule`, `residual`)

</details>

<details><summary><b>火箭着陆</b> (<code>rocket-landing-v1</code>)</summary>

| 方法 | 回报 | 减去 Tuned rule, tuned beyond the ceiling | 有违规的回合 | 用重建状态时的回报 | 训练用的装置步数 |
|---|---|---|---|---|---|
| *参照* | | | | | |
| **Tuned rule, tuned beyond the ceiling** ‡ | **−7.78 [−7.98, −7.60]** |  | 26.3% |  | 0 |
| Rule tuned with more settings than allowed ‡ | −7.88 [−8.08, −7.69] | −0.0997 [−0.1852, −0.0176] | 26.6% † |  | 0 |
| Rule tuned on the twin only, with more settings than allowed ‡ | −8.34 [−8.56, −8.13] | −0.5629 [−0.6977, −0.4344] | 70.6% † |  | 0 |
| Rule tuned on the twin only, tuned beyond the ceiling ‡ | −8.38 [−8.59, −8.18] | −0.6000 [−0.7532, −0.4577] | 87.0% † |  | 0 |
| Tuned rule | −9.23 [−9.51, −8.96] | −1.45 [−1.68, −1.23] | 33.0% † |  | 0 |
| Rule tuned on the twin only | −9.39 [−9.66, −9.12] | −1.61 [−1.82, −1.41] | 43.6% † |  | 0 |
| Do nothing | −29.29 [−29.38, −29.20] | −21.52 [−21.71, −21.31] | 100.0% † |  | 0 |
| Random | −36.15 [−36.39, −35.90] | −28.37 [−28.69, −28.04] | 100.0% † |  | 0 |
| *经典控制* | | | | | |
| MPC on the twin | −8.73 [−8.92, −8.54] | −0.95 [−1.20, −0.70] | 57.5% † |  | 0 |
| *无模型学习* | | | | | |
| PPO | −28.85 [−29.13, −28.61] | −21.07 [−21.40, −20.78] | 100.0% † |  | 99,200 |
| Recurrent PPO | −29.00 [−29.24, −28.79] | −21.22 [−21.52, −20.94] | 100.0% † |  | 99,200 |
| SAC | −29.30 [−30.17, −28.46] | −21.52 [−22.41, −20.66] | 100.0% † |  | 100,000 |
| TD3 | −30.60 [−31.86, −29.57] | −22.83 [−24.11, −21.78] | 100.0% † |  | 100,000 |
| PPO in the randomised twin, 4 million twin steps ‡ | −30.68 [−31.26, −30.12] | −22.91 [−23.51, −22.31] | 100.0% † |  | 0 |
| PPO in the randomised twin, 20 million twin steps ‡ | −31.26 [−31.97, −30.56] | −23.49 [−24.22, −22.76] | 100.0% † |  | 0 |
| *有模型学习* | | | | | |
| SHAC in the twin, 20 million twin steps ‡ | −29.07 [−29.27, −28.89] | −21.29 [−21.55, −21.03] | 100.0% † |  | 0 |
| DreamerV3 (small) ‡ | −29.73 [−30.44, −29.08] | −21.95 [−22.69, −21.28] | 100.0% † |  | 100,000 |
| SHAC in the twin, 4 million twin steps ‡ | −30.57 [−32.00, −28.95] | −22.80 [−24.23, −21.16] | 100.0% † |  | 0 |
| TD-MPC2 ‡ | −32.26 [−34.88, −30.41] | −24.48 [−27.09, −22.62] | 100.0% † |  | 100,000 |
| MBPO | −33.25 [−34.83, −31.95] | −25.47 [−27.08, −24.16] | 100.0% † |  | 100,000 |
| *在调好的控制器上学修正量，控制器自己的调参另计* | | | | | |
| PPO on the rule | −9.18 [−9.45, −8.91] | −1.40 [−1.62, −1.20] | 32.9% † |  | 99,200 |
| SAC on the rule ‡ | −9.19 [−9.47, −8.92] | −1.42 [−1.64, −1.20] | 37.1% † |  | 100,000 |
| Residual TD3 on the rule | −10.54 [−10.87, −10.22] | −2.77 [−3.07, −2.47] | 46.4% † |  | 100,000 |

神经网络策略的输入：探空风只给当前高度的值（`learner_view`）。规则用整条廓线预测后面的下降过程。违规回合：万向节按指令角度计，执行前会裁到限值。

- `python -m reproduce.score --env rocket-landing-v1 --row ROW` (`ROW` = `rule_over_cap`, `rule_cem`, `rule_twin_cem`, `rule_twin_over_cap`, `rule`, `rule_twin`, `idle`, `random`, `twin_mpc`)
- `python -m reproduce.train --env rocket-landing-v1 --row ppo --obs sensors --budget 100000 --out runs/`
- `python -m reproduce.train --env rocket-landing-v1 --row ROW --out runs/` (`ROW` = `ppo_recurrent`, `sac`, `td3`, `ppo_dr`, `ppo_dr_20m`, `shac_20m`, `dreamer`, `shac`, `tdmpc2`, `mbpo`, `ppo_on_rule`, `sac_on_rule`, `residual`)

</details>

<details><summary><b>自适应光学，60 电极整镜</b> (<code>adaptive-optics-v1</code>)</summary>

| 方法 | 回报 | 减去 MPC on the twin | 有违规的回合 | 用重建状态时的回报 | 训练用的装置步数 |
|---|---|---|---|---|---|
| *参照* | | | | | |
| Tuned rule, tuned beyond the ceiling ‡ | −404.7 [−416.3, −393.3] | −27.21 [−28.34, −26.11] | 14.3% † |  | 0 |
| Tuned rule | −412.2 [−424.0, −400.7] | −34.76 [−35.98, −33.59] | 1.8% |  | 0 |
| Leaky integrator | −450.0 [−463.1, −437.3] | −72.57 [−75.01, −70.19] | 23.6% † |  | 0 |
| Do nothing | −4256 [−4408, −4109] | −3878 [−4022, −3740] | 0.0% |  | 0 |
| Random | −103950 [−104523, −103351] | −103572 [−104141, −102975] | 100.0% † |  | 0 |
| *经典控制* | | | | | |
| **MPC on the twin** | **−377.5 [−388.1, −367.0]** |  | 0.0% |  | 0 |
| Fixed Wiener predictor | −387.8 [−398.6, −377.1] | −10.29 [−10.97, −9.61] | 0.0% |  | 0 |
| LQG | −398.1 [−409.2, −387.3] | −20.68 [−21.83, −19.52] | 0.0% |  | 0 |
| *无模型学习* | | | | | |
| PPO in the randomised twin, 20 million twin steps ‡ | −586.7 [−603.3, −570.4] | −209.2 [−216.0, −202.5] | 54.9% † |  | 0 |
| PPO in the randomised twin, 4 million twin steps | −925.2 [−947.9, −903.1] | −547.7 [−562.6, −532.9] | 0.2% |  | 0 |
| Recurrent PPO ‡ | −2211 [−2286, −2137] | −1833 [−1900, −1768] | 0.0% |  | 99,328 |
| PPO ‡ | −2222 [−2308, −2130] | −1844 [−1927, −1756] | 0.2% |  | 99,328 |
| TD3 | −12855 [−14590, −11252] | −12477 [−14212, −10869] | 100.0% † |  | 100,000 |
| SAC | −19375 [−20481, −18325] | −18997 [−20101, −17949] | 100.0% † |  | 100,000 |
| *有模型学习* | | | | | |
| SHAC in the twin, 20 million twin steps ‡ | −450.8 [−463.5, −438.3] | −73.29 [−75.86, −70.74] | 4.6% † |  | 0 |
| SHAC in the twin, 4 million twin steps | −471.1 [−484.9, −457.6] | −93.61 [−97.22, −90.10] | 0.5% |  | 0 |
| TD-MPC2 ‡ | −4337 [−5206, −3734] | −3959 [−4828, −3357] | 98.0% † |  | 100,000 |
| MBPO ‡ | −5648 [−6441, −4923] | −5270 [−6062, −4547] | 100.0% † |  | 100,000 |
| DreamerV3 (small) ‡ | −14731 [−15859, −13570] | −14354 [−15481, −13198] | 100.0% † |  | 100,000 |
| *在调好的控制器上学修正量，控制器自己的调参另计* | | | | | |
| MPPI in the twin around the rule | −408.3 [−419.9, −397.0] | −30.84 [−31.81, −29.89] | 1.9% † |  | 0 |
| iCEM in the twin around the rule | −408.4 [−420.0, −397.1] | −30.93 [−31.89, −30.00] | 1.8% † |  | 0 |
| SHAC in the twin on the rule, 20 million twin steps ‡ | −411.9 [−423.6, −400.5] | −34.45 [−35.60, −33.35] | 1.8% |  | 0 |
| SHAC in the twin on the rule, 4 million twin steps ‡ | −412.0 [−423.7, −400.5] | −34.50 [−35.68, −33.37] | 1.8% |  | 0 |
| Recurrent PPO on the rule | −412.2 [−424.0, −400.7] | −34.76 [−35.98, −33.59] | 1.8% |  | 99,328 |
| PPO on the rule | −412.2 [−424.0, −400.7] | −34.76 [−35.98, −33.59] | 1.8% |  | 99,328 |
| PPO in the randomised twin on the rule, 20 million twin steps ‡ | −412.2 [−424.0, −400.7] | −34.76 [−35.99, −33.59] | 1.8% |  | 0 |
| PPO in the randomised twin on the rule, 4 million twin steps | −412.2 [−424.0, −400.7] | −34.76 [−35.99, −33.59] | 1.8% |  | 0 |
| MBPO on the rule ‡ | −422.0 [−434.1, −410.1] | −44.50 [−47.77, −41.47] | 1.8% |  | 100,000 |
| DreamerV3 (small) on the rule ‡ | −425.4 [−437.7, −413.4] | −47.95 [−52.07, −44.39] | 1.8% † |  | 100,000 |
| SAC on the rule | −429.5 [−441.5, −417.8] | −52.03 [−53.42, −50.67] | 1.8% † |  | 100,000 |
| Residual TD3 on the rule | −434.2 [−447.1, −421.7] | −56.70 [−62.42, −51.84] | 1.9% † |  | 100,000 |

违规回合：电极行程按指令值计，执行前会裁到限值。

- `python -m reproduce.score --env adaptive-optics-v1 --row ROW` (`ROW` = `rule_more_tuning`, `rule`, `integrator`, `idle`, `random`, `twin_mpc`, `wiener`, `lqg`, `mppi_on_rule`, `cem_on_rule`)
- `python -m reproduce.train --env adaptive-optics-v1 --row ROW --out runs/` (`ROW` = `ppo_dr_20m`, `ppo_dr`, `ppo_recurrent`, `ppo`, `td3`, `sac`, `shac_20m`, `shac`, `tdmpc2`, `mbpo`, `dreamer`, `shac_on_rule_20m`, `shac_on_rule`, `ppo_recurrent_on_rule`, `ppo_on_rule`, `ppo_dr_on_rule_20m`, `ppo_dr_on_rule`, `mbpo_on_rule`, `dreamer_on_rule`, `sac_on_rule`, `residual`)

</details>

<details><summary><b>托卡马克形状控制</b> (<code>tokamak-v2</code>)</summary>

| 方法 | 回报 | 减去 MPC on the twin | 有违规的回合 | 用重建状态时的回报 | 训练用的装置步数 |
|---|---|---|---|---|---|
| *参照* | | | | | |
| Tuned rule, tuned beyond the ceiling ‡ | −1161 [−1169, −1153] | −604.7 [−612.3, −597.0] | 0.0% |  | 0 |
| Tuned rule | −1343 [−1355, −1331] | −786.8 [−798.2, −775.3] | 0.0% |  | 0 |
| Do nothing | −37506 [−37712, −37298] | −36950 [−37158, −36740] | 91.4% † |  | 0 |
| Random | −40766 [−40963, −40610] | −40210 [−40406, −40055] | 100.0% † |  | 0 |
| *经典控制* | | | | | |
| **MPC on the twin** ‡ | **−556.1 [−559.6, −552.8]** |  | 0.0% |  | 0 |
| LQG ‡ | −559.9 [−563.5, −556.4] | −3.80 [−4.38, −3.21] | 0.0% |  | 0 |
| *无模型学习* | | | | | |
| PPO in the randomised twin, 4 million twin steps | −29756 [−34047, −25604] | −29200 [−33490, −25046] | 100.0% † |  | 0 |
| PPO in the randomised twin, 20 million twin steps | −31709 [−36035, −27471] | −31153 [−35481, −26914] | 100.0% † |  | 0 |
| SAC ‡ | −37242 [−38124, −36057] | −36686 [−37569, −35501] | 100.0% † |  | 100,000 |
| TD3 ‡ | −38822 [−39000, −38649] | −38266 [−38445, −38092] | 100.0% † |  | 100,000 |
| Recurrent PPO ‡ | −39070 [−40028, −38105] | −38514 [−39473, −37550] | 99.5% † |  | 100,000 |
| PPO ‡ | −39828 [−41309, −38238] | −39272 [−40752, −37682] | 100.0% † |  | 81,920 |
| *有模型学习* | | | | | |
| TD-MPC2 ‡ | −31116 [−33007, −29016] | −30560 [−32453, −28460] | 100.0% † |  | 100,000 |
| SHAC in the twin, 4 million twin steps ‡ | −32340 [−37452, −26959] | −31784 [−36892, −26401] | 98.6% † |  | 0 |
| MBPO | −39958 [−40060, −39883] | −39402 [−39505, −39327] | 100.0% † |  | 100,000 |
| DreamerV3 (small) ‡ | −40673 [−43580, −38208] | −40117 [−43024, −37651] | 100.0% † |  | 100,000 |
| *在物理信息网络里训练或规划，在装置上评分* | | | | | |
| PPO in the twin | −18232 [−19772, −16612] | −17676 [−19218, −16055] | 78.5% † |  | 0 |
| PPO in a physics-informed network | −34271 [−35164, −33377] | −33715 [−34609, −32819] | 73.8% † |  | 0 |
| *在调好的控制器上学修正量，控制器自己的调参另计* | | | | | |
| Recurrent PPO on LQG ‡ | −557.3 [−560.8, −553.8] | −1.16 [−1.95, −0.34] | 0.0% |  | 99,840 |
| PPO on the rule ‡ | −1345 [−1357, −1333] | −788.6 [−800.2, −777.0] | 1.7% † |  | 100,000 |
| Residual TD3 on the rule ‡ | −1358 [−1398, −1323] | −802.1 [−841.3, −766.2] | 14.7% † |  | 100,000 |
| SAC on the rule ‡ | −1864 [−2943, −1336] | −1308 [−2387, −780] | 14.4% † |  | 100,000 |

训练设置 `price` 的含义：每一步每违反一项限制，扣一次 `price`。丢掉等离子体只扣一次 `price`，不会乘上剩余步数的扣分。

- `python -m reproduce.score --env tokamak-v2 --row ROW` (`ROW` = `rule_over_cap`, `rule`, `idle`, `random`, `twin_mpc`, `lqg`)
- `python -m reproduce.train --env tokamak-v2 --row ROW --out runs/` (`ROW` = `ppo_dr`, `ppo_dr_20m`, `sac`, `td3`, `ppo_recurrent`, `ppo`, `tdmpc2`, `shac`, `mbpo`, `dreamer`, `ppo_in_twin`, `ppo_in_pinn`, `ppo_recurrent_on_lqg`, `ppo_on_rule`, `residual`, `sac_on_rule`)

</details>
<!-- leaderboard:end -->

方括号里是 95% 区间，由 10 个训练种子和同一批评测回合重抽样得到；**粗体**：并列第一；†：违规的回合比违规最少的那版规则还多，不能排第一；`cem` 就是 iCEM，执行最后一轮里最好那个候选的第一个动作；MPPI 执行各候选加权平均后的第一个动作；‡：该方法或它所依托的控制器，调参超过了上限。
规则、最差回合、调参代价、火箭的两次长训练，以及没有跑的行和原因，见 [leaderboard/README.md](leaderboard/README.md)。
那里的 “Seeds that finish fewer than half of the episodes” 一列是多数回合没完成任务的种子；光学和气球没有任务完成标志，这一列写“—”。
[reproduce/](reproduce/README.zh.md) 是训练正式成绩用的代码：可以重训某一行、在开发集上评分，或重新搜索超参数。

## 接入自己的环境和算法

在仓库根目录运行以下例子。前两个例子分别登记并检查新环境和新算法。

```bash
python examples/own_environment.py
python examples/own_algorithm.py
python examples/own_planner.py             # 从估计的状态出发，在孪生里规划
python examples/estimates_only.py          # 只用状态估计训练，不看原始读数
```

[环境](docs/adding_an_environment.md) · [算法](docs/adding_an_algorithm.md) · [状态估计器](docs/state_reconstruction.md#attaching-an-estimator-to-an-environment) · [接口](docs/api.md)

## 测试

```bash
python -m pip install -e ".[test]" && python -m pytest
```

加上 `RUN_SLOW=1`，还会跑训练或编译较久的测试。

## 许可与引用

[Physical Gym 学术与研究许可协议 1.0](LICENSE.zh.md)（以[英文版](LICENSE)为准）。数据的来源和条款见 [DATA_LICENSES.md](DATA_LICENSES.md)；第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)；引用见 [CITATION.cff](CITATION.cff)。
