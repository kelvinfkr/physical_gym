# Physical Gym

用 JAX 写的物理强化学习环境，整个训练循环都在显卡上跑。控制器只看得到传感器读数；每个主要环境另带一个有误差的孪生模型，可以拿来估计状态、做规划或训练。 [English](README.md)

**谁可以用。** 源码公开，仅限学校和研究机构的非商业使用（科研和教学）。公司，以及不在此范围内的人，要先取得书面许可，请在仓库里提 issue。0.1.1 及以前的版本按 MIT 许可发布，继续适用 MIT。见[许可](#许可与引用)。

```
          动作
   ┌──────────────────────────────────────────────┐
   ▼                                              │
  装置 ──► 仪表 ──► 状态重建 ──► 策略 ────────────┘
 计分、计步  有噪声、  机理孪生同化读数
            延迟、缺测
```

- **装置和孪生**：策略在装置上计分，装置步数要计数。孪生可以随便用，它的误差都列了出来。教学水箱、CartPole、Pendulum 也有孪生；Acrobot 和两个 MountainCar 没有。
- **学习算法**：PPO、SAC、TD3 在装置上学；MBPO、PETS、TD-MPC2、DreamerV3 用装置数据学一个模型；SHAC 对孪生求梯度；iCEM、MPPI 在孪生里规划。
- **观测**：`obs="sensors"` 是原始读数；`obs="belief"` 再加上滤波器重建的状态和不确定度；`obs="full"` 是真实状态，只作参照，不参与排名。经典练习环境和 Gymnasium 一样，直接给全部状态。
- **速度**：`reset`、`step` 是纯函数，环境和学习算法编译成一个程序。没有显卡也能用 CPU 跑。
- **验证**：每个物理环境有一张验证卡，写明和什么比过、误差多少、哪些检查没通过。教学水箱没有做过验证；经典练习环境和 Gymnasium 对过数。

> **现状：早期版本。** 物理环境逐个上线，每个都附验证卡和基线，已上线的见[环境表](#环境)。另有一个教学用的水箱环境和五个经典练习环境。

## 0.2.0 的已知问题

发布后的复查发现了下面这些错误，0.3.0 会改正。**用受影响的方法跑过的结果，到时应当重跑。** 除表中另有说明的以外，错在训练代码里，所以 `pg.learn` 接受的环境都受影响：
自适应光学的两个任务、水箱和倒立摆。更小的问题会列在 0.3.0 的更新说明里。

| 受影响的部分 | 错在哪里 |
|---|---|
| `"ppo"`、`"ppo_twin"`、`train_ppo`；`"ppo_recurrent"` 设了 `action_bound="tanh"` 时 | 动作连续时，熵奖励是在动作压进取值范围之前算的，会把动作推向上下限。默认设置就受影响，本页和[自适应光学页](docs/envs/adaptive_optics.md#baselines)上的 PPO 结果也在内 |
| `"sac"`，`n_step` 大于 1 时 | 训练目标里少了一部分熵项。默认值 1 不受影响 |
| `"mbpo"` | 一开始用了还没拟合过的模型产生的数据。`num_envs` 大于 1 时，每个装置步对应的学习量比设定的少。动作接近上下限时，熵项可能没有梯度 |
| `"td3"` | 策略的第一次更新可能早一次 |
| `"sac"`、`"td3"`，回放缓存很小时 | 到时限结束的回合，最后一个观测可能被换成别的回合的 |
| `"shac"` | 因梯度异常而跳过的更新，仍会让策略稍有变动 |
| `"ppo"`、`"sac"`、`"td3"`、`"mbpo"`、`"shac"` | 并行环境少、训练又长时，观测的归一化可能不再更新 |
| `"tdmpc2"` | `utd` 为小数时，每轮都取整，更新次数不对。多数奖励很小、少数很大时，大的那些分不出高低。热身回合都比规划步长短时，训练片段会跨回合 |
| `"dreamer"` | 两段训练片段重叠时，同一个种子可能跑出不同结果。`action_repeat` 大于 1 时，热身比设定的长 |
| `"pets"` | 每一轮拟合模型都漏掉一部分数据。预算只够一次试验时，返回的模型从未拟合过 |
| `"dreamer"`、`"tdmpc2"`、`"pets"` | 存档点的个数会改变训练长度 |
| 自适应光学的 `"cem"` 和 `"mppi"` | 每个回合的前 14 帧，估计器交给规划器的状态是错的。`rule`、`lqg`、`twin_mpc` 和 `obs="belief"` 不受影响 |
| 自适应光学说明页 | 状态估计器那张表是用 `rule_more_tuning` 测的，页面误写成 `rule`，先验也不是估计器自己的那一个；按页面所写的条件重测，误差是 96 和 101 纳米，不是 100 和 105（60 个电极） |
| `pg.assim` 的状态估计器 | `EnKF(taper=...)`：对某个变量关掉的传感器仍可能改动它。`EKF`、`Variational`：准确已知的量会带上很小的不确定度 |
| `python -m physical_gym.assim.blind`、`assert_blind_choice` | 调参脚本如果在检查开始前就导入了 `make`，会漏查 |
| `asymmetric=True` 与 `on=` 或 `stack=` 同时使用 | 价值网络能读到装置的隐藏状态。默认关闭 |
| `pg.evaluate` | 默认种子是 0，和 `pg.learn` 相同，请另给一个，例如 `seed=1000`。传入孪生的名字会照样打分而不提醒；环境外面的包装器会被忽略 |
| 本页的循环示例 | 只有 `truncated` 为真且 `terminated` 为假时，才用 `info["final_obs"]` 估计后续回报 |
| 水箱的两张表 | 训练种子里的 1 也用来调过规则。水箱说明页上写着 100,000 步和 1,000,000 步的 PPO，实际是 98,304 步和 999,424 步 |

## 安装

```bash
git clone https://github.com/kelvinfkr/physical_gym && cd physical_gym
pip install -e .            # 需要 jax、numpy 和 scipy（NumPy 适配器另需 gymnasium）；用 NVIDIA 显卡再装 pip install "jax[cuda12]"
```

## 无模型：在装置上学

```python
import physical_gym as pg

policy, log = pg.learn("toy-tank-v1", algo="ppo", steps=500_000)
print(pg.evaluate("toy-tank-v1", policy, episodes=256)["return_mean"], log["plant_steps"])
```

## 有模型：在孪生里学，不用装置步数

```python
import physical_gym as pg

print(pg.mismatch("toy-tank-v1"))                                    # 孪生错在哪里
policy, log = pg.learn("toy-tank-v1", algo="shac", steps=1_000_000)  # 梯度穿过孪生的物理方程
print(pg.evaluate("toy-tank-v1", policy, episodes=256)["return_mean"], log["plant_steps"])   # 装置步数为 0
```

`python examples/model_free.py` 和 `python examples/model_based.py` 会把它们和基线放在一起比。下表用同一组 256 个装置回合，学出来的策略各有 5 个训练种子，写均值（范围）：

| 策略 | 用模型 | 学习用的装置步数 | 回报 | 最差 5% | 溢流回合 |
|---|---|---|---|---|---|
| 随机 | 不用 | 0 | −37.3 | −50.4 | 56% |
| 调过的规则 | 不用 | 在装置上调参，至多 360 万步 | −7.6 | −48.4 | 17% |
| 孪生 MPC | 孪生 | 0 | −8.5 | −49.9 | 20% |
| PPO | 不用 | 499,712 | −9.8 (−13.0 到 −7.8) | −49.6 (−50.0 到 −48.8) | 24% (19% 到 29%) |
| SHAC | 孪生 | **0**（孪生里 999,424 步） | −7.4 (−7.5 到 −7.4) | −49.1 (−49.2 到 −49.0) | 17% (17% 到 18%) |

这是**玩具问题上的演示**，不是正式成绩（`python scripts/measure_readme_table.py`）。学出来的策略评估时不带探索噪声。表是用 0.1.1 测的；用 0.2.0 再跑一次，PPO 是 −9.7，SHAC 是 −7.4（训练不能精确复现到最后一位）。SHAC 没用装置步数就追平了调过的规则；PPO 各种子差别较大，需要更多步数。孪生 MPC 在孪生的回合上胜过规则（−4.9 对 −5.7），
在装置上没有，因为装置的阀门特性和它规划时用的不同。
好的策略也会溢流，因为进水偏大时可能超过阀门的排水能力。每个脚本在 CPU 上大约跑一分钟。

## 自己写循环

接口与 Gymnasium 同名同义（包装器相同；`step` 返回 Gymnasium 的五个返回值，另加放在第二位的 `state`），但写成纯函数：随机数 key、状态、参数都是入参，所以 `jit`、`vmap`、`scan`、`grad` 直接能用。

```python
import jax, physical_gym as pg

envs, params = pg.make_vec("toy-tank-v1", num_envs=4096)      # batched, resets itself
obs, state = envs.reset(jax.random.PRNGKey(0), params)
step = jax.jit(envs.step)
for t in range(100):
    k1, k2 = jax.random.split(jax.random.PRNGKey(t))
    action = envs.sample_action(k1, params)
    obs, state, reward, terminated, truncated, info = step(k2, state, action, params)
    # where an episode ended, obs is already the first one of the next; info["final_obs"] is the last one: bootstrap from it
```

## 用模型做规划

```python
import jax, jax.numpy as jnp, physical_gym as pg

env, params = pg.make("Pendulum-v1")                      # the plant
model, mparams = pg.make("Pendulum-v1", role="twin")      # wrong mass, wrong length
obs, _ = env.reset(jax.random.PRNGKey(0), params)

state = pg.model_state(model, obs, mparams)               # what the observation says about the state
actions = jnp.zeros((20, 1))
value_and_grad = jax.jit(lambda a: pg.rollout_value_and_grad(model, state, a, mparams))
for _ in range(100):                                       # gradient ascent through the physics
    value, grad = value_and_grad(actions)
    actions = jnp.clip(actions + 0.05 * grad, -2, 2)
```

`python examples/planning.py` 用 CEM、iCEM、MPPI 在同一个有误差的孪生里规划，控制倒立摆（64 个回合，不学习，一个种子）：

| 策略 | 回报 | 最差 5% |
|---|---|---|
| 随机 | −1269.7 | −1759.2 |
| CEM | −196.0 | −421.2 |
| iCEM | −162.2 | −332.7 |
| MPPI | −191.0 | −403.4 |

接口细节和怎么写新环境见 [docs/api.md](docs/api.md)（英文）。

## 环境

![湍流波前、变形镜加上的波前、剩余波前、恒星的像](docs/media/adaptive_optics.gif)

*`adaptive-optics-v1` 的一个仿真回合：前 160 毫秒镜面保持平直，之后由基线规则闭环。*

| 环境 | 状态 | 说明页 |
|---|---|---|
| `adaptive-optics-v1`、`adaptive-optics-modal14-v1`：用变形镜压平湍流波前，每秒 500 次 | 可用；仿真器与 HCIPy 比对过，孪生与天上实测的斜率比对过 | [adaptive_optics](docs/envs/adaptive_optics.md) |
| `toy-tank-v1` | 可用，仅供教学，未做物理验证 | [toy_tank](docs/envs/toy_tank.md) |
| `CartPole-v1`、`Pendulum-v1`、`Acrobot-v1`、`MountainCar-v0`、`MountainCarContinuous-v0` | 可用，练习用；常数与 Gymnasium 同名任务相同，前两个带孪生 | [api](docs/api.md) |
| `loon-balloon` | 准备中 | |
| `rocket-landing` | 准备中 | |
| `battery-fastcharge` | 准备中 | |
| `tokamak` | 准备中 | |

想加新环境，见 [docs/adding_an_environment.md](docs/adding_an_environment.md)（英文）。

## 算法

| 类别 | 算法 | 用什么模型 | 用法 |
|---|---|---|---|
| 参照 | 随机 | 不用 | `pg.baselines(env)["random"]` |
| 参照 | 规则，在装置上调 | 不用 | `pg.baselines(env)["rule"]` |
| 参照 | 规则，只在孪生上调 | 孪生 | 开发中 |
| 参照 | 什么都不做 | 不用 | 开发中 |
| 经典控制 | 带状态滤波的孪生 MPC | 孪生 | `pg.baselines(env)["twin_mpc"]`, `pg.twin_mpc(twin)` |
| 经典控制 | iCEM、MPPI | 孪生 | `pg.learn(env, "cem")`（实际是 iCEM）、`"mppi"`，不用训练；状态可见时也可用 `pg.shooting_mpc(twin, config)`，另有普通 CEM |
| 经典控制 | LQG，目前只有自适应光学 | 孪生 | `pg.baselines("adaptive-optics-v1")["lqg"]` |
| 经典控制 | iLQR、梯度 MPC、系统辨识后的 MPC | 孪生 | 开发中 |
| 无模型强化学习 | PPO，前馈或循环网络 | 不用 | `pg.learn(env, "ppo", steps=...)`, `"ppo_recurrent"` |
| 无模型强化学习 | SAC、TD3 | 不用 | `pg.learn(env, "sac", steps=...)`, `"td3"` |
| 残差强化学习 | 本表任一学习算法，在现成控制器上学一个修正量 | 同该算法 | `pg.learn(env, "td3", on="rule", scale=0.2, steps=...)` |
| 无模型强化学习 | 在参数随机化的孪生里训练 PPO | 孪生 | `pg.learn(env, "ppo_twin", steps=...)` |
| 无模型强化学习 | DQN / PQN | 不用 | 开发中 |
| 有模型强化学习 | SHAC：对孪生求梯度 | 孪生 | `pg.learn(env, "shac", steps=...)` |
| 有模型强化学习 | MBPO、PETS、TD-MPC2、DreamerV3 | 从数据学 | `pg.learn(env, "mbpo", steps=...)`, `"pets"`, `"tdmpc2"`, `"dreamer"` |
| 有模型强化学习 | 孪生加残差网络；物理约束代理模型 | 孪生加学习 | 开发中 |
| 参照（看得到真实状态），不参与排名 | 知道真实状态和参数的 MPC | 装置本身 | 开发中 |

端到端训练速度还没有测。

## 观测

| `obs` | 策略看到什么 | 状态 |
|---|---|---|
| `sensors`（默认） | 仪表读数，带噪声、延迟和缺测 | 可用 |
| `belief` | 读数，加上孪生从读数重建的状态和不确定度 | 可用 |
| `full` | 仿真真实状态；参照（看得到真实状态），不参与排名 | 可用 |

用法 `pg.make(name, obs="belief")`。原理、怎么接自己的估计器、怎么检查信息泄漏，见
[docs/state_reconstruction.md](docs/state_reconstruction.md)（英文）。

## 成绩表

“not run”表示还没有跑。

<!-- leaderboard words: Method = 方法; Return = 回报; Minus = 减去; Return on the reconstructed state = 用重建状态时的回报; Plant steps: training = 训练用的装置步数; not run = 未跑; added = 补于 -->
<!-- leaderboard:begin -->
*No official results yet.*
<!-- leaderboard:end -->

**正式评测在 2026 年 12 月 23 日进行**，成绩随下一版公布。在此之前，这里只有不用学习的控制器有数，来自 512 个开发回合，**不是正式成绩**。

| `adaptive-optics-v1` | 回报（开发集，非正式） | 减去 `rule`，同一批回合 | 调参用的装置步数 |
|---|---|---|---|
| `twin_mpc`：孪生里的预测控制 | −376.2 [−387.5, −365.7] | +34.0 [+32.9, +35.1] | 0 |
| `lqg`：卡尔曼滤波加预测，设置在孪生上选 | −396.9 [−408.5, −386.1] | +13.3 [+11.9, +14.7] | 0 |
| `rule`：最小方差控制 | −410.2 [−422.4, −398.8] |  | 4,608,000 |
| PPO、循环 PPO、SAC、TD3、SHAC、MBPO、iCEM、MPPI | 正式评测进行中 | | |
| TD-MPC2, DreamerV3, PETS | 未跑 | | |

方括号里是按回合计算的 95% 区间。14 个镜面模态的小环境上有一份 PPO 的开发成绩：[没有追上规则](docs/envs/adaptive_optics.md#baselines)（英文）。评测规则见 [leaderboard/README.md](leaderboard/README.md)（英文）。

## 测试

```bash
pip install -e ".[test]" && pytest
```

已知偏差：`Pendulum-v1` 与 Gymnasium 1.4.0 做 64 位整段轨迹对照，在 CPU 上状态最多差 1.2e-9，奖励最多差 4.3e-9，来自 200 步的舍入累积；单步结果只差舍入误差。这个任务的测试限值是 1e-7（CartPole 和 Acrobot 是 1e-9），与 0.1.0 相同，测试通过。

## 许可与引用

[Physical Gym 学术与研究许可协议 1.0](LICENSE.zh.md)（以[英文版](LICENSE)为准）。数据的来源和条款见 [DATA_LICENSES.md](DATA_LICENSES.md)；第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)；引用见 [CITATION.cff](CITATION.cff)。
