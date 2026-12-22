# physical_gym_gallery

**纯 JAX 写的物理环境，有模型和无模型强化学习都能直接上手。** [English](README.md)

真实装置里，每走一步都很贵，状态藏在仪表后面，而工程师手里已经有一个“差不多对”的模型。这个仓库保留了这个结构：

```
          动作
   ┌──────────────────────────────────────────────┐
   ▼                                              │
  装置 ──► 仪表 ──► 状态重建 ──► 策略 ────────────┘
 计分、计步  有噪声、  机理孪生同化读数
            延迟、缺测
```

- **每个环境都是一对**：计分用的*装置*，和误差已登记、可以随便用的*孪生*。
- **第一行代码就能选有模型或无模型**：PPO 在装置上学；SHAC 对孪生求梯度；CEM、iCEM、MPPI 在孪生里规划。
- **状态不会直接给你**：`obs="sensors"` 是原始读数，`obs="belief"` 再加上滤波器重建的状态和不确定度，`obs="full"` 是真值，只作上界参照。
- **全程在加速卡上跑**：`reset`、`step` 是纯函数，整段训练是一次 `jit`。没有显卡用 CPU 也能跑。
- **物理可以核对**：每个环境有一张验证卡，写明和什么比过、误差多少、哪些没通过。

> **现状：早期版本。** 物理环境逐个上线，每个都附验证卡和基线，已上线的见[环境表](#环境)。另有一个教学用的水箱环境和五个经典练习环境。

<!-- website: link goes here once the page is online -->

## 安装

```bash
git clone https://github.com/kelvinfkr/physical_gym_gallery && cd physical_gym_gallery
pip install -e .            # 只需要 jax 和 numpy（NumPy 适配器另需 gymnasium）；用 NVIDIA 显卡再装 pip install "jax[cuda12]"
```

## 无模型：在装置上学

```python
import physical_gym_gallery as pgg

policy, log = pgg.learn("toy-tank-v1", algo="ppo", steps=500_000)
print(pgg.evaluate("toy-tank-v1", policy, episodes=256)["return_mean"], log["plant_steps"])
```

## 有模型：在孪生里学，不用装置步数

```python
import physical_gym_gallery as pgg

print(pgg.mismatch("toy-tank-v1"))                                    # 孪生错在哪里
policy, log = pgg.learn("toy-tank-v1", algo="shac", steps=1_000_000)  # 梯度穿过孪生的物理方程
print(pgg.evaluate("toy-tank-v1", policy, episodes=256)["return_mean"], log["plant_steps"])   # 装置步数为 0
```

`python examples/model_free.py` 和 `python examples/model_based.py` 会把它们和基线放在一起比。下表用同一组 256 个装置回合，学出来的策略各有 5 个训练种子，写均值（范围）：

| 策略 | 用模型 | 学习用的装置步数 | 回报 | 最差 5% | 溢流回合 |
|---|---|---|---|---|---|
| 随机 | 不用 | 0 | −37.3 | −50.4 | 56% |
| 调过的规则 | 不用 | 在装置上调参，至多 360 万步 | −7.6 | −48.4 | 17% |
| 孪生 MPC | 孪生 | 0 | −8.5 | −49.9 | 20% |
| PPO | 不用 | 499,712 | −9.8 (−13.0 到 −7.8) | −49.6 (−50.0 到 −48.8) | 24% (19% 到 29%) |
| SHAC | 孪生 | **0**（孪生里 999,424 步） | −7.4 (−7.5 到 −7.4) | −49.1 (−49.2 到 −49.0) | 17% (17% 到 18%) |

这是**玩具问题上的演示**，不是正式成绩（`python scripts/measure_readme_table.py`）。学出来的策略评估时不带探索噪声。SHAC 没用装置步数就追平了调过的规则；PPO 各种子差别较大，需要更多步数。孪生 MPC 在孪生的回合上胜过规则（−4.9 对 −5.7），
在装置上没有，因为装置的阀门特性和它规划时用的不同。
好的策略也会溢流，因为进水偏大时可能超过阀门的排水能力。每个脚本在 CPU 上大约跑一分钟。

## 自己写循环

接口与 Gymnasium 同名同义（五个返回值、包装器），但写成纯函数：随机数 key、状态、参数都是入参，所以 `jit`、`vmap`、`scan`、`grad` 直接能用。

```python
import jax, physical_gym_gallery as pgg

envs, params = pgg.make_vec("toy-tank-v1", num_envs=4096)      # batched, resets itself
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
import jax, jax.numpy as jnp, physical_gym_gallery as pgg

env, params = pgg.make("Pendulum-v1")                      # the plant
model, mparams = pgg.make("Pendulum-v1", role="twin")      # wrong mass, wrong length
obs, _ = env.reset(jax.random.PRNGKey(0), params)

state = pgg.model_state(model, obs, mparams)               # what the observation says about the state
actions = jnp.zeros((20, 1))
value_and_grad = jax.jit(lambda a: pgg.rollout_value_and_grad(model, state, a, mparams))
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

| 环境 | 状态 | 说明页 |
|---|---|---|
| `toy-tank-v1` | 可用，仅供教学，未做物理验证 | [toy_tank](docs/envs/toy_tank.md) |
| `loon-balloon-v0`：平流层气球靠选风层驻留 | 即将上线 | |
| `rocket-landing-v0`：火箭一级降落在晃动的甲板上 | 即将上线 | |
| `adaptive-optics-v1`：用变形镜压平湍流波前 | 即将上线 | |
| `battery-fastcharge-v1`：锂电池快充，不析锂 | 即将上线 | |
| `tokamak-v2`：控制聚变等离子体的形状和位置 | 即将上线 | |
| `CartPole-v1`、`Pendulum-v1`、`Acrobot-v1`、`MountainCar-v0`、`MountainCarContinuous-v0` | 可用，练习用；常数与 Gymnasium 同名任务相同，前两个带孪生 | [api](docs/api.md) |

想加新环境，见 [docs/adding_an_environment.md](docs/adding_an_environment.md)（英文）。

## 算法

| 类别 | 算法 | 用什么模型 | 用法 |
|---|---|---|---|
| 参照 | 随机 | 不用 | `pgg.baselines(env)["random"]` |
| 参照 | 规则，在装置上调 | 不用 | `pgg.baselines(env)["rule"]` |
| 参照 | 什么都不做 | 不用 | 开发中 |
| 经典控制 | 带状态滤波的孪生 MPC | 孪生 | `pgg.baselines(env)["twin_mpc"]`, `pgg.twin_mpc(twin)` |
| 经典控制 | CEM、iCEM、MPPI | 孪生 | 状态可见：`pgg.shooting_mpc(twin, config)`；状态隐藏：`python -m physical_gym_gallery.mbrl.train --algo mpc` |
| 经典控制 | LQR / LQG、iLQR、梯度 MPC、系统辨识后的 MPC | 孪生 | 开发中 |
| 无模型强化学习 | PPO，前馈或循环网络 | 不用 | `pgg.learn(env, "ppo", steps=...)` |
| 无模型强化学习 | SAC、TD3、DQN / PQN、残差强化学习、孪生里做域随机化 | 不用 / 孪生 | 开发中 |
| 有模型强化学习 | SHAC：对孪生求梯度 | 孪生 | `pgg.learn(env, "shac", steps=...)` |
| 有模型强化学习 | MBPO、PETS、TD-MPC2、DreamerV3 | 从数据学 | 开发中 |
| 有模型强化学习 | 孪生加残差网络；物理约束代理模型 | 孪生加学习 | 开发中 |
| 上限，不参与排名 | 知道真实状态和参数的 MPC | 装置本身 | 开发中 |

端到端训练速度还没有测。

## 观测

| `obs` | 策略看到什么 | 状态 |
|---|---|---|
| `sensors`（默认） | 仪表读数，带噪声、延迟和缺测 | 可用 |
| `belief` | 读数，加上孪生从读数重建的状态和不确定度 | 可用 |
| `full` | 仿真真实状态，只作上界参照 | 可用 |

用法 `pgg.make(name, obs="belief")`。原理、怎么接自己的估计器、怎么检查信息泄漏，见
[docs/state_reconstruction.md](docs/state_reconstruction.md)（英文）。

## 成绩表

“not run”表示还没有跑。

<!-- leaderboard:begin -->
| Environment | random | tuned rule | MPC on the twin | PPO | SAC | SHAC | MBPO | TD-MPC2 | DreamerV3 | knows the true state (not ranked) |
|---|---|---|---|---|---|---|---|---|---|---|
| `battery-fastcharge-v1` | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| `loon-balloon-v0` | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| `rocket-landing-v0` | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| `adaptive-optics-v1` | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
| `tokamak-v2` | not run | not run | not run | not run | not run | not run | not run | not run | not run | not run |
<!-- leaderboard:end -->

还没有正式成绩，评测程序随第一批成绩一起公开。规则见 [leaderboard/README.md](leaderboard/README.md)（英文）。

## 许可与引用

代码 [MIT](LICENSE)；数据见 [DATA_LICENSES.md](DATA_LICENSES.md)；第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)；引用见 [CITATION.cff](CITATION.cff)。
