# physical_gym_gallery

**纯 JAX 写的物理环境，有模型和无模型强化学习都能直接上手。** [English](README.md)

真实装置里，每走一步都很贵，状态藏在仪表后面，而工程师手里已经有一个“差不多对”的模型。这个仓库保留了这个结构：

```
          动作
   ┌──────────────────────────────────────────────┐
   ▼                                              │
  装置 ──► 仪表 ──► 状态重建 ──► 策略 ────────────┘
 计分、计步  有噪声、  机理孪生同化读数
            延迟、缺测  （下一步上线）
```

- **每个环境都是一对**：计分用的*装置*，和误差已登记、可以随便用的*孪生*。
- **第一行代码就能选有模型或无模型**：PPO 在装置上学；SHAC 对孪生求梯度；MPC 在孪生里规划。
- **全程在加速卡上跑**：`reset`、`step` 是纯函数，整段训练是一次 `jit`。没有显卡用 CPU 也能跑。
- **物理可以核对**：每个环境有一张验证卡，写明和什么比过、误差多少、哪些没通过。

> **现状：第一次发布，只有框架。** 目前只有一个教学用的水箱环境。下面五个物理环境正在移植，到一个加一个，都会附验证卡和基线。

## 安装

```bash
git clone https://github.com/kelvinfkr/physical_gym_gallery && cd physical_gym_gallery
pip install -e .            # 只需要 jax 和 numpy；用 NVIDIA 显卡再装 pip install "jax[cuda12]"
```

## 无模型：在装置上学

```python
import physical_gym_gallery as pgg

policy, log = pgg.learn("toy-tank-v0", algo="ppo", steps=500_000)
print(pgg.evaluate("toy-tank-v0", policy, episodes=256)["return_mean"], log["plant_steps"])
```

## 有模型：在孪生里学，不用装置步数

```python
import physical_gym_gallery as pgg

print(pgg.mismatch("toy-tank-v0"))                                    # 孪生错在哪里
policy, log = pgg.learn("toy-tank-v0", algo="shac", steps=1_000_000)  # 梯度穿过孪生的物理方程
print(pgg.evaluate("toy-tank-v0", policy, episodes=256)["return_mean"], log["plant_steps"])   # 装置步数为 0
```

`python examples/model_free.py` 和 `python examples/model_based.py` 会把它们和基线放在同一组 256 个装置回合上比：

| 策略 | 用模型 | 学习用的装置步数 | 回报 | 最差 5% | 溢流回合 |
|---|---|---|---|---|---|
| 随机 | 不用 | 0 | −37.3 | −50.4 | 56% |
| 调过的规则 | 不用 | 在装置上调参，至多 360 万步 | −7.6 | −48.4 | 17% |
| 孪生 MPC | 孪生 | 0 | −9.8 | −50.1 | 24% |
| PPO | 不用 | 499,712 | −9.6 | −49.1 | 21% |
| SHAC | 孪生 | **0**（孪生里 999,424 步） | −7.6 | −49.6 | 18% |

这是**玩具问题上一个训练种子的演示**，不是正式成绩。SHAC 没用装置步数就追平了调过的规则，PPO 和孪生 MPC 在这里没追上。
好的策略也会溢流，因为进水偏大时可能超过阀门的排水能力。每个脚本在 CPU 上大约跑一分钟。

完整接口见 [docs/api.md](docs/api.md)（英文）。与 Gymnasium 同名同义的接口（`terminated` / `truncated`、空间、包装器）下一步上线。

## 环境

| 环境 | 状态 | 说明页 |
|---|---|---|
| `toy-tank-v0` | 可用，仅供教学，未做物理验证 | [toy_tank](docs/envs/toy_tank.md) |
| `battery-fastcharge-v0`：锂电池快充，不析锂 | 即将上线 | |
| `loon-balloon-v0`：平流层气球靠选风层驻留 | 即将上线 | |
| `rocket-landing-v0`：火箭一级降落在晃动的甲板上 | 即将上线 | |
| `adaptive-optics-v0`：用变形镜压平湍流波前 | 即将上线 | |
| `tokamak-shape-v0`：控制聚变等离子体的形状和位置 | 即将上线 | |
| CartPole、Pendulum 等练习环境 | 即将上线 | |

想加新环境，见 [docs/adding_an_environment.md](docs/adding_an_environment.md)（英文）。

## 算法

| 算法 | 用不用模型 | 状态 | 单张 L40S 端到端每秒步数 |
|---|---|---|---|
| PPO（前馈或循环网络） | 不用 | 可用 | not measured |
| SHAC：对孪生求梯度 | 用孪生 | 可用 | not measured |
| 孪生 MPC：粒子滤波加交叉熵规划 | 用孪生，不学习 | 可用 | not measured |
| MBPO | 从数据学模型 | 开发中 | not measured |
| CEM / MPPI、PETS、TD-MPC2、DreamerV3 | 从数据学模型 | 开发中 | not measured |

## 观测

| `obs_level` | 策略看到什么 | 状态 |
|---|---|---|
| `sensors`（默认） | 仪表读数，带噪声、延迟和缺测 | 可用 |
| `belief` | 孪生从读数重建的状态和不确定度 | 即将上线 |
| `full` | 仿真真实状态，只作上界参照 | 可用 |

## 成绩表

“not run”表示还没有跑。

<!-- leaderboard:begin -->
| Environment | random | tuned rule | twin MPC | PPO (model-free) | model-based RL |
|---|---|---|---|---|---|
| `battery-fastcharge-v0` | not run | not run | not run | not run | not run |
| `loon-balloon-v0` | not run | not run | not run | not run | not run |
| `rocket-landing-v0` | not run | not run | not run | not run | not run |
| `adaptive-optics-v0` | not run | not run | not run | not run | not run |
| `tokamak-shape-v0` | not run | not run | not run | not run | not run |
<!-- leaderboard:end -->

规则和提交格式见 [leaderboard/README.md](leaderboard/README.md)（英文）。

## 许可与引用

代码 [MIT](LICENSE)；数据见 [DATA_LICENSES.md](DATA_LICENSES.md)；第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)；引用见 [CITATION.cff](CITATION.cff)。
