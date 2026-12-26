# Physical Gym · Paper experiments

**What must a controller know before it acts?** Start with one board, two heaters and three models that predict the same calibration record. They disagree about a new operating point. One well-timed reading makes a previously infeasible target reachable in the simulation.

[Two-heater code](two_heater/) · [Board rendering](two_heater/RENDER.md) · [Five environments](FIVE.md) · [Silicon growth](silicon_growth/) · [中文说明](#中文说明)

![Two heaters and the simulated response to a single temperature reading](figures/heater.jpg)

## Reproduce the 40 °C experiment on a CPU

From this directory, run the following commands. The stored fits are sufficient for the first test.

```sh
cd two_heater
python3 -m pip install -r requirements.txt
python3 feedback40.py
python3 verify_board.py
```

The smallest worst-case error over 601,859 preset combinations is **1.428 °C**. With one simulated temperature reading at 20 seconds it falls to **0.138 °C**. [The experiment](two_heater/README.md) includes the matching preset control, timing sweep, error assumptions and every one-second trajectory. To repeat the model fit, [fetch the three original records](two_heater/PROVENANCE.md) and run the [modelling agent](two_heater/PROTOCOL.md).

## Five physical environments

The controller can use a model to estimate hidden quantities and plan actions. A separate simulated plant evaluates those actions. A change in the action changes the next reading. The five environments test different parts of that process. The heater experiment is an additional worked example.

| Environment | Question | Code and evidence |
|---|---|---|
| [Adaptive optics](figures/optics.jpg) | What will the wavefront be when the mirror moves? | [Model and validation](../../docs/envs/adaptive_optics.md) |
| [Fast charging](figures/battery.jpg) | Can a charger infer a hidden plating risk? | [Model and validation](../../docs/envs/battery_fastcharge.md) |
| [Balloon](figures/balloon.jpg) | Which wind will a descent encounter? | [Model and validation](../../docs/envs/loon_balloon.md) |
| [Rocket landing](figures/rocket.jpg) | How late can the engine ignite? | [Model and validation](../../docs/envs/rocket_landing.md) |
| [Tokamak](figures/tokamak.jpg) | Which sensors first reveal a disturbance? | [Model and validation](../../docs/envs/tokamak.md) |

| Adaptive optics | Fast charging |
|---|---|
| ![Wavefront errors](figures/optics.jpg) | ![Calibration and constraint violations](figures/battery.jpg) |
| **Balloon station keeping** | **Rocket landing** |
| ![Descent timing](figures/balloon.jpg) | ![Ignition window](figures/rocket.jpg) |
| **Tokamak shape control** | **Silicon growth, paired replay** |
| ![Sensor comparison](figures/tokamak.jpg) | ![Diameter trajectory](figures/silicon.jpg) |

The study uses [version 0.3.0](https://github.com/kelvinfkr/physical_gym/tree/b4bf184b997568a0033108b367aefab50d596898). See the [reproduction directory](../../reproduce/) for the study protocol. Figures show illustrative 3D geometry beside numerical results. The five task images refer to the original evaluations or diagnostic simulations, not new trials. The silicon example contains [one paired hour of simulated crystal growth](silicon_growth/). The render shows a downstream wafer.

## 中文说明

从双加热器开始。三个功率模型能解释同一段调试记录，但控制目标改变后，它们对同一指令会产生不同的预测。先读一次第二路温度，再决定剩余时间内的指令，即可在给定仿真条件下让三个模型都进入容差范围。[读图、拟合、校准与复现步骤](two_heater/PROTOCOL.md)保留原始数据来源与模型选择依据。

五个正式任务共用独立评分的思路。可改变控制器拿到的模型与估计信息，检查这些信息是否及时改变了动作及其后果。另附[单晶硅直径轨迹](silicon_growth/)与[七张实验图](figures/)。

## Terms

The [Physical Gym Academic and Research License](../../LICENSE) applies to the project materials. See [third-party notices](two_heater/PROVENANCE.md) for the measurement sources. Code here is for offline simulation.
