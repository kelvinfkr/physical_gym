# Physical Gym ｜双加热器读图与模型校准

本包对应论文中的双加热器建模实验。程序从一张已知类型的 TCLab 电路板布板图提出两种物理模型，用真实测温记录辨别热耦合，再固定参数做独立回放。程序只做离线研究，没有设备控制接口。

可先查看 [论文实验的逐步判别记录](reference/trace.md)。每次成功运行都会根据实际输入与测温误差生成一份新的 trace.md。读图程序输出候选结构，能否迁移要由独立实验检验。

**English quick start.** See [the worked example](reference/trace.md). The commands below reproduce the offline experiment from cached board labels and pad coordinates. No external model is called by default. Use `--page park.pdf` to detect pads again. Add `--reader ./my_reader` to call a local adapter that reads the prompt on stdin, receives the page path as its sole argument and returns a JSON object following the schema in reading_prompt.txt. The parser expects the single upright TCLab layout in Park et al., Fig. 2(a). The program estimates parameters and checks transfer on measured temperature records. It has no actuator interface.

## 复现步骤

在解压目录中运行以下命令。测试环境为 Python 3.9.6、NumPy 2.0.2、SciPy 1.13.1、Pillow 11.3.0 和 PyMuPDF 1.26.5。

```sh
python3 -m pip install -r requirements.txt
python3 get_data.py
python3 run.py --out run-01
python3 verify.py
```

直接运行 `python3 run.py` 会在当前工作目录生成 run-output/。每次运行请选一个新的或空的输出目录。默认读取已有的多模态识图结果 hypothesis.json 和图像检测结果 features.json，再重新进行配对、模型选择、参数校准和独立回放。默认运行无需调用在线模型。verify.py 在临时目录重新拟合，并检查能量守恒、预测阶段的数据隔离、传感器标签互换、无激励输入、数值结果和判别记录。

## 重新读图

如需处理 PDF，请先安装可选依赖 PyMuPDF。原图来自 [Park 等的作者稿](https://apm.byu.edu/prism/uploads/Members/2020_park_tclab.pdf) 第 5 页图 2(a)。第 4 页解释器件，第 8 页表 1 给出物理量。包内保留测得的特征和文字读图假设，未附原图。可将作者稿保存为 park.pdf 后执行以下命令。也可提供完整的第 5 页彩色图像。

```sh
python3 vision.py park.pdf
python3 run.py --page park.pdf --out new-geometry
python3 verify.py park.pdf
```

视觉部分分为两步。多模态读图给出器件类型和从左至右的标签，图像程序独立测量排针和焊盘位置。程序只支持该图的竖版、彩色、已知面板位置，按排针节距 2.54 mm 估计比例尺。约 15.3 mm 的中心距只是提出换热假设的线索。不同图像渲染方式可能略微改变坐标，识别不清时程序会停止。

可用 --labels reviewed.json 代入审核后的标签文件，格式见 hypothesis.json。若已有本地多模态模型，可用 --reader 指向自己信任的可执行适配器。该选项与 --labels 互斥。程序把图纸绝对路径作为唯一参数，把 reading_prompt.txt 发至适配器标准输入，读取标准输出中的一个 JSON 对象。无法确定时应返回 {"review_required":true,"reason":"说明原因"}。包内不含模型权重。论文记录使用留存的多模态读图结果。外部接口用返回留存标签的测试程序核对过，未评测其他视觉模型。

```sh
python3 run.py --page park.pdf --reader ./my_reader --out new-reading
```

## 如何解释输出

1. model.json 记录几何依据、Q/T 配对、候选结构、参数次序、单位与最终估计。599 行中的前 420 行用于拟合，后 179 行连续预测。引入热交换后合并 RMSE 从 3.388 降至 1.951 °C，超过 5% 的选择门槛。确定结构后才用 599 行重估。对调传感器会将误差推至 8.333 °C，两个拟合参数触及边界，程序拒绝导出。
2. hold.csv 与 transfer.csv 记录原始指令、测温、固定模型及文献参数的预测。只用首行温度初始化，首行不计分。另一份 APMonitor 记录两路 RMSE 为 0.85 和 0.56 °C。跨实验室回放为 10.65 和 4.34 °C，超过诊断门槛。
3. checks.json 给出逐路误差、计分行数、误差占实测极差的百分比和复核决定。跨实验室数据的第二路输入始终为零，无法估计第二路功率增益。diagnostic.csv 只作事后诊断。仅用前 151 行重估第一路增益后，在随后 750 行上第二路相对误差仍为 23.49%。超过 10% 的示例阈值，保留拒绝迁移的决定。该阈值无现场验收含义。
4. reference/ 保存论文版本的部分基准值，实测记录与相应轨迹由程序获取和生成。受限于给定的两类方程、颜色模板和传感器排布，不能把此例外推到任意 CAD 或工艺图。新的设备还需重新确认几何、工况和参数可辨识性。

## 记录来源

以下数据从各自原始仓库按原字节下载，run.py 核验散列值。相应许可文件见 data/。

- [train.csv](https://github.com/APMonitor/arduino/blob/f36e65a70dd7122d1829883899e40e56bf6c4279/2_Regression/Energy_balance_MIMO/Python_minimize/data.txt)
- [hold.csv](https://github.com/APMonitor/arduino/blob/f36e65a70dd7122d1829883899e40e56bf6c4279/2_Regression/2nd_order_MIMO/GEKKO/data.txt)
- [transfer.csv](https://github.com/dowlinglab/pyomo-doe/blob/d250c5b0625afb35007c075df1e0f7125e74017d/data/tclab_step_test.csv)

## 扰动试验与可执行模型

完成原有校准后，在本目录运行以下命令。默认使用已存档的图纸解释。第二条命令需要 C99 编译器，若仅运行 Python 对照可省略 --compile。

```sh
python3 run.py
python3 feedback.py --compile
```

程序将选定的模型结构与拟合参数写入 run-output/thermal.c，在 CPU 上编译临时动态库，并用同一输入序列与 Python 逐步比较。实测记录中第二路关闭，前 126.13 秒该路传感器升温 2.19 °C。独立的扰动试验在校准模型上比较固定占空比与 PI，两者均从相同稳态开始。第二路关闭，第一路目标温度为 43 °C。第 300 秒将环境温度从 23 降至 18 °C，统计 303 至 600 秒的 100 个温度误差以及 300 至 597 秒的占空比。该仿真采用探索性选择的增益，不代表设备试验或跨实验室验证。

## Executable model and feedback experiment

Run the commands above after installing the requirements. The optional --compile flag requires a C99 compiler. The exporter writes run-output/thermal.c and compares the compiled CPU state transition against Python over 598 recorded input intervals. The disturbance test uses the calibrated model as the plant. It compares fixed duty with proportional-integral control at a 43 °C target when ambient temperature falls from 23 to 18 °C at 300 s. Commands update every 3 s. The gains were chosen in exploratory simulations. The outputs fixed.csv, pi.csv and feedback.json are separate from the five-task benchmark. The reference directory contains the generated C source and full traces. See Supplementary Section 28.

## 补充材料第 28.1 节的增益与决策试验

在本目录执行 python3 run.py 后，运行 python3 excitation.py --compile。若无 C99 编译器可去掉 --compile。在同一个 run-output/ 目录中，gain_replay.csv 保存独立实测记录与五种增益下的连续回放，gain_commands.csv 保存全部候选占空比对应的预测温度，gain_test.json 汇总验证误差和备选指令。随附的 reference/ 目录含参考输出。两个 CSV 可直接放入论文源码包的 figure1/ 目录用于重绘。

第二路加热器在 150.14 秒首次通电。第一项检验根据实际输入序列预测温度。第二项检验从通电时刻的共同模型状态出发，固定第一路占空比为 41%，每路增益假设下分别枚举 101 个第二路恒定占空比。保持 60 秒，以末时刻第二路温度相对目标的绝对误差最小为准。27 °C 目标下，0.8、1.0、1.2 倍拟合增益对应 64%、51%、43% 的占空比。该计算不向硬件发送任何指令。增益扰动是事后灵敏度设定，不能解释为实际设备的制造误差分布。

## Reproducing the gain test in Supplementary Section 28.1

Run python3 excitation.py --compile after python3 run.py. The optional compilation check compares all 505 predicted terminal temperatures against C99. The script checks equality over 50 inactive intervals and the fit on the next 150 readings under recorded commands. The separate command calculation starts from the shared state at activation, holds the first input at 41% for 60 seconds and compares 101 choices of constant second duty for each gain. Predictions do not use later observations. Targets of 26, 27 and 28 degrees Celsius are illustrative. No command is applied to hardware. See Supplementary Section 28.1.

## 图 2 与同预算控制对照

从智能体目录依次运行以下命令。程序只读本地记录，无需连接设备或网络。结果写入 run-output/，可与 reference/ 核对。不同软件版本或浮点平台可能产生末位差异。

~~~sh
python3 run.py
python3 power_laws.py
python3 estimation_control.py
python3 matched_pi.py
~~~

图 2a 和 2b 使用 power_laws.csv 和 power_commands.csv。在 599 点记录的前 300 个间隔上重新拟合，切换时刻的温度读数对应上一个指令。模型用记录中的指令预测余下 298 点。另从相同预测状态起，按 1 个百分点枚举 101 个第二路恒定指令，计算 60 秒后的传感器温度。各模型的分歧取决于目标温度。

图 2c 和 2d 使用 ekf.csv 与 control.csv。先在另一份实测记录的前 61 个采样点上更新状态，再从末次估计另起一次 600 秒仿真。continuation.csv 单列实际记录的 140 步续报。pid_trials.csv 和 pi_trials.csv 分别含 512 组整定记录，固定基线和调参后的两组方案见 estimation_control.json 及 matched_pi.json。稳态起始的图 1 扰动试验采用另一初值。

## Figure 2 and the matched search budget

Use the four commands above. The power-law fit uses only intervals 1 to 300 from the 599-point acquisition, with a common power at half command. Recorded replay is separate from the model-only command calculation. A second acquisition provides 61 samples for state estimation and another 140 samples for checking the forecast without updates. No measured temperatures from the latter segment enter the controller tests. PI and PID searches each draw 512 candidates. The nominal gain is used for tuning, followed by two gain perturbations with frozen controller settings. See Supplementary Sections 28.5 through 28.7 for definitions and assumptions.

To redraw the main figure, copy power_laws.csv, power_commands.csv, ekf.csv and control.csv from run-output/ into figure1/ in the manuscript archive, then run python3 figure1/draw.py from the manuscript root with ReportLab and NumPy installed.

## 图 3 的共同可行指令

在解压目录依次运行下列命令。第一步根据同一份实测记录拟合模型并计算 101 个恒定指令下的终点温度。第二步读取完整的 `run-output/power_commands.csv`，写出 `run-output/feasibility.csv`，与 `reference/feasibility.csv` 逐项核对。各档指令和集合须完全相同，预测温度与误差允许 0.00005 °C 的绝对数值偏差。

~~~sh
python3 power_laws.py
python3 common_command.py --check
~~~

第一路指令保持 5%，第二路指令按 1 个百分点取遍 0% 至 100%。对每个目标温度，程序先找出各模型在 60 秒后预测误差不超过 0.2 °C 的指令，再取交集。空白交集表示这三个模型下没有共同达标的恒定指令。另以三个预测误差的绝对值最大者为代价，在 101 个档位中取代价最小的档位。目标为 37 °C 时，52% 和 53% 都能达标。目标为 40 °C 时，最有利的共同指令为 75%，最坏误差仍有 1.438 °C。此处检验的是模型预测，未向硬件发送指令。

## Common commands in Figure 3

Run the two commands above in the extracted directory. The first fits the recorded response and writes simulated terminal readings for all 101 constant commands. The second reads `run-output/power_commands.csv`, computes `run-output/feasibility.csv` and checks all 85 entries against the supplied reference. The check requires identical commands and feasible sets. It allows an absolute numerical difference of 0.00005 °C in predictions and errors.

Heater 1 stays at 5%. At each target from 36 to 40 °C, each model admits those integer commands for heater 2 that keep the predicted second sensor reading within ±0.2 °C at 60 s. The intersection column lists commands that satisfy all three models. A blank entry denotes the empty set. The minimax column gives the command with the smallest worst absolute error, choosing the smaller command in a tie. At 37 °C both 52% and 53% meet the tolerance. At 40 °C the best common command is 75% and its worst error is 1.438 °C. These are simulated endpoints. The experiment sends no commands to hardware.

To redraw Figure 3, copy `run-output/power_commands.csv` to the manuscript's `figure1/` directory and run `python3 figure1/feasibility.py` from the manuscript root with NumPy and ReportLab installed.
