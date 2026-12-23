# Third-party notices

What this package owes to other people's work, and on what terms. "Rewritten" means that we wrote the code from the publication and took no code
from the implementation named beside it. "Adapted" means that parts follow the structure or the details of that implementation; its licence and
copyright then stay with those parts, and the header of the file names both. Nothing under the GPL, the LGPL, a non-commercial licence or an unknown licence
was used. Data files are listed in [DATA_LICENSES.md](DATA_LICENSES.md).

## DreamerV3 (MIT): adapted

`physical_gym/mbrl/dreamer.py` and its earlier version `reproduce/exam/mbrl/dreamer.py` are adapted from https://github.com/danijar/dreamerv3. Changes: written again as pure JAX functions without the network
library of the original; vector observations only; a smaller model, other batch shapes, learning rate and schedule; optional held actions, known clock and
smaller action noise. The docstring of the file has the full list.

```
Copyright (c) 2024 Danijar Hafner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## TD-MPC2 (MIT): adapted

`physical_gym/mbrl/tdmpc.py` and its earlier version `reproduce/exam/mbrl/tdmpc.py` are adapted from https://github.com/nicklashansen/tdmpc2. Changes: written again in JAX (the original uses PyTorch); one task
only; standardised observations and scaled rewards; the discount of the environment; optional held actions, history, clock and shaping. The docstring of the
file has the full list.

```
MIT License

Copyright (c) Nicklas Hansen (2023).

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Balloon Learning Environment (Apache-2.0): adapted

The physical constants of the balloon and its safety layers (`physical_gym/envs/loon_balloon/params.py`, `balloon.py`, `solar.py`), the reward (`service_value` in `env.py`) and
the score and default parameters of StationSeeker (`seeker.py`) follow https://github.com/google/balloon-learning-environment, Copyright The Balloon Learning
Environment Authors, licensed under the Apache License, Version 2.0 ([full text](LICENSES/Apache-2.0.txt)). Changes: written again in JAX; the altitude
is solved as an equilibrium; some constants were calibrated on recorded flights; StationSeeker reads the winds of this environment and can be tuned.

## Rewritten code

| Part (below `physical_gym/`) | Follows | Implementations we know of | Relation |
|---|---|---|---|
| `envs/classic/cartpole.py`, `pendulum.py`, `mountain_car.py` | Barto, Sutton and Anderson 1983; equation of a uniform rod; Moore 1990 | [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) (MIT, Copyright (c) 2016 OpenAI, Copyright (c) 2022 Farama Foundation) | rewritten; the constants, limits, rewards and spaces of `CartPole-v1`, `Pendulum-v1`, `MountainCar-v0` and `MountainCarContinuous-v0` are Gymnasium's, on purpose |
| `envs/classic/acrobot.py` | Sutton and Barto, *Reinforcement Learning: An Introduction*, the acrobot example | Gymnasium's `Acrobot-v1`, which comes from RLPy (BSD-3-Clause, Copyright 2013, RLPy) | rewritten; constants, limits, reward and spaces are those of `Acrobot-v1` |
| `compat/` | interface of Gymnasium; pure `reset` and `step` with explicit parameters | Gymnasium (MIT); [gymnax](https://github.com/RobertTLange/gymnax) (Apache-2.0) | rewritten; names and meaning of the wrappers follow Gymnasium, the argument order differs from gymnax |
| `train/ppo.py`, `train/networks.py`, `mbrl/ppo_recurrent.py` | Schulman et al., arXiv:1707.06347 | [PureJaxRL](https://github.com/luchris429/purejaxrl) (Apache-2.0) | rewritten; the idea of compiling environment and learner into one program is PureJaxRL's |
| `train/sac.py` | Haarnoja et al., arXiv:1812.05905 | | rewritten |
| `train/td3.py` | Fujimoto et al., arXiv:1802.09477 | [TD3](https://github.com/sfujim/TD3) (MIT) | rewritten |
| `mbrl/shac.py` | Xu et al., arXiv:2204.07137 | the authors' code has a non-commercial licence and was not used | rewritten from the paper |
| `mbrl/mbpo.py` | Janner et al., arXiv:1906.08253 | [mbpo](https://github.com/jannerm/mbpo) (MIT) | rewritten |
| `mbrl/pets.py` | Chua et al., arXiv:1805.12114 | [handful-of-trials](https://github.com/kchua/handful-of-trials) (MIT, Copyright (c) 2019 Kurtland Chua) | rewritten; settings the paper does not print are the values of the authors' cart-pole configuration |
| `mbrl/planners.py`, `planning.py` | CEM as in Chua et al.; iCEM, Pinneri et al., arXiv:2008.06389; MPPI, Williams et al., arXiv:1707.02342 | [iCEM](https://github.com/martius-lab/iCEM) (MIT) | rewritten |
| `correction.py` | learning on top of a controller: Silver et al., arXiv:1812.06298; Johannink et al., arXiv:1812.03201 | | rewritten |
| `assim/` | textbook filters: extended and ensemble Kalman filter, variational smoothing | | our own code |
| `envs/adaptive_optics/` | published formulas, one by one in [sources.md](docs/envs/adaptive_optics/sources.md) | [HCIPy](https://github.com/ehpor/hcipy) 0.7.1 (MIT, Copyright (c) 2018 Emiel H. Por): only run for comparison, not included | our own code; the interaction matrix is a data file under CC BY 4.0 |
| `envs/adaptive_optics/lqg.py` | textbook LQG control on an autoregressive model | the Riccati equation is solved by SciPy | our own code |

## Packages installed separately

[JAX](https://github.com/jax-ml/jax) (Apache-2.0), [NumPy](https://numpy.org) (BSD-3-Clause) and [SciPy](https://scipy.org) (BSD-3-Clause).
The tests and the NumPy adapters also use Gymnasium (MIT), the tests pytest (MIT), and the script that draws the film Matplotlib (its own BSD-style licence)
and Pillow (MIT-CMU licence).
None of them is included here.

## FreeGS and FreeGSNKE (LGPL-3.0): not included

[FreeGS](https://github.com/freegs-plasma/freegs) 0.8.2 and FreeGSNKE 4.0.0 (N. C. Amorisco et al., Physics of Plasmas 31, 042517 (2024), doi:10.1063/5.0188467) were run
as independent references for `physical_gym/envs/tokamak`. Only the numbers of the comparison are here (`docs/envs/tokamak/`). No code, machine description or example
data of theirs is included or was adapted. The form of the current profile is that of Jeon 2015 (arXiv:1503.03135), written from the publication.

## PyBaMM (BSD-3-Clause)

`envs/battery_fastcharge/data/params_base.json`, the open-circuit, conductivity and exchange-current functions in
`envs/battery_fastcharge/model.py`, and `docs/envs/battery_fastcharge/pybamm_prada2013_params.json` contain values and formulas from the
parameter sets Prada2013, Chen2020 and OKane2022 of [PyBaMM](https://github.com/pybamm-team/PyBaMM).

```
Copyright (c) 2018, the PyBaMM team.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
