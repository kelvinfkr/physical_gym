# Third-party notices

What this package owes to other people's work, and on what terms. "Rewritten" means that we wrote the code from the publication and took no code
from the implementation named beside it. "Adapted" means that parts follow the structure or the details of that implementation; its licence and
copyright then stay with those parts, and the header of the file names both. Nothing under the GPL, the LGPL, a non-commercial licence or an unknown licence
was used. Data files are listed in [DATA_LICENSES.md](DATA_LICENSES.md).

## DreamerV3 (MIT): adapted

`physical_gym/mbrl/dreamer.py` is adapted from https://github.com/danijar/dreamerv3. Changes: written again as pure JAX functions without the network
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

`physical_gym/mbrl/tdmpc.py` is adapted from https://github.com/nicklashansen/tdmpc2. Changes: written again in JAX (the original uses PyTorch); one task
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
The tests and the NumPy adapters also use Gymnasium (MIT), the tests pytest (MIT), and the script that draws the film Matplotlib (its own BSD-style licence).
None of them is included here.

