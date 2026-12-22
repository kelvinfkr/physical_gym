# Third-party notices

No third-party source files are included.
Runtime dependencies are installed separately under their own licences:
JAX (Apache-2.0) and NumPy (BSD-3-Clause).

`CartPole-v1` and `Pendulum-v1` are written from their published equations and use the constants, limits, rewards and spaces of the
tasks of the same id in [Gymnasium](https://github.com/Farama-Foundation/Gymnasium) (MIT). Gymnasium itself is needed only by the tests.

Ideas we follow, with our own implementation:

- The end-to-end `jit` + `scan` layout of the PPO trainer follows the style of
  [PureJaxRL](https://github.com/luchris429/purejaxrl) (Apache-2.0).
- SHAC follows Xu et al., "Accelerated Policy Learning with Parallel Differentiable Simulation", ICLR 2022 (arXiv:2204.07137).
  Differences from the paper are listed in `physical_gym_gallery/mbrl/shac.py`.
- CEM, iCEM and MPPI follow Chua et al. 2018 (arXiv:1805.12114), Pinneri et al. 2020 (arXiv:2008.06389) and Williams et al. 2018
  (arXiv:1707.02342). Differences are listed in `physical_gym_gallery/mbrl/planners.py`.
- `reset(key, params)` / `step(key, state, action, params)` as pure functions with explicit parameters is the convention
  popularised by [gymnax](https://github.com/RobertTLange/gymnax) (Apache-2.0). The argument order here is different.

When an environment brings in third-party code or parameters, its notice is added to this file.

