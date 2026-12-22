# Third-party notices

This version contains no third-party source code. Runtime dependencies are installed separately under their own licences:
JAX (Apache-2.0) and NumPy (BSD-3-Clause).

Ideas we follow, with our own implementation:

- The end-to-end `jit` + `scan` layout of the PPO trainer follows the style of
  [PureJaxRL](https://github.com/luchris429/purejaxrl) (Apache-2.0).
- SHAC follows Xu et al., "Accelerated Policy Learning with Parallel Differentiable Simulation", ICLR 2022 (arXiv:2204.07137).
  Differences from the paper are listed in `physical_gym_gallery/mbrl/shac.py`.
- `reset(key, params)` / `step(key, state, action, params)` as pure functions with explicit parameters is the convention
  popularised by [gymnax](https://github.com/RobertTLange/gymnax) (Apache-2.0). The argument order here is different.

When an environment brings in third-party code or parameters, its notice is added to this file.
