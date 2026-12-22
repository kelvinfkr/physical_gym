# Adding an environment

1. **Create `physical_gym_gallery/envs/<name>/`** with a module-level
   - `make_env(role="plant", obs_level="sensors")`; give the environment an `estimator()` if `obs="belief"` should work
     ([state_reconstruction.md](state_reconstruction.md)),
   - `MISMATCH`: a dict, one entry per difference between plant and twin, with both values, the unit and the source,
   - `baselines()`: `{"random": Policy, "rule": Policy, "twin_mpc": Policy}`.

   [`envs/toy_tank`](../physical_gym_gallery/envs/toy_tank/__init__.py) is the smallest complete example, and
   [api.md](api.md) lists the methods.
2. **Register the pair** with one `_register_pair(...)` line in `physical_gym_gallery/envs/__init__.py`.
3. **Run `pytest`.** `tests/test_envs.py` picks up every environment registered this way and checks that plant and twin have the same
   spaces and different physics, that rollouts are finite and stay inside the spaces, that the reward equals minus the cost terms,
   that seeds reproduce and batching changes nothing, and that gradients agree with finite differences where
   `differentiable = True`.
4. **Add physics tests** in `tests/test_<name>.py`: conservation laws, limiting cases, and the comparison your page quotes.
5. **Write the page** `docs/envs/<name>.md` from [the template](envs/_template.md).
6. **Declare data.** Every data file goes in `DATA_LICENSES.md` with its source and licence. Files must be small (under 1 MB) and
   under a licence that allows redistribution. Third-party code or parameters go in `THIRD_PARTY_NOTICES.md`.

## What we ask of the physics

- Every parameter has a source or is marked as chosen.
- The plant has been compared with something independent: measured data or a separate program. The page gives the error.
- The reward is made of physical quantities and costs. Shaping terms are off by default.
- What was not modelled and what failed validation are written down.
- If the step cannot be differentiated, say `differentiable = False` and why.
