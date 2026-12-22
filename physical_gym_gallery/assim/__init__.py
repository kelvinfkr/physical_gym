"""Observation, state reconstruction and data assimilation as part of the environment.

    from physical_gym_gallery import assim
    env = assim.make("toy-tank-v1", obs="belief")

See docs/state_reconstruction.md.
"""
from . import linear_gaussian
from .ekf import EKF
from .enkf import EnKF, EnsembleBelief
from .evaluate import assert_isolated, check_isolation, evaluate_reconstruction
from .protocol import (BeliefEstimator, Field, FromCore, TwinModel, dense_records, resample, usable,
                       vector_field)
from .variational import Variational
from .wrapper import (BeliefEnv, BeliefState, belief_policy, get_estimator, make, register_estimator)


def _tank(env, params=None, **options):
    from .toy_tank import tank_estimator
    return tank_estimator(env, params, **options)


for _n in ("toy-tank-v1", "toy-tank-twin-v1"):
    register_estimator(_n, _tank)
