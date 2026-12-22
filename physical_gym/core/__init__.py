# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""physical_gym.core: the shared functional environment contract (see docs/api.md)."""
from . import spaces
from .batch import compact_apply
from .env import (OBS_LEVELS, EmptyParams, Env, Wrapper, batch_reset, batch_step, check_finite,
                  ensemble_step, flatten_tree, implements, index_tree, stack_trees, tile_params,
                  tree_where, unwrap_state)
from .export import export_rollout, load_rollout
from .observation import (Reading, SensorSpec, SensorState, just_reported, sensor_init, sensor_read,
                          sensor_update)
from .registry import make, register, registered
from .rollout import Policy, RolloutState, Transition, as_policy, make_vec_env, random_policy, rollout, rollout_init
from .spaces import Box, Dict, Discrete, MultiDiscrete, Space, Tuple
from .wrappers import AutoReset, EpisodeStats, FreezeDone, History, VecEnv, WithPrivileged, costly_reset

__all__ = [n for n in dir() if not n.startswith("_")]
from . import twin
from .twin import (Belief, ControlLog, EnsembleKalman, Estimator, ObsBatch, ObservationRecord, ReplaySource,
                   SensorInfo, SensorRegistry, empty_obs_batch, pack_records, visible)

__all__ = [n for n in dir() if not n.startswith("_")]
