# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""How many random rounds and how many updates an off-policy learner makes. A round is one step of all environments."""
from __future__ import annotations

from fractions import Fraction


def random_rounds(start_steps: int, num_envs: int) -> int:
    """Rounds with uniform random actions: none if none are asked for, otherwise whole rounds, rounded down but at least one."""
    return 0 if int(start_steps) <= 0 else max(1, int(start_steps) // int(num_envs))


class UpdateSchedule:
    """Updates after each round for ``grad_steps`` updates per environment step. At most one update per round is asked for: one after every
    round. A whole number: that many. Anything else: the part that is left over is carried to the next round, so that the ratio holds over the run."""

    def __init__(self, num_envs: int, grad_steps: float):
        want = int(num_envs) * float(grad_steps)
        near = Fraction(want).limit_denominator(1000)
        self.rate = Fraction(1) if want <= 1 else Fraction(round(want)) if abs(want - round(want)) < 1e-9 else near
        self.whole = self.rate.denominator == 1
        self.most = -(-self.rate.numerator // self.rate.denominator)          # in any one round

    def before(self, t):
        """Updates that rounds 0 to t - 1 stand for; ``t`` may be traced. Without products that grow with ``t`` times the denominator."""
        p, q = self.rate.numerator, self.rate.denominator
        return t * p if q == 1 else t // q * p + t % q * p // q

    def after(self, t):
        """Updates of round ``t``."""
        return self.before(t + 1) - self.before(t)

    def total(self, start: int, rounds: int) -> int:
        """Updates of a run whose first ``max(start - 1, 0)`` rounds only fill the replay."""
        return int(self.before(rounds) - self.before(max(start - 1, 0)))
