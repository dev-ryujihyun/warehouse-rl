"""Frozen experimental settings shared by training and artifact checks."""
from dataclasses import dataclass

ALGORITHMS = ('q_learning', 'expected_sarsa', 'dyna_q')
COMPLETION = 'all_three_delivered'
PER_DELIVERY = 'per_delivery'
REWARD_MODES = (COMPLETION, PER_DELIVERY)
ALPHA = 0.15
PLAN_STEPS = 5


@dataclass(frozen=True)
class Profile:
    seeds: tuple[int, ...]
    budget: int
    validation: int  # episodes per horizon
    test: int

    @property
    def checkpoints(self):
        return self.budget // 10, self.budget // 2, self.budget


PROFILES = {'smoke': Profile((11,), 2_000, 6, 12),
            'full': Profile((11, 22, 33, 44, 55), 3_000_000, 60, 300)}
