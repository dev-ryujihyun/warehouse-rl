"""Three tabular learners. No learner queries the simulator's transition law."""
from collections import Counter
from random import Random
from time import perf_counter

from .config import ALGORITHMS, ALPHA, COMPLETION, PER_DELIVERY, PLAN_STEPS, Profile
from .environment import ALL_DELIVERED, HORIZONS, ORDER_NAMES, Q_SIZE, State, initial, legal, offset, step, terminal
from .evaluation import episodes


def epsilon(i: int, budget: int) -> float:
    return 1.0 - 0.95 * min(1.0, i / (0.7 * budget))


def potential(s: State) -> float:
    return 0.0 if terminal(s) else 0.25 * s[2].bit_count() + 0.125 * bool(s[3])


def _completion(before_mask, after_mask):
    return float(after_mask == ALL_DELIVERED)


_ORDER_CREDIT = 1 / len(ORDER_NAMES)


def _per_delivery(before_mask, after_mask):
    # At most one unload per real transition. A pickup or blocked gate leaves the mask unchanged.
    return _ORDER_CREDIT if after_mask != before_mask else 0.0


BASE_REWARD = {COMPLETION: _completion, PER_DELIVERY: _per_delivery}


def behavior(q, s, eps, rng):
    actions = legal(s)
    if rng.random() < eps:
        return rng.choice(actions)
    base = offset(s)
    best = max(q[base + a] for a in actions)
    return rng.choice([a for a in actions if q[base + a] == best])


def update(q, index, nxt, reward, done, expected_eps=0.0):
    target = reward
    if not done:
        base = offset(nxt)
        values = [q[base + a] for a in legal(nxt)]
        best = max(values)
        target += best + expected_eps * (sum(values) / len(values) - best) if expected_eps else best
    q[index] += ALPHA * (target - q[index])


class EmpiricalModel:
    """Q-array indices bijectively identify observed state/action pairs."""
    def __init__(self):
        self.pairs = []
        self.counts = {}
        self.totals = Counter()

    def observe(self, index, outcome):
        if index not in self.counts:
            self.pairs.append(index)
            self.counts[index] = Counter()
        self.counts[index][outcome] += 1
        self.totals[index] += 1

    def sample(self, rng):
        index = rng.choice(self.pairs)
        ticket = rng.randrange(self.totals[index])
        for outcome, count in self.counts[index].items():
            if ticket < count:
                return index, outcome
            ticket -= count
        raise AssertionError('outcome counts do not sum to visit count')


def train(algorithm: str, seed: int, profile: Profile, *, reward_mode=COMPLETION):
    if algorithm not in ALGORITHMS:
        raise ValueError(f'unknown algorithm: {algorithm}')
    if reward_mode not in BASE_REWARD:
        raise ValueError(f'unknown reward: {reward_mode}')
    base_reward = BASE_REWARD[reward_mode]
    env, action_rng, plan_rng = (Random(10 * seed + k) for k in range(3))
    model = EmpiricalModel() if algorithm == 'dyna_q' else None
    expected = algorithm == 'expected_sarsa'
    q = [0.0] * Q_SIZE
    rows = []
    s = initial(env.choice(HORIZONS), env)
    elapsed = 0.0
    planned = completed = 0
    for end in profile.checkpoints:
        start = perf_counter()
        for i in range(completed, end):
            if terminal(s):
                s = initial(env.choice(HORIZONS), env)
            a = behavior(q, s, epsilon(i, profile.budget), action_rng)
            nxt = step(s, a, env)
            done = terminal(nxt)
            reward = base_reward(s[2], nxt[2]) + potential(nxt) - potential(s)
            index = offset(s) + a
            outcome = (nxt, reward, done)
            update(q, index, *outcome, epsilon(i + 1, profile.budget) if expected else 0.0)
            if model is not None:
                model.observe(index, outcome)
                for _ in range(PLAN_STEPS):
                    remembered, sample = model.sample(plan_rng)
                    update(q, remembered, *sample)
                    planned += 1
            s = nxt
        elapsed += perf_counter() - start
        completed = end
        counts = {h: 0 for h in HORIZONS}
        for h, _, _, _, _, success, _ in episodes(q, profile.validation, test=False):
            counts[h] += success
        rows.append(dict(algorithm=algorithm, train_seed=seed, real_steps=end,
                         planning_updates=planned, train_seconds=elapsed,
                         validation_success=sum(counts.values()), validation_trials=len(HORIZONS) * profile.validation,
                         **{f'validation_success_h{h}': n for h, n in counts.items()}))
    return q, rows
