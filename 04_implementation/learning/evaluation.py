"""Exact finite-horizon baselines and held-out greedy-policy rollouts."""
from functools import lru_cache
from random import Random

from .environment import ALL_DELIVERED, D, HORIZONS, ORDER_NAMES, State, initial, legal, offset, outcomes, step, terminal


@lru_cache(maxsize=None)
def _values(s: State) -> tuple[float, float]:
    if terminal(s):
        success = float(s[2] == ALL_DELIVERED)
        return success, success
    best, total = 0.0, 0.0
    actions = legal(s)
    for a in actions:
        optimal = uniform = 0.0
        for p, nxt in outcomes(s, a):
            vmax, vmean = _values(nxt)
            optimal += p * vmax
            uniform += p * vmean
        best = max(best, optimal)
        total += uniform
    return best, total / len(actions)


def baselines() -> dict[int, tuple[float, float]]:
    result = {}
    for h in HORIZONS:
        x, y = (_values((h, D, 0, 0, busy)) for busy in (0, 1))
        result[h] = ((x[0] + y[0]) / 2, (x[1] + y[1]) / 2)
    return result


def scenario_seed(horizon: int, episode: int, *, test: bool) -> int:
    return (2_000_000 if test else 1_000_000) + 1000 * horizon + episode


def rollout(q: list[float], horizon: int, seed: int, *, trace: list | None = None) -> tuple[State, str, int]:
    """Return final state, chronological unload order, and actual grid cells travelled."""
    rng = Random(seed)
    s = initial(horizon, rng)
    order = ''
    distance = 0
    while not terminal(s):
        base = offset(s)
        # All legal lists are sorted; max retains the first tie.
        a = max(legal(s), key=lambda action: q[base + action])
        nxt = step(s, a, rng)
        distance += nxt[1] != s[1]
        if nxt[2] != s[2]:
            order += ORDER_NAMES[s[3] - 1]
        if trace is not None:
            trace.append((a, s[4], nxt[1], nxt[3], nxt[2]))
        s = nxt
    return s, order, distance


def episodes(q: list[float], per_horizon: int, *, test: bool):
    """Yield horizon, episode, scenario seed, steps, mask, success and unload order."""
    for h in HORIZONS:
        for j in range(per_horizon):
            seed = scenario_seed(h, j, test=test)
            s, order, _ = rollout(q, h, seed)
            yield h, j, seed, h - s[0], s[2], int(s[2] == ALL_DELIVERED), order
