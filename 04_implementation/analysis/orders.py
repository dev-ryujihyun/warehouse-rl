"""Chronological delivery-order counts, always normalized by all test trials."""
import csv
from dataclasses import dataclass
from itertools import permutations

from learning.config import ALGORITHMS
from learning.environment import HORIZONS, ORDER_NAMES
from learning.records import Records

ORDER_FIELDS = ('algorithm', 'horizon', 'delivered_order', 'episodes', 'trials', 'share_pct',
                'mean_distance_cells', 'mean_completion_steps')
ORDERS = tuple(''.join(order) for size in range(len(ORDER_NAMES) + 1)
               for order in permutations(ORDER_NAMES, size))
FULL_ORDERS = tuple(order for order in ORDERS if len(order) == len(ORDER_NAMES))


@dataclass(slots=True)
class OrderTotals:
    episodes: int = 0
    distance: int = 0
    steps: int = 0

    def add(self, distance, steps):
        self.episodes += 1
        self.distance += distance
        self.steps += steps


def aggregate_orders(totals, profile):
    """Pool integer sums across seeds and horizons before dividing by observed episodes."""
    horizons = tuple(map(str, HORIZONS))
    allowed = {(algorithm, horizon, order) for algorithm in ALGORITHMS
               for horizon in horizons for order in ORDERS}
    for key, group in totals.items():
        if (key not in allowed or type(group.episodes) is not int or group.episodes < 0
                or not 0 <= group.distance <= group.steps <= int(key[1]) * group.episodes):
            raise ValueError(f'delivery orders: invalid totals {key}: {group!r}')
    per_horizon = len(profile.seeds) * profile.test
    rows = []
    for algorithm in ALGORITHMS:
        for horizon in horizons:
            actual = sum(group.episodes for (a, h, _), group in totals.items()
                         if (a, h) == (algorithm, horizon))
            if actual != per_horizon:
                raise ValueError(f'delivery orders: {(algorithm, horizon)}: '
                                 f'trials={actual}, expected={per_horizon}')
        for horizon in ('all', *horizons):
            selected = horizons if horizon == 'all' else (horizon,)
            trials = per_horizon * len(selected)
            for order in ORDERS:
                groups = [totals[algorithm, h, order] for h in selected if (algorithm, h, order) in totals]
                episodes = sum(g.episodes for g in groups)
                distance = f'{sum(g.distance for g in groups) / episodes:.6f}' if episodes else ''
                completion = (f'{sum(g.steps for g in groups) / episodes:.6f}'
                              if episodes and order in FULL_ORDERS else '')
                rows.append(dict(zip(ORDER_FIELDS, (algorithm, horizon, order, episodes, trials,
                                                    f'{100 * episodes / trials:.6f}', distance, completion))))
    return rows


def write_orders(directory, rows):
    with (directory / 'delivery_orders.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=ORDER_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def check_orders(root, rows):
    records = Records(root / 'delivery_orders.csv', ORDER_FIELDS, ORDER_FIELDS[:3])
    for expected in rows:
        key = tuple(expected[field] for field in ORDER_FIELDS[:3])
        actual = records.take(*key)
        values = tuple(str(expected[field]) for field in ORDER_FIELDS[3:])
        if tuple(actual[field] for field in ORDER_FIELDS[3:]) != values:
            raise ValueError(f'{records.path}: {key}: replayed {values}')
    records.finish()
