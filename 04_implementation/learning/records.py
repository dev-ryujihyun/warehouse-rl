"""CSV contracts shared by training, verification and route rendering."""
import csv
from dataclasses import dataclass

from .environment import HORIZONS, ORDER_NAMES

TEST_COLUMNS = ('algorithm', 'train_seed', 'horizon', 'episode', 'scenario_seed',
                'steps', 'delivered_mask', 'success', 'delivered_order')
LEARNING_COLUMNS = ('algorithm', 'train_seed', 'real_steps', 'planning_updates',
                    'train_seconds', 'validation_success', 'validation_trials',
                    *(f'validation_success_h{h}' for h in HORIZONS))
SUMMARY_COLUMNS = ('algorithm', 'train_seed', 'horizon', 'successes', 'trials', 'success_pct',
                   'delivered_orders', 'requested_orders', 'fulfillment_pct')


@dataclass
class TestCounts:
    """Terminal outcomes; partial and zero-delivery trials remain in both denominators."""
    successes: int = 0
    trials: int = 0
    delivered_orders: int = 0

    @property
    def success_pct(self):
        return 100 * self.successes / self.trials if self.trials else 0.0

    @property
    def requested_orders(self):
        return len(ORDER_NAMES) * self.trials

    @property
    def fulfillment_pct(self):
        return 100 * self.delivered_orders / self.requested_orders if self.trials else 0.0

    @classmethod
    def pooled(cls, counts):
        result = cls()
        for count in counts:
            result.successes += count.successes
            result.trials += count.trials
            result.delivered_orders += count.delivered_orders
        return result

    def summary_values(self):
        return (str(self.successes), str(self.trials), f'{self.success_pct:.6f}',
                str(self.delivered_orders), str(self.requested_orders), f'{self.fulfillment_pct:.6f}')


class Records:
    """Consume expected keys once, independent of CSV row order."""
    def __init__(self, path, columns, key_fields):
        self.path = path
        self.rows = {}
        with path.open(encoding='utf-8', newline='') as f:
            reader = csv.DictReader(f, strict=True)
            if reader.fieldnames != list(columns):
                raise ValueError(f'{path}: expected columns {columns}')
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f'{path}:{reader.line_num}: wrong number of columns')
                key = tuple(row[k] for k in key_fields)
                if key in self.rows:
                    raise ValueError(f'{path}: duplicate key {key}')
                self.rows[key] = row

    def take(self, *values):
        key = tuple(map(str, values))
        if key not in self.rows:
            raise ValueError(f'{self.path}: missing key {key}')
        return self.rows.pop(key)

    def finish(self):
        if self.rows:
            raise ValueError(f'{self.path}: unexpected key {next(iter(self.rows))}')


class TestLog(Records):
    def __init__(self, root):
        super().__init__(root / 'log/test_episodes.csv', TEST_COLUMNS, TEST_COLUMNS[:4])

    def match(self, key, result):
        row = self.take(*key)
        for field, value in zip(TEST_COLUMNS[4:], result, strict=True):
            if row[field] != str(value):
                raise ValueError(f'{self.path}: {key} {field}: logged {row[field]!r}, replayed {value}')
        return int(row['success'])
