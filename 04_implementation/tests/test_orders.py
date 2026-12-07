import csv
import unittest
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from learning.config import ALGORITHMS
from learning.environment import HORIZONS
from analysis.orders import (FULL_ORDERS, ORDER_FIELDS, ORDERS, OrderTotals,
                                   aggregate_orders, check_orders, write_orders)
from learning.records import TEST_COLUMNS, TestLog


class DeliveryOrderTest(unittest.TestCase):
    def setUp(self):
        self.profile = SimpleNamespace(seeds=(11, 22), test=4)
        self.counts = defaultdict(OrderTotals)
        for algorithm in ALGORITHMS:
            for i, horizon in enumerate(HORIZONS):
                for order, count in (('', 4 - i), ('C', 2), ('CA', 1), ('CAB', i + 1)):
                    for _ in range(count):
                        self.counts[algorithm, str(horizon), order].add(20 + i, horizon)
        self.rows = aggregate_orders(self.counts, self.profile)

    def test_all_prefixes_zero_counts_and_all_trial_denominators(self):
        self.assertEqual(len(ORDERS), 16)
        self.assertEqual(set(FULL_ORDERS), {'ABC', 'ACB', 'BAC', 'BCA', 'CAB', 'CBA'})
        self.assertEqual(len(self.rows), len(ALGORITHMS) * (len(HORIZONS) + 1) * 16)
        indexed = {(row['algorithm'], row['horizon'], row['delivered_order']): row
                   for row in self.rows}
        for algorithm in ALGORITHMS:
            all_cab = indexed[algorithm, 'all', 'CAB']
            self.assertEqual((all_cab['episodes'], all_cab['trials'], all_cab['share_pct']),
                             (6, 24, '25.000000'))
            self.assertEqual(indexed[algorithm, 'all', '']['episodes'], 9)
            self.assertEqual(indexed[algorithm, 'all', 'CA']['episodes'], 3)
            for horizon in ('all', *map(str, HORIZONS)):
                rows = [indexed[algorithm, horizon, order] for order in ORDERS]
                self.assertEqual(sum(row['episodes'] for row in rows), rows[0]['trials'])
                self.assertAlmostEqual(sum(float(row['share_pct']) for row in rows), 100, places=5)
                self.assertEqual(indexed[algorithm, horizon, 'ABC']['share_pct'], '0.000000')
            for i, horizon in enumerate(HORIZONS):
                self.assertEqual(indexed[algorithm, str(horizon), 'CAB']['episodes'], i + 1)
                self.assertEqual(indexed[algorithm, str(horizon), 'CAB']['trials'], 8)

    def test_means_weight_episodes_and_distinguish_timeout_from_completion(self):
        indexed = {(r['algorithm'], r['horizon'], r['delivered_order']): r for r in self.rows}
        for algorithm in ALGORITHMS:
            # CAB occurred once at h23, twice at h25, three times at h27.
            pooled = indexed[algorithm, 'all', 'CAB']
            self.assertEqual((pooled['mean_distance_cells'], pooled['mean_completion_steps']),
                             ('21.333333', '25.666667'))
            partial = indexed[algorithm, '23', 'CA']
            self.assertEqual((partial['mean_distance_cells'], partial['mean_completion_steps']),
                             ('20.000000', ''))
            missing = indexed[algorithm, 'all', 'ABC']
            self.assertEqual((missing['mean_distance_cells'], missing['mean_completion_steps']), ('', ''))

    def test_rejects_invalid_prefix_and_incomplete_trial_counts(self):
        for key, value in ((('q_learning', 'all', 'CAB'), 1),
                           (('q_learning', str(HORIZONS[0]), 'AA'), 1),
                           (('q_learning', str(HORIZONS[0]), ''), -1),
                           (('q_learning', str(HORIZONS[0]), ''), 0),
                           (('q_learning', str(HORIZONS[0]), ''), 1.5)):
            with self.subTest(key=key, value=value):
                counts = self.counts.copy()
                counts[key] = OrderTotals(value)
                with self.assertRaises(ValueError):
                    aggregate_orders(counts, self.profile)

    def test_csv_round_trip_and_missing_extra_duplicate_tampered_rows(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = root
            write_orders(directory, self.rows)
            check_orders(root, self.rows)
            with (directory / 'delivery_orders.csv').open(encoding='utf-8', newline='') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, list(ORDER_FIELDS))
                self.assertEqual(len(list(reader)), 192)
            mutations = [('missing', self.rows[1:]),
                         ('extra', [*self.rows, dict(self.rows[0], delivered_order='AA')]),
                         ('duplicate', [*self.rows, self.rows[0]])]
            for field, value in (('episodes', 999), ('trials', 999), ('share_pct', '100.000000'),
                                 ('mean_distance_cells', '0.000000'), ('mean_completion_steps', '23.000000')):
                mutations.append((field, [dict(self.rows[0], **{field: value}), *self.rows[1:]]))
            for name, rows in mutations:
                with self.subTest(mutation=name):
                    write_orders(directory, rows)
                    with self.assertRaises(ValueError):
                        check_orders(root, self.rows)

    def test_raw_log_compares_chronological_order_not_just_mask(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'log').mkdir()
            key = ('q_learning', 11, HORIZONS[0], 0)
            for order, mask, success in (('CAB', 7, 1), ('CA', 5, 0), ('', 0, 0)):
                result = (2_023_000, HORIZONS[0], mask, success, order)
                with (root / 'log/test_episodes.csv').open('w', encoding='utf-8', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(TEST_COLUMNS)
                    writer.writerow((*key, *result))
                records = TestLog(root)
                records.match(key, result)
                records.finish()
                with self.assertRaisesRegex(ValueError, 'delivered_order'):
                    TestLog(root).match(key, (*result[:-1], 'ABC' if order != 'ABC' else 'CAB'))
