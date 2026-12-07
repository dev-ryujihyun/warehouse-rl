import csv
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from learning.environment import D, EAST, LOAD_A, LOAD_C, NORTH, Q_SIZE, WEST, offset
from learning.evaluation import rollout, scenario_seed
from learning.records import SUMMARY_COLUMNS, TEST_COLUMNS, TestCounts, TestLog
from analysis.orders import OrderTotals
from analysis.replay import replay_horizon


class DeliveryOrderTest(unittest.TestCase):
    def test_unloads_determine_order_not_pickups_or_final_mask_sort(self):
        # C direct, then back to D and around the A gate. No stochastic passage.
        actions = (LOAD_C, WEST, WEST, WEST, WEST, EAST, EAST, EAST, EAST,
                   LOAD_A, WEST, WEST, WEST, NORTH, NORTH, EAST)
        positions = (D, D, 43, 42, 41, 40, 41, 42, 43, D, D, 43, 42, 41, 31, 21)
        q = [0.0] * Q_SIZE
        for horizon, expected_load, expected_order in ((10, 1, 'C'), (16, 0, 'CA')):
            for i, (pos, action) in enumerate(zip(positions[:horizon], actions)):
                mask = 0 if i < 5 else 4
                cargo = 3 if 1 <= i < 5 else int(i >= 10)
                for busy in (0, 1):
                    q[offset((horizon - i, pos, mask, cargo, busy)) + action] = 1.0
            final, order, distance = rollout(q, horizon, seed=11)
            self.assertEqual((final[3], order), (expected_load, expected_order))
            # Two stationary pickups; the four-cell return to D counts in full.
            self.assertEqual(distance, horizon - 2)

    def test_replay_counts_unloads_including_partial_and_zero_trials(self):
        q = [0.0] * Q_SIZE
        actions = (LOAD_C, WEST, WEST, WEST, WEST, EAST, EAST, EAST, EAST, LOAD_A)
        positions = (D, D, 43, 42, 41, 40, 41, 42, 43, D)
        for i, (pos, action) in enumerate(zip(positions, actions)):
            for busy in (0, 1):
                mask = 0 if i < 5 else 4
                cargo = 3 if 1 <= i < 5 else 0
                q[offset((10 - i, pos, mask, cargo, busy)) + action] = 1.0
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'log').mkdir()
            with (root / 'log/test_episodes.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(TEST_COLUMNS)
                for horizon, trials in ((10, 2), (1, 1)):
                    for episode in range(trials):
                        seed = scenario_seed(horizon, episode, test=True)
                        final, order, _ = rollout(q, horizon, seed)
                        writer.writerow(('q_learning', 11, horizon, episode, seed,
                                         horizon - final[0], final[2], 0, order))
            log = TestLog(root)
            orders = defaultdict(OrderTotals)
            partial = replay_horizon(q, log, 'q_learning', 11, 10, 2, orders)
            zero = replay_horizon(q, log, 'q_learning', 11, 1, 1, orders)
            log.finish()
        self.assertEqual(partial, TestCounts(0, 2, 2))
        self.assertEqual(zero, TestCounts(0, 1, 0))
        pooled = TestCounts.pooled((partial, zero))
        self.assertEqual(pooled, TestCounts(0, 3, 2))
        self.assertEqual(pooled.requested_orders, 9)
        self.assertAlmostEqual(pooled.fulfillment_pct, 100 * 2 / 9)
        self.assertEqual(dict(zip(SUMMARY_COLUMNS[3:], pooled.summary_values())),
                         {'successes': '0', 'trials': '3', 'success_pct': '0.000000',
                          'delivered_orders': '2', 'requested_orders': '9',
                          'fulfillment_pct': '22.222222'})
