import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from analysis.rewards import COMPARISON_COLUMNS, compare_rewards
from learning.config import ALGORITHMS, COMPLETION, PER_DELIVERY, PLAN_STEPS, PROFILES
from learning.environment import HORIZONS
from learning.records import LEARNING_COLUMNS, SUMMARY_COLUMNS, TestCounts
from learning.storage import write_manifest


class RewardComparisonTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.baseline = Path(self.directory.name) / 'baseline'
        self.delivery = Path(self.directory.name) / 'delivery'
        self._arm(self.baseline, COMPLETION, 0)
        self._arm(self.delivery, PER_DELIVERY, 1)

    @staticmethod
    def _csv(path, fields, rows):
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _arm(self, root, reward, extra, profile_name='smoke'):
        root.mkdir(exist_ok=True)
        (root / 'model').mkdir(exist_ok=True)
        (root / 'log').mkdir(exist_ok=True)
        profile = PROFILES[profile_name]
        entries = [dict(algorithm=a, train_seed=s, path=f'model/{a}-{s}.json.gz', sha256='0' * 64)
                   for a in ALGORITHMS for s in profile.seeds]
        write_manifest(root, profile_name, entries, reward_mode=reward)
        summary, learning = [], []
        for algorithm in ALGORITHMS:
            for seed in profile.seeds:
                counts = [TestCounts(i + extra, profile.test, 2 * profile.test + i + extra)
                          for i, _ in enumerate(HORIZONS)]
                for horizon, count in zip((*map(str, HORIZONS), 'all'),
                                          (*counts, TestCounts.pooled(counts)), strict=True):
                    values = (algorithm, str(seed), horizon, *count.summary_values())
                    summary.append(dict(zip(SUMMARY_COLUMNS, values, strict=True)))
                for index, checkpoint in enumerate(profile.checkpoints):
                    values = (algorithm, seed, checkpoint,
                              checkpoint * PLAN_STEPS if algorithm == 'dyna_q' else 0,
                              str(index + 1), len(HORIZONS) * extra,
                              len(HORIZONS) * profile.validation,
                              *(extra for _ in HORIZONS))
                    learning.append(dict(zip(LEARNING_COLUMNS, values, strict=True)))
        self._csv(root / 'summary.csv', SUMMARY_COLUMNS, summary)
        self._csv(root / 'log/learning.csv', LEARNING_COLUMNS, learning)

    def test_counts_deltas_figures_and_read_only_check(self):
        rows = compare_rewards(self.baseline, self.delivery, write=True)
        self.assertEqual(len(rows), len(ALGORITHMS) * (len(HORIZONS) + 1))
        all_row = next(row for row in rows if row['horizon'] == 'all')
        self.assertEqual(all_row['completion_successes'], '3')
        self.assertEqual(all_row['per_delivery_successes'], '6')
        self.assertEqual(all_row['completion_trials'], '36')
        self.assertEqual(all_row['per_delivery_requested_orders'], '108')
        self.assertEqual(all_row['success_delta_pp'], '8.333333')
        self.assertEqual(all_row['fulfillment_delta_pp'], '2.777778')
        paths = [self.baseline / 'reward_comparison.csv',
                 self.baseline / 'figures/reward_comparison.svg',
                 self.baseline / 'figures/reward_learning.svg']
        before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths]
        self.assertEqual(compare_rewards(self.baseline, self.delivery, write=False), rows)
        self.assertEqual(before, [(p.read_bytes(), p.stat().st_mtime_ns) for p in paths])

    def test_tampering_missing_duplicate_and_extra_comparison_rows(self):
        original = compare_rewards(self.baseline, self.delivery, write=True)
        changed = [dict(row) for row in original]
        changed[0]['fulfillment_delta_pp'] = '0.000000'
        variants = [changed, original[:-1], original + [original[0]],
                    original + [dict(original[0], horizon='unknown')]]
        for rows in variants:
            with self.subTest(rows=len(rows)):
                self._csv(self.baseline / 'reward_comparison.csv', COMPARISON_COLUMNS, rows)
                with self.assertRaises(ValueError):
                    compare_rewards(self.baseline, self.delivery, write=False)

    def test_rejects_swapped_arms_and_profile_mismatch(self):
        with self.assertRaises(ValueError):
            compare_rewards(self.delivery, self.baseline, write=True)
        self._arm(self.delivery, PER_DELIVERY, 1, profile_name='full')
        with self.assertRaisesRegex(ValueError, 'same profile'):
            compare_rewards(self.baseline, self.delivery, write=True)
        self.assertFalse((self.baseline / 'reward_comparison.csv').exists())

    def test_rejects_stale_summary_and_unmatched_seed(self):
        path = self.delivery / 'summary.csv'
        with path.open(encoding='utf-8', newline='') as stream:
            original = list(csv.DictReader(stream))
        for field, value in (('success_pct', '99.000000'), ('train_seed', '999'),
                             ('delivered_orders', '0'), ('trials', '11')):
            rows = [dict(row) for row in original]
            rows[0][field] = value
            self._csv(path, SUMMARY_COLUMNS, rows)
            with self.subTest(field=field), self.assertRaises(ValueError):
                compare_rewards(self.baseline, self.delivery, write=True)

    def test_rejects_inconsistent_all_summary_and_validation(self):
        path = self.delivery / 'summary.csv'
        with path.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        row = next(row for row in rows if row['horizon'] == 'all')
        row.update(zip(SUMMARY_COLUMNS[3:], TestCounts(7, 36, 79).summary_values(), strict=True))
        self._csv(path, SUMMARY_COLUMNS, rows)
        with self.assertRaisesRegex(ValueError, 'all totals'):
            compare_rewards(self.baseline, self.delivery, write=True)
        self._arm(self.delivery, PER_DELIVERY, 1)
        path = self.delivery / 'log/learning.csv'
        with path.open(encoding='utf-8', newline='') as stream:
            rows = list(csv.DictReader(stream))
        rows[0]['validation_success'] = '2'
        self._csv(path, LEARNING_COLUMNS, rows)
        with self.assertRaisesRegex(ValueError, 'validation totals'):
            compare_rewards(self.baseline, self.delivery, write=True)


if __name__ == '__main__':
    unittest.main()
