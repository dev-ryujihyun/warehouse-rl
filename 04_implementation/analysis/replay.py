"""Audit the declared sample, replay each held-out episode and reconcile the counts."""
from collections import defaultdict
from math import isfinite
from pathlib import Path

from learning.config import ALGORITHMS, PLAN_STEPS, PROFILES
from learning.environment import ALL_DELIVERED, HORIZONS
from learning.evaluation import rollout, scenario_seed
from .orders import OrderTotals, aggregate_orders, check_orders
from learning.records import LEARNING_COLUMNS, SUMMARY_COLUMNS, Records, TestCounts, TestLog
from learning.storage import load_model, read_manifest


def check_learning(records, algorithm, seed, profile):
    previous = 0.0
    for n in profile.checkpoints:
        key = (algorithm, seed, n)
        row = records.take(*key)
        expected_plan = PLAN_STEPS * n if algorithm == 'dyna_q' else 0
        try:
            sec = float(row['train_seconds'])
            wins = [int(row[f'validation_success_h{h}']) for h in HORIZONS]
            ok = (isfinite(sec) and sec >= previous and int(row['planning_updates']) == expected_plan
                  and all(0 <= x <= profile.validation for x in wins)
                  and int(row['validation_success']) == sum(wins)
                  and int(row['validation_trials']) == len(HORIZONS) * profile.validation)
        except ValueError:
            ok = False
        if not ok:
            raise ValueError(f'{records.path}: invalid checkpoint {key}')
        previous = sec


def replay_horizon(q, test_log, algorithm, seed, horizon, trials, order_totals, *, traces=None):
    """Check each test run before measuring it; the offline viewer can retain its path."""
    counts = TestCounts()
    for j in range(trials):
        scenario = scenario_seed(horizon, j, test=True)
        trace = None if traces is None else []
        state, order, distance = rollout(q, horizon, scenario, trace=trace)
        steps = horizon - state[0]
        success = int(state[2] == ALL_DELIVERED)
        test_log.match((algorithm, seed, horizon, j),
                       (scenario, steps, state[2], success, order))
        counts.successes += success
        counts.trials += 1
        counts.delivered_orders += state[2].bit_count()
        order_totals[algorithm, str(horizon), order].add(distance, steps)
        if traces is not None:
            traces.append(trace)
    return counts


def replay(root: Path, *, require_full: bool = False, expected_reward=None):
    name, _, entries = read_manifest(root, expected_reward=expected_reward)
    if require_full and name != 'full':
        raise ValueError(f'{root}/model/manifest.json: default submission must use profile full')
    profile = PROFILES[name]
    learning = Records(root / 'log/learning.csv', LEARNING_COLUMNS, LEARNING_COLUMNS[:3])
    test = TestLog(root)
    summary = Records(root / 'summary.csv', SUMMARY_COLUMNS, SUMMARY_COLUMNS[:3])
    totals = {algo: [] for algo in ALGORITHMS}
    order_totals = defaultdict(OrderTotals)
    for entry in entries:
        algorithm, seed = entry['algorithm'], entry['train_seed']
        q = load_model(root, entry)
        check_learning(learning, algorithm, seed, profile)
        counts = {h: replay_horizon(q, test, algorithm, seed, h, profile.test, order_totals)
                  for h in HORIZONS}
        counts['all'] = TestCounts.pooled(counts.values())
        for horizon, count in counts.items():
            key = (algorithm, seed, horizon)
            row = summary.take(*key)
            expected = count.summary_values()
            if tuple(row[col] for col in SUMMARY_COLUMNS[3:]) != expected:
                raise ValueError(f'{summary.path}: {key}: replayed {expected}')
        totals[algorithm].append(counts['all'])
    for records in (test, summary, learning):
        records.finish()
    check_orders(root, aggregate_orders(order_totals, profile))
    return name, len(entries), {algorithm: TestCounts.pooled(counts)
                                for algorithm, counts in totals.items()}
