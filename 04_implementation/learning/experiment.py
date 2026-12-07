"""Train every predeclared seed; export raw observations before aggregating."""
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
from itertools import product
from pathlib import Path

from analysis.results import generate
from .config import ALGORITHMS, COMPLETION, PROFILES, REWARD_MODES
from .evaluation import episodes
from .records import LEARNING_COLUMNS, TEST_COLUMNS
from .storage import save_model, write_manifest
from .training import train


def _fit(root, profile, reward_mode, pair):
    algorithm, seed = pair
    q, rows = train(algorithm, seed, profile, reward_mode=reward_mode)
    entry = save_model(root, algorithm, seed, q)
    test_rows = [(algorithm, seed, *row) for row in episodes(q, profile.test, test=True)]
    return entry, rows, test_rows


def run_experiment(root: Path, profile_name: str, reward_mode=COMPLETION, jobs=1) -> None:
    profile = PROFILES[profile_name]
    if reward_mode not in REWARD_MODES or jobs < 1:
        raise ValueError('expected a supported reward and at least one worker')
    # Exclusive create: never truncate a previous submission or a partial run.
    root.mkdir(parents=True, exist_ok=False)
    for subdir in ('log', 'model', 'figures'):
        (root / subdir).mkdir()
    entries = []
    fit = partial(_fit, root, profile, reward_mode)
    pairs = list(product(ALGORITHMS, profile.seeds))
    workers = min(jobs, len(pairs))
    with ((ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as pool,
          (root / 'log/learning.csv').open('w', encoding='utf-8', newline='') as learning,
          (root / 'log/test_episodes.csv').open('w', encoding='utf-8', newline='') as test):
        checkpoints = csv.DictWriter(learning, fieldnames=LEARNING_COLUMNS)
        checkpoints.writeheader()
        trials = csv.writer(test)
        trials.writerow(TEST_COLUMNS)
        for entry, rows, test_rows in (pool.map(fit, pairs) if pool else map(fit, pairs)):
            checkpoints.writerows(rows)
            trials.writerows(test_rows)
            entries.append(entry)
            print(f'{reward_mode} {entry["algorithm"]} seed={entry["train_seed"]}: '
                  f'real={profile.budget} planning={rows[-1]["planning_updates"]}', flush=True)
    write_manifest(root, profile_name, entries, reward_mode)
    generate(root)
