"""Versioned JSON artifacts with deterministic compression and strict validation."""
import gzip
import hashlib
import json
import math
import re
import zlib
from pathlib import Path

from .config import ALGORITHMS, ALPHA, COMPLETION, PLAN_STEPS, PROFILES, REWARD_MODES
from .environment import (A, ACTION_COUNT, B, C, BUSY_PASS, CELL_COUNT, D, EAST, ENV_ID, FLIP,
                          GATES, GRID, HEIGHT, HORIZONS, LOAD_A, LOAD_B, LOAD_C, NORTH,
                          LOAD_COUNT, MASK_COUNT, OTHER_PASS, Q_SIZE, SOUTH, WEST, WIDTH)


def _settings(profile_name, reward_mode=COMPLETION):
    if not isinstance(profile_name, str) or profile_name not in PROFILES:
        raise ValueError(f'manifest profile: unknown profile {profile_name!r}')
    if type(reward_mode) is not str or reward_mode not in REWARD_MODES:
        raise ValueError(f'manifest reward: unknown reward {reward_mode!r}')
    profile = PROFILES[profile_name]
    return {
        'algorithms': list(ALGORITHMS),
        'seeds': list(profile.seeds),
        'real_budget': profile.budget,
        'checkpoints': list(profile.checkpoints),
        'alpha': ALPHA,
        'discount': 1.0,
        'initial_q': 0.0,
        'q_size': Q_SIZE,
        'q_index': f'(((((t*{CELL_COUNT}+pos)*{MASK_COUNT}+mask)*{LOAD_COUNT}+load)*2+busy)*{ACTION_COUNT}+a)',
        'environment': {
            'grid': list(GRID),
            'width': WIDTH,
            'height': HEIGHT,
            'cell_count': CELL_COUNT,
            'coordinates': 'zero_based_row_column',
            'position_index': f'row*{WIDTH}+column',
            'shelf': '#',
            'locations': {name: {'position': pos, 'row': pos // WIDTH,
                                 'column': pos % WIDTH}
                          for name, pos in (('D', D), ('A', A), ('B', B), ('C', C))},
            'actions': {'NORTH': NORTH, 'EAST': EAST, 'SOUTH': SOUTH,
                        'WEST': WEST, 'LOAD_A': LOAD_A, 'LOAD_B': LOAD_B, 'LOAD_C': LOAD_C},
            'mask_count': MASK_COUNT,
            'load_count': LOAD_COUNT,
            'delivery_bits': {'A': 1, 'B': 2, 'C': 4},
            'cargo_codes': {'empty': 0, 'A': 1, 'B': 2, 'C': 3},
            'all_delivered_mask': 7,
            'action_count': ACTION_COUNT,
            'gates': [{'order': name, 'positions': list(gate), 'bidirectional': True}
                      for name, gate in zip(('A', 'B'), GATES)],
            'gate_pass_probability': {
                'busy': BUSY_PASS,
                'other': OTHER_PASS,
            },
            'congestion_flip_probability': FLIP,
            'transition_order': ['passage_or_pickup', 'automatic_delivery',
                                 'congestion_flip', 'decrement_time'],
            'pickup': 'empty_at_D_pending_orders_only',
            'movement': 'in_bounds_cardinal_nonshelf_no_wait',
        },
        'shaping': {'delivered': 0.25, 'loaded': 0.125, 'terminal': 0.0},
        'epsilon': {'initial': 1.0, 'final': 0.05, 'decay_budget_fraction': 0.7,
                    'expected_sarsa_target': 'next_real_step'},
        'training': {
            'horizons': list(HORIZONS),
            'initial_horizon': 'uniform',
            'initial_congestion': 'uniform',
            'environment_seed': '10*train_seed',
            'behavior_seed': '10*train_seed+1',
            'planning_seed': '10*train_seed+2',
            'greedy_ties': 'uniform',
            'reward': reward_mode,
            'terminal_bootstrap': 0.0,
        },
        'planning': {'steps_per_real_step': PLAN_STEPS,
                     'pair_sampling': 'uniform_observed_pairs',
                     'outcome_sampling': 'empirical_frequencies'},
        'evaluation': {
            'horizons': list(HORIZONS),
            'validation_per_horizon': profile.validation,
            'test_per_horizon': profile.test,
            'validation_seed': '1000000+1000*horizon+episode',
            'test_seed': '2000000+1000*horizon+episode',
            'episode_index_start': 0,
            'initial_congestion': 'first_random_less_than_0.5_is_A',
            'random_draws_per_step': ['passage', 'congestion_flip'],
            'greedy_ties': 'lowest_action_id',
            'shaping': False,
        },
    }


def _validate_entry(entry, location):
    if type(entry) is not dict or set(entry) != {'algorithm', 'train_seed', 'path', 'sha256'}:
        raise ValueError(f'{location}: expected algorithm, train_seed, path, sha256')
    algorithm, seed = entry['algorithm'], entry['train_seed']
    if type(algorithm) is not str or algorithm not in ALGORITHMS:
        raise ValueError(f'{location}.algorithm: invalid algorithm {algorithm!r}')
    if type(seed) is not int:
        raise ValueError(f'{location}.train_seed: expected integer')
    expected_path = f'model/{algorithm}-{seed}.json.gz'
    if type(entry['path']) is not str or entry['path'] != expected_path:
        raise ValueError(f'{location}.path: expected {expected_path!r}')
    if type(entry['sha256']) is not str or re.fullmatch(r'[0-9a-f]{64}', entry['sha256']) is None:
        raise ValueError(f'{location}.sha256: expected 64 lowercase hexadecimal digits')
    return algorithm, seed


def _validate_entries(entries, profile_name, location):
    if type(entries) is not list:
        raise ValueError(f'{location}: expected model entry array')
    expected = {(algorithm, seed) for algorithm in ALGORITHMS
                for seed in PROFILES[profile_name].seeds}
    seen = set()
    for index, entry in enumerate(entries):
        key = _validate_entry(entry, f'{location}[{index}]')
        if key in seen:
            raise ValueError(f'{location}: duplicate model {key!r}')
        if key not in expected:
            raise ValueError(f'{location}: unexpected model {key!r}')
        seen.add(key)
    missing = expected - seen
    if missing:
        raise ValueError(f'{location}: missing models {sorted(missing)!r}')


def _validate_q(q, location):
    if type(q) is not list or len(q) != Q_SIZE:
        raise ValueError(f'{location}.q: expected array of length {Q_SIZE}')
    for index, value in enumerate(q):
        if type(value) not in (int, float) or (type(value) is float and not math.isfinite(value)):
            raise ValueError(f'{location}.q[{index}]: expected finite numeric value (not bool)')


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key {key!r}')
        result[key] = value
    return result


def _parse_json(data, location):
    try:
        return json.loads(data, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as exc:
        raise ValueError(f'{location}: invalid JSON: {exc}') from exc


def _read_bytes(path):
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f'{path}: cannot read: {exc}') from exc


def save_model(root: Path, algorithm: str, seed: int, q) -> dict:
    """Save the final Q table without rounding; output directories must exist."""
    entry = {'algorithm': algorithm, 'train_seed': seed,
             'path': f'model/{algorithm}-{seed}.json.gz', 'sha256': '0' * 64}
    _validate_entry(entry, 'model entry')
    path = root / entry['path']
    _validate_q(q, str(path))
    payload = json.dumps({'q': q}, allow_nan=False, separators=(',', ':')).encode('utf-8')
    # Explicit filename and mtime avoid embedding paths or wall-clock timestamps.
    with path.open('wb') as stream:
        with gzip.GzipFile(filename='', mode='wb', fileobj=stream, mtime=0) as compressed:
            compressed.write(payload)
    entry['sha256'] = hashlib.sha256(_read_bytes(path)).hexdigest()
    return entry


def write_manifest(root: Path, profile_name: str, entries, reward_mode=COMPLETION) -> None:
    """Write frozen settings, reward identity and the complete model inventory."""
    settings = _settings(profile_name, reward_mode)
    path = root / 'model/manifest.json'
    _validate_entries(entries, profile_name, f'{path}.models')
    manifest = {'format_version': 1, 'environment': ENV_ID,
                'profile': profile_name, 'settings': settings, 'models': entries}
    path.write_text(json.dumps(manifest, allow_nan=False, sort_keys=True, indent=2) + '\n',
                    encoding='utf-8')


def read_manifest(root: Path, *, expected_reward=None) -> tuple[str, str, list]:
    """Reject incompatible settings, wrong reward arms and incomplete inventories."""
    path = root / 'model/manifest.json'
    if expected_reward is not None and (type(expected_reward) is not str
                                        or expected_reward not in REWARD_MODES):
        raise ValueError(f'{path}: unknown expected reward {expected_reward!r}')
    manifest = _parse_json(_read_bytes(path), str(path))
    keys = {'format_version', 'environment', 'profile', 'settings', 'models'}
    if type(manifest) is not dict or set(manifest) != keys:
        raise ValueError(f'{path}: expected manifest keys {sorted(keys)!r}')
    if type(manifest['format_version']) is not int or manifest['format_version'] != 1:
        raise ValueError(f'{path}.format_version: expected integer 1')
    if manifest['environment'] != ENV_ID:
        raise ValueError(f'{path}.environment: expected {ENV_ID}')
    profile_name = manifest['profile']
    declared_settings = manifest['settings']
    training = declared_settings.get('training') if type(declared_settings) is dict else None
    if type(training) is not dict or 'reward' not in training:
        raise ValueError(f'{path}.settings.training.reward: missing reward identity')
    reward_mode = training['reward']
    try:
        settings = _settings(profile_name, reward_mode)
    except ValueError as exc:
        raise ValueError(f'{path}: {exc}') from exc
    if expected_reward is not None and reward_mode != expected_reward:
        raise ValueError(f'{path}.settings.training.reward: expected {expected_reward!r}, '
                         f'got {reward_mode!r}')
    # JSON encodings distinguish booleans from numbers, unlike Python equality.
    actual = json.dumps(manifest['settings'], sort_keys=True, separators=(',', ':'))
    expected = json.dumps(settings, sort_keys=True, separators=(',', ':'))
    if actual != expected:
        raise ValueError(f'{path}.settings: does not match frozen {profile_name!r} settings')
    entries = manifest['models']
    _validate_entries(entries, profile_name, f'{path}.models')
    return profile_name, reward_mode, entries


def load_model(root: Path, entry) -> list:
    """Check the compressed-file digest and restore a finite, correctly sized Q table."""
    _validate_entry(entry, 'model entry')
    path = root / entry['path']
    compressed = _read_bytes(path)
    if hashlib.sha256(compressed).hexdigest() != entry['sha256']:
        raise ValueError(f'{path}: SHA-256 mismatch')
    try:
        payload = gzip.decompress(compressed)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(f'{path}: invalid gzip: {exc}') from exc
    model = _parse_json(payload, str(path))
    if type(model) is not dict or set(model) != {'q'}:
        raise ValueError(f'{path}: expected exactly one JSON key: q')
    _validate_q(model['q'], str(path))
    return model['q']
