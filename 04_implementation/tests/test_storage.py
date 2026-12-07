import gzip
import hashlib
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from learning.config import ALGORITHMS, COMPLETION, PER_DELIVERY, PROFILES, REWARD_MODES
from learning.environment import Q_SIZE
from learning.storage import load_model, read_manifest, write_manifest
from analysis.replay import replay
from analysis.results import generate


class ArtifactContractTest(unittest.TestCase):
    def test_manifest_declares_grid_and_rejects_old_environment(self):
        entries = [{'algorithm': algorithm, 'train_seed': 11,
                    'path': f'model/{algorithm}-11.json.gz', 'sha256': '0' * 64}
                   for algorithm in ALGORITHMS]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'model').mkdir()
            write_manifest(root, 'smoke', entries)
            self.assertEqual(read_manifest(root), ('smoke', COMPLETION, entries))
            path = root / 'model/manifest.json'
            manifest = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(manifest['environment'], 'warehouse-grid-v4')
            settings = manifest['settings']
            self.assertEqual(settings['q_size'], Q_SIZE)
            self.assertEqual(settings['q_index'], '(((((t*100+pos)*8+mask)*4+load)*2+busy)*7+a)')
            self.assertEqual(settings['training']['horizons'], [23, 25, 27])
            self.assertEqual(settings['evaluation']['horizons'], [23, 25, 27])
            self.assertEqual(settings['training']['reward'], 'all_three_delivered')
            environment = settings['environment']
            self.assertEqual((environment['width'], environment['height']), (10, 10))
            self.assertEqual(environment['locations']['C'], {'position': 40, 'row': 4, 'column': 0})
            self.assertEqual(environment['actions']['LOAD_C'], 6)
            self.assertEqual(environment['action_count'], 7)
            self.assertEqual(environment['mask_count'], 8)
            self.assertEqual(environment['load_count'], 4)
            self.assertEqual(environment['delivery_bits'], {'A': 1, 'B': 2, 'C': 4})
            self.assertEqual(environment['cargo_codes'], {'empty': 0, 'A': 1, 'B': 2, 'C': 3})
            self.assertEqual(environment['all_delivered_mask'], 7)
            self.assertEqual(environment['gate_pass_probability'], {'busy': 0.2, 'other': 0.85})
            self.assertEqual([gate['positions'] for gate in environment['gates']],
                             [[22, 23], [65, 66]])
            for old in ('warehouse-v1', 'warehouse-grid-v2', 'warehouse-grid-v3'):
                manifest['environment'] = old
                path.write_text(json.dumps(manifest), encoding='utf-8')
                with self.assertRaises(ValueError):
                    read_manifest(root)
            manifest['environment'] = 'warehouse-grid-v4'
            environment['gate_pass_probability']['busy'] = 1.0
            path.write_text(json.dumps(manifest), encoding='utf-8')
            with self.assertRaises(ValueError):
                read_manifest(root)

    def test_frozen_completion_manifest_round_trips_without_byte_changes(self):
        original = Path(__file__).resolve().parents[2] / '05_analysis/model/manifest.json'
        before = original.read_bytes()
        manifest = json.loads(before)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'model').mkdir()
            write_manifest(root, manifest['profile'], manifest['models'])
            self.assertEqual((root / 'model/manifest.json').read_bytes(), before)
            self.assertEqual(read_manifest(root, expected_reward=COMPLETION),
                             (manifest['profile'], COMPLETION, manifest['models']))

    def test_reward_identity_and_shared_settings_for_both_arms(self):
        entries = [{'algorithm': algorithm, 'train_seed': seed,
                    'path': f'model/{algorithm}-{seed}.json.gz', 'sha256': '0' * 64}
                   for algorithm in ALGORITHMS for seed in PROFILES['smoke'].seeds]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'model').mkdir()
            path = root / 'model/manifest.json'
            settings = {}
            for reward in REWARD_MODES:
                with self.subTest(reward=reward):
                    write_manifest(root, 'smoke', entries, reward_mode=reward)
                    self.assertEqual(read_manifest(root), ('smoke', reward, entries))
                    self.assertEqual(read_manifest(root, expected_reward=reward),
                                     ('smoke', reward, entries))
                    other = PER_DELIVERY if reward == COMPLETION else COMPLETION
                    with self.assertRaisesRegex(ValueError, 'expected .*got'):
                        read_manifest(root, expected_reward=other)
                    # Reject a swapped arm before trying any Q table or derived CSV.
                    for reader in (replay, generate):
                        with self.assertRaisesRegex(ValueError, 'expected .*got'):
                            reader(root, expected_reward=other)
                        with self.assertRaisesRegex(ValueError, 'profile full'):
                            reader(root, require_full=True, expected_reward=reward)
                    settings[reward] = json.loads(path.read_text())['settings']
                    self.assertEqual(settings[reward]['training'].pop('reward'), reward)
            self.assertEqual(settings[COMPLETION], settings[PER_DELIVERY])

    def test_manifest_rejects_missing_unknown_or_tampered_reward_settings(self):
        entries = [{'algorithm': algorithm, 'train_seed': 11,
                    'path': f'model/{algorithm}-11.json.gz', 'sha256': '0' * 64}
                   for algorithm in ALGORITHMS]
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'model').mkdir()
            path = root / 'model/manifest.json'
            write_manifest(root, 'smoke', entries, reward_mode=PER_DELIVERY)
            valid = path.read_text()
            for invalid in (None, True, 1, [], {}, 'per_order', 'ALL_THREE_DELIVERED'):
                with self.subTest(reward=invalid):
                    manifest = json.loads(valid)
                    manifest['settings']['training']['reward'] = invalid
                    path.write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(ValueError, 'reward'):
                        read_manifest(root)
                    with self.assertRaisesRegex(ValueError, 'reward'):
                        write_manifest(root, 'smoke', entries, reward_mode=invalid)
            for container in ('reward', 'training', 'settings'):
                manifest = json.loads(valid)
                if container == 'reward':
                    del manifest['settings']['training']['reward']
                elif container == 'training':
                    manifest['settings']['training'] = []
                else:
                    manifest['settings'] = None
                path.write_text(json.dumps(manifest))
                with self.subTest(missing=container), self.assertRaisesRegex(ValueError, 'reward identity'):
                    read_manifest(root)
            for key, value in (('alpha', 0.2), ('discount', True)):
                manifest = json.loads(valid)
                manifest['settings'][key] = value
                path.write_text(json.dumps(manifest))
                with self.subTest(tampered=key), self.assertRaisesRegex(ValueError, 'frozen'):
                    read_manifest(root, expected_reward=PER_DELIVERY)
            path.write_text(valid)
            for invalid in (True, 1, [], {}, 'per_order'):
                with self.subTest(expected=invalid), self.assertRaisesRegex(ValueError, 'expected reward'):
                    read_manifest(root, expected_reward=invalid)

    def test_compare_rejects_swapped_arms_and_profile_mismatch_before_replay(self):
        script = Path(__file__).resolve().parents[2] / 'run.py'
        with TemporaryDirectory() as temporary:
            baseline, per_delivery = (Path(temporary) / name for name in ('baseline', 'per_delivery'))
            for root in (baseline, per_delivery):
                (root / 'model').mkdir(parents=True)
            for baseline_reward, other_reward, other_profile, message in (
                    (PER_DELIVERY, COMPLETION, 'smoke', 'expected'),
                    (COMPLETION, COMPLETION, 'smoke', 'expected'),
                    (COMPLETION, PER_DELIVERY, 'full', 'profiles must match')):
                for root, reward, profile in ((baseline, baseline_reward, 'smoke'),
                                               (per_delivery, other_reward, other_profile)):
                    entries = [{'algorithm': algorithm, 'train_seed': seed,
                                'path': f'model/{algorithm}-{seed}.json.gz', 'sha256': '0' * 64}
                               for algorithm in ALGORITHMS for seed in PROFILES[profile].seeds]
                    write_manifest(root, profile, entries, reward_mode=reward)
                result = subprocess.run(
                    [sys.executable, '-B', '-S', str(script), 'compare',
                     '--baseline', str(baseline), '--per-delivery', str(per_delivery)],
                    capture_output=True, text=True, check=False)
                with self.subTest(baseline=baseline_reward, other=other_reward, profile=other_profile):
                    self.assertEqual(result.returncode, 1, result.stderr)
                    self.assertIn(message, result.stderr)
                    self.assertNotIn('VERIFIED', result.stdout)

    def test_rejects_old_q_dimensions_even_with_valid_digest(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'model').mkdir()
            relative = 'model/q_learning-11.json.gz'
            payload = gzip.compress(json.dumps({'q': [0.0] * 273600}).encode())
            (root / relative).write_bytes(payload)
            entry = {'algorithm': 'q_learning', 'train_seed': 11,
                     'path': relative, 'sha256': hashlib.sha256(payload).hexdigest()}
            with self.assertRaises(ValueError):
                load_model(root, entry)
