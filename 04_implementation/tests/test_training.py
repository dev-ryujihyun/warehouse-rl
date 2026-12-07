import unittest
from unittest.mock import Mock

from learning.config import ALPHA, COMPLETION, PER_DELIVERY
from learning.environment import A, B, C, D, EAST, LOAD_A, LOAD_B, LOAD_C, Q_SIZE, SOUTH, WEST, offset
from learning.training import BASE_REWARD, EmpiricalModel, behavior, potential, update


class LearningTest(unittest.TestCase):
    def test_base_credit_survives_timeout_only_for_per_delivery(self):
        # Pick up C, deliver C and A, then finish B or run out of time still carrying it.
        prefix = [(27, D, 0, 0, 0), (26, D, 0, 3, 0), (22, C, 4, 0, 0),
                  (18, D, 4, 0, 0), (17, D, 4, 1, 0), (13, A, 5, 0, 0),
                  (9, D, 5, 0, 0), (8, D, 5, 2, 0)]
        for end, expected in [((0, D, 5, 2, 0), (0, 2/3)),
                              ((0, B, 7, 0, 0), (1, 1))]:
            for mode, total in zip((COMPLETION, PER_DELIVERY), expected):
                credit = BASE_REWARD[mode]
                self.assertEqual(credit(5, 5), 0)  # No payment for carrying or waiting.
                self.assertAlmostEqual(credit(5, 7), 1 if mode == COMPLETION else 1/3)
                path = prefix + [end]
                self.assertAlmostEqual(sum(credit(s[2], nxt[2]) + potential(nxt) - potential(s)
                                           for s, nxt in zip(path, path[1:])), total)

    def test_no_bootstrap_from_terminal_q(self):
        for expected_eps in (None, 0.5):
            for nxt in ((0, A, 1, 0, 0), (3, A, 7, 0, 0), (0, C, 4, 0, 0)):
                with self.subTest(expected_eps=expected_eps, nxt=nxt):
                    q = [100.0] * Q_SIZE
                    update(q, 0, nxt, 0.75, True, expected_eps)
                    self.assertAlmostEqual(q[0], 100 + ALPHA * (0.75 - 100))

    def test_expectation_and_max_exclude_illegal_actions(self):
        q = [100.0] * Q_SIZE
        s = (14, 23, 0, 1, 0)  # North is a shelf; pickups are illegal.
        for a, value in ((EAST, 0.0), (SOUTH, 1.0), (WEST, 2.0)):
            q[offset(s) + a] = value
        q[0] = q[1] = 0.0
        update(q, 0, s, 0.0, False, 0.25)
        update(q, 1, s, 0.0, False)
        self.assertAlmostEqual(q[0], ALPHA * 1.75)
        self.assertAlmostEqual(q[1], ALPHA * 2.0)

    def test_pickup_mask_excludes_moves_and_delivered_order(self):
        q = [100.0] * Q_SIZE
        s = (4, D, 4, 0, 0)  # C completed: A and B remain, not just C.
        q[offset(s) + LOAD_A] = 0.0
        q[offset(s) + LOAD_B] = 2.0
        q[0] = q[1] = 0.0
        update(q, 0, s, 0.0, False, 0.75)
        update(q, 1, s, 0.0, False)
        self.assertAlmostEqual(q[0], ALPHA * 1.25)
        self.assertAlmostEqual(q[1], ALPHA * 2.0)

    def test_empirical_distribution_retains_both_outcomes(self):
        model = EmpiricalModel()
        passed = ((3, A, 1, 0, 0), 0.125, False)
        blocked = ((3, 23, 0, 1, 0), 0.0, False)
        key = offset((4, 23, 0, 1, 0)) + WEST
        for out in (passed, blocked, passed):
            model.observe(key, out)
        rng = Mock()
        rng.choice.side_effect = lambda pairs: pairs[0]
        rng.randrange.side_effect = [0, 1, 2]
        self.assertEqual([model.sample(rng) for _ in range(3)],
                         [(key, passed), (key, passed), (key, blocked)])
        self.assertEqual(model.pairs, [key])
        rng.randrange.assert_called_with(3)

    def test_behavior_masks_exploration_and_exploitation(self):
        q = [100.0] * Q_SIZE
        s = (14, 23, 0, 1, 0)
        for action, value in ((EAST, 0.0), (SOUTH, 1.0), (WEST, 2.0)):
            q[offset(s) + action] = value
        rng = Mock()
        rng.random.return_value = 0.5
        rng.choice.side_effect = lambda actions: actions[0]
        self.assertEqual(behavior(q, s, 0.0, rng), WEST)
        rng.choice.assert_called_with([WEST])
        self.assertEqual(behavior(q, s, 1.0, rng), EAST)
        rng.choice.assert_called_with((EAST, SOUTH, WEST))
        depot = (27, D, 5, 0, 0)
        self.assertEqual(behavior(q, depot, 0.0, rng), LOAD_B)
        self.assertEqual(behavior(q, depot, 1.0, rng), LOAD_B)
        depot = (27, D, 3, 0, 0)
        self.assertEqual(behavior(q, depot, 0.0, rng), LOAD_C)
        self.assertEqual(behavior(q, depot, 1.0, rng), LOAD_C)
