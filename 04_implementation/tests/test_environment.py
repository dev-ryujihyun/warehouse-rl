import unittest
from collections import deque
from itertools import permutations
from unittest.mock import Mock

from learning.environment import (
    A, ACTION_COUNT, B, C, CELL_COUNT, D, EAST, ENV_ID, GATES, GRID, HEIGHT,
    HORIZONS, LOAD_A, LOAD_B, LOAD_C, NORTH, Q_SIZE, SOUTH, WEST, WIDTH,
    initial, legal, offset, outcomes, pass_probability, step, terminal,
)
from learning.evaluation import baselines, scenario_seed


class WarehouseTest(unittest.TestCase):
    # Every station has a four-edge direct trip; returning reverses its actions.
    trips = ((WEST, NORTH, NORTH, WEST), (EAST, SOUTH, SOUTH, EAST),
             (WEST, WEST, WEST, WEST))
    route = (LOAD_A, WEST, NORTH, NORTH, WEST, EAST, SOUTH, SOUTH,
             EAST, LOAD_B, EAST, SOUTH, SOUTH, EAST, WEST, NORTH, NORTH,
             WEST, LOAD_C, WEST, WEST, WEST, WEST)

    def test_delivery_on_last_step_and_early_delivery(self):
        for order in permutations(range(3)):
            for horizon in (23, 27):
                rng = Mock()
                rng.random.side_effect = [0.0, 0.9] * 23
                s = (horizon, D, 0, 0, 0)
                mask = 0
                for index, station in enumerate(order):
                    s = step(s, (LOAD_A, LOAD_B, LOAD_C)[station], rng)
                    self.assertEqual(s[3], station + 1)
                    for action in self.trips[station]:
                        s = step(s, action, rng)
                    mask |= 1 << station
                    self.assertEqual(s[2:4], (mask, 0))
                    self.assertEqual(terminal(s), index == 2)
                    if index < 2:
                        for action in reversed(self.trips[station]):
                            s = step(s, (action + 2) % 4, rng)
                self.assertEqual(s, (horizon - 23, (A, B, C)[order[-1]], 7, 0, 0))
                self.assertEqual(legal(s), ())
                self.assertEqual(rng.random.call_count, 46)
                with self.assertRaises(ValueError):
                    step(s, WEST, rng)

    def test_blocked_reverse_crossing_costs_deadline(self):
        rng = Mock()
        # The sixth action is the congested return through A's gate.
        rng.random.side_effect = [0.0, 0.9] * 5 + [0.2, 0.15] + [0.0, 0.9] * 17
        s = (23, D, 0, 0, 0)
        actions = self.route[:6] + (EAST,) + self.route[6:-1]
        for action in actions:
            s = step(s, action, rng)
        self.assertEqual(s, (0, 41, 3, 3, 0))
        self.assertEqual(legal(s), ())

    def test_grid_coordinates_actions_and_indexing(self):
        self.assertEqual(ENV_ID, 'warehouse-grid-v4')
        self.assertEqual(GRID, (
            '..........', '.####.###.', '..A...#...', '..#.#.#.#.',
            'C...D.....', '.##.#.#.#.', '...#..B...', '.###.###..',
            '....#..##.', '..........'))
        self.assertEqual((WIDTH, HEIGHT, CELL_COUNT, ACTION_COUNT), (10, 10, 100, 7))
        self.assertEqual((D, A, B, C), (44, 22, 66, 40))
        self.assertEqual(GATES, ((22, 23), (65, 66)))
        self.assertEqual(HORIZONS, (23, 25, 27))
        self.assertEqual((NORTH, EAST, SOUTH, WEST, LOAD_A, LOAD_B, LOAD_C), tuple(range(7)))
        self.assertEqual(Q_SIZE, 1254400)
        self.assertEqual(offset((27, 99, 7, 3, 1)) + LOAD_C, Q_SIZE - 1)
        # Exhaustive dense encoding includes unused shelf/terminal slots.
        for t in range(28):
            for pos in range(100):
                for mask in range(8):
                    for load in range(4):
                        for busy in range(2):
                            expected = (((t * 100 + pos) * 8 + mask) * 4 + load) * 2 + busy
                            self.assertEqual(offset((t, pos, mask, load, busy)), expected * 7)

    def test_bounds_shelves_corners_and_no_row_wrap(self):
        deltas = ((-1, 0), (0, 1), (1, 0), (0, -1))
        for pos in range(CELL_COUNT):
            r, c = divmod(pos, WIDTH)
            expected = tuple(a for a, (dr, dc) in enumerate(deltas)
                             if GRID[r][c] != '#' and 0 <= r + dr < HEIGHT
                             and 0 <= c + dc < WIDTH and GRID[r + dr][c + dc] != '#')
            s = (18, pos, 0, 1, 0)
            with self.subTest(pos=pos):
                self.assertEqual(legal(s), expected)
                for action in range(ACTION_COUNT):
                    rng = Mock()
                    rng.random.side_effect = [0.0, 0.9]
                    if action in expected:
                        dr, dc = deltas[action]
                        self.assertEqual(step(s, action, rng)[1], (r + dr) * WIDTH + c + dc)
                    else:
                        with self.assertRaises(ValueError):
                            step(s, action, rng)
                        rng.random.assert_not_called()
        for pos, actions in ((0, (EAST, SOUTH)), (9, (SOUTH, WEST)),
                             (90, (NORTH, EAST)), (99, (NORTH, WEST))):
            self.assertEqual(legal((18, pos, 0, 1, 0)), actions)

    def test_connectedness_and_shortest_paths_both_directions(self):
        floor = {r * WIDTH + c for r, row in enumerate(GRID)
                 for c, tile in enumerate(row) if tile != '#'}
        self.assertEqual(len(floor), 73)
        self.assertEqual(CELL_COUNT - len(floor), 27)
        gates = {frozenset(pair) for pair in GATES}

        def distances(start, avoid_gates):
            distance = {start: 0}
            queue = deque([start])
            while queue:
                pos = queue.popleft()
                for action in legal((18, pos, 0, 1, 0)):
                    rng = Mock()
                    rng.random.side_effect = [0.0, 0.9]
                    dest = step((18, pos, 0, 1, 0), action, rng)[1]
                    if avoid_gates and frozenset((pos, dest)) in gates:
                        continue
                    if dest not in distance:
                        distance[dest] = distance[pos] + 1
                        queue.append(dest)
            return distance

        self.assertEqual(set(distances(D, False)), floor)
        for station in (A, B):
            for start, end in ((D, station), (station, D)):
                self.assertEqual(distances(start, False)[end], 4)
                self.assertEqual(distances(start, True)[end], 6)
        for start, end in ((D, C), (C, D)):
            self.assertEqual(distances(start, False)[end], 4)
            self.assertEqual(distances(start, True)[end], 4)
        for order in permutations((A, B, C)):
            legs = ((D, order[0]), (order[0], D), (D, order[1]),
                    (order[1], D), (D, order[2]))
            self.assertEqual(3 + sum(distances(a, False)[b] for a, b in legs), 23)

    def test_pickup_and_terminal_masks(self):
        for mask in range(8):
            expected = tuple(action for bit, action in
                             ((1, LOAD_A), (2, LOAD_B), (4, LOAD_C)) if not mask & bit)
            self.assertEqual(legal((27, D, mask, 0, 0)), expected)
        self.assertFalse(terminal((3, B, 3, 0, 0)))
        with self.assertRaises(ValueError):
            step((18, D, 0, 0, 0), WEST, Mock())
        rng = Mock()
        rng.random.side_effect = [0.99, 0.14]
        self.assertEqual(step((18, D, 0, 0, 0), LOAD_A, rng), (17, D, 0, 1, 1))
        self.assertEqual(rng.random.call_count, 2)
        for s in ((3, C, 7, 0, 0), (0, D, 0, 0, 0)):
            self.assertTrue(terminal(s))
            self.assertEqual(legal(s), ())
            with self.assertRaises(ValueError):
                step(s, LOAD_A, Mock())

    def test_bidirectional_gate_probabilities_and_flip_order(self):
        for pos, action, destination, branch in (
            (22, EAST, 23, 0), (23, WEST, 22, 0),
            (65, EAST, 66, 1), (66, WEST, 65, 1),
        ):
            for busy in (0, 1):
                s = (18, pos, 0, 0, busy)
                probability = 0.2 if busy == branch else 0.85
                with self.subTest(pos=pos, busy=busy):
                    self.assertEqual(pass_probability(s, action), probability)
                    rng = Mock()
                    rng.random.side_effect = [probability, 0.15,
                                              probability - 1e-9, 0.0]
                    self.assertEqual(step(s, action, rng), (17, pos, 0, 0, busy))
                    self.assertEqual(step(s, action, rng),
                                     (17, destination, 0, 0, 1 - busy))
                    distribution = list(outcomes(s, action))
                    self.assertAlmostEqual(sum(p for p, _ in distribution), 1.0)
                    self.assertAlmostEqual(sum(p for p, nxt in distribution
                                               if nxt[1] == destination), probability)
                    self.assertAlmostEqual(sum(p for p, nxt in distribution
                                               if nxt[4] != busy), 0.15)
        self.assertEqual(pass_probability((18, D, 0, 1, 0), WEST), 1.0)

    def test_c_path_is_deterministic_and_wrong_station_does_not_deliver(self):
        for busy in (0, 1):
            for pos, action in tuple((p, WEST) for p in range(41, 45)) + tuple(
                    (p, EAST) for p in range(40, 44)):
                self.assertEqual(pass_probability((27, pos, 0, 3, busy), action), 1.0)
        for station, source, action in ((A, 23, WEST), (B, 65, EAST), (C, 41, WEST)):
            for cargo in (1, 2, 3):
                rng = Mock()
                rng.random.side_effect = [0.0, 0.9]
                nxt = step((2, source, 0, cargo, 0), action, rng)
                if station == (A, B, C)[cargo - 1]:
                    self.assertEqual(nxt, (1, station, 1 << (cargo - 1), 0, 0))
                else:
                    self.assertEqual(nxt, (1, station, 0, cargo, 0))

    def test_initial_congestion_and_scenario_seeds(self):
        rng = Mock()
        rng.random.side_effect = [0.49, 0.5]
        self.assertEqual(initial(23, rng), (23, D, 0, 0, 0))
        self.assertEqual(initial(27, rng), (27, D, 0, 0, 1))
        for h in HORIZONS:
            self.assertEqual(scenario_seed(h, 7, test=False), 1_000_000 + 1000 * h + 7)
            self.assertEqual(scenario_seed(h, 7, test=True), 2_000_000 + 1000 * h + 7)

    def test_exact_success_probabilities(self):
        # Independently computed with coordinate states and literal grid/probabilities,
        # without importing production transitions. Initial congestion is mixed 50:50.
        reference = {23: (0.21980991699264152, 4.686847544342971e-10),
                     25: (0.609892343489149, 3.745246667979649e-09),
                     27: (0.8348816167970808, 1.6384568345669552e-08)}
        actual = baselines()
        self.assertEqual(set(actual), set(reference))
        for h, expected_pair in reference.items():
            for value, expected in zip(actual[h], expected_pair, strict=True):
                self.assertAlmostEqual(value, expected, delta=max(1e-18, abs(expected) * 1e-12))
