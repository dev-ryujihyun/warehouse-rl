"""Deadline deliveries on the 10×10 warehouse shelf grid."""
from functools import lru_cache
from random import Random

ENV_ID = 'warehouse-grid-v4'
GRID = ('..........',
        '.####.###.',
        '..A...#...',
        '..#.#.#.#.',
        'C...D.....',
        '.##.#.#.#.',
        '...#..B...',
        '.###.###..',
        '....#..##.',
        '..........')
HEIGHT, WIDTH = len(GRID), len(GRID[0])
CELL_COUNT = HEIGHT * WIDTH
_tiles = ''.join(GRID)
ORDER_NAMES = 'ABC'
D = _tiles.index('D')
STATIONS = A, B, C = tuple(_tiles.index(marker) for marker in ORDER_NAMES)
NORTH, EAST, SOUTH, WEST, LOAD_A, LOAD_B, LOAD_C = range(7)
PICKUPS = (LOAD_A, LOAD_B, LOAD_C)
DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))
ACTION_COUNT = len(DELTAS) + len(PICKUPS)
MASK_COUNT = 1 << len(STATIONS)
LOAD_COUNT = 1 + len(STATIONS)
ALL_DELIVERED = MASK_COUNT - 1
# The shorter approach to A enters from the east; the one to B from the west.
GATES = ((A, A + 1), (B - 1, B))
_gate_zone = {(src, dst): zone for zone, (u, v) in enumerate(GATES)
              for src, dst in ((u, v), (v, u))}
HORIZONS = (23, 25, 27)


def _landing(pos: int, dr: int, dc: int) -> int:
    r, c = divmod(pos, WIDTH)
    r, c = r + dr, c + dc
    if _tiles[pos] == '#' or not (0 <= r < HEIGHT and 0 <= c < WIDTH) or GRID[r][c] == '#':
        return -1
    return r * WIDTH + c


_landings = tuple(tuple(_landing(pos, dr, dc) for dr, dc in DELTAS) for pos in range(CELL_COUNT))
_moves = tuple(tuple(a for a, dest in enumerate(row) if dest >= 0) for row in _landings)
FLIP = 0.15
BUSY_PASS, OTHER_PASS = 0.20, 0.85
State = tuple[int, int, int, int, int]  # time left, position, delivered, cargo, congestion
Q_SIZE = (max(HORIZONS) + 1) * CELL_COUNT * MASK_COUNT * LOAD_COUNT * 2 * ACTION_COUNT


@lru_cache(maxsize=None)
def offset(s: State) -> int:
    t, pos, mask, load, busy = s
    return ((((t * CELL_COUNT + pos) * MASK_COUNT + mask) * LOAD_COUNT + load) * 2 + busy) * ACTION_COUNT


def initial(horizon: int, rng: Random) -> State:
    return horizon, D, 0, 0, int(rng.random() >= 0.5)


def terminal(s: State) -> bool:
    return s[0] == 0 or s[2] == ALL_DELIVERED


@lru_cache(maxsize=None)
def legal(s: State) -> tuple[int, ...]:
    if terminal(s):
        return ()
    _, pos, mask, load, _ = s
    if pos == D and load == 0:
        return tuple(action for i, action in enumerate(PICKUPS) if not mask & (1 << i))
    return _moves[pos]


def pass_probability(s: State, a: int) -> float:
    if a < LOAD_A:
        zone = _gate_zone.get((s[1], _landings[s[1]][a]))
        if zone is not None:
            return BUSY_PASS if zone == s[4] else OTHER_PASS
    return 1.0


def successor(s: State, a: int, passed: bool, next_busy: int) -> State:
    """Resolve a legal action given the two exogenous outcomes."""
    t, pos, mask, load, _ = s
    if a >= LOAD_A:
        load = a - LOAD_A + 1
    elif passed:
        pos = _landings[pos][a]
        if load and pos == STATIONS[load - 1]:
            mask |= 1 << (load - 1)
            load = 0
    return t - 1, pos, mask, load, next_busy


def step(s: State, a: int, rng: Random) -> State:
    if a not in legal(s):
        raise ValueError(f'illegal action {a} in state {s}')
    passed = rng.random() < pass_probability(s, a)
    flipped = rng.random() < FLIP
    return successor(s, a, passed, s[4] ^ flipped)


def outcomes(s: State, a: int):
    """Exact transition law for a legal action; not used by any learner."""
    if a not in legal(s):
        raise ValueError(f'illegal action {a} in state {s}')
    p = pass_probability(s, a)
    for passed, weight in ((True, p), (False, 1 - p)):
        if weight:
            yield weight * (1 - FLIP), successor(s, a, passed, s[4])
            yield weight * FLIP, successor(s, a, passed, 1 - s[4])
