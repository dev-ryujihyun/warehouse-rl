"""Replay every saved model's checked test routes for an offline comparison."""
from collections import defaultdict
import json
import re
from pathlib import Path

from analysis.charts import REWARD_LABELS, STYLE
from learning.config import ALGORITHMS, PROFILES
from learning.environment import D, DELTAS, GATES, GRID, HORIZONS, PICKUPS, STATIONS
from learning.evaluation import scenario_seed
from analysis.orders import OrderTotals
from learning.records import TestCounts, TestLog
from analysis.replay import replay_horizon
from learning.storage import load_model


def collect_routes(root, profile_name, entries, *, reward_mode):
    """Return aligned route data and counts derived only from verified CSV rows."""
    profile = PROFILES[profile_name]
    records = TestLog(root)
    counts, routes = {}, {}
    order_totals = defaultdict(OrderTotals)
    for entry in entries:
        algorithm, seed = entry['algorithm'], entry['train_seed']
        q = load_model(root, entry)
        for h in HORIZONS:
            traces = []
            count = replay_horizon(q, records, algorithm, seed, h, profile.test, order_totals, traces=traces)
            routes[f'{algorithm}/{seed}/{h}'] = traces
            counts[algorithm, seed, str(h)] = count
        counts[algorithm, seed, 'all'] = TestCounts.pooled(
            counts[algorithm, seed, str(h)] for h in HORIZONS)
    records.finish()

    payload = {
        'profile': profile_name,
        'reward': reward_mode,
        'rewardLabel': REWARD_LABELS[reward_mode],
        'algorithms': [{'id': algorithm, 'name': STYLE[algorithm][0],
                        'color': STYLE[algorithm][1]} for algorithm in ALGORITHMS],
        'seeds': list(profile.seeds),
        'horizons': list(HORIZONS),
        'perHorizon': profile.test,
        'grid': {
            'rows': list(GRID), 'depot': D, 'stations': list(STATIONS),
            'gates': [list(gate) for gate in GATES],
            'moves': [list(delta) for delta in DELTAS],
            'pickups': list(PICKUPS),
        },
        'scenarioSeeds': {str(horizon): [scenario_seed(horizon, episode, test=True)
                                        for episode in range(profile.test)]
                          for horizon in HORIZONS},
        'routes': routes,
    }
    return payload, counts, order_totals


def write_view(directory, payload):
    """Embed replay data, renderer, and licensed GIF codec in one offline HTML file."""
    web = Path(__file__).parent
    template_path = web / 'templates' / 'route_view.html'
    destination = Path(directory) / 'delivery_routes.html'
    try:
        template = template_path.read_text(encoding='utf-8')
        tokens = ('__ROUTE_DATA__', '__GIF_CODEC__', '__GIF_EXPORT__')
        for token in tokens:
            if template.count(token) != 1:
                raise ValueError(f'{template_path}: {token} 토큰이 정확히 하나 있어야 합니다')
        vendor = web / 'vendor'
        notice = (vendor / 'gifenc-1.0.3.NOTICE.txt').read_text(encoding='utf-8')
        codec = (vendor / 'gifenc-1.0.3.cjs').read_text(encoding='utf-8')
        exporter = (web / 'route_gif.js').read_text(encoding='utf-8')
        # Line comments retain the full license without interpreting comment delimiters.
        codec = '\n'.join('// ' + line for line in notice.splitlines()) + '\n' + codec
        for name, source in (('GIF codec', codec), ('GIF exporter', exporter)):
            if '</script' in source.lower() or '<!--' in source:
                raise ValueError(f'{name}: HTML에 안전하게 삽입할 수 없는 스크립트 내용입니다')
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        # Script raw-text elements recognize closing tags even inside JSON strings.
        data = (data.replace('&', '\\u0026').replace('<', '\\u003c')
                .replace('>', '\\u003e').replace('\u2028', '\\u2028')
                .replace('\u2029', '\\u2029'))
        replacements = dict(zip(tokens, (data, codec, exporter)))
        # Substitute once so tokens inside embedded assets/data remain literal.
        rendered = re.sub('|'.join(tokens), lambda match: replacements[match.group()], template)
        destination.write_text(rendered, encoding='utf-8')
    except (OSError, UnicodeError) as exc:
        raise ValueError(f'{destination}: 경로 비교 HTML 파일을 저장할 수 없습니다: {exc}') from exc
