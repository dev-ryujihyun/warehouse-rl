"""Matched reward-arm comparisons; replay of model outcomes belongs to the caller."""
import csv
from math import ceil, isfinite
from pathlib import Path

from .charts import STYLE, _line, _text
from learning.config import ALGORITHMS, COMPLETION, PER_DELIVERY, PLAN_STEPS, PROFILES
from learning.environment import HORIZONS, ORDER_NAMES
from learning.records import LEARNING_COLUMNS, SUMMARY_COLUMNS, Records, TestCounts
from learning.storage import read_manifest

HORIZON_LABELS = (*map(str, HORIZONS), 'all')
COUNT_COLUMNS = SUMMARY_COLUMNS[3:]
COMPARISON_COLUMNS = (
    'algorithm', 'horizon',
    *(f'completion_{field}' for field in COUNT_COLUMNS),
    *(f'per_delivery_{field}' for field in COUNT_COLUMNS),
    'success_delta_pp', 'fulfillment_delta_pp',
)


def _integer(row, field, path, low, high):
    try:
        value = int(row[field])
    except ValueError as exc:
        raise ValueError(f'{path}: invalid {field}: {row[field]!r}') from exc
    if str(value) != row[field] or not low <= value <= high:
        raise ValueError(f'{path}: invalid {field}: {row[field]!r}')
    return value


def _summaries(root, profile):
    records = Records(root / 'summary.csv', SUMMARY_COLUMNS,
                      ('algorithm', 'train_seed', 'horizon'))
    counts = {}
    for algorithm in ALGORITHMS:
        for seed in profile.seeds:
            for horizon in HORIZON_LABELS:
                row = records.take(algorithm, seed, horizon)
                trials = profile.test * (len(HORIZONS) if horizon == 'all' else 1)
                _integer(row, 'trials', records.path, trials, trials)
                successes = _integer(row, 'successes', records.path, 0, trials)
                requested = len(ORDER_NAMES) * trials
                _integer(row, 'requested_orders', records.path, requested, requested)
                delivered = _integer(row, 'delivered_orders', records.path,
                                     len(ORDER_NAMES) * successes,
                                     (len(ORDER_NAMES) - 1) * trials + successes)
                count = TestCounts(successes, trials, delivered)
                for field, value in zip(COUNT_COLUMNS, count.summary_values(), strict=True):
                    if row[field] != value:
                        raise ValueError(f'{records.path}: {(algorithm, seed, horizon)}: stale {field}')
                counts[algorithm, seed, horizon] = count
            pooled = TestCounts.pooled(counts[algorithm, seed, str(h)] for h in HORIZONS)
            if pooled != counts[algorithm, seed, 'all']:
                raise ValueError(f'{records.path}: {(algorithm, seed)}: inconsistent all totals')
    records.finish()
    return {(a, h): TestCounts.pooled(counts[a, seed, h] for seed in profile.seeds)
            for a in ALGORITHMS for h in HORIZON_LABELS}


def _learning(root, profile):
    records = Records(root / 'log/learning.csv', LEARNING_COLUMNS,
                      ('algorithm', 'train_seed', 'real_steps'))
    successes = {}
    for algorithm in ALGORITHMS:
        for seed in profile.seeds:
            previous_seconds = 0.0
            for checkpoint in profile.checkpoints:
                row = records.take(algorithm, seed, checkpoint)
                planning = checkpoint * PLAN_STEPS if algorithm == 'dyna_q' else 0
                _integer(row, 'planning_updates', records.path, planning, planning)
                trials = profile.validation * len(HORIZONS)
                _integer(row, 'validation_trials', records.path, trials, trials)
                total = _integer(row, 'validation_success', records.path, 0, trials)
                by_horizon = sum(_integer(row, f'validation_success_h{h}', records.path,
                                          0, profile.validation) for h in HORIZONS)
                if total != by_horizon:
                    raise ValueError(f'{records.path}: inconsistent validation totals')
                seconds = float(row['train_seconds'])
                if not isfinite(seconds) or seconds < previous_seconds:
                    raise ValueError(f'{records.path}: invalid cumulative train_seconds')
                previous_seconds = seconds
                key = algorithm, checkpoint
                successes[key] = successes.get(key, 0) + total
    records.finish()
    denominator = profile.validation * len(HORIZONS) * len(profile.seeds)
    return {key: 100 * value / denominator for key, value in successes.items()}


_REWARD_INK = ('#165ba4', '#a54414')


def _mark(x, y, arm, radius=6):
    color = _REWARD_INK[arm]
    if arm == 0:
        return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}"/>'
    return (f'<path d="M{x:.2f} {y-radius:.2f}l{radius} {radius} -{radius} {radius} '
            f'-{radius} -{radius}z" fill="white" stroke="{color}" stroke-width="3"/>')


def _stroke(arm):
    dash = ' stroke-dasharray="9 6"' if arm else ''
    return f'stroke="{_REWARD_INK[arm]}" stroke-width="3.5"{dash} fill="none"'


def _canvas(title, subtitle, height, *, curves=False):
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{height}" '
           f'viewBox="0 0 1040 {height}" role="img" aria-labelledby="title desc">',
           f'<title id="title">{title}</title>',
           '<desc id="desc">파란 원은 마지막 배송 보상, 주황색 빈 마름모는 건당 보상이다. '
           '두 조건의 수치를 그림 안에 함께 표시했다.</desc>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Noto Sans CJK KR, Malgun Gothic, sans-serif">',
           _text(28, 42, title, 30, weight=700), _text(28, 72, subtitle, 18),
           '<rect x="26" y="89" width="988" height="65" rx="8" fill="#f1f5f9" stroke="#b8c5d0"/>',
           _text(45, 129, '범례', 21, weight=700)]
    for arm, (x, label) in enumerate(((148, '마지막 배송 보상 · 세 번째 배송에만 1점'),
                                       (615, '건당 보상 · 하차마다 1/3점'))):
        if curves:
            svg.append(f'<path d="M{x-26} 122h52" {_stroke(arm)}/>')
        svg.extend([_mark(x, 122, arm, 8), _text(x+37, 130, label, 20, weight=700)])
    return svg


def _save(path, svg):
    path.write_text('\n'.join([*svg, '</g>', '</svg>', '']), encoding='utf-8')


def _paired_chart(path, profile_name, profile, pooled):
    svg = _canvas('보상별 세 주문을 모두 배송한 비율과 주문 배송률',
                  f'최종 시험 · {profile_name} · 같은 학습 시드 {len(profile.seeds)}개와 같은 시험 시나리오', 881)
    # The axis and the numerical columns do not share space: tiny or equal rates
    # remain distinguishable without staggering or hiding their text.
    panels = (('success_pct', '세 주문을 모두 배송한 비율 (%)', 118),
              ('fulfillment_pct', '주문 배송률 (%)', 581))
    svg.append(_text(32, 235, '마감', 18, weight=700))
    for _, title, left in panels:
        svg.append(_text(left, 203, title, 24, weight=700))
        for tick in (0, 50, 100):
            svg.append(_text(left+2.45*tick, 235, tick, 16, anchor='middle'))
        for arm, label in enumerate(('마지막만', '건당')):
            svg.append(_text(left+340+67*arm, 235, label, 18, anchor='end',
                             color=_REWARD_INK[arm], weight=700))
    for ai, algorithm in enumerate(ALGORITHMS):
        top = 250 + 183 * ai
        svg.extend([f'<rect x="26" y="{top}" width="988" height="30" rx="4" fill="#eaf0f4"/>',
                    _text(38, top+23, STYLE[algorithm][0], 20, weight=700)])
        for _, _, left in panels:
            for tick in (0, 50, 100):
                x = left+tick*2.45
                svg.append(_line(x, top+36, x, top+167, '#cdd6dd'))
        for hi, horizon in enumerate(HORIZON_LABELS):
            y = top + 53 + 34*hi
            svg.append(_text(36, y+6, '전체' if horizon == 'all' else f'{horizon} step',
                             17, weight=700 if horizon == 'all' else 400))
            for metric, _, left in panels:
                values = [getattr(arm[algorithm, horizon], metric) for arm in pooled]
                x0, x1 = (left+v*2.45 for v in values)
                svg.append(_line(x0, y-4, x1, y+4, '#566673'))
                svg.extend([_mark(x1, y+4, 1, 7), _mark(x0, y-4, 0, 5)])
                for arm, v in enumerate(values):
                    svg.append(_text(left+340+67*arm, y+6, f'{v:.2f}', 18, anchor='end',
                                     color=_REWARD_INK[arm], weight=700))
    svg.extend([_text(28, 820, '점이 오른쪽에 있을수록 비율이 높습니다. 옆 숫자는 각 보상으로 학습한 모델의 시험 결과(%)입니다.', 18),
                _text(28, 854, '왼쪽: 세 건을 마친 시험 / 전체 시험     ·     오른쪽: 배송한 주문 / 받은 주문', 18)])
    _save(path, svg)


def _learning_chart(path, profile_name, profile, learning):
    svg = _canvas('학습 중 평가: 세 주문을 모두 배송한 비율',
                  f'{profile_name} · 학습 시드 {len(profile.seeds)}개의 성공·시행 횟수 합산 · 실제로 측정한 세 시점', 638,
                  curves=True)
    top, bottom = 236, 428
    ymax = max(20, 20*ceil(max(max(arm.values()) for arm in learning)/20))
    svg.append(_text(28, 186, '세로축: 세 주문을 모두 배송한 비율 (%)', 18, weight=700))
    for ai, algorithm in enumerate(ALGORITHMS):
        left = 56 + 340*ai
        right = left + 252
        svg.append(_text((left+right)/2, 218, STYLE[algorithm][0], 22, anchor='middle', weight=700))
        for tick in range(0, ymax+1, 10 if ymax <= 40 else 20):
            y = bottom - tick*(bottom-top)/ymax
            svg.extend([_line(left, y, right+8, y, '#cdd6dd'),
                        _text(left-9, y+5, tick, 16, anchor='end')])
        xs = [left+check/profile.budget*(right-left) for check in profile.checkpoints]
        points = [[(x, bottom-rates[algorithm, check]*(bottom-top)/ymax)
                   for x, check in zip(xs, profile.checkpoints)] for rates in learning]
        for arm, series in enumerate(points):
            coordinates = ' '.join(f'{x:.2f},{y:.2f}' for x, y in series)
            svg.append(f'<polyline points="{coordinates}" {_stroke(arm)}/>')
        # The smaller solid dot is still visible inside the open diamond at ties.
        for arm in (1, 0):
            for x, y in points[arm]:
                svg.append(_mark(x, y, arm, 8 if arm else 4.5))
        for x, check in zip(xs, profile.checkpoints):
            label = f'{check//10000}만' if check % 10000 == 0 else f'{check:,}'
            svg.append(_text(x, bottom+29, label, 17, anchor='middle', weight=700))
        for arm, rates in enumerate(learning):
            y = 492 + 33*arm
            svg.append(_mark(left-15, y-6, arm, 6))
            for x, check in zip(xs, profile.checkpoints):
                svg.append(_text(x, y, f'{rates[algorithm, check]:.2f}', 17, anchor='middle',
                                 color=_REWARD_INK[arm], weight=700))
    svg.extend([_text(28, 566, '가로축: 창고에서 실제로 행동한 횟수(step). 아래 두 줄은 각 시점에서 측정한 비율(%)입니다.', 18),
                _text(28, 600, '점이 겹쳐 보일 때는 아래 수치를 비교하세요. 선 사이의 값은 측정하지 않았습니다.', 18)])
    _save(path, svg)


def compare_rewards(baseline, per_delivery, *, write: bool):
    """Write paired artifacts, or independently reconcile the persisted comparison CSV.

    Both manifests and every seed/horizon summary are validated before pooling.
    The caller must replay the models against their episode logs to establish that
    summary inputs describe actual policy outcomes. Checking never writes files.
    Returns the deterministic CSV rows (string-valued dictionaries).
    """
    baseline, per_delivery = Path(baseline), Path(per_delivery)
    profile_name, _, _ = read_manifest(baseline, expected_reward=COMPLETION)
    other_profile, _, _ = read_manifest(per_delivery, expected_reward=PER_DELIVERY)
    if profile_name != other_profile:
        raise ValueError('reward comparison: both arms must use the same profile')
    profile = PROFILES[profile_name]
    pooled = (_summaries(baseline, profile), _summaries(per_delivery, profile))
    learning = (_learning(baseline, profile), _learning(per_delivery, profile))
    rows = []
    for algorithm in ALGORITHMS:
        for horizon in HORIZON_LABELS:
            first, second = (arm[algorithm, horizon] for arm in pooled)
            values = (algorithm, horizon, *first.summary_values(), *second.summary_values(),
                      f'{second.success_pct - first.success_pct:.6f}',
                      f'{second.fulfillment_pct - first.fulfillment_pct:.6f}')
            rows.append(dict(zip(COMPARISON_COLUMNS, values, strict=True)))
    path = baseline / 'reward_comparison.csv'
    if write:
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=COMPARISON_COLUMNS, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        directory = baseline / 'figures'
        directory.mkdir(exist_ok=True)
        _paired_chart(directory / 'reward_comparison.svg', profile_name, profile, pooled)
        _learning_chart(directory / 'reward_learning.svg', profile_name, profile, learning)
    else:
        records = Records(path, COMPARISON_COLUMNS, ('algorithm', 'horizon'))
        for expected in rows:
            actual = records.take(expected['algorithm'], expected['horizon'])
            for field in COMPARISON_COLUMNS:
                if actual[field] != expected[field]:
                    raise ValueError(f'{path}: {(expected["algorithm"], expected["horizon"])}: '
                                     f'{field}: stored {actual[field]!r}, expected {expected[field]!r}')
        records.finish()
    return rows
