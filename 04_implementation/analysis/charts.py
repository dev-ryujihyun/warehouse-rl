"""Standalone SVG figures for the recorded validation and held-out test metrics."""
from decimal import Decimal
from math import ceil, floor
from statistics import mean
from xml.sax.saxutils import escape

from learning.config import ALGORITHMS, COMPLETION, PER_DELIVERY
from learning.environment import HORIZONS
from .orders import FULL_ORDERS, ORDERS

STYLE = {'q_learning': ('Q-learning', '#165ba4'),
         'expected_sarsa': ('Expected SARSA', '#a54414'),
         'dyna_q': ('Dyna-Q', '#08735a')}
REWARD_LABELS = {COMPLETION: '마지막 배송 보상', PER_DELIVERY: '건당 보상'}
LEFT, TOP, BASE = 100, 280, 650
DASHES = {'q_learning': '', 'expected_sarsa': '16 8', 'dyna_q': '3 7'}
ENCODINGS = {'q_learning': '원 · 실선 · 단색 막대',
             'expected_sarsa': '사각형 · 긴 파선 · 빗금 막대',
             'dyna_q': '삼각형 · 점선 · 점무늬 막대'}


def _text(x, y, text, size=13, anchor='start', color='#24374a', weight=400):
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}">{escape(str(text))}</text>')


def _line(x1, y1, x2, y2, color):
    return f'<path d="M{x1:.2f},{y1:.2f} L{x2:.2f},{y2:.2f}" fill="none" stroke="{color}"/>'


def _canvas(title, note, width=1400, height=850):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc" '
        'font-family="sans-serif">',
        f'<title id="title">{escape(title)}</title><desc id="desc">{escape(note)}</desc>',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        '<defs>'
        '<pattern id="expected_sarsa-fill" width="10" height="10" patternUnits="userSpaceOnUse">'
        '<rect width="10" height="10" fill="white"/>'
        '<path d="M-2,2 L2,-2 M0,10 L10,0 M8,12 L12,8" stroke="#a54414" stroke-width="3"/>'
        '</pattern>'
        '<pattern id="dyna_q-fill" width="10" height="10" patternUnits="userSpaceOnUse">'
        '<rect width="10" height="10" fill="white"/>'
        '<circle cx="5" cy="5" r="2.5" fill="#08735a"/>'
        '</pattern></defs>',
        _text(30, 45, title, 32, weight=700),
        _text(30, 82, note, 21),
    ]


def _frame(title, note, right, limit):
    svg = _canvas(title, note)
    svg.extend(_algorithm_key())
    svg.append(_text(LEFT, TOP - 22, '비율 (%) · 위로 갈수록 높음', 21, weight=700))
    for i in range(6):
        y = BASE - (BASE - TOP) * i / 5
        svg.extend((_line(LEFT, y, right, y, '#82929e' if i == 0 else '#dce3e8'),
                    _text(LEFT - 14, y + 7, f'{limit*i/5:g}%', 20, 'end')))
    return svg


def _point(x, y, algorithm, tip):
    name, color = STYLE[algorithm]
    if algorithm == 'q_learning':
        shape = f'<circle cx="{x:.2f}" cy="{y:.2f}" r="8"/>'
    elif algorithm == 'expected_sarsa':
        shape = f'<rect x="{x-8:.2f}" y="{y-8:.2f}" width="16" height="16"/>'
    else:
        shape = f'<path d="M{x:.2f},{y-10:.2f} L{x+10:.2f},{y+8:.2f} L{x-10:.2f},{y+8:.2f} Z"/>'
    return (f'<g fill="{color}" stroke="white" stroke-width="1.5">'
            f'<title>{escape(name + ": " + tip)}</title>{shape}</g>')


def _bar(x, y, width, height, algorithm, tip):
    color = STYLE[algorithm][1]
    fill = color if algorithm == 'q_learning' else f'url(#{algorithm}-fill)'
    return (f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
            f'fill="{fill}" stroke="{color}" stroke-width="2">'
            f'<title>{escape(tip)}</title></rect>')


def _range(x, low, high, algorithm):
    color = STYLE[algorithm][1]
    return (f'<path d="M{x:.2f},{low:.2f} V{high:.2f} '
            f'M{x-7:.2f},{low:.2f} H{x+7:.2f} M{x-7:.2f},{high:.2f} H{x+7:.2f}" '
            f'fill="none" stroke="{color}" stroke-width="2.5"/>')


def _learning_curve(profile, learning, caption):
    checkpoints = profile.checkpoints
    series, ranges = {}, {}
    for a in ALGORITHMS:
        series[a], ranges[a] = [], []
        for n in checkpoints:
            rows = [learning[a, seed, n] for seed in profile.seeds]
            values = [100 * int(r['validation_success']) / int(r['validation_trials']) for r in rows]
            series[a].append(mean(values))
            ranges[a].append((min(values), max(values)))
    limit = max(20, 20 * ceil(max(high for values in ranges.values() for _, high in values) / 20))
    right = 990
    svg = _frame('학습 중 평가 · 세 주문을 모두 배송한 비율',
                 f'{caption} · 평가 {len(HORIZONS)*profile.validation}회/시드', right, limit)
    xs = [LEFT + (right - LEFT) * n / profile.budget for n in checkpoints]
    svg.append(_text(LEFT, BASE + 34, '0', 20, 'middle'))
    for x, n in zip(xs, checkpoints):
        svg.append(_line(x, TOP, x, BASE, '#dce3e8'))
        svg.append(_text(x, BASE + 34, f'{n:,}', 20, 'middle'))
    svg.extend((_text((LEFT + right) / 2, 734, '실제 경험 (step, 계획 갱신 제외) →', 23, 'middle'),
                _range(46, 777, 802, 'q_learning'),
                _text(70, 797, '점: 시드 평균 · 수직선: 시드 최솟값–최댓값 (신뢰구간 아님) · 같은 시점의 점은 겹치지 않게 좌우로 나눠 표시', 21),
                _text(1050, 298, '최종 측정값', 22, weight=700)))
    marks = []
    ranked = sorted(ALGORITHMS, key=lambda a: -series[a][-1])
    for i, a in enumerate(ALGORITHMS):
        name, color = STYLE[a]
        ys = [BASE - (BASE - TOP) * rate / limit for rate in series[a]]
        mark_xs = [x + (i - 1) * 19 for x in xs]
        coords = ' '.join(f'{x:.2f},{y:.2f}' for x, y in zip(mark_xs, ys))
        svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" '
                   f'stroke-width="3.5" stroke-dasharray="{DASHES[a] or "none"}"/>')
        for x, y, n, rate, (low, high) in zip(mark_xs, ys, checkpoints, series[a], ranges[a]):
            svg.append(_range(x, BASE - (BASE - TOP) * low / limit,
                              BASE - (BASE - TOP) * high / limit, a))
            marks.append(_point(x, y, a, f'{n:,} step · {rate:.2f}% · 시드 범위 {low:.2f}–{high:.2f}%'))
        label_y = 365 + ranked.index(a) * 102
        svg.extend((_line(mark_xs[-1] + 9, ys[-1], 1030, label_y, color),
                    _point(1050, label_y, a, name),
                    _text(1072, label_y + 6, name, 22, weight=700),
                    _text(1072, label_y + 38, f'{series[a][-1]:.2f}%', 25, color=color, weight=700)))
    return svg + marks


def _test_bars(profile, rates, caption):
    right = 1330
    groups = [*(str(h) for h in HORIZONS), 'all']
    svg = _frame('최종 시험 · 마감별 세 주문을 모두 배송한 비율',
                 f'{caption} · 시험 {profile.test}회/마감/시드, 전체 {profile.test * len(HORIZONS)}회/시드',
                 right, 100)
    span = (right - LEFT) / len(groups)
    for j, h in enumerate(groups):
        center = LEFT + (j + 0.5) * span
        svg.append(_text(center, 741, '전체 마감 합산' if h == 'all' else f'마감 {h} step', 23, 'middle', weight=700))
        for i, a in enumerate(ALGORITHMS):
            values = [rates[a, seed, h] for seed in profile.seeds]
            rate = mean(values)
            x = center + (i - 1) * 88
            height = (BASE - TOP) * rate / 100
            y = BASE - height
            name, color = STYLE[a]
            svg.extend((_bar(x - 27, y, 54, height, a, f'{name}: {rate:.2f}%'),
                        _range(x, BASE - (BASE - TOP) * min(values) / 100,
                               BASE - (BASE - TOP) * max(values) / 100, a),
                        _point(x, y, a, f'{name}: {rate:.2f}%'),
                        _text(x, BASE + 37, f'{rate:.2f}', 22, 'middle', color, 700)))
    svg.extend((_range(46, 781, 806, 'q_learning'),
                _text(70, 803, '막대·점: 시드 평균 (%) · 수직 범위: 시드 최솟값–최댓값 (신뢰구간 아님) · 0도 점과 수치로 표시', 21)))
    return svg


def _algorithm_key(width=1400, y=112):
    svg = [f'<rect x="24" y="{y}" width="{width-48}" height="110" rx="8" '
           'fill="#f3f6f9" stroke="#a7b4be"/>',
           _text(42, y + 28, '범례 · 색·도형·선·무늬는 알고리즘을 뜻함 (보상 조건은 그림 상단에 표기)', 21, weight=700)]
    span = (width - 84) / len(ALGORITHMS)
    for i, algorithm in enumerate(ALGORITHMS):
        x = 42 + i * span
        name, color = STYLE[algorithm]
        svg.extend((f'<path d="M{x},{y+57} h64" fill="none" stroke="{color}" '
                    f'stroke-width="3.5" stroke-dasharray="{DASHES[algorithm] or "none"}"/>',
                    _point(x + 32, y + 57, algorithm, name),
                    _bar(x + 78, y + 45, 30, 25, algorithm, name),
                    _text(x + 122, y + 65, name, 24, weight=700),
                    _text(x + 122, y + 94, ENCODINGS[algorithm], 19)))
    return svg


def _paired_test_bars(pooled, profile_name):
    right = 1330
    sample = pooled[ALGORITHMS[0], 'all']
    svg = _frame('최종 시험 · 세 주문을 모두 배송한 비율과 주문 배송률',
                 f'{profile_name} · 세 마감 합산 · 알고리즘별 {sample.trials:,} 에피소드, '
                 f'{sample.requested_orders:,}건 접수', right, 100)
    for j, label in enumerate(('세 주문을 모두 배송한 비율 · 에피소드 기준', '주문 배송률 · 주문 기준')):
        center = LEFT + (right - LEFT) * (j + .5) / 2
        svg.append(_text(center, 759, label, 24, 'middle', weight=700))
        for i, algorithm in enumerate(ALGORITHMS):
            group = pooled[algorithm, 'all']
            rate, numerator, denominator = ((group.success_pct, group.successes, group.trials) if j == 0 else
                                            (group.fulfillment_pct, group.delivered_orders, group.requested_orders))
            x = center + (i - 1) * 180
            y = BASE - (BASE - TOP) * rate / 100
            name, color = STYLE[algorithm]
            svg.extend((_bar(x - 48, y, 96, BASE - y, algorithm,
                             f'{name} · {label}: {numerator:,}/{denominator:,} ({rate:.2f}%)'),
                        _point(x, y, algorithm, name),
                        _text(x, BASE + 35, f'{rate:.2f}%', 24, 'middle', color, 700),
                        _text(x, BASE + 65, f'{numerator:,}/{denominator:,}', 20, 'middle')))
    svg.append(_text(30, 813, '막대·점: 시드·마감 합산 비율 · 각 수치 아래에 분자/분모 표시 · 두 지표의 분모가 서로 다름', 21))
    return svg


def write_charts(directory, profile_name, profile, learning, rates, pooled, *, reward_mode):
    identity = f'{profile_name} · {REWARD_LABELS[reward_mode]}'
    caption = f'{identity} · 학습 시드 {len(profile.seeds)}개 평균'
    if profile_name == 'smoke':
        caption += ' (동작 점검용)'
    for filename, elements in [('learning_curve.svg', _learning_curve(profile, learning, caption)),
                               ('test_success.svg', _test_bars(profile, rates, caption)),
                               ('test_fulfillment.svg', _paired_test_bars(pooled, identity))]:
        (directory / filename).write_text('\n'.join([*elements, '</svg>', '']), encoding='utf-8')


def write_order_chart(directory, profile_name, rows, *, reward_mode):
    """Compare six complete orders with all-trial shares and explicit failure totals."""
    indexed = {(row['algorithm'], row['delivered_order']): row for row in rows
               if row['horizon'] == 'all'}
    maximum = max(100 * indexed[a, order]['episodes'] / indexed[a, order]['trials']
                  for a in ALGORITHMS for order in FULL_ORDERS)
    limit = max(10, 10 * ceil(maximum / 10))
    title = '세 주문을 모두 배송한 순서'
    note = ('분모: 알고리즘별 전체 시험 에피소드(실패 포함). '
            '시드·마감 합산. 여섯 막대의 합은 세 주문을 모두 배송한 비율.')
    svg = _canvas(title, note, height=980)
    svg.extend(_algorithm_key())
    svg.append(_text(30, 258, f'{profile_name} · {REWARD_LABELS[reward_mode]} · '
                     f'마감 {", ".join(map(str, HORIZONS))} step · 하차 순서 기준 · 같은 축 범위 적용', 21))
    if profile_name == 'smoke':
        svg.append(_text(1370, 45, '동작 점검용 · 순위 해석 금지', 21, 'end', '#a54414'))
    for i, algorithm in enumerate(ALGORITHMS):
        x = 30 + i * 460
        start, width = x + 105, 200
        name, color = STYLE[algorithm]
        trials = indexed[algorithm, '']['trials']
        counts = {order: indexed[algorithm, order]['episodes'] for order in ORDERS}
        success = sum(counts[order] for order in FULL_ORDERS)
        svg.extend((_point(x + 10, 298, algorithm, name),
                    _text(x + 30, 305, name, 25, color=color, weight=700),
                    _text(x, 337, f'전체 시험 {trials:,}회', 21)))
        for tick in range(5):
            value = limit * tick / 4
            tx = start + width * tick / 4
            svg.extend((_line(tx, 360, tx, 724, '#dce3e8'),
                        _text(tx, 752, f'{value:g}%', 18, 'middle')))
        for j, order in enumerate(FULL_ORDERS):
            y = 366 + j * 64
            count = counts[order]
            share = 100 * count / trials
            svg.extend((_text(x, y + 23, '→'.join(order), 22, weight=600),
                        _bar(start, y, width * share / limit, 32, algorithm,
                             f'{name}: {order}, {count}/{trials} ({share:.6f}%)'),
                        _text(start + width + 15, y + 16, f'{share:.2f}%', 22,
                              color=color, weight=700),
                        _text(start + width + 15, y + 42, f'{count:,}회', 20)))
        svg.extend((_text(x + 215, 789, '전체 시행 대비 비율 (%) →', 21, 'middle'),
                    _line(x, 808, x + 430, 808, '#a7b4be'),
                    _text(x, 840, f'3건 완료 {success:,}회 · {100 * success / trials:.2f}%',
                          23, color=color, weight=700),
                    _text(x, 874, f'실패 {trials - success:,}회 · '
                          f'{100 * (trials - success) / trials:.2f}%', 23, weight=700)))
        for delivered in range(3):
            count = sum(value for order, value in counts.items() if len(order) == delivered)
            svg.append(_text(x, 905 + delivered * 28,
                             f'{delivered}건 배송 후 종료: {count:,}회 '
                             f'({100 * count / trials:.2f}%)', 20))
    svg.append('</svg>')
    (directory / 'delivery_orders.svg').write_text('\n'.join(svg) + '\n', encoding='utf-8')


def write_efficiency_chart(directory, profile_name, rows, *, reward_mode):
    """Plot episode-weighted efficiency within each exact complete-order cohort."""
    indexed = {(row['algorithm'], row['delivered_order']): row for row in rows
               if row['horizon'] == 'all'}
    title = '세 주문의 배송 순서별 이동 거리와 완료 시간'
    note = ('해당 순서로 세 주문을 모두 배송한 에피소드의 평균. '
            '학습 시드·세 마감을 합산하고 각 에피소드에 같은 가중치 적용.')
    svg = _canvas(title, note, width=1600, height=1300)
    svg.extend(_algorithm_key(width=1600))
    svg.append(_text(30, 258, f'{profile_name} · {REWARD_LABELS[reward_mode]} · '
                     f'마감 {", ".join(map(str, HORIZONS))} step · 하차 순서 기준 · '
                     '점: 평균 · n: 해당 순서로 세 건을 마친 시험 수', 21))
    if profile_name == 'smoke':
        svg.append(_text(1570, 45, '동작 점검용 · 순위 해석 금지', 21, 'end', '#a54414'))

    # One row per order/algorithm avoids overlapping points, even for identical means.
    top, bottom = 332, 1034
    for j, order in enumerate(FULL_ORDERS):
        y = 352 + j * 120
        if j % 2 == 0:
            svg.append(f'<rect x="20" y="{y - 19}" width="1560" height="108" fill="#f3f6f9"/>')
        svg.append(_text(32, y + 42, '→'.join(order), 24, weight=700))
        for i, algorithm in enumerate(ALGORITHMS):
            name, color = STYLE[algorithm]
            svg.append(_text(180, y + i * 34 + 7, name, 21, color=color, weight=600))
    svg.extend((_text(32, 313, '배송 순서', 21, weight=700),
                _text(180, 313, '알고리즘', 21, weight=700)))

    panels = (
        ('mean_distance_cells', '이동 거리', '격자 칸', 440, 720, 820, 940),
        ('mean_completion_steps', '완료 시간', 'step', 1040, 1320, 1420, 1560),
    )
    for field, heading, unit, left, right, value_x, count_x in panels:
        observed = [float(row[field]) for (algorithm, order), row in indexed.items()
                    if algorithm in ALGORITHMS and order in FULL_ORDERS
                    and row['episodes'] > 0 and row[field] != '']
        svg.extend((_text(left, 303, f'{heading} ({unit})', 24, weight=700),
                    _text(value_x, 313, '평균', 21, 'end', weight=700),
                    _text(count_x, 313, '표본 수 n', 21, 'end', weight=700)))
        if observed:
            # A padded, expanded axis exposes small differences; dot position, not
            # bar length, encodes the mean. All cohorts share this panel's scale.
            spread = max(max(observed) - min(observed), 1.0)
            lower = max(0, floor(min(observed) - spread * 0.1))
            upper = ceil(max(observed) + spread * 0.1)
            for tick in range(5):
                x = left + (right - left) * tick / 4
                value = lower + (upper - lower) * tick / 4
                svg.extend((_line(x, top, x, bottom, '#d6dfe6'),
                            _text(x, 1065, f'{value:.2f}', 18, 'middle')))
            svg.extend((_line(left, bottom, right, bottom, '#758898'),
                        _text((left + right) / 2, 1100, f'평균 ({unit}) · 오른쪽으로 증가 →', 19, 'middle'),
                        _text((left + right) / 2, 1129,
                              f'확대 축 {lower:.2f}–{upper:.2f}', 20, 'middle')))
        else:
            svg.extend((_text((left + right) / 2, 1065, '관측 없음 · 축 범위 미정', 20, 'middle'),
                        _text((left + right) / 2, 1100, f'평균 ({unit})', 20, 'middle')))
        for j, order in enumerate(FULL_ORDERS):
            for i, algorithm in enumerate(ALGORITHMS):
                y = 352 + j * 120 + i * 34
                row = indexed.get((algorithm, order))
                count = row['episodes'] if row is not None else 0
                value = row[field] if row is not None else ''
                if count > 0 and value != '':
                    average = float(value)
                    label = f'{Decimal(value):.2f}'
                    x = left + (right - left) * (average - lower) / (upper - lower)
                    svg.extend((_point(x, y, algorithm,
                                       f'{"→".join(order)}, 평균 {label} {unit}, n={count:,}'),
                                _text(value_x, y + 7, label, 22, 'end',
                                      STYLE[algorithm][1], weight=700),
                                _text(count_x, y + 7, f'n={count:,}', 21, 'end')))
                else:
                    svg.extend((_text((left + right) / 2, y + 7, '관측 없음', 21, 'middle'),
                                _text(value_x, y + 7, '—', 22, 'end'),
                                _text(count_x, y + 7, 'n=0', 21, 'end')))
    svg.extend((_line(28, 1150, 1572, 1150, '#a7b4be'),
                _text(28, 1180, '거리: 적재소 D에서 출발해 세 번째로 하차할 때까지 실제 이동한 칸 수. '
                      '복귀·재방문 포함, 적재·통과 실패는 0칸.', 21),
                _text(28, 1214, '시간: 시작부터 세 번째 하차까지 사용한 step 수. '
                      '적재·통과 실패 포함, 실제 초 단위 시간과는 다름.', 21),
                _text(28, 1248, '배송 순서는 정책이 선택한 결과이므로 순서별 차이는 인과 효과가 아님. '
                      '세 주문을 모두 배송한 비율과 순서별 횟수도 함께 볼 것.', 21),
                _text(28, 1282, '두 그래프의 n은 세 건을 마친 동일한 시험의 수. '
                      '관측이 없으면 점 없이 —와 n=0으로 표시하며 평균을 0으로 대체하지 않음.', 21),
                '</svg>'))
    (directory / 'order_efficiency.svg').write_text('\n'.join(svg) + '\n', encoding='utf-8')
