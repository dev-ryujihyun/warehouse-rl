"""Generate descriptive comparisons directly from recorded experiment logs."""
import csv
from itertools import combinations
from statistics import mean

from .charts import STYLE, write_charts, write_efficiency_chart, write_order_chart
from learning.config import ALGORITHMS, COMPLETION, PROFILES
from learning.environment import HEIGHT, HORIZONS, WIDTH
from learning.evaluation import baselines
from .orders import FULL_ORDERS, ORDERS, aggregate_orders, write_orders
from learning.records import SUMMARY_COLUMNS, TestCounts
from web.routes import collect_routes, write_view
from learning.storage import read_manifest


def _table(lines, headings, rows):
    lines.append('| ' + ' | '.join(headings) + ' |')
    lines.append('| ' + ' | '.join('---' for _ in headings) + ' |')
    for row in rows:
        lines.append('| ' + ' | '.join(map(str, row)) + ' |')
    lines.append('')


def _delivery_orders(lines, rows):
    indexed = {(row['algorithm'], row['horizon'], row['delivered_order']): row
               for row in rows}
    horizons = ('all', *map(str, HORIZONS))

    def cell(algorithm, horizon, order):
        row = indexed[algorithm, horizon, order]
        return f'{row["episodes"]:,} ({float(row["share_pct"]):.2f}%)'

    def common(counts):
        maximum = max(counts.values())
        if maximum == 0:
            return '관측 없음'
        names = ' / '.join(order or '배송 없음'
                           for order, count in counts.items() if count == maximum)
        return f'{names} ({maximum:,}회; 동률 모두 표시)'

    lines.extend(['## 실제 배송 완료 순서', '',
                  '시험을 재실행해 목적지에서 하차한 순서다. 적재 순서나 계획 경로와는 다르다. '
                  '빈 문자열은 배송 0건, A·CA 등은 마감까지 일부만 배송한 실패이며, ABC 등 길이 3인 순서만 세 주문을 모두 배송한 성공이다. '
                  '비율의 분모는 해당 알고리즘·마감에서 시작한 모든 에피소드다. '
                  '학습 시드를 합산하고, 전체 행은 세 마감도 합산한다. '
                  '16개 범주의 합은 100%, 세 건으로 끝난 여섯 순서의 비율을 더하면 세 주문을 모두 배송한 비율이 된다(반올림 오차 가능).', '',
                  '[16개 순서의 정확한 건수·분모·비율 CSV](delivery_orders.csv)', '',
                  '![세 주문을 모두 배송한 여섯 순서와 실패의 전체 시험 대비 비율](figures/delivery_orders.svg)', '',
                  '### 전체 시험의 대표 순서와 첫 배송 목적지', '',
                  '세 주문을 모두 배송한 순서 중 최빈 순서는 성공한 에피소드에서 가장 자주 나타난 순서다. '
                  '첫 배송 목적지는 부분 배송도 포함하며, 한 건도 배송하지 못한 경우는 따로 센다.', ''])
    for algorithm in ALGORITHMS:
        counts = {order: indexed[algorithm, 'all', order]['episodes'] for order in ORDERS}
        first = {name: sum(count for order, count in counts.items() if order.startswith(name))
                 for name in 'ABC'}
        first[''] = counts['']
        trials = indexed[algorithm, 'all', '']['trials']
        distribution = ', '.join(f'{name or "배송 없음"} {count:,}회 '
                                 f'({100 * count / trials:.2f}%)' for name, count in first.items())
        lines.append(f'- **{STYLE[algorithm][0]}** ({trials:,}회): 세 주문을 모두 배송한 최빈 순서 '
                     f'{common({order: counts[order] for order in FULL_ORDERS})}; '
                     f'첫 배송 최빈 범주 {common(first)}. 첫 배송 분포: {distribution}.')
    lines.extend(['', '### 세 주문을 모두 배송한 여섯 순서: 건수 (전체 시행 대비 %)', ''])
    _table(lines, ('마감', '배송 순서', *(STYLE[a][0] for a in ALGORITHMS)),
           (('전체' if h == 'all' else f'{h} step', ' → '.join(order), *(cell(a, h, order) for a in ALGORITHMS))
            for h in horizons for order in FULL_ORDERS))
    lines.extend(['### 실패의 부분 배송 순서: 건수 (전체 시행 대비 %)', '',
                  '아래 0·1·2건 배송 범주는 모두 마감 내 세 주문을 마치지 못한 실패다. '
                  '관측 0회인 범주도 생략하지 않는다.', ''])
    _table(lines, ('마감', '종료 시 배송 순서', *(STYLE[a][0] for a in ALGORITHMS)),
           (('전체' if h == 'all' else f'{h} step', ' → '.join(order) if order else '없음 (0건)',
             *(cell(a, h, order) for a in ALGORITHMS))
            for h in horizons for order in ORDERS if order not in FULL_ORDERS))
    lines.extend(['## 세 주문의 배송 순서별 이동 거리와 완료 시간', '',
                  '![세 주문을 모두 배송한 순서별 평균 이동 거리와 완료 시간](figures/order_efficiency.svg)', '',
                  '점 하나는 같은 알고리즘이 **해당 순서로 세 주문을 모두 배송한 에피소드**의 평균이다. '
                  '이동 거리는 실제로 이동한 모든 칸을 센다(복귀·우회 포함). '
                  '완료 시간은 시작부터 세 번째 하차까지의 step 수다. 적재나 게이트 통과 실패도 1 step을 쓴다. '
                  '마지막 하차 뒤에는 복귀하지 않는다. 마감에 실패한 에피소드는 제외하며, 관측이 없으면 평균을 표시하지 않는다.', '',
                  '세 마감과 학습 시드를 합치되 각 에피소드에 같은 가중치를 준다. '
                  '[CSV](delivery_orders.csv)의 `horizon=23`, `25`, `27`로 마감을 나누어 볼 수 있다. '
                  '배송 순서는 정책이 선택한 결과다. 따라서 순서별 평균 차이만으로 순서를 바꾼 효과나 최적 경로를 판단할 수 없다. '
                  '표본 수와 세 주문을 모두 배송한 비율을 함께 보아야 한다.', ''])


def generate(root, *, require_full=False, expected_reward=None):
    """Regenerate this reward arm's analysis from its trained models and raw logs."""
    profile_name, reward_mode, entries = read_manifest(root, expected_reward=expected_reward)
    if require_full and profile_name != 'full':
        raise ValueError(f'{root}/model/manifest.json: default submission must use profile full')
    profile = PROFILES[profile_name]
    horizons = tuple(map(str, HORIZONS)) + ('all',)
    route_data, counts, order_totals = collect_routes(root, profile_name, entries, reward_mode=reward_mode)
    order_rows = aggregate_orders(order_totals, profile)

    rates = {}
    for key, count in counts.items():
        algorithm, seed, horizon = key
        expected = profile.test * (len(HORIZONS) if horizon == 'all' else 1)
        if count.trials != expected:
            raise ValueError(f'test_episodes.csv: {key}: trials={count.trials}, expected={expected}')
        rates[key] = count.success_pct
    pooled = {(a, h): TestCounts.pooled(counts[a, seed, h] for seed in profile.seeds)
              for a in ALGORITHMS for h in horizons}

    learning = {}
    with (root / 'log' / 'learning.csv').open(
            encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = (row['algorithm'], int(row['train_seed']), int(row['real_steps']))
            if key in learning:
                raise ValueError(f'learning.csv: duplicate key {key}')
            learning[key] = row
    expected_keys = {(algorithm, seed, checkpoint)
                     for algorithm in ALGORITHMS for seed in profile.seeds
                     for checkpoint in profile.checkpoints}
    if learning.keys() != expected_keys:
        missing = sorted(expected_keys - learning.keys())
        extra = sorted(learning.keys() - expected_keys)
        raise ValueError(f'learning.csv: missing={missing}, extra={extra}')

    theoretical = {str(h): (100 * optimal, 100 * uniform)
                   for h, (optimal, uniform) in baselines().items()}
    theoretical['all'] = tuple(mean(theoretical[str(h)][i] for h in HORIZONS)
                               for i in (0, 1))
    lines = [
        f'# {WIDTH}×{HEIGHT} 창고 최종 시험 | {"마지막 배송 보상" if reward_mode == COMPLETION else "건당 보상"}', '',
        f'- `{profile_name}` · 학습 시드 {", ".join(map(str, profile.seeds))} · '
        f'정책당 학습 {profile.budget:,} step, 최종 시험 마감별 {profile.test:,}회 '
        f'(전체 {len(HORIZONS) * profile.test:,}회). 모든 정책에 같은 시험 시나리오를 사용했다.',
        '- 기본 보상: ' + (
            f'**마지막 배송 보상** (`{reward_mode}`). 세 번째 상자를 내릴 때만 1점을 준다. 두 건에서 마감되면 총점은 0이다.'
            if reward_mode == COMPLETION else
            f'**건당 보상** (`{reward_mode}`). 상자를 내릴 때마다 1/3점을 준다. '
            '두 건에서 마감되면 총점은 2/3이고, 세 건을 모두 마쳐도 추가 보너스는 없다.'),
        '- 학습할 때는 기본 보상에 진행도 변화 `Φ(다음) − Φ(현재)`를 더한다(reward shaping). '
        '종료 전 `Φ = 0.25 × 배송 건수 + 0.125 × 적재 여부`다. 출발과 종료에서 Φ가 0이므로 '
        '한 에피소드의 총점은 바뀌지 않는다.',
        '- **세 주문을 모두 배송한 비율**은 세 주문을 마감 내 모두 배송한 에피소드 수 / 시작한 전체 에피소드 수, '
        '**주문 배송률**은 하차한 주문 수 / 접수한 전체 주문 수다. 에피소드마다 세 주문을 접수하며 '
        '실패·부분 배송도 두 분모에 포함한다. 이 정의는 보상 조건과 관계없이 같다.',
        '- 모든 학습 시드의 마지막 모델을 평가했다. 같은 시나리오로 여러 모델을 시험했으므로 '
        '각 기록을 독립 표본으로 보지 않는다. 범위는 시드별 최솟값과 최댓값이다. '
        '차이는 반올림 전 비율로 계산하고 퍼센트포인트(%p)로 표시한다.', '',
    ]
    if profile_name == 'smoke':
        lines.extend(['**smoke는 실행 경로 점검용이며 알고리즘 순위나 본실험 결론에 사용하지 않는다.**', ''])

    lines.extend(['[학습된 정책의 시험 배송 경로를 step별로 비교하기](delivery_routes.html)', '',
                  '## 이 보상 조건의 전체 결과', '',
                  '세 마감과 학습 시드를 합산한 최종 시험 결과다.'])
    for algorithm in ALGORITHMS:
        count = pooled[algorithm, 'all']
        lines.append(f'- **{STYLE[algorithm][0]}**: 세 주문을 모두 배송한 비율 {count.success_pct:.2f}% '
                     f'({count.successes:,}/{count.trials:,}회), 주문 배송률 {count.fulfillment_pct:.2f}% '
                     f'({count.delivered_orders:,}/{count.requested_orders:,}건).')
    lines.append('')

    lines.extend(['## 최종 시험: 세 주문을 모두 배송한 비율과 주문 배송률', '',
                  '반올림한 비율을 평균 내지 않고 성공·시행 수와 배송·접수 건수를 먼저 합산했다.', '',
                  '![세 마감을 합친 세 주문을 모두 배송한 비율과 주문 배송률](figures/test_fulfillment.svg)', ''])
    _table(lines, ('알고리즘', '마감', '3건 완료 / 전체 에피소드 (회)', '세 주문을 모두 배송한 비율 (%)',
                   '배송 / 접수 (건)', '주문 배송률 (%)'),
           ((STYLE[a][0], '전체' if h == 'all' else f'{h} step', f'{c.successes:,} / {c.trials:,}', f'{c.success_pct:.2f}',
             f'{c.delivered_orders:,} / {c.requested_orders:,}', f'{c.fulfillment_pct:.2f}')
            for (a, h), c in pooled.items()))

    lines.extend(['## 이론 기준선 (실측 시험 아님)', '',
                  '모형을 아는 최적 정책(`oracle`)과 합법 행동을 균등하게 고르는 무작위 정책(`uniform_random`)의 '
                  '세 주문을 모두 배송할 이론 확률이다. 최적 정책은 이 확률이 가장 높은 행동을 고르며, '
                  '주문 배송률의 최적값이나 상한을 나타내지는 않는다. '
                  '따라서 건당 보상으로 학습한 정책에도 세 주문을 모두 배송한 비율과 비교할 때만 사용한다. '
                  '초기 혼잡은 균등하게 섞고, 전체 값은 세 마감의 균등 평균이다. '
                  '학습 시드·시험 시행 수·학습 시간은 해당하지 않는다.', ''])
    _table(lines, ('마감', '최적 정책 (`oracle`, %)', '무작위 정책 (`uniform_random`, %)'),
           (('전체' if h == 'all' else f'{h} step', f'{theoretical[h][0]:.6f}', f'{theoretical[h][1]:.6g}') for h in horizons))

    lines.extend(['## 최종 시험: 학습 시드별 분포', '',
                  '최적 정책과의 격차 = 세 주문을 모두 배송할 이론 확률 − 실측 비율의 시드 평균이다. '
                  '유한 표본의 실측 비율은 이론 기대값보다 높을 수 있으므로 음의 격차도 가능하다.', ''])
    lines.extend(['![마감별 최종 시험 세 주문을 모두 배송한 비율](figures/test_success.svg)', ''])
    rows = []
    for algorithm in ALGORITHMS:
        for horizon in horizons:
            values = [rates[algorithm, seed, horizon] for seed in profile.seeds]
            trials = counts[algorithm, profile.seeds[0], horizon].trials
            group = pooled[algorithm, horizon]
            rows.append((STYLE[algorithm][0], '전체' if horizon == 'all' else f'{horizon} step', len(values), trials,
                         f'{group.successes}/{group.trials}', f'{mean(values):.6f}',
                         f'{min(values):.6f}', f'{max(values):.6f}',
                         f'{theoretical[horizon][0] - mean(values):.6f}'))
    _table(lines, ('알고리즘', '마감', '학습 시드 수', '시드당 시행 수', '합산 성공/시행',
                   '평균 (%)', '최소 (%)', '최대 (%)', '최적 정책과의 격차 (%p)'), rows)
    _delivery_orders(lines, order_rows)

    lines.extend(['## 같은 학습 시드의 쌍별 차이', '',
                  '차이 = 앞 알고리즘 − 뒤 알고리즘의 세 주문을 모두 배송한 비율이며, 양수는 앞쪽이 높다는 뜻이다. '
                  '평균은 같은 시드끼리 계산한 차이의 산술평균이다.', ''])
    rows = []
    for first, second in combinations(ALGORITHMS, 2):
        for horizon in horizons:
            differences = [rates[first, seed, horizon] - rates[second, seed, horizon]
                           for seed in profile.seeds]
            for seed, difference in zip(profile.seeds, differences):
                rows.append((STYLE[first][0], STYLE[second][0], '전체' if horizon == 'all' else f'{horizon} step', seed, f'{difference:.6f}'))
            rows.append((STYLE[first][0], STYLE[second][0], '전체' if horizon == 'all' else f'{horizon} step', '평균', f'{mean(differences):.6f}'))
    _table(lines, ('앞 알고리즘', '뒤 알고리즘', '마감', '학습 시드', '차이 (%p)'), rows)

    lines.extend(['## 실제 경험에 따른 학습 중 평가', '',
                  f'학습 중 평가(validation)는 체크포인트마다 별도 시나리오를 마감별 {profile.validation}회 사용한다. '
                  '각 칸에는 성공 횟수 / 전체 시험 횟수와 세 주문을 모두 배송한 비율(%)을 적었다. 최종 시험(test)과 분리하며 Q값이나 학습 난수 생성기의 상태를 바꾸지 않는다. '
                  '체크포인트마다 같은 평가 시나리오를 재사용한다.', ''])
    lines.extend(['![실제 경험에 따른 학습 중 평가의 세 주문을 모두 배송한 비율](figures/learning_curve.svg)', ''])
    validation_rows, cost_rows = [], []
    for algorithm in ALGORITHMS:
        for seed in profile.seeds:
            for checkpoint in profile.checkpoints:
                row = learning[algorithm, seed, checkpoint]
                cells = []
                for horizon in HORIZONS:
                    successes = int(row[f'validation_success_h{horizon}'])
                    cells.append(f'{successes}/{profile.validation} '
                                 f'({100 * successes / profile.validation:.6f}%)')
                successes, trials = int(row['validation_success']), int(row['validation_trials'])
                cells.append(f'{successes}/{trials} ({100 * successes / trials:.6f}%)')
                validation_rows.append((STYLE[algorithm][0], seed, checkpoint, *cells))
                planning = int(row['planning_updates'])
                cost_rows.append((STYLE[algorithm][0], seed, checkpoint, planning, checkpoint + planning,
                                  f'{float(row["train_seconds"]):.6f}'))
    _table(lines, ('알고리즘', '학습 시드', '실제 경험 (step)',
                   *(f'마감 {h} step' for h in HORIZONS), '전체'), validation_rows)

    lines.extend(['## 누적 갱신 수와 학습 시간', '',
                  '환경과 상호작용하는 매 step에 실제 경험으로 TD 갱신을 한 번 수행한다. '
                  '계획 갱신(planning update)은 실제 경험 예산에서는 제외하지만 총 갱신 수와 계산 비용에는 포함한다. '
                  '학습 시간은 `perf_counter`로 측정한 누적 초이며 학습 중 평가 시간은 제외한다. '
                  '같은 실제 경험 예산이 같은 계산량이나 실행 시간을 뜻하지는 않는다.', ''])
    _table(lines, ('알고리즘', '학습 시드', '실제 경험 갱신 (회)', '계획 갱신 (회)',
                   '총 갱신 (회)', '누적 학습 시간 (초, 평가 제외)'), cost_rows)
    lines.extend(['## 해석 범위', '',
                  '마감별 세 주문을 모두 배송한 비율과 최적 정책과의 격차는 시간 제약에 따른 성능 차이를, '
                  '학습 중 평가 곡선은 실제 경험당 표본 효율을 보여준다. '
                  'Dyna-Q의 추가 계획 비용은 갱신 수와 학습 시간을 함께 보아야 한다. '
                  '결론은 이 창고 모형·학습 설정·학습 시드·시나리오에 한정된다.', ''])

    directory = root / 'figures'
    directory.mkdir(exist_ok=True)
    write_charts(directory, profile_name, profile, learning, rates, pooled, reward_mode=reward_mode)
    write_order_chart(directory, profile_name, order_rows, reward_mode=reward_mode)
    write_efficiency_chart(directory, profile_name, order_rows, reward_mode=reward_mode)
    write_orders(root, order_rows)
    write_view(root, route_data)
    with (root / 'summary.csv').open(
            'w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(SUMMARY_COLUMNS)
        writer.writerows((*key, *count.summary_values()) for key, count in counts.items())
    with (root / 'comparison.md').open('w', encoding='utf-8', newline='') as stream:
        stream.write('\n'.join(lines))
