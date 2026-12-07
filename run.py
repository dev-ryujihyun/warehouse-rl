"""Offline warehouse RL experiments. With no arguments, replay the submission."""
import argparse
import csv
from pathlib import Path
import sys

if sys.version_info < (3, 10):
    sys.exit('ERROR: CPython 3.10 이상이 필요합니다. python3 --version을 확인하세요.')

ROOT = Path(__file__).resolve().parent
SUBMITTED = ROOT / "05_analysis"
sys.path.insert(0, str(ROOT / "04_implementation"))

from analysis.results import generate
from analysis.rewards import compare_rewards
from learning.config import COMPLETION, PER_DELIVERY, PROFILES, REWARD_MODES
from learning.experiment import run_experiment
from analysis.replay import replay
from learning.storage import read_manifest


def _positive_jobs(value):
    jobs = int(value)
    if jobs < 1:
        raise argparse.ArgumentTypeError('--jobs에는 1 이상의 정수를 지정하세요.')
    return jobs


def _test_table(root, reward_mode, result):
    name, models, totals = result
    print(f'{root}: reward={reward_mode} profile={name} models={models} '
          f'episodes={sum(count.trials for count in totals.values())}')
    print(f'{"algorithm":16} {"success/trials":>15} {"success rate":>14} '
          f'{"delivered/requested":>20} {"fulfillment rate":>17}')
    for algorithm, count in totals.items():
        print(f'{algorithm:16} {f"{count.successes}/{count.trials}":>15} {count.success_pct:13.2f}% '
              f'{f"{count.delivered_orders}/{count.requested_orders}":>20} {count.fulfillment_pct:16.2f}%')


def _verify_pair(baseline, per_delivery, *, require_full=False, regenerate=False):
    first, _, _ = read_manifest(baseline, expected_reward=COMPLETION)
    second, _, _ = read_manifest(per_delivery, expected_reward=PER_DELIVERY)
    if first != second:
        raise ValueError(f'paired profiles must match: baseline={first}, per_delivery={second}')
    if require_full and first != 'full':
        raise ValueError('default submission must use profile full for both rewards')
    for root, reward in ((baseline, COMPLETION), (per_delivery, PER_DELIVERY)):
        if regenerate:
            generate(root, require_full=require_full, expected_reward=reward)
            _generated(root)
        result = replay(root, require_full=require_full, expected_reward=reward)
        _test_table(root, reward, result)


def _generated(root):
    print(f'{root}: figures/learning_curve.svg, figures/test_success.svg, figures/test_fulfillment.svg, '
          'figures/delivery_orders.svg, figures/order_efficiency.svg, delivery_orders.csv, '
          'delivery_routes.html, summary.csv, comparison.md')


def _paired(baseline, per_delivery, *, write):
    compare_rewards(baseline, per_delivery, write=write)
    if write:
        print(f'{baseline}: reward_comparison.csv, figures/reward_comparison.svg, '
              'figures/reward_learning.svg')
    print('PAIRED VERIFIED: all_three_delivered + per_delivery')


def main():
    parser = argparse.ArgumentParser(description='창고 배송 모델을 학습하거나 저장된 모델로 제출 결과를 검증합니다.')
    commands = parser.add_subparsers(dest='command')
    verify = commands.add_parser('verify', help='저장된 모델로 시험을 다시 치르고 원자료와 대조')
    verify.add_argument('--source', type=Path, help='검증할 실험 폴더. 생략하면 두 보상 조건을 모두 검증합니다.')
    analyze = commands.add_parser('analyze', help='저장된 모델과 기록에서 분석 표·그래프·경로 화면을 다시 생성')
    analyze.add_argument('--source', type=Path, help='분석할 실험 폴더. 생략하면 제출된 두 보상 조건을 함께 분석합니다.')
    train = commands.add_parser('train', help='선택한 보상으로 새 모델을 학습하고 결과를 저장')
    train.add_argument('--profile', choices=PROFILES, required=True, help='smoke: 짧은 실행 확인 / full: 제출본과 같은 학습 예산')
    train.add_argument('--reward', choices=REWARD_MODES, default=COMPLETION, help='기본 보상: 마지막 배송 보상(세 번째 배송에만 1점, 기본값) 또는 건당 보상')
    train.add_argument('--jobs', type=_positive_jobs, default=1, help='동시에 학습할 모델 수(기본값: 1)')
    train.add_argument('--output', type=Path, required=True, help='결과를 저장할 새 폴더 경로')
    compare = commands.add_parser('compare', help='같은 프로필로 학습한 두 보상 조건을 검증하고 비교표·그래프 생성')
    compare.add_argument('--baseline', type=Path, required=True, help='마지막 배송 보상(all_three_delivered) 결과 폴더')
    compare.add_argument('--per-delivery', type=Path, required=True, help='건당 보상(per_delivery) 결과 폴더')
    args = parser.parse_args()
    try:
        if args.command == 'train':
            run_experiment(args.output, args.profile, reward_mode=args.reward, jobs=args.jobs)
            return 0
        if args.command == 'compare':
            _verify_pair(args.baseline, args.per_delivery)
            _paired(args.baseline, args.per_delivery, write=True)
            return 0
        source = getattr(args, 'source', None)
        if source is not None:
            if args.command == 'analyze':
                generate(source)
                _generated(source)
            _, reward, _ = read_manifest(source)
            _test_table(source, reward, replay(source))
            print('VERIFIED')
            return 0
        per_delivery = SUBMITTED / PER_DELIVERY
        _verify_pair(SUBMITTED, per_delivery, require_full=True, regenerate=args.command == 'analyze')
        _paired(SUBMITTED, per_delivery, write=args.command == 'analyze')
        return 0
    except (OSError, ValueError, csv.Error) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
