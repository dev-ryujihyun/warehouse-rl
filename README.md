# Warehouse RL | 창고 배송의 두 보상 방식 비교

세 번째 상자를 내려야 1점을 주는 **마지막 배송 보상**과 상자마다 1/3점씩 주는 **건당 보상**을 비교했다. 두 건만 배송하고 끝나면 각각 0점과 2/3점이다. 시험에서 Dyna-Q는 건당 보상을 받도록 학습했을 때 상자를 1,169개 더 배송했지만, 세 주문을 모두 마친 횟수는 316회 줄었다. [실험 결과와 해석](06_report/report.md)

[실험 설계](02_spec/design.md) · [알고리즘별 학습 곡선](05_analysis/figures/reward_learning.svg) · [보상별 최종 성적](05_analysis/figures/reward_comparison.svg) · [배송 경로와 순서](06_report/figures/routes-seed44-h27-ep182.png)

## 제출본 검증

저장소를 내려받은 뒤 `run.py`가 있는 폴더에서 다음 한 줄을 실행한다. CPython 3.10 이상이면 된다. 패키지 설치, 네트워크 연결, GPU, 재학습은 필요 없다.

```sh
python3 run.py verify
```

`python3 run.py`도 같은 검증을 실행한다. 두 보상으로 학습한 모델 30개가 같은 시나리오 900개씩을 다시 주행한다. 프로그램은 **27,000회**의 배송 기록을 원자료와 대조하고, 순서별 거리·완료 시간과 두 보상의 성적 차이가 제출된 집계와 일치하는지 확인한다. 모델과 파일은 수정하지 않는다.

마지막 줄이 `PAIRED VERIFIED: all_three_delivered + per_delivery`이고 종료 코드가 0이면 통과다. 한 조건만 확인하려면 `python3 run.py verify --source ./05_analysis/per_delivery`처럼 해당 폴더를 지정한다. 이때 통과 표시는 `VERIFIED`다. 두 명령 모두 파일 해시와 `warehouse-grid-v4`의 지도·행동 규칙을 확인하므로 다른 창고에서 학습한 모델로 대체할 수 없다.

## 10×10 창고의 적재·이동 규칙과 배송 순서

```text
..........
.####.###.
..A...#...
..#.#.#.#.
C...D.....
.##.#.#.#.
...#..B...
.###.###..
....#..##.
..........
```

`D`는 적재소, `A·B·C`는 배송지, `#`는 선반이다. 세 배송지 모두 D에서 네 칸 거리다. C로 가는 길은 늘 열려 있다. A와 B 앞에는 게이트가 하나씩 있다. 출발할 때 두 게이트 중 하나를 같은 확률로 뽑는다. 로봇이 지나가려 할 때 뽑힌 쪽이 닫혀 있을 확률은 80%, 다른 쪽은 15%다. 한 번에 상자 하나만 실을 수 있으므로 세 번 나가고 두 번 돌아와야 한다. 최단 시간은 **23 step**이다(적재 3회 + 이동 5구간 × 4칸).

로봇은 D에서 다음에 실을 상자와 배송지까지 갈 길을 직접 고른다. 예를 들어 C와 A에 상자를 내리고 B행 상자는 실은 채 마감을 맞았다면 기록은 `C → A`다. 이때 총보상은 마지막 배송 보상에서 **0**, 건당 보상에서 **2/3**이다. 시험에서는 보상에 관계없이 똑같이 센다. 이 시험에서는 세 건을 다 마치지 못했으니, 세 주문을 모두 배송한 비율은 **0회 / 1회 = 0%**, 세 상자 중 둘을 내렸으니 주문 배송률은 **2건 / 3건 ≈ 66.67%**다.

## 자료 안내

| 폴더 | 내용 |
|---|---|
| [01_research](01_research/background.md) · [02_spec](02_spec/design.md) · [03_plan](03_plan/plan.md) | 연구 질문과 참고문헌, 창고·보상·평가 규칙, 단계별 작업과 완료 기준 |
| `04_implementation/` | `learning/`은 환경과 학습, `analysis/`는 평가와 집계, `web/`은 경로 재생과 GIF 저장, `tests/`는 회귀 검사 |
| `05_analysis/` | [마지막 배송 보상 결과](05_analysis/comparison.md). 하위 `per_delivery/`에는 [건당 보상 결과](05_analysis/per_delivery/comparison.md)가 있다. 각 조건의 `model/`에는 최종 Q-table 15개와 SHA-256 해시 목록, `log/`에는 학습·시험 기록이 있다. |
| `06_report/` | 보고서([Markdown](06_report/report.md) · [PDF](06_report/report.pdf)), 5분 발표자료([PPTX](06_report/warehouse-rl-5min.pptx) · [PDF](06_report/warehouse-rl-5min.pdf) · [대본](06_report/warehouse-rl-5min-script.md)), [상세 발표](06_report/warehouse-rl-presentation.pptx), 보충 설명([HTML](06_report/warehouse-rl-explained.html) · [PDF](06_report/warehouse-rl-explained.pdf)), 배송 순서를 표시한 경로 지도, 보상별·알고리즘별 배송 GIF |
| [07_future_works](07_future_works/next-experiments.md) | 이번 실험만으로 답할 수 없는 질문과 후속 실험 설계 |

## 그래프와 경로 읽기

먼저 그림 위의 **범례**를 확인한다. 두 보상을 비교하는 그래프에서는 **파란 원이 마지막 배송 보상**, **주황색 빈 마름모가 건당 보상**이다. 한 보상 안에서 알고리즘을 비교할 때는 **원(Q-learning)·네모(Expected SARSA)·세모(Dyna-Q)**로 바뀐다. 색만 보고 두 종류의 그림을 같은 방식으로 읽지 않도록 한다.

- **학습 중 평가와 최종 시험.** [학습 곡선](05_analysis/figures/reward_learning.svg)은 30만·150만·300만 step에서 세 주문을 모두 배송한 비율을 보여 준다. [최종 성적 그래프](05_analysis/figures/reward_comparison.svg)와 [마감별 비교표(CSV)](05_analysis/reward_comparison.csv)는 학습이 끝난 모델을 별도의 시험에서 평가한 결과다.
- **배송 순서.** [마지막 배송 보상](05_analysis/figures/delivery_orders.svg)과 [건당 보상](05_analysis/per_delivery/figures/delivery_orders.svg) 그래프에서 각 순서가 **전체 출발** 중 차지하는 비율을 비교한다. 마감까지 한두 곳만 다녀온 시험도 분모에 남는다.
- **거리와 시간.** 순서별 평균은 [마지막 배송 보상](05_analysis/figures/order_efficiency.svg)과 [건당 보상](05_analysis/per_delivery/figures/order_efficiency.svg)에서 따로 볼 수 있다. 거리는 실제 움직인 칸 수, 완료 시간은 마지막 하차까지 쓴 행동 수다. 게이트에 막히면 거리만 그대로다. `n=0`이면 그 순서로 마친 시험이 없어 평균을 낼 수 없다.
- **경로 재생.** [마지막 배송 보상 화면](05_analysis/delivery_routes.html)과 [건당 보상 화면](05_analysis/per_delivery/delivery_routes.html)에서 같은 학습 시드·마감·시험 번호를 선택한다. 1배속에서는 0.24초마다 다음 행동의 결과를 보여 준다. 멈춘 뒤 슬라이더를 움직이면 같은 시점의 세 로봇을 비교할 수 있다.

그림이나 표를 다시 만들 때는 `python3 run.py analyze`를 실행한다. `analyze --source ./runs/full-1`처럼 폴더를 지정하면 해당 조건만 분석한다. 모델과 원자료는 바뀌지 않는다.

## 시험 182번의 배송 경로 지도와 GIF

[경로 지도(PNG)](06_report/figures/routes-seed44-h27-ep182.png)에는 **출발점 D, 이동 경로, 배송 순서, 마지막 위치**를 표시했다. 노란 숫자 1·2·3은 상자를 내린 순서, 화살표는 이동 방향, 큰 색 도형은 마지막에 멈춘 칸이다. 같은 방향으로 여러 번 지난 길은 한 번만 그리되 총 이동 거리에는 모두 센다.

같은 **학습 시드 44 · 마감 27 step · 시험 182번**의 [마지막 배송 보상 GIF](06_report/figures/comparison-seed44-h27-ep182-1x.gif)에서는 세 모델 모두 마감에 맞춰 도착하지만, 두 번째 배송지는 서로 다르다. [건당 보상 GIF](06_report/figures/per-delivery-comparison-seed44-h27-ep182-1x.gif)에서는 Expected SARSA만 세 주문을 모두 마친다. 마지막 배송 보상 모델은 [Q-learning](06_report/figures/q_learning-seed44-h27-ep182-1x.gif), [Expected SARSA](06_report/figures/expected_sarsa-seed44-h27-ep182-1x.gif), [Dyna-Q](06_report/figures/dyna_q-seed44-h27-ep182-1x.gif)으로 나눠 볼 수도 있다.

GIF는 출발 장면과 27번의 행동을 한 장면씩 보여 준다(1배속 28프레임, 7.92초). A·B 옆의 선은 벽이 아니라 게이트다. 닫힌 게이트를 만나면 로봇은 제자리에서 한 번의 행동을 쓴다. 매 행동 후 15% 확률로 A와 B의 닫힘 확률이 서로 바뀐다.

다른 시험의 이동 과정도 저장할 수 있다. 경로 화면에서 시드·마감·시험 번호·배속을 고르고 GIF 저장 메뉴를 연다. 세 모델을 나란히 저장하거나 하나만 고를 수 있다. 현재 재생 위치와 관계없이 시작부터 마지막 행동까지 저장한다.

## 직접 학습하기 (선택)

두 보상 조건을 각각 새 폴더에 학습한 뒤 비교한다. `--output`에는 존재하지 않는 경로를 지정한다. `--jobs`는 동시에 학습할 모델 수다(기본 1). 명령이 작동하는지만 빠르게 확인하려면 두 `full`을 모두 `smoke`로 바꾸고 새 폴더명을 쓴다. `smoke` 결과는 성능 비교용이 아니다.

```sh
python3 run.py train --profile full --reward all_three_delivered --jobs 4 --output ./runs/completion
python3 run.py train --profile full --reward per_delivery --jobs 4 --output ./runs/per-order
python3 run.py compare --baseline ./runs/completion --per-delivery ./runs/per-order
```

각 출력 폴더에 모델(`model/`), 원자료(`log/`), 그래프(`figures/`), 요약표(`summary.csv`, `delivery_orders.csv`), 분석 문서(`comparison.md`), 경로 화면(`delivery_routes.html`)이 생긴다. `compare`는 두 결과를 검증하고 마지막 배송 보상 폴더에 비교표와 그래프를 저장한다.

환경 규칙과 학습·평가 코드의 회귀 검사는 다음 명령으로 실행한다.

```sh
PYTHONPATH=04_implementation python3 -B -S -m unittest discover -s 04_implementation/tests
```
