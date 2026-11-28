# 누화가 있는 3레인 SerDes의 TX 에너지 비교

[실험 결과](RESULTS_KO.md) · [seed별 그림](TRADEOFF.png) · [집계 JSON](comparison.json) · [원시 측정과 실행 기록](raw_results.tar.gz)

2단 버퍼의 20레인 EDP 시험은 보조 실험이다. 이 시험은 기존 3레인 SerDes의 가운데 레인과 양옆 누화원, 총 108개 MOS, 합성 RC/RLC 채널을 사용한다. 모든 레인이 프리드라이버 폭 두 개, 출력 폭, P/N 폭 비, enable 폭 비, 송신 직렬 저항을 공유한다. 목적함수는 전원에서 적분한 TX 페이로드 pJ/bit다.

## 탐색 예산과 품질 기준

- 제약 BO, SCBO, DNN-Opt는 타깃 데이터만 사용한다. KATO, MLP200, 무작위 소스 매핑, elite 소스 매핑에는 같은 2레인 설계 50개의 보관된 네 조건 측정을 제공한다. 소스 시드와 선택 설계는 실행 프로토콜에 기록한다.
- 기존 3레인 연구의 네 개발 채널과 공통 초기점 8개를 사용한다. seed 21–23에서 방법당 `18설계 × 4조건 + 3설계 × 8조건 = 96` transient를 지불한다. 첫 단계의 상위 두 후보와 제약 여유 최대 후보를 긴 검증으로 넘긴다. 검증을 통과한 최저 에너지 후보를 잠근다. 통과 후보가 없으면 제약 위반이 가장 작은 후보를 진단용으로 남기고 개발 실패로 기록한다.
- 개발의 한 transient에는 64비트 훈련 패킷 세 개와 독립 페이로드 한 개가 들어간다. 프레임 사이는 교번 패턴 8비트로 구분한다. 처음 세 프레임에서 위상 코드 16·32·48의 세 레인 최악 마진을 읽고 포물선으로 공통 위상 하나를 선택한다. 그 위상에서 별도 페이로드를 채점한다. 짧은 개발 페이로드는 64비트, 긴 검증 페이로드는 128비트다.
- 회로를 잠근 뒤 seed 49108에서 RC 8채널과 RLC 8채널을 시험한다. 각 채널에서 훈련 64비트 세 패킷으로 위상을 정하고 새 512비트 패킷 네 개로 판정한다. 세 레인의 모든 패킷이 aperture margin ≥ 0.08 V/VDD, 중심 비트 오류 0, overshoot ≤ 0.20 VDD일 때 채널을 통과한다. 모든 탐색 seed와 방법은 같은 채널·패킷을 공유한다.
- 실행 시간을 추정할 때 기존 bo11을 채널 0의 첫 훈련·검증 패킷에서 한 번씩 돌려 시간과 TX 에너지를 기록했다. 사이징 및 위상 선택에는 동결된 개발 채널과 훈련 관측만 주어진다.
- RX 보정 교차 평가는 잠근 TX와 같은 검증 파형을 써서 무보정, 그리드, 포물선을 비교한다. 포물선과 그리드는 같은 세 관측을 공유한다. 훈련 패킷 전송에 든 TX 에너지는 실제로 적분한다. 수신기, 보정 로직, 마진 모니터의 전력은 모델 범위 밖이다.

SCBO·KATO·DNN-Opt는 기존 7개 비교의 순차 구현을 재사용한다. SCBO와 KATO의 초기 관측 수를 8개로 맞췄다. KATO는 보관된 두 레인 측정으로 소스 GP를 훈련한다. MLP200은 같은 200회 측정에서 만든 설계별 집계값을 학습하고 타깃 초기점에서 출력 오프셋을 맞춘다. 두 매핑 방법은 동일한 MLP와 타깃 GP를 사용하며, 같은 의미의 여섯 좌표에 각각 무작위 소스 설계 세 개와 소스 품질·에너지 순위 상위 세 개를 대응시킨다. 소스 측정은 당시 실행의 시뮬레이터와 회로 해시로 추적한다.

## 재현

저장소 루트에서 NumPy, SciPy, PyTorch, Matplotlib와 ngspice가 설치된 환경을 사용한다.

보관된 측정에서 보고서와 그림을 다시 생성할 수 있다.

```bash
results=implementation_results/20261128_serdes_seven
replay=$(mktemp -d)
tar -xzf "$results/raw_results.tar.gz" -C "$replay"
python -m experiments.report_serdes_seven "$replay/campaigns/20261128_serdes_seven" "$replay/report"
```

처음부터 SPICE를 실행하려면 다음 명령을 사용한다.

```bash
export NGSPICE_BIN=/absolute/path/to/ngspice
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=campaigns/20261128_serdes_seven
python -m experiments.run_serdes_seven --output "$out" --workers 12
python -m experiments.report_serdes_seven "$out" implementation_results/20261128_serdes_seven
```

실행 폴더의 `protocol.json`은 입력 해시와 측정 정의를, `runs/`는 21개 탐색 기록을, `locked.json`은 독립 시험 전 동결된 설계를 보존한다. `dev/`와 `holdout/`에 저장된 측정은 같은 프로토콜로 재개할 때 재사용한다. `summary.json`은 독립 패킷별 곡선, 보정 코드, 통과 여부, 에너지 및 회계를 담는다. 보고서 생성 시 원자료에서 품질 통과와 훈련 에너지를 다시 계산한다.

## 전이 탐색과 제약 BO의 비교

[seed 31–35와 독립 RC/RLC 16채널의 결과](../20261129_serdes_response_transfer/README.md)

`response_transfer`는 채널별 마진과 오버슈트를 모델링하고, 소스 회로에서 학습한 사이징 응답이 타깃 교차검증 오차를 줄이는 지표에만 가중치를 준다. `response_search`는 같은 탐색과 검증 절차를 타깃 관측만으로 수행한다. 두 방법 모두 짧은 측정 12·15·18번째 직후 긴 검증을 한 번씩 수행하고, 검증 결과가 도착하면 다음 후보의 예상 마진을 보정한다. BO와 같은 공통 초기점 8개와 `18 × 4 + 3 × 8 = 96`회 타깃 개발 예산이다. 소스 전이 방법의 보관된 200회 측정은 별도로 기록한다.

기존 결과를 보관한 폴더와 다른 출력 경로를 사용한다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.run_serdes_seven \
  --methods constrained_search response_search response_transfer \
  --seeds 31 32 33 34 35 --holdout-seed 49118 \
  --output campaigns/serdes_response_transfer --workers 12
```

`summary.json`의 `paired_vs_constrained_search`에는 같은 탐색 seed에서 개발·독립 검증을 모두 통과했는지와, 두 설계가 모두 통과했을 때의 독립 채널 평균 TX pJ/bit 차이가 기록된다. 음의 차이가 에너지 개선이다.

이 실행은 기존 2레인 기록을 3레인 타깃으로 전이한다. 새 PDK나 TX 토폴로지의 타깃 벤치에서는 같은 최적화기를 재사용하고, 물리적으로 대응하는 사이징 변수에 공통 역할 이름을 지정한다. 추가된 변수의 효과는 타깃 측정으로 학습한다. 새 PDK 모델과 확장 TX의 측정 하네스는 별도로 연결해야 한다.
