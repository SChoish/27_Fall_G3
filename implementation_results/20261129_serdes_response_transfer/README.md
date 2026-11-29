# 3레인 SerDes 응답 전이 실험

[결과 보고서](RESULTS_KO.md) · [집계 JSON](comparison.json) · [원시 측정 및 실행 기록](raw_results.tar.gz)

커밋 `4aa61b0`에 동결된 제약 BO, 응답 탐색, 응답 전이를 탐색 seed 31–35와 새 홀드아웃 seed 49118에서 비교했다. [실험 조건과 재현 명령](../20261128_serdes_seven/README.md#전이-탐색과-제약-bo의-비교)

다음 명령은 저장한 SPICE 측정에서 보고서와 집계 JSON을 다시 생성한다. 보관 파일에는 개발 측정, 탐색 기록, 동결 설계, 독립 패킷의 위상별 마진·오류·에너지 및 실행 매니페스트가 들어 있다.

```bash
results=implementation_results/20261129_serdes_response_transfer
replay=$(mktemp -d)
tar -xzf "$results/raw_results.tar.gz" -C "$replay"
python -m experiments.report_serdes_response "$replay/campaigns/serdes_response_transfer" "$replay/report"
```

보고서는 타깃 예산과 공통 초기점, 개발 중 긴 검증의 순서, 개발·독립 패킷 분리, 원자료의 품질 판정과 에너지를 확인한다. 재개한 초기 개발 측정은 SHA-256으로 일치 여부를 검사한다. 완료된 개별 SPICE 측정만 회계에 포함했다.

## 후속 비교 · 제약 BO에 에너지 전이

[탐색 seed 41–45와 독립 RC/RLC 16채널 결과](../20261129_serdes_energy_transfer/README.md)

`energy_transfer_bo`는 기존 제약 BO에 보관된 2레인 TX 에너지 모델을 더한다. 소스 보정의 가중치는 각 탐색 단계의 3레인 에너지 관측으로 3-fold 교차검증해 정한다. 전이는 `log(TX pJ/bit)` 예측 평균에만 적용한다. BO의 예측 분산, 마진·오버슈트 모델, 획득함수, 공통 초기점 8개와 마지막 긴 검증 3개를 두 실행에서 동일하게 설정한다. 각 실행은 타깃 SPICE 96회를 쓰며, 전이 버전의 보관된 소스 SPICE 200회를 별도 기록한다.

기존 결과 폴더와 다른 경로에서 새 seed로 실행한다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.run_serdes_seven \
  --methods constrained_search energy_transfer_bo \
  --seeds 41 42 43 44 45 --holdout-seed 49119 \
  --output campaigns/serdes_energy_transfer --workers 12
```

두 방법의 개발·독립 검증 통과 여부와 통과한 설계의 에너지 차이는 `summary.json`의 `paired_vs_constrained_search.energy_transfer_bo`에 기록된다. 선택 과정의 소스 가중치는 `runs/*-energy_transfer_bo.json`에서 확인할 수 있다. 이 명령은 기존 3레인 타깃을 사용한다.
