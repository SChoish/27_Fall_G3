# 3레인 SerDes 에너지 전이 BO 비교

[결과 보고서](RESULTS_KO.md) · [집계 JSON](comparison.json) · [원시 측정 및 실행 기록](raw_results.tar.gz)

커밋 `1b0435e`의 제약 BO와 `energy_transfer_bo`를 탐색 seed 41–45와 독립 홀드아웃 seed 49119에서 비교했다. 두 방법은 타깃 96회 예산, 공통 초기점 8개, 개발 검증 일정, RX 보정, 홀드아웃을 공유한다. 전이 방법은 소스 에너지 예측을 타깃 에너지 예측 평균에만 반영한다. [실험 조건과 실행 명령](../20261129_serdes_response_transfer/README.md#후속-비교--제약-bo에-에너지-전이)

보관된 측정에서 결과를 다시 집계할 수 있다.

```bash
results=implementation_results/20261129_serdes_energy_transfer
replay=$(mktemp -d)
tar -xzf "$results/raw_results.tar.gz" -C "$replay"
python -m experiments.report_serdes_energy_transfer "$replay/campaigns/serdes_energy_transfer" "$replay/report"
```

재집계 시 공통 초기점, 타깃 예산, 동결 설계와 개발·독립 패킷 분리를 확인한다. 저장된 패킷별 마진·오류·오버슈트·에너지에서 품질 판정과 평균 에너지를 다시 계산한다. 실행 매니페스트는 측정 기록과 함께 들어 있다.
