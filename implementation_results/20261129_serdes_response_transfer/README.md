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
