# 3레인 SerDes 브래킷 탐색과 전이

[결과 보고서](RESULTS_KO.md) · [집계 JSON](comparison.json) · [개발·독립 측정 기록](raw_results.tar.gz)

커밋 `5909b35`의 `bracket_search`와 `bracket_transfer`를 탐색 seed 61–65와 독립 RC/RLC 채널 seed 49122에서 비교했다. 두 방법은 같은 초기 설계 8개, 타깃 SPICE 96회 예산과 RX 위상 보정을 사용한다. [알고리즘과 전체 실행 명령](../../experiments/README.md#three-lane-bracketing-of-measured-sizing-directions)

보관된 측정에서 보고서와 집계 JSON을 다시 생성할 수 있다.

```bash
results=implementation_results/20261129_serdes_bracket_transfer
replay=$(mktemp -d)
tar -xzf "$results/raw_results.tar.gz" -C "$replay"
python -m experiments.report_serdes_bracket_transfer "$replay/campaigns/serdes_bracket_transfer" "$replay/report"
```

재집계는 공통 초기 설계, 실측으로 좁힌 구간, 개발·독립 패킷 분리, 채널별 통과, 에너지와 예산을 확인한다.
