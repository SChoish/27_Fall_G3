# 긴 검증을 기준으로 한 3레인 SerDes 사이징

[독립 비교 결과](RESULTS_KO.md) · [집계 JSON](comparison.json) · [독립 비교 원시 기록](raw_results.tar.gz)

초기 긴 검증을 쓰는 타깃 전용 탐색의 일정을 기존 타깃 전용 브래킷과 비교한다. 세 방식은 8개 초기 설계, 총 18개 짧은 설계 × 4조건, 긴 설계 3개 × 8조건의 논리 SPICE 96회를 공유한다.

| 방법 | 긴 검증 시점 |
|---|---|
| 브래킷 탐색 | 12·15·18번째 짧은 설계 직후 |
| 초기 기준점 | 8·13·18번째 |
| 늦은 기준점 | 12·15·18번째 |

초기·늦은 기준점 방식은 같은 후보·회귀·예비 여유 규칙을 사용한다. 검증을 먼저 하면 그때 관측된 후보와 이후 탐색에 들어가는 피드백 시점도 달라진다. 긴 합격점만 중심으로 삼고, 기존 중심보다 에너지가 낮은 긴 합격점으로만 교체한다. 마진·오버슈트 여유는 짧은 패킷의 채널별 변화량을 두 긴 패킷 각각에 적용한다.

## 단일 seed 물리 파일럿

seed 70의 초기 기준점 방식에서 96회 모두 완료했고 세 긴 검증이 통과했다. 긴 검증 TX 평균은 0.35834, 0.29964, 0.26317 pJ/bit였다. 이는 개발 측정 결과다. 브래킷 seed 64의 실제 긴 측정 기록에는 15번째 통과 이후 18번째에 최저 마진 0.01910 V/VDD인 후보가 있다. 새 피드백 규칙에 이 측정을 재입력하자 기존 중심을 유지하고 반경을 0.10에서 0.05로 줄였다. [파일럿 측정 및 실행 기록](pilot_raw.tar.gz) · [브래킷 측정 기록](../20261129_serdes_bracket_transfer/README.md)

## 독립 비교 실행

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.run_serdes_seven --output campaigns/serdes_long_anchor \
  --methods bracket_search long_anchor_early long_anchor_late \
  --seeds 71 72 73 74 75 --holdout-seed 49123 --workers 8
```

필요하면 `NGSPICE_BIN`에 ngspice 경로를 지정한다. 초기 기준점의 첫 긴 검증 설계는 방법 공통 에너지 참조용으로 같은 홀드아웃에서 평가한다. 다섯 seed는 같은 RC 8채널과 RLC 8채널을 공유한다.

```bash
results=implementation_results/20261129_serdes_long_anchor
replay=$(mktemp -d)
tar -xzf "$results/raw_results.tar.gz" -C "$replay"
python -m experiments.report_serdes_long_anchor "$replay/campaigns/serdes_long_anchor" "$replay/report"
```
