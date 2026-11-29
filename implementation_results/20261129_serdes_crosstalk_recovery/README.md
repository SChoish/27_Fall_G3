# GF180 SerDes 중앙 레인 누화 마진 복구

[실험 결과](RESULTS_KO.md) · [비교 JSON](comparison.json) · [원시 측정](raw_results.tar.gz)

[실험 프로토콜](protocol.json) · [이전 GF180 실험과 실패 진단](../20261129_serdes_bounded_rx/RESULTS_KO.md)

타깃 전용과 소스 전이를 같은 초기 설계 8개, 짧은 평가 72회, 긴 검증 24회로 비교한다. 짧은 개발 조건 네 개 중 두 개는 이전 개발 조건이고, 나머지 두 개는 2.24–2.38 Gb/s 및 0.085–0.105 pF 범위로 새로 생성한 RC와 RLC 조건이다. 두 스트레스 조건에서는 양옆 레인이 중앙 레인 비트의 반대를 동시에 송신한다. 긴 개발 검사도 이 두 조건에서 상관 패킷을 두 개씩 사용한다.

후보와 긴 검사 대상을 고를 때 중앙 레인 예측 마진에 0.02 V/VDD 여유를 준다. 실제 통과 마진은 0.08 V/VDD이며 비트 오류와 오버슈트 조건도 적용한다. 스트레스 검사에서 중앙 레인이 탈락하면 다음 제안에서 각 폭과 저항의 독립 변동, 두 변수 조합, 여러 변수 조합을 평가한다. 통과가 예측되고 기준 TX 이하 에너지인 후보에서 최소 중앙 마진이 가장 높은 점을 먼저 고른다. 그런 후보가 없으면 전체 후보에서 최소 중앙 마진을 최대화한다. 긴 검사를 통과한 기준 TX는 더 낮은 에너지로 긴 검사를 통과한 설계가 나오면 갱신한다.

소스 전이 방식은 기존 SKY130 모델의 최악 레인 마진 변화량을 중앙 레인 변화량의 대리 예측으로 쓴다. 타깃 실측에서 예측 오차가 줄어든 경우에만 양의 가중치를 얻으며 가중치는 복구 제안의 중앙 레인 항에 적용된다. 기존 소스 측정 비용은 576회다.

독립 검증은 새 seed 49132에서 생성한 일반 조건 8개와 스트레스 조건 8개에서 수행한다. 이전 실패 채널을 포함한 seed 49125의 패킷은 후보 생성과 새 성능 계산에 사용하지 않는다. RX 코드는 실험 전체에서 16–48로 제한한다.

## 저장소 루트에서 실행

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
models=$(mktemp -d)
tar -xzf implementation_results/20261129_serdes_delta_pdk/source_raw.tar.gz -C "$models"
gzip -dc third_party/gf180_serdes/gf180_tt.spice.gz > "$models/gf180_tt.spice"
python -m experiments.run_pdk_delta_transfer \
  --domain gf180_split --gf-model "$models/gf180_tt.spice" \
  --models "$models/campaigns/serdes_source_sky_base_deeper" \
  --rx-policy quadratic_bounded --methods target_only contrast \
  --seeds 101 102 103 104 105 --stress-development-seed 49131 --holdout-seed 49132 \
  --workers 12 --output campaigns/serdes_gf_split_crosstalk
```

## 측정 결과 재집계

저장소 루트에서 위와 같이 소스 모델과 GF180 모델을 먼저 풀고 같은 디렉터리에 원시 기록을 푼다.

```bash
tar -xzf implementation_results/20261129_serdes_crosstalk_recovery/raw_results.tar.gz -C "$models"
python -m experiments.report_pdk_delta_transfer \
  --run "$models/campaigns/serdes_gf_split_crosstalk" \
  --models "$models/campaigns/serdes_source_sky_base_deeper" \
  --gf-model "$models/gf180_tt.spice" --output campaigns/serdes_crosstalk_report
```
