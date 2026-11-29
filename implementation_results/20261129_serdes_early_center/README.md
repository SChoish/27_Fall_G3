# 중앙 레인 변화량 전이의 68회·96회 검증

[새 독립 패널 결과](RESULTS_KO.md) · [비교 JSON](comparison.json) · [타깃 원시 측정](target_raw.tar.gz) · [소스 실측과 모델](source_raw.tar.gz)

[타깃 전용의 68회·96회 결과](BASELINE_KO.md) · [68회 검증 원시 기록](prefix_raw.tar.gz)

[소스 실측 계약](source_protocol.json) · [타깃 비교 계약](target_protocol.json) · [이전 누화 복구 결과](../20261129_serdes_crosstalk_recovery/RESULTS_KO.md)

68회에서는 짧은 검사 13점과 긴 검사 2점, 96회에서는 짧은 검사 18점과 긴 검사 3점의 기록으로 TX를 확정한다. 과거 seed 101–105에서 타깃 전용의 두 시점 TX를 기존 독립 패널로 먼저 비교한다. 그대로 재사용할 수 있는 설계–채널 기록을 재사용하고, 새로 필요한 기록에는 같은 RX 보정과 페이로드를 적용한다.

새 비교에서는 두 탐색 방법을 111–115의 대응 seed와 새 독립 패널 49134에서 평가한다. 두 방법은 각 시점까지의 긴 개발 검사 결과로 TX를 확정한다. 모든 TX를 확정한 뒤 같은 새 채널 16개로 검증한다. 먼저 도달한 경우는 68회 설계와 같은 seed의 96회 타깃 전용 설계가 모두 완전 통과하고, 68회 TX 에너지가 96회 기준 이하인 경우다.

소스는 SKY130의 기존 두 TX 구조에서 양옆 레인이 중앙 비트의 반대를 송신하는 64비트 패킷을 측정한다. 모형의 마진 라벨은 실제 보정 위상에서의 중앙 레인 변화량이다. 타깃의 일반 제안에서는 측정값으로 추정한 오차를 줄이는 경우 이 마진 델타를 섞어 저에너지 후보의 순위를 정한다. 중앙 마진 실패 뒤 복구에서는 두 방법 모두 타깃 실측을 사용한다. 소스와 타깃 개발 및 독립 평가에는 각각 별도의 시드를 쓴다.

## 실행

저장소 루트에서 ngspice와 실험용 Python 환경을 사용한다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export NGSPICE_BIN=/path/to/ngspice
model=$(mktemp -d)
gzip -dc third_party/gf180_serdes/gf180_tt.spice.gz > "$model/gf180_tt.spice"
tar -xzf implementation_results/20261129_serdes_crosstalk_recovery/raw_results.tar.gz -C "$model"
python -m experiments.evaluate_serdes_prefix \
  --previous "$model/campaigns/serdes_gf_split_crosstalk" --gf-model "$model/gf180_tt.spice" \
  --output campaigns/serdes_gf_prefix --workers 6

python -m experiments.collect_tx_deltas --gf-model "$model/gf180_tt.spice" \
  --center-stress-root 49133 --output campaigns/serdes_center_measure --workers 12
python -m experiments.train_tx_deltas campaigns/serdes_center_measure \
  --gf-model "$model/gf180_tt.spice" --output campaigns/serdes_center_models \
  --train-domains sky130_base sky130_deeper --forbid-domain gf180_split --modes contrast

python -m experiments.run_pdk_delta_transfer --domain gf180_split --gf-model "$model/gf180_tt.spice" \
  --models campaigns/serdes_center_models --rx-policy quadratic_bounded --methods target_only contrast \
  --early-center --stress-development-seed 49131 --holdout-seed 49134 \
  --seeds 111 112 113 114 115 --workers 12 --output campaigns/serdes_gf_early_center
python -m experiments.report_pdk_delta_transfer --gf-model "$model/gf180_tt.spice" \
  --models campaigns/serdes_center_models --run campaigns/serdes_gf_early_center \
  --output campaigns/serdes_early_center_report
```

## 보관한 결과 재집계

```bash
results=implementation_results/20261129_serdes_early_center
replay=$(mktemp -d)
tar -xzf "$results/source_raw.tar.gz" -C "$replay"
tar -xzf "$results/target_raw.tar.gz" -C "$replay"
gzip -dc third_party/gf180_serdes/gf180_tt.spice.gz > "$replay/gf180_tt.spice"
python -m experiments.report_pdk_delta_transfer --gf-model "$replay/gf180_tt.spice" \\
  --models "$replay/campaigns/serdes_center_source_job/models" \\
  --run "$replay/campaigns/serdes_gf_early_center" --output "$replay/report"
```
