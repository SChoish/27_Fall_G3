# GF180 SerDes의 관측 범위 RX 위상 보정

[신규 비교 결과](RESULTS_KO.md) · [비교 JSON](comparison.json) · [신규 원시 측정](raw_results.tar.gz)

[동결 설계 재채점 결과](REPLAY_KO.md) · [재채점 JSON](replay.json) · [새 비교 프로토콜](protocol.json)

기존 PTM·GF180 결과의 저장된 세 RX 관측(16·32·48)과 512비트 페이로드 파형을 사용해, 포물선 꼭짓점의 선택 범위만 16–48로 제한해 재채점했다. 기존 설계 선택과 개발 통과 기록은 그대로 사용했다. [기존 PTM 기록](../20261129_serdes_long_anchor/README.md) · [기존 GF180 기록과 체크포인트](../20261129_serdes_delta_pdk/README.md)

## 개발부터 범위를 제한한 새 비교

`quadratic_bounded`는 탐색의 64비트 페이로드, 긴 개발 검증의 128비트 페이로드와 독립 512비트 페이로드를 모두 같은 방식으로 채점한다. 관측은 레인당 64비트씩 세 번이다. 위상은 관측 범위의 기존 4단위 코드 중 하나로 정한다. 세 방법은 같은 초기 설계 8개와 공통 개발 채널을 사용한다. 방법당 seed마다 짧은 평가 18점에 SPICE 72회, 긴 검증 3점에 24회를 배정한다. 개발 단계의 각 SPICE 실행에는 훈련 프레임 3개와 페이로드 1개가 들어간다. 첫 긴 검증은 짧은 검사를 통과한 초기 설계 중 패킷 TX 에너지의 기하평균이 가장 낮은 설계를 선택한다. 초기점 선택 규칙과 긴 검증 시점 8·13·18은 공통으로 고정한다.

저장소 루트에서 기존 SKY130 모델과 GF180 모델을 준비한다. ngspice가 PATH에 없다면 `NGSPICE_BIN`을 지정한다.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
model_root=$(mktemp -d)
source_results=implementation_results/20261129_serdes_delta_pdk
tar -xzf "$source_results/source_raw.tar.gz" -C "$model_root"
gzip -dc third_party/gf180_serdes/gf180_tt.spice.gz > "$model_root/gf180_tt.spice"

python -m experiments.run_pdk_delta_transfer --domain gf180_split \
  --gf-model "$model_root/gf180_tt.spice" \
  --models "$model_root/campaigns/serdes_source_sky_base_deeper" \
  --rx-policy quadratic_bounded --methods target_only set_mlp contrast \
  --seeds 91 92 93 94 95 --holdout-seed 49125 --workers 12 \
  --output campaigns/serdes_gf_split_bounded
```

학습 모델은 기존 SKY130 소스 체크포인트를 재사용한다. 새 SPICE는 타깃과 새 독립 채널 측정에 사용한다.

## 측정 결과 재집계

위 명령이 생성한 개발·독립 원시 기록의 범위, 초기점, RX 훈련 예산과 대응 설계를 검사하고 한국어 보고서와 JSON을 만든다. 저장소 루트에서 위와 동일한 `model_root`를 사용한다. 보관한 결과를 재집계하려면 같은 디렉터리에 원시 기록을 함께 푼다.

```bash
tar -xzf implementation_results/20261129_serdes_bounded_rx/raw_results.tar.gz -C "$model_root"
python -m experiments.report_pdk_delta_transfer \
  --run "$model_root/campaigns/serdes_gf_split_bounded" \
  --models "$model_root/campaigns/serdes_source_sky_base_deeper" \
  --gf-model "$model_root/gf180_tt.spice" --output campaigns/serdes_gf_split_report
```
