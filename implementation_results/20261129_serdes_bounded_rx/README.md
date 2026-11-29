# GF180 SerDes의 관측 범위 RX 위상 보정

[동결 설계 재채점 결과](REPLAY_KO.md) · [재채점 JSON](replay.json) · [새 비교 프로토콜](protocol.json)

기존 PTM·GF180 결과의 저장된 세 RX 관측(16·32·48)과 512비트 페이로드 파형을 사용해, 포물선 꼭짓점의 선택 범위만 16–48로 제한해 재채점했다. 기존 설계 선택과 개발 통과 기록은 그대로 사용했다. [기존 PTM 기록](../20261129_serdes_long_anchor/README.md) · [기존 GF180 기록과 체크포인트](../20261129_serdes_delta_pdk/README.md)

## 개발부터 범위를 제한한 새 비교

`quadratic_bounded`는 탐색의 64비트 페이로드, 긴 개발 검증의 128비트 페이로드와 독립 512비트 페이로드를 모두 같은 방식으로 채점한다. 관측은 레인당 64비트씩 세 번이다. 위상은 관측 범위의 기존 4단위 코드 중 하나로 정한다. 타깃 전용, 집합 MLP, 대조학습 모두 같은 초기 설계 8개, 타깃 SPICE 96회, 공통 개발 채널, 8·13·18번째 긴 검증 일정을 쓴다. 첫 긴 검증은 짧은 검사를 통과한 초기 설계 중 저에너지 순으로 선택한다. 검증 일정과 초기점 선택 규칙은 이 비교에서 공통으로 고정한다.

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
