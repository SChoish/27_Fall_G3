# 대응 사이징 변화량과 교차 PDK SerDes

[GF180 전단 분리 결과](RESULTS_KO.md) · [네 소스 보류 도메인 검증](SOURCE_FOLDS_KO.md) · [타깃 원시 기록](target_raw.tar.gz) · [소스 실측과 모델](source_raw.tar.gz)

## 실제 ngspice 포트 점검

두 공정의 세 TX 구조를 같은 세 레인·누화 경로·개발 RC/RLC 채널에 연결했다. 기준 구조는 108 MOS·6변수이며, 프리드라이버 한 단 추가와 pull-up/pull-down 구동 분리는 각각 114 MOS·7변수다. 깊은 구조는 패킷 생성 시 신호 극성을 맞춘다. 공정별 명목 VDD를 사용하고 상대 전압 마진을 측정한다. 두 누화원·R/L/C·수신 포트를 명시한 실제 넷리스트를 계산에 썼다.

| 공정·TX | 명목 설계 | 고구동 참조 |
|---|---:|---:|
| SKY130 기준 | 4/4 | 3/4 |
| SKY130 추가 단 | 4/4 | 4/4 |
| SKY130 전단 분리 | 4/4 | 4/4 |
| GF180 기준 | 3/4 | 4/4 |
| GF180 추가 단 | 4/4 | 4/4 |
| GF180 전단 분리 | 3/4 | 4/4 |

포트 점검은 설계·도메인당 네 개발 조건에서 각자 세 RX 훈련 프레임과 짧은 페이로드를 사용한 물리 SPICE 48회다. 별도로 위상·극성을 살피는 단일 패킷 12회를 실행했다. 이 표는 개발 품질 점검이다. [포트 원자료](ports_raw.tar.gz)

## 대응 데이터 수집과 학습

공통 초기점마다 고정 시드가 고른 단일 변수 두 방향과 두 변수 조합 두 방향을 ±0.06 로그 단위로 측정한다. 합법 범위에 맞춰 두 방향의 크기를 함께 줄이며, 중복 방향은 대체한다. SKY130 기준·추가 단과 GF180 기준·전단 분리의 각 72개 설계에서 조건 4개를 계산한다. 최대 1,152회이며, 기존 2레인 200회와 개별 집계한다.

그래프는 MOS, net, 제어 변수, R/L/C, RX 포트와 게이트·드레인·소스·벌크 연결을 포함한다. 공정 이름 없이 물리 치수, 변수 범위, 패키지 값, UI와 전압을 입력한다. hidden 64의 핀 유형별 평균 집계 세 층에서 두 설계를 같은 인코더로 계산한다. 설계 표현의 차이로 예측하는 출력은 패킷별 로그 에너지, 부호 있는 마진·오버슈트 여유의 변화다. 회귀만 쓰는 모델, 같은 회귀에 대조 손실 0.1을 추가한 모델, 대응을 섞은 대조군과 집합 MLP를 비교할 수 있다.

```bash
mkdir -p campaigns/serdes_pdk_models
gzip -dc third_party/gf180_serdes/gf180_tt.spice.gz > campaigns/serdes_pdk_models/gf180_tt.spice
gf=campaigns/serdes_pdk_models/gf180_tt.spice
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m experiments.collect_tx_deltas --gf-model "$gf" --output campaigns/serdes_pdk_source --workers 4

python -m experiments.train_tx_deltas campaigns/serdes_pdk_source \
  --gf-model "$gf" --output campaigns/serdes_source_loo_gf_split \
  --holdout-domain gf180_split --modes regression contrast shuffled set_mlp

python -m experiments.train_tx_deltas campaigns/serdes_pdk_source \
  --gf-model "$gf" --output campaigns/serdes_source_sky_base_deeper \
  --train-domains sky130_base sky130_deeper --forbid-domain gf180_split \
  --modes regression contrast shuffled set_mlp

python -m experiments.run_pdk_delta_transfer --gf-model "$gf" --domain gf180_split \
  --models campaigns/serdes_source_sky_base_deeper --output campaigns/serdes_gf_split_transfer \
  --seeds 81 82 83 84 85 --holdout-seed 49124 --workers 4
```

학습은 최대 100 epoch이고, 10 epoch마다 거짓 합격 비율과 변화량 오차 순으로 체크포인트를 고른다. 교차 PDK·구조를 동시에 평가하는 모델은 SKY130 기준과 추가 단에서 전체 기준점 그룹을 나눠 학습·검증하고, GF180과 전단 분리 구조의 라벨은 모두 제외한다. 각 타깃 최적화에는 학습한 모형을 고정하고, 짧은 실측에서 에너지·마진·오버슈트별 전이 가중치와 긴 실측의 안전 여유만 갱신한다. 독립 채널 통과와 최종 에너지는 타깃 SPICE로 판정한다.

## 저장된 자료로 결과 재집계

```bash
results=implementation_results/20261129_serdes_delta_pdk
replay=$(mktemp -d)
tar -xzf "$results/source_raw.tar.gz" -C "$replay"
tar -xzf "$results/target_raw.tar.gz" -C "$replay"
gzip -dc third_party/gf180_serdes/gf180_tt.spice.gz > "$replay/gf180_tt.spice"
python -m experiments.report_tx_delta_folds "$replay/campaigns" "$replay/report"
python -m experiments.report_pdk_delta_transfer \
  --run "$replay/campaigns/serdes_gf_split_transfer" \
  --models "$replay/campaigns/serdes_source_sky_base_deeper" \
  --gf-model "$replay/gf180_tt.spice" --output "$replay/report"
```
