"""Audit the paired energy-only transfer experiment and format its results."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.report_serdes_seven import audit, fmt
from experiments.run_phase_sizing import init
from experiments.run_serdes_seven import PRIMARY_RX, d, mean, paired_vs_bo, rank, read
from experiments.serdes_phase_measure import MARGIN_MIN, OVERSHOOT_MAX
from experiments.serdes_response_search import ENERGY_TRANSFER_ARM


BO = "constrained_search"
METHODS = (BO, ENERGY_TRANSFER_ARM)
SEEDS = (41, 42, 43, 44, 45)
NAMES = {BO: "제약 BO", ENERGY_TRANSFER_ARM: "에너지 전이 BO"}


def verify(folder, protocol, locks, data, episodes):
    if (protocol["arms"], protocol["seeds"], protocol["holdout"]["seed"]) != (list(METHODS), list(SEEDS), 49119):
        raise ValueError("Unexpected evaluation panel")
    if protocol["energy_transfer"]["source_labels"] != ["log_tx_pj_bit"]:
        raise ValueError("The source model must use energy only")
    if protocol["source_measurements"] != {BO: 0, ENERGY_TRANSFER_ARM: 200}:
        raise ValueError("Invalid source cost")
    if (d.file_hash(folder / "protocol.json") != locks["protocol_sha256"] or
            d.file_hash(folder / "locked.json") != data["locked_sha256"]):
        raise ValueError("Protocol or lock hash differs")
    physical_count = sum(len(list((folder / "dev" / stage).glob("*.json"))) for stage in ("search", "validation"))
    if (data["logical_development_transients"], data["source_archive_transients"],
            data["physical_development_transients"]) != (960, 200, physical_count):
        raise ValueError("Incorrect budget totals")

    source_weights = {}
    trajectories = {}
    dev_packets = set()
    for row in locks["runs"]:
        seed, arm = row["seed"], row["arm"]
        run = read(folder / "runs" / f"{seed}-{arm}.json")
        trace, checks = run["trace"], run["validation"]
        if (len(trace), len(checks), run["target_calls"]) != (18, 3, {"search": 72, "validation": 24}):
            raise ValueError("Incorrect exploration or validation budget")
        if run["source_calls"] != protocol["source_measurements"][arm]:
            raise ValueError("Wrong source usage")
        if [r["design"] for r in trace[:8]] != [x.tolist() for x in init(seed)]:
            raise ValueError("Common initial points differ")
        trajectories[seed, arm] = [r["design"] for r in trace]
        if any("after_search" in r for r in checks):
            raise ValueError("The final validation cannot be used to guide short exploration")
        if len({tuple(r["design"]) for r in checks}) != 3 or any(
                r["design"] not in [p["design"] for p in trace] for r in checks):
            raise ValueError("Invalid validation shortlist")
        selected = min(checks, key=rank)
        if run["selected"] != selected or locks["designs"][row["design"]] != selected["design"] or (
                row["development_pass"] != selected["measurement"]["feasible"]):
            raise ValueError("Invalid frozen design")
        weights = [r["source_energy_weight"] for r in run["decisions"] if "source_energy_weight" in r]
        if arm == ENERGY_TRANSFER_ARM:
            if len(weights) != 10 or not all(0 <= w <= 1 for w in weights):
                raise ValueError("Unexpected logged source weights")
            source_weights[seed] = weights
        elif weights:
            raise ValueError("Baseline used source energy")
        for visit in trace + checks:
            for packet in visit["measurement"]["packets"]:
                dev_packets.update([packet["payload_seed"], *packet.get("probe_seeds", [])])
    test_packets = {p["seed"] for row in episodes.values() for p in row["probe"] + row["validation"]}
    if len(test_packets) != 112 or dev_packets & test_packets:
        raise ValueError("Development and holdout packets must be disjoint")
    first_difference = {
        seed: next((index for index, (a, b) in enumerate(
            zip(trajectories[seed, BO], trajectories[seed, ENERGY_TRANSFER_ARM]), 1) if a != b), None)
        for seed in SEEDS
    }
    return source_weights, first_difference


def channel_comparison(data, episodes, methods=METHODS, seeds=SEEDS):
    selected = {(r["seed"], r["arm"]): r["design"] for r in data["per_seed"]}
    paired, failures = [], {m: Counter() for m in methods}
    for seed in seeds:
        diffs, gains, losses = [], 0, 0
        keys = [selected[seed, arm] for arm in methods]
        for channel in range(data["holdout_channels"]):
            original, transfer = [episodes[channel, key]["methods"][PRIMARY_RX] for key in keys]
            if original["all_pass"] and transfer["all_pass"]:
                diffs.append(transfer["energy"] - original["energy"])
            gains += transfer["all_pass"] and not original["all_pass"]
            losses += original["all_pass"] and not transfer["all_pass"]
            for arm, row in zip(methods, (original, transfer)):
                if not row["all_pass"]:
                    failures[arm].update(total=1, margin=int(row["margin"] < MARGIN_MIN),
                                         errors=int(row["errors"] > 0),
                                         overshoot=int(row["overshoot"] > OVERSHOOT_MAX))
        paired.append(dict(seed=seed, gains=gains, losses=losses, both=len(diffs),
                           mean_delta=mean(diffs), deltas=diffs))
    return paired, failures


def report(folder, out):
    protocol, locks, data = [read(folder / name) for name in ("protocol.json", "locked.json", "summary.json")]
    episodes = audit(data, protocol, locks)
    weights, first_difference = verify(folder, protocol, locks, data, episodes)
    paired = paired_vs_bo(data["per_seed"])
    if paired != data["paired_vs_constrained_search"]:
        raise ValueError("Paired result differs from original summary")
    channels, failures = channel_comparison(data, episodes)
    lines = [
        "# 3레인 SerDes 에너지 전이 BO",
        "",
        "탐색 seed 41–45에서 공통 초기점 8개, 타깃 SPICE 96회, 같은 포물선 RX 보정을 적용했다. "
        "새 RC 8채널과 RLC 8채널의 채널당 512비트 패킷 4개에서 세 레인 모두 "
        "마진 ≥ 0.08 V/VDD, 중심 오류 0, 오버슈트 ≤ 0.20 VDD면 통과로 집계했다.",
        "",
        "| 방법 | 개발 통과 seed | 개발과 독립 16채널 전부 통과 seed | 채널 통과 합계 | "
        "전부 통과한 설계 평균 TX pJ/bit | 모든 설계 평균 TX pJ/bit |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in METHODS:
        row = data["methods"][arm]
        lines.append(f"| {NAMES[arm]} | {row['development_pass_seeds']}/5 | {row['qualified_seeds']}/5 | "
                     f"{row['channel_pass']}/80 | {fmt(row['qualified_tx_pj_bit'])} | "
                     f"{fmt(row['all_design_tx_pj_bit'])} |")
    lines += ["", "## 같은 seed와 채널에서 비교", "",
              "| seed | 제약 BO 통과·pJ/bit | 전이 BO 통과·pJ/bit | 함께 통과 | "
              "전이 추가 통과 / 새 실패 | 함께 통과한 채널의 전이 − BO pJ/bit |",
              "|---:|---|---|---:|---:|---:|"]
    indexed = {(r["seed"], r["arm"]): r for r in data["per_seed"]}
    for row in channels:
        original, transfer = [indexed[row["seed"], arm] for arm in METHODS]
        lines.append(f"| {row['seed']} | {original['passed']}/16 · {fmt(original['tx_pj_bit'])} | "
                     f"{transfer['passed']}/16 · {fmt(transfer['tx_pj_bit'])} | {row['both']} | "
                     f"{row['gains']} / {row['losses']} | {fmt(row['mean_delta'], sign=True)} |")
    deltas = [v for row in channels for v in row["deltas"]]
    qualified_deltas = [r["delta_tx_pj_bit"] for r in paired[ENERGY_TRANSFER_ARM] if r["delta_tx_pj_bit"] is not None]
    lines += ["", f"동일 채널·seed에서 함께 통과한 {len(deltas)}조합의 평균 전이 − BO는 "
              f"{fmt(mean(deltas), sign=True)} pJ/bit였다. "
              f"두 방법이 모두 개발과 16개 독립 채널을 통과한 짝은 {len(qualified_deltas)}/5였다."]
    if qualified_deltas:
        lines.append(f"완전 통과 짝의 평균 전이 − BO는 {fmt(mean(qualified_deltas), sign=True)} pJ/bit였다.")
    lines += ["", "| 방법 | 채널 실패 | 마진 미달 | 중심 오류 | 오버슈트 초과 |",
              "|---|---:|---:|---:|---:|"]
    for arm, f in failures.items():
        lines.append(f"| {NAMES[arm]} | {f['total']} | {f['margin']} | {f['errors']} | {f['overshoot']} |")

    pooled_weights = np.array(list(weights.values())).ravel()
    lines += [
        "", "## 측정 범위와 비용", "",
        f"에너지 전이는 탐색 제안 {len(pooled_weights)}개 중 {int((pooled_weights > 0).sum())}개에 "
        f"소스 보정을 적용했다. 전체 평균 가중치는 {pooled_weights.mean():.3f}이었다. "
        f"실제 제안이 달라진 seed는 {sum(value is not None for value in first_difference.values())}/5였다.",
        f"타깃 개발 비용은 총 {data['logical_development_transients']:,}회였고, 중복 제거 후 실제 SPICE는 "
        f"{data['physical_development_transients']:,}회였다. 독립 평가에 "
        f"{data['physical_holdout_transients']:,}회를 별도 사용했다. 전이 BO에는 저장된 소스 측정 200회가 들어갔다.",
        "다섯 seed는 같은 16개 독립 채널을 공유한다. 에너지는 페이로드 TX 공급을 적분한 pJ/bit이며 "
        "RX 및 보정 로직 전력은 모델 범위 밖이다.", "",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "RESULTS_KO.md").write_text("\n".join(lines))
    d.write_json(out / "comparison.json", dict(
        methods=data["methods"], per_seed=data["per_seed"], paired_vs_constrained_bo=paired,
        paired_channels=channels, channel_failures=failures, energy_source_weights=weights,
        first_different_short_evaluation=first_difference,
        summary_sha256=d.file_hash(folder / "summary.json"),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.run, args.output)
