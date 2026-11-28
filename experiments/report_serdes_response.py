"""Verify and report the fixed 5-seed response-transfer SerDes comparison."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.report_serdes_seven import audit, fmt
from experiments.run_serdes_seven import PRIMARY_RX, d, mean, paired_vs_bo, rank, read
from experiments.serdes_phase_measure import MARGIN_MIN, OVERSHOOT_MAX
from experiments.serdes_response_search import ARMS as RESPONSE_ARMS, VALIDATE_AFTER
from experiments.run_phase_sizing import init


BO = "constrained_search"
METHODS = (BO, *RESPONSE_ARMS)
LABELS = dict(zip(METHODS, ("제약 BO", "응답 탐색", "응답 전이")))
SEEDS = (31, 32, 33, 34, 35)


def verify_runs(folder, protocol, data, locks, episodes):
    if protocol["arms"] != list(METHODS) or protocol["seeds"] != list(SEEDS):
        raise ValueError("Unexpected comparison panel")
    if protocol["holdout"]["seed"] != 49118:
        raise ValueError("Unexpected holdout panel")
    if d.file_hash(folder / "protocol.json") != locks["protocol_sha256"]:
        raise ValueError("Mismatched frozen design protocol")
    if d.file_hash(folder / "locked.json") != data["locked_sha256"]:
        raise ValueError("Mismatched frozen designs")
    if data["logical_development_transients"] != len(METHODS) * len(SEEDS) * 96:
        raise ValueError("Wrong total logical budget")
    physical = sum(len(list((folder / "dev" / stage).glob("*.json"))) for stage in ("search", "validation"))
    if data["physical_development_transients"] != physical:
        raise ValueError("Wrong number of distinct development transients")
    checkpoint = folder / "interrupted_checkpoint.json"
    reused = 0
    if checkpoint.is_file():
        for file, expected in read(checkpoint)["files"].items():
            if d.file_hash(folder / file) != expected:
                raise ValueError(f"Resumed measurement changed: {file}")
            reused += file.startswith("dev/")
    if data["source_archive_transients"] != 200 or protocol["source_measurements"] != {
            BO: 0, "response_search": 0, "response_transfer": 200}:
        raise ValueError("Wrong source budget")
    dev_seeds = set()
    source_weights = []
    for frozen in locks["runs"]:
        seed, method = frozen["seed"], frozen["arm"]
        run = read(folder / "runs" / f"{seed}-{method}.json")
        trace, checks = run["trace"], run["validation"]
        if len(trace) != 18 or len(checks) != 3 or run["target_calls"] != {"search": 72, "validation": 24}:
            raise ValueError("Wrong search or validation budget")
        if run["source_calls"] != protocol["source_measurements"][method]:
            raise ValueError("Wrong source measurement count")
        if [r["design"] for r in trace[:8]] != [p.tolist() for p in init(seed)]:
            raise ValueError("Common initial points differ")
        if len({tuple(r["design"]) for r in checks}) != 3:
            raise ValueError("Repeated long validation")
        if min(checks, key=rank) != run["selected"]:
            raise ValueError("Selection used a row other than the best long check")
        if (frozen["development_pass"] != run["selected"]["measurement"]["feasible"] or
                locks["designs"][frozen["design"]] != run["selected"]["design"]):
            raise ValueError("Frozen row differs from development selection")
        if method in RESPONSE_ARMS:
            if [r["after_search"] for r in checks] != list(VALIDATE_AFTER):
                raise ValueError("Unexpected validation schedule")
            for check in checks:
                if check["design"] not in [r["design"] for r in trace[:check["after_search"]]]:
                    raise ValueError("Validation was taken before its short observation")
            for item in run["decisions"]:
                if "source_weights" in item:
                    expected = sum(step <= item["search_observations"] for step in VALIDATE_AFTER)
                    if expected != item["validation_observations"]:
                        raise ValueError("Future validation information reached a proposal")
                    weights = np.asarray(item["source_weights"])
                    if not ((weights >= 0) & (weights <= 1)).all():
                        raise ValueError("Transfer weights outside [0,1]")
                    if method == "response_search" and weights.any():
                        raise ValueError("Target-only response search used a source prior")
                    if method == "response_transfer":
                        source_weights.append(weights)
        for row in trace + checks:
            for packet in row["measurement"]["packets"]:
                dev_seeds.update([packet["payload_seed"], *packet.get("probe_seeds", [])])
    test_seeds = {p["seed"] for row in episodes.values() for p in row["probe"] + row["validation"]}
    if len(test_seeds) != protocol["holdout"]["channels"] * 7 or dev_seeds.intersection(test_seeds):
        raise ValueError("Development and holdout packet IDs overlap")
    weights = np.asarray(source_weights)
    return dict(proposals=len(weights), proposals_using_source=int(np.any(weights > 0, axis=1).sum()),
                mean_energy_weight=float(weights[:, 0].mean()),
                mean_quality_weight=float(weights[:, 1:].mean()), recovered_development_measurements=reused)


def diagnose_channels(episodes, rows, channel_count):
    designs = {(r["seed"], r["arm"]): r["design"] for r in rows}
    failures = {}
    for method in METHODS:
        channels = Counter()
        strikes = Counter(margin=0, errors=0, overshoot=0, remediable_by_common_phase=0)
        for seed in SEEDS:
            key = designs[seed, method]
            for channel in range(channel_count):
                row = episodes[channel, key]
                result = row["methods"][PRIMARY_RX]
                if result["all_pass"]:
                    continue
                channels[channel] += 1
                strikes["margin"] += result["margin"] < MARGIN_MIN
                strikes["errors"] += result["errors"] > 0
                strikes["overshoot"] += result["overshoot"] > OVERSHOOT_MAX
                margins = np.asarray([p["margin"] for p in row["validation"]])
                errors = np.asarray([p["errors"] for p in row["validation"]])
                overshoot = max(p["overshoot"] for p in row["validation"])
                good = (margins >= MARGIN_MIN).all(axis=(0, 1)) & (errors == 0).all(axis=(0, 1))
                strikes["remediable_by_common_phase"] += bool(good.any() and overshoot <= OVERSHOOT_MAX)
        failures[method] = dict(count=sum(channels.values()), by_channel=dict(sorted(channels.items())), **strikes)

    contrasts = []
    for old, new in ((BO, RESPONSE_ARMS[0]), (BO, RESPONSE_ARMS[1]), RESPONSE_ARMS):
        diffs = []
        gains = losses = 0
        for seed in SEEDS:
            for channel in range(channel_count):
                a, b = [episodes[channel, designs[seed, m]]["methods"][PRIMARY_RX] for m in (old, new)]
                if a["all_pass"] and b["all_pass"]:
                    diffs.append(b["energy"] - a["energy"])
                gains += b["all_pass"] and not a["all_pass"]
                losses += a["all_pass"] and not b["all_pass"]
        contrasts.append(dict(reference=old, method=new, joint_pass=len(diffs), gains=gains, losses=losses,
                              delta_tx_pj_bit=mean(diffs)))
    return failures, contrasts


def report(folder, out):
    protocol, locks, data = [read(folder / name) for name in ("protocol.json", "locked.json", "summary.json")]
    episodes = audit(data, protocol, locks)
    diagnostics = verify_runs(folder, protocol, data, locks, episodes)
    paired = paired_vs_bo(data["per_seed"])
    if paired != data["paired_vs_constrained_search"]:
        raise ValueError("Paired comparison differs from original summary")
    failures, contrasts = diagnose_channels(episodes, data["per_seed"], protocol["holdout"]["channels"])
    lines = [
        "# 3레인 SerDes 응답 탐색과 전이 비교", "",
        "탐색 seed 31–35, 방법·seed마다 공통 초기점 8개 및 타깃 SPICE 96회. "
        "세 방법 모두 새 RC 8채널과 RLC 8채널, 채널당 512비트 패킷 네 개, 공통 포물선 RX 보정으로 평가했다. "
        "채널 통과는 세 레인의 모든 패킷에서 마진 ≥ 0.08 V/VDD, 중심 오류 0, overshoot ≤ 0.20 VDD를 뜻한다.", "",
        "| 방법 | 개발 통과 seed | 개발 및 독립 16채널 통과 seed | 채널 통과 합계 | 통과 설계 평균 TX pJ/bit | "
        "모든 설계 평균 TX pJ/bit |", "|---|---:|---:|---:|---:|---:|",
    ]
    for method in METHODS:
        r = data["methods"][method]
        lines.append(f"| {LABELS[method]} | {r['development_pass_seeds']}/5 | {r['qualified_seeds']}/5 | "
                     f"{r['channel_pass']}/80 | {fmt(r['qualified_tx_pj_bit'])} | {fmt(r['all_design_tx_pj_bit'])} |")
    lines += ["", "## 짝지은 seed 비교", "",
              "| seed | 방법 | 독립 채널 통과 | TX pJ/bit | 두 설계 모두 완전 통과 시 BO 대비 Δ pJ/bit |",
              "|---:|---|---:|---:|---:|"]
    changes = {(method, p["seed"]): p["delta_tx_pj_bit"] for method, pairs in paired.items() for p in pairs}
    for r in data["per_seed"]:
        seed, method = r["seed"], r["arm"]
        tx = fmt(r["tx_pj_bit"])
        lines.append(f"| {seed} | {LABELS[method]} | {r['passed']}/16 | {tx} | "
                     f"{fmt(changes.get((method, seed)), sign=True)} |")
    all_designs = {(r["seed"], r["arm"]): r for r in data["per_seed"]}
    both = []
    for seed in SEEDS:
        baseline, transfer = [all_designs[seed, method] for method in RESPONSE_ARMS]
        if all(r["all_pass"] and r["development_pass"] for r in (baseline, transfer)):
            both.append(transfer["tx_pj_bit"] - baseline["tx_pj_bit"])
    ref = data["baseline"][PRIMARY_RX]
    lines += [
        "", f"두 응답 방법이 모두 개발·독립 검증을 통과한 seed는 {len(both)}개였다.",
        f"고구동 기준은 {ref['passed']}/16채널, {fmt(ref['tx_pj_bit'])} pJ/bit였다.",
        "", "## 같은 채널과 seed에서의 품질·에너지 차이", "",
        "| 비교 | 함께 통과 | 추가 통과 | 새 실패 | 함께 통과한 조합에서 Δ TX pJ/bit |",
        "|---|---:|---:|---:|---:|",
    ]
    for comparison in contrasts:
        label = f"{LABELS[comparison['reference']]} 대비 {LABELS[comparison['method']]}"
        lines.append(f"| {label} | {comparison['joint_pass']} | {comparison['gains']} | {comparison['losses']} | "
                     f"{fmt(comparison['delta_tx_pj_bit'], sign=True)} |")
    lines += [
        "", "| 방법 | 전체 실패 | 마진 미달 | 중심 오류 | 오버슈트 초과 | 사후 공통 위상으로 회복 가능한 실패 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method, f in failures.items():
        lines.append(f"| {LABELS[method]} | {f['count']} | {f['margin']} | {f['errors']} | {f['overshoot']} | "
                     f"{f['remediable_by_common_phase']} |")
    channel_totals = Counter()
    for f in failures.values():
        channel_totals.update(f["by_channel"])
    if channel_totals:
        channel, total = channel_totals.most_common(1)[0]
        transfer = failures["response_transfer"]["by_channel"].get(channel, 0)
        lines.append(f"\n채널 인덱스 {channel}에서 전체 {sum(channel_totals.values())}건 중 {total}건이 실패했고, "
                     f"응답 전이는 이 채널에서 {transfer}/5 seed가 실패했다.")
    lines += [
        "", "## 전이 적용 범위와 측정 비용", "",
        "응답 탐색과 응답 전이는 기존 3레인 개발 기록에서 정한 마진 보정 초기값을 공유하며, "
        "12·15·18번째 탐색 직후 동일한 예산으로 긴 검증을 활용한다. "
        "두 응답 방법의 비교에서 추가 입력은 2레인 소스 데이터다. "
        "제약 BO와의 비교에는 응답별 모델과 긴 검증 일정의 효과가 함께 들어간다.",
        f"응답 전이는 제안 {diagnostics['proposals']}개 중 {diagnostics['proposals_using_source']}개에 "
        f"양의 소스 가중치를 적용했다. 평균 가중치는 에너지 {diagnostics['mean_energy_weight']:.3f}, "
        f"품질 지표 {diagnostics['mean_quality_weight']:.3f}였다.",
        f"타깃 개발 {data['logical_development_transients']:,}회는 중복 파형 재사용 후 "
        f"물리 transient {data['physical_development_transients']:,}회였다. "
        f"독립 홀드아웃은 별도 물리 transient {data['physical_holdout_transients']:,}회였다. "
        "전이에는 기존 2레인 소스 측정 200회가 추가로 필요했다.",
    ]
    if diagnostics["recovered_development_measurements"]:
        count = diagnostics["recovered_development_measurements"]
        lines.append(f"실행 재개 시 초기 개발 측정 {count}건을 재사용했고, 원본과 재사용 파일의 SHA-256이 일치했다.")
    lines += [
        "", "다섯 탐색 seed는 같은 16개 홀드아웃 채널을 공유한다. "
        "측정 에너지는 TX 공급에서 적분한 페이로드 pJ/bit다. "
        "RX 회로와 마진 모니터의 전력은 모델 범위 밖이다.", "",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "RESULTS_KO.md").write_text("\n".join(lines))
    d.write_json(out / "comparison.json", dict(
        methods=data["methods"], per_seed=data["per_seed"], paired_vs_constrained_bo=paired,
        paired_transfer_minus_response=both, transfer_diagnostics=diagnostics, high_drive=ref,
        channel_failures=failures, paired_channel_contrasts=contrasts,
        summary_sha256=d.file_hash(folder / "summary.json"),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.run, args.output)
