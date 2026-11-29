"""Verify and report the early versus late three-lane SerDes schedule trial."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.report_serdes_energy_transfer import channel_comparison
from experiments.report_serdes_seven import audit, fmt
from experiments.run_phase_sizing import init
from experiments.run_serdes_seven import d, mean, paired_vs, rank, read
from experiments.serdes_anchor_search import EARLY, LATE, MAX_RADIUS, MIN_RADIUS, SCHEDULES, AnchorSearch
from experiments.serdes_response_search import VALIDATE_AFTER


SEEDS = (71, 72, 73, 74, 75)
BRACKET = "bracket_search"
METHODS = (BRACKET, EARLY, LATE)
NAMES = dict(zip(METHODS, ("브래킷 탐색", "초기 기준점", "늦은 기준점")))


def verify(folder, protocol, locks, data, episodes):
    if (protocol["arms"], protocol["seeds"], protocol["holdout"]["seed"]) != (list(METHODS), list(SEEDS), 49123):
        raise ValueError("Unexpected experimental panel")
    if any(protocol["source_measurements"].values()) or data["source_archive_transients"]:
        raise ValueError("The three scheduling arms must use target data only")
    if (locks["protocol_sha256"] != d.file_hash(folder / "protocol.json") or
            data["locked_sha256"] != d.file_hash(folder / "locked.json")):
        raise ValueError("Frozen comparison hashes differ")
    physical = sum(len(list((folder / "dev" / stage).glob("*.json"))) for stage in ("search", "validation"))
    if (data["logical_development_transients"], data["physical_development_transients"]) != (1440, physical):
        raise ValueError("Wrong target measurement accounting")
    initial = {r["seed"]: r for r in locks["initial_references"]}
    dev_packets = set()
    runtime = {m: [] for m in METHODS}
    failures = {m: Counter({"long_checks": 0, "failed_long": 0, "short_pass_long_fail": 0}) for m in METHODS}
    for slot in locks["runs"]:
        seed, arm = slot["seed"], slot["arm"]
        run = read(folder / "runs" / f"{seed}-{arm}.json")
        trace, checks = run["trace"], run["validation"]
        if (len(trace), len(checks), run["target_calls"], run["source_calls"]) != (
                18, 3, {"search": 72, "validation": 24}, 0):
            raise ValueError("Invalid per-method budget")
        if [r["after_search"] for r in checks] != list(SCHEDULES.get(arm, VALIDATE_AFTER)):
            raise ValueError("Long validations differ from the prescribed schedule")
        if [r["design"] for r in trace[:8]] != [r.tolist() for r in init(seed)]:
            raise ValueError("Common initial designs differ")
        if len({tuple(r["design"]) for r in checks}) != 3 or any(
                r["design"] not in [p["design"] for p in trace[:r["after_search"]]] for r in checks):
            raise ValueError("Long validation used an unmeasured or repeated design")
        if run["selected"] != min(checks, key=rank) or locks["designs"][slot["design"]] != run["selected"]["design"]:
            raise ValueError("Selected design differs from the measured shortlist")
        short_qualified = {tuple(r["design"]): r["measurement"]["feasible"] for r in trace}
        for r in checks:
            failed = not r["measurement"]["feasible"]
            failures[arm].update(long_checks=1, failed_long=int(failed),
                                 short_pass_long_fail=int(failed and short_qualified[tuple(r["design"])]))
        for r in trace + checks:
            for packet in r["measurement"]["packets"]:
                dev_packets.update([packet["payload_seed"], *packet.get("probe_seeds", [])])
        if arm == EARLY and locks["designs"][initial[seed]["design"]] != checks[0]["design"]:
            raise ValueError("Common initial energy reference differs from the first check")
        if arm in SCHEDULES:
            for decision in run["decisions"]:
                if decision["distance"] > decision["radius"] + 1e-12 or any(decision["weights"]):
                    raise ValueError("Arm exceeded its radius or used source information")
            radius = .10
            for j, check in enumerate(checks):
                old = AnchorSearch.best_long(checks[:j])
                update = check["anchor_update"]
                measured = check["measurement"]
                improvement = old is not None and measured["feasible"] and measured["energy"] < old["measurement"]["energy"]
                if update["radius_before"] != radius or improvement != update["improved"]:
                    raise ValueError("Long-anchor feedback differs from the observed quality and energy")
                if improvement or not measured["feasible"]:
                    radius = float(np.clip(radius * (1.2 if improvement else .5), MIN_RADIUS, MAX_RADIUS))
                if radius != update["radius_after"]:
                    raise ValueError("Unexpected long-validation radius response")
        runtime[arm].append(run["timing"])
    test_packets = {p["seed"] for row in episodes.values() for p in row["probe"] + row["validation"]}
    if len(test_packets) != 112 or dev_packets & test_packets:
        raise ValueError("Development and held-out packets overlap")
    return runtime, failures


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    folder, out = args.run, args.output
    protocol, lock, data, manifest = [read(folder / name) for name in
                                     ("protocol.json", "locked.json", "summary.json", "manifest.json")]
    if manifest["run"]["status"] != "completed":
        raise ValueError("Unfinished experiment")
    episodes = audit(data, protocol, lock)
    runtime, failures = verify(folder, protocol, lock, data, episodes)
    comparisons = {}
    for old, new in ((BRACKET, EARLY), (BRACKET, LATE), (LATE, EARLY)):
        rows, _ = channel_comparison(data, episodes, (old, new), SEEDS)
        both = [pair["delta_tx_pj_bit"] for pair in paired_vs(data["per_seed"], old)[new]
                if pair["delta_tx_pj_bit"] is not None]
        comparisons[f"{old}:{new}"] = dict(seed_pairs=rows, fully_qualified=len(both),
                                           mean_full_delta=mean(both),
                                           mean_common_delta=mean(v for r in rows for v in r["deltas"]))
    initial = {r["seed"]: r for r in data["initial_references"]}
    improvements = {
        arm: [
            1 - r["tx_pj_bit"] / initial[r["seed"]]["tx_pj_bit"]
            for r in data["per_seed"]
            if r["arm"] == arm and r["development_pass"] and r["all_pass"]
            and initial[r["seed"]]["development_pass"] and initial[r["seed"]]["all_pass"]
        ] for arm in METHODS
    }
    lines = ["# 3레인 SerDes 초기 긴 검증 비교", "",
             "seed 71–75에 공통 초기 설계 8개와 타깃 SPICE 96회를 사용했다. "
             "설계를 동결한 뒤 독립 RC 8채널과 RLC 8채널을 채널당 512비트 패킷 네 개로 검증했다.", "",
             "| 방법 | 개발 통과 | 개발·독립 16채널 모두 통과 | 채널 통과 | 완전 통과 TX pJ/bit | "
             "적격 초기 참조와 쌍 수 | 참조 대비 에너지 절감 중앙값 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in METHODS:
        row = data["methods"][arm]
        change = improvements[arm]
        median = f"{np.median(change)*100:.2f}%" if change else "—"
        lines.append(f"| {NAMES[arm]} | {row['development_pass_seeds']}/5 | {row['qualified_seeds']}/5 | "
                     f"{row['channel_pass']}/80 | {fmt(row['qualified_tx_pj_bit'])} | {len(change)}/5 | {median} |")
    lines += ["", "적격 초기 참조는 초기 기준점 방식에서 첫 긴 검증을 통과하고 같은 독립 16채널에 합격한 "
              "공통 초기 설계다. 최적화기의 선택에는 개발 측정과 RX 훈련 관측만 제공했다.", "",
              "| 비교 | 완전 통과 쌍 | 완전 통과 쌍 평균 Δ TX pJ/bit | 같은 seed·채널 공동 통과 평균 Δ |",
              "|---|---:|---:|---:|"]
    for label, row in comparisons.items():
        old, new = label.split(":")
        lines.append(f"| {NAMES[old]} 대비 {NAMES[new]} | {row['fully_qualified']}/5 | "
                     f"{fmt(row['mean_full_delta'], sign=True)} | {fmt(row['mean_common_delta'], sign=True)} |")
    lines += ["", "## 개발에서의 긴 패킷 실패", "",
              "| 방법 | 전체 긴 검증 | 긴 검증 실패 | 짧게 통과한 뒤 긴 검증 실패 |",
              "|---|---:|---:|---:|"]
    for arm, row in failures.items():
        lines.append(f"| {NAMES[arm]} | {row['long_checks']} | {row['failed_long']} | "
                     f"{row['short_pass_long_fail']} |")
    nlogical, nphysical = [data[k] for k in ("logical_development_transients", "physical_development_transients")]
    lines += ["", f"개발 논리 SPICE {nlogical:,}회 중 {nphysical:,}회가 고유 물리 측정이고 "
              f"{nlogical-nphysical:,}회가 캐시 재사용이다. 독립 평가에는 {data['physical_holdout_transients']:,}회, "
              f"전체 벽시계에는 {manifest['run']['runtime_seconds']:.0f}초가 들었다.", "",
              "| 방법 | 후보 점수 계산 합계(초) | 긴 평가 후보 선정 합계(초) | 방법별 실행 경과 중앙값(초) |",
              "|---|---:|---:|---:|"]
    for arm, rows in runtime.items():
        a, b = [sum(row[k] for row in rows) for k in ("proposals_seconds", "shortlist_seconds")]
        wall = np.median([r["wall_seconds"] for r in rows])
        lines.append(f"| {NAMES[arm]} | {a:.3f} | {b:.3f} | {wall:.1f} |")
    lines += ["", "같은 16채널을 모든 탐색 seed에서 반복 평가했다. 비교에는 소스 학습이나 다른 PDK를 사용하지 않았다.", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "RESULTS_KO.md").write_text("\n".join(lines))
    d.write_json(out / "comparison.json", dict(methods=data["methods"], per_seed=data["per_seed"],
                 comparisons=comparisons, qualified_reference_improvements=improvements,
                 initial_references=list(initial.values()), runtime=runtime, development_failures=failures,
                 summary_sha256=d.file_hash(folder / "summary.json")))


if __name__ == "__main__":
    main()
