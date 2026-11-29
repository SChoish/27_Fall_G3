"""Audit and report the feasibility-bracketing comparison for three-lane SerDes."""
import argparse
from collections import Counter
from math import isclose
from pathlib import Path

import numpy as np

from experiments.report_serdes_energy_transfer import channel_comparison
from experiments.report_serdes_seven import audit, fmt
from experiments.run_phase_sizing import init
from experiments.run_serdes_seven import PRIMARY_RX, d, mean, paired_vs, rank, read
from experiments.serdes_direction_search import BRACKET_ARMS
from experiments.serdes_response_search import VALIDATE_AFTER


SEARCH, TRANSFER = BRACKET_ARMS
SEEDS = (61, 62, 63, 64, 65)
NAMES = {SEARCH: "브래킷 탐색", TRANSFER: "브래킷 전이"}


def audit_moves(run):
    radius, previous_failure = .10, None
    counts = Counter()
    improvements = Counter()
    trace = run["trace"]
    for offset, decision in enumerate(run["decisions"], start=8):
        if decision["search_observations"] != offset:
            raise ValueError("Unexpected proposal observation count")
        kind = decision["direction"]
        counts[kind] += 1
        if kind == "global":
            previous_failure = None
            continue
        if not isclose(decision["radius"], radius, rel_tol=0., abs_tol=1e-12):
            raise ValueError("Unexpected trust radius")
        if decision["validation_observations"] != sum(i <= offset for i in VALIDATE_AFTER):
            raise ValueError("Long check observed out of order")
        anchor = decision["anchor_step"] - 1
        if not 0 <= anchor < offset:
            raise ValueError("Anchor must be a measured point")
        endpoint_step = decision.get("endpoint_step")
        if endpoint_step is not None:
            endpoint = endpoint_step - 1
            if not 0 <= endpoint < offset:
                raise ValueError("Endpoint must be a measured point")
            origin, end, proposal = [np.asarray(trace[i]["point"]) for i in (anchor, endpoint, offset)]
            ray = end - origin
            fraction = float(np.dot(proposal - origin, ray) / np.dot(ray, ray))
            if not 0 < fraction <= .65 + 1e-12:
                raise ValueError("Proposal exceeds the bracketing interval")
            np.testing.assert_allclose(proposal, origin + fraction * ray, rtol=0., atol=1e-12)
            if kind == "refine" and (anchor, endpoint) != previous_failure:
                raise ValueError("Refinement must use the previous rejected point on the same ray")
        old, new = [trace[i]["measurement"] for i in (anchor, offset)]
        old_labels, new_labels = old["labels"], new["labels"]
        improved = False
        if new_labels is not None:
            before, after = [max(0., max(y[1:])) for y in (old_labels, new_labels)]
            improved = after < before - .01 or (before == after == 0 and new_labels[0] < old_labels[0] - .002)
        if improved != decision["measured_improvement"]:
            raise ValueError("Recorded improvement differs from the SPICE labels")
        improvements[kind] += int(improved)
        radius = max(.035, min(.18, radius * (1.18 if improved else .72)))
        previous_failure = (anchor, offset) if old["feasible"] and not new["feasible"] else None
    return dict(counts=dict(counts), measured_improvements=dict(improvements))


def verify(folder, protocol, locks, data, episodes):
    if (protocol["arms"], protocol["seeds"], protocol["holdout"]["seed"]) != (list(BRACKET_ARMS), list(SEEDS), 49122):
        raise ValueError("Unexpected held-out comparison")
    if protocol["dev"]["direction_validation_after_search_designs"] != list(VALIDATE_AFTER):
        raise ValueError("Wrong validation schedule")
    if protocol["source_measurements"] != {SEARCH: 0, TRANSFER: 200} or data["source_archive_transients"] != 200:
        raise ValueError("Wrong source cost")
    if d.file_hash(folder / "protocol.json") != locks["protocol_sha256"] or (
            d.file_hash(folder / "locked.json") != data["locked_sha256"]):
        raise ValueError("Inconsistent frozen protocol or design hashes")
    physical = sum(len(list((folder / "dev" / stage).glob("*.json"))) for stage in ("search", "validation"))
    if (data["logical_development_transients"], data["physical_development_transients"]) != (960, physical):
        raise ValueError("Wrong physical or logical target budget")

    moves = {arm: {} for arm in BRACKET_ARMS}
    dev_packets = set()
    for row in locks["runs"]:
        seed, arm = row["seed"], row["arm"]
        run = read(folder / "runs" / f"{seed}-{arm}.json")
        trace, checks = run["trace"], run["validation"]
        if (len(trace), len(run["decisions"]), run["target_calls"]) != (18, 10, {"search": 72, "validation": 24}):
            raise ValueError("Wrong per-run target budget")
        if run["source_calls"] != protocol["source_measurements"][arm]:
            raise ValueError("Wrong per-run source cost")
        if [r["design"] for r in trace[:8]] != [x.tolist() for x in init(seed)]:
            raise ValueError("Wrong common initial points")
        if [r["after_search"] for r in checks] != list(VALIDATE_AFTER):
            raise ValueError("Wrong per-run validation schedule")
        if len({tuple(r["design"]) for r in checks}) != 3 or any(
                r["design"] not in [v["design"] for v in trace[:r["after_search"]]] for r in checks):
            raise ValueError("Validation used a repeated or unmeasured point")
        winner = min(checks, key=rank)
        if (run["selected"] != winner or locks["designs"][row["design"]] != winner["design"] or
                row["development_pass"] != winner["measurement"]["feasible"]):
            raise ValueError("Frozen design differs from the measured shortlist winner")
        moves[arm][seed] = audit_moves(run)
        if arm == SEARCH and moves[arm][seed]["counts"].get("source", 0):
            raise ValueError("Target-only arm used source reranking")
        for visit in trace + checks:
            for p in visit["measurement"]["packets"]:
                dev_packets.update([p["payload_seed"], *p.get("probe_seeds", [])])
    test_packets = {p["seed"] for row in episodes.values() for p in row["probe"] + row["validation"]}
    if len(test_packets) != 112 or test_packets & dev_packets:
        raise ValueError("Development and holdout packet IDs overlap")
    return moves


def report(folder, out):
    protocol, locks, data = [read(folder / name) for name in ("protocol.json", "locked.json", "summary.json")]
    episodes = audit(data, protocol, locks)
    moves = verify(folder, protocol, locks, data, episodes)
    paired = paired_vs(data["per_seed"], SEARCH)
    if paired != data["paired_vs_bracket_search"]:
        raise ValueError("Paired comparison differs from runner output")
    channels, failures = channel_comparison(data, episodes, BRACKET_ARMS, SEEDS)
    lines = [
        "# 3레인 SerDes 브래킷 탐색과 전이", "",
        "탐색 seed 61–65에 공통 초기 설계 8개, 타깃 SPICE 96회와 같은 포물선 RX 보정을 적용했다. "
        "동결 설계를 새 RC 8채널과 RLC 8채널에서 평가했다. 채널당 512비트 패킷 네 개에서 "
        "세 레인 모두 마진 ≥ 0.08 V/VDD, 중심 오류 0, 오버슈트 ≤ 0.20 VDD면 통과다.", "",
        "| 방법 | 개발 통과 seed | 개발 및 독립 16채널 전부 통과 seed | 채널 통과 합계 | "
        "완전 통과 설계 평균 TX pJ/bit | 모든 설계 평균 TX pJ/bit |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in BRACKET_ARMS:
        row = data["methods"][arm]
        lines.append(f"| {NAMES[arm]} | {row['development_pass_seeds']}/5 | {row['qualified_seeds']}/5 | "
                     f"{row['channel_pass']}/80 | {fmt(row['qualified_tx_pj_bit'])} | "
                     f"{fmt(row['all_design_tx_pj_bit'])} |")
    indexed = {(r["seed"], r["arm"]): r for r in data["per_seed"]}
    lines += ["", "## 같은 seed와 채널에서 비교", "",
              "| seed | 탐색 통과·pJ/bit | 전이 통과·pJ/bit | 함께 통과 | 전이 추가 통과 / 새 실패 | "
              "함께 통과한 채널에서 Δ TX pJ/bit |", "|---:|---|---|---:|---:|---:|"]
    for r in channels:
        original, transfer = [indexed[r["seed"], arm] for arm in BRACKET_ARMS]
        lines.append(f"| {r['seed']} | {original['passed']}/16 · {fmt(original['tx_pj_bit'])} | "
                     f"{transfer['passed']}/16 · {fmt(transfer['tx_pj_bit'])} | {r['both']} | "
                     f"{r['gains']} / {r['losses']} | {fmt(r['mean_delta'], sign=True)} |")
    common = [value for r in channels for value in r["deltas"]]
    qualified = [r["delta_tx_pj_bit"] for r in paired[TRANSFER] if r["delta_tx_pj_bit"] is not None]
    same = sum(indexed[s, SEARCH]["design"] == indexed[s, TRANSFER]["design"] for s in SEEDS)
    lines += ["", f"함께 통과한 {len(common)}개 채널·seed 조합에서 평균 전이 − 탐색이 "
              f"{fmt(mean(common), sign=True)} pJ/bit였다. 완전 통과한 짝은 {len(qualified)}/5개였고, "
              f"두 알고리즘이 같은 설계를 동결한 seed는 {same}/5였다."]
    if qualified:
        lines.append(f"완전 통과한 짝에서 평균 차이는 {fmt(mean(qualified), sign=True)} pJ/bit였다.")

    lines += ["", "## 실측 탐색 동작과 실패 원인", "",
              "| 방법 | 채널 실패 | 마진 미달 | 중심 오류 | 오버슈트 초과 |",
              "|---|---:|---:|---:|---:|"]
    for arm in BRACKET_ARMS:
        f = failures[arm]
        lines.append(f"| {NAMES[arm]} | {f['total']} | {f['margin']} | {f['errors']} | {f['overshoot']} |")
    influence = sum(r["counts"].get("source", 0) for r in moves[TRANSFER].values())
    improved = sum(r["measured_improvements"].get("source", 0) for r in moves[TRANSFER].values())
    refined = [sum(r["counts"].get("refine", 0) for r in moves[arm].values()) for arm in BRACKET_ARMS]
    reference = data["baseline"][PRIMARY_RX]
    lines += [
        "", f"전이는 초기점 이후 제안 50개 중 {influence}개에서 소스 순위로 후보를 바꿨고, "
        f"그중 {improved}개가 실측으로 개선됐다. 실패 후 같은 방향으로 범위를 좁힌 제안은 "
        f"탐색 {refined[0]}개, 전이 {refined[1]}개였다.",
        f"고구동 기준은 {reference['passed']}/16채널, {fmt(reference['tx_pj_bit'])} pJ/bit였다.",
        f"타깃 개발은 논리 {data['logical_development_transients']:,}회와 고유 SPICE "
        f"{data['physical_development_transients']:,}회였고, 독립 평가는 {data['physical_holdout_transients']:,}회였다. "
        "전이는 기존 2레인 소스 SPICE 측정 200회를 추가로 사용했다.",
        "", "다섯 seed는 같은 16개 독립 채널을 공유한다. 검증 범위는 기존 3레인 PTM 45 nm 회로와 "
        "측정한 RC/RLC 조건이다.", "",
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "RESULTS_KO.md").write_text("\n".join(lines))
    d.write_json(out / "comparison.json", dict(
        methods=data["methods"], per_seed=data["per_seed"], paired_vs_bracket_search=paired,
        paired_channels=channels, move_counts=moves, channel_failures=failures,
        summary_sha256=d.file_hash(folder / "summary.json"),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.run, args.output)
