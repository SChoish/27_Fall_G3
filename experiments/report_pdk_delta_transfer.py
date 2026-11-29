"""Audit the graph-transfer comparison on the independently measured target."""
import argparse
from pathlib import Path

from experiments.report_serdes_seven import fmt
from experiments.run_pdk_delta_transfer import TARGET, final_report
from experiments.run_serdes_seven import mean, rank, read
from experiments.serdes_anchor_search import EARLY, SCHEDULES
from experiments.serdes_phase_measure import PRIMARY_RX, assess, d
from experiments.collect_tx_deltas import domains, initial


def verify(folder, protocol, lock, data, domain):
    if d.file_hash(domain.model) != protocol["model_sha256"]:
        raise ValueError("Different target PDK model")
    if [(r["seed"], r["arm"]) for r in lock["runs"]] != [
            (s, arm) for s in protocol["seeds"] for arm in protocol["methods"]]:
        raise ValueError("Missing paired trial")
    dev_seeds = set()
    timing = {m: [] for m in protocol["methods"]}
    for row in lock["runs"]:
        seed, arm = row["seed"], row["arm"]
        run = read(folder / "runs" / f"{seed}-{arm}.json")
        if run["source_measurements"] != (0 if arm == TARGET else data["source_measurements"]):
            raise ValueError("Unexpected source cost")
        trace, checks = run["trace"], run["validation"]
        if (len(trace), len(checks), run["logical_target_calls"]) != (18, 3, 96):
            raise ValueError("Unmatched target budget")
        if [r["after_search"] for r in checks] != list(SCHEDULES[EARLY]) or (
                [r["design"] for r in trace[:8]] != [x.tolist() for x in initial(domain, seed)]):
            raise ValueError("Unexpected schedule or initial designs")
        selected = min(checks, key=rank)
        if run["selected"] != selected or lock["designs"][row["design"]] != selected["design"]:
            raise ValueError("Frozen design differs from measurements")
        for visit in trace + checks:
            for packet in visit["measurement"]["packets"]:
                dev_seeds.update([packet["payload_seed"], *packet.get("probe_seeds", [])])
        for visit in run["decisions"]:
            if visit["distance"] > visit["radius"] + 1e-12 or (arm == TARGET and any(visit["weights"])):
                raise ValueError("Target-only source leakage or out-of-radius candidate")
        timing[arm].append(run["timing"])
    episodes = data["measurements"]
    expected = {(i, key) for i in range(16) for key in lock["designs"]}
    if len(episodes) != len(expected) or set((r["channel"], r["design"]) for r in episodes) != expected:
        raise ValueError("Incomplete independent panel")
    ids = {p["seed"] for r in episodes for p in r["packets"]}
    if len(ids) != 112 or ids.intersection(dev_seeds):
        raise ValueError("Development and independent packets overlap")
    for r in episodes:
        frames = r["packets"]
        if [p["bits"] for p in frames] != [64]*3+[512]*4:
            raise ValueError("Unexpected held-out packet length")
        if any("invalid" in p for p in frames):
            actual = dict(all_pass=False, energy=None, reason="invalid_transient")
        else:
            actual = assess(frames[:3], frames[3:], (PRIMARY_RX,))[PRIMARY_RX]
        if r["measurement"] != actual:
            raise ValueError("Held-out result differs from mapped phase and curves")
    expected = final_report(lock, episodes, protocol["methods"])
    if any(value != data[key] for key, value in expected.items()):
        raise ValueError("Published summary differs from the raw episodes")
    return timing


def report(folder, models, output, gf):
    protocol, lock, data = [read(folder / name) for name in ("protocol.json", "locked.json", "summary.json")]
    domain = domains(gf)[protocol["domain"]]
    timing = verify(folder, protocol, lock, data, domain)
    source = read(models / "protocol.json")
    seen = set(source["train_domains"] + source["validation_domains"])
    if any(p == domain.process or t == domain.topology for p, t in (name.split("_", 1) for name in seen)):
        raise ValueError("Source folds are not independent of the target design domain")
    validation = {}
    for m in protocol["methods"]:
        if m != TARGET:
            rows = read(models / m / "validation.json")
            validation[m] = min(rows, key=lambda r: (r["false_pass_rate"], r["mse"]))
    lines = [
        "# 교차 PDK·TX 사이징 변화량 전이", "",
        f"타깃은 {domain.name}이며, 소스 모델 학습과 체크포인트 선택에는 "
        f"{', '.join(sorted(seen))}의 실측만 사용했다. 각 방법·seed는 초기점 8개와 타깃 SPICE 96회를 공유한다. "
        "완전 통과는 개발 긴 검증과 독립 16채널을 모두 통과한 경우다.", "",
        "| 방법 | 개발 통과 | 완전 통과 | 독립 채널 통과 | 완전 통과 TX pJ/bit | "
        "초기 참조와 적격 쌍 | 참조 대비 TX 절감 중앙값 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    n = len(protocol["seeds"])
    for method, r in data["methods"].items():
        v = r["median_initial_energy_reduction"]
        rate = "—" if v is None else f"{100*v:.2f}%"
        lines.append(f"| {method} | {r['dev_pass']}/{n} | {r['qualified_seeds']}/{n} | "
                     f"{r['channel_pass']}/{16*n} | {fmt(r['qualified_tx_pj_bit'])} | "
                     f"{r['initial_reference_pairs']}/{n} | {rate} |")
    rows = []
    for method, pairs in data["paired_vs_target"].items():
        deltas = [r["delta_tx_pj_bit"] for r in pairs if r["delta_tx_pj_bit"] is not None]
        rows.append(dict(method=method, qualified_pairs=len(deltas), mean_delta=mean(deltas)))
    lines += ["", "| 타깃 전용 대비 | 완전 통과 쌍 | 평균 Δ TX pJ/bit |", "|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['method']} | {r['qualified_pairs']}/{n} | {fmt(r['mean_delta'], sign=True)} |")
    lines += ["", "## 소스 검증과 실측 비용", "",
              "| 모델 | 선택 epoch | 거짓 합격 비율 | 표준화 변화량 MSE | 선택 후보 실제 통과율 |",
              "|---|---:|---:|---:|---:|"]
    for name, r in validation.items():
        lines.append(f"| {name} | {r['epoch']} | {r['false_pass_rate']:.4f} | {r['mse']:.4f} | "
                     f"{r['top_pick_pass_rate']:.4f} |")
    lines += ["", f"선행 소스 비용 {data['source_measurements']:,}회, 타깃 개발 논리 "
              f"{data['logical_target_measurements']:,}회 및 고유 물리 {data['physical_target_measurements']:,}회, "
              f"독립 검증 {data['physical_holdout_transients']:,}회.",
              "TX pJ/bit는 페이로드 중 적분한 공급 에너지다. 같은 독립 16채널을 모든 seed가 공유한다.", ""]
    output.mkdir(parents=True, exist_ok=True)
    (output / "RESULTS_KO.md").write_text("\n".join(lines))
    d.write_json(output / "comparison.json", dict(methods=data["methods"], paired=rows,
                 validation=validation, per_seed=data["per_seed"], timing=timing,
                 summary_sha256=d.file_hash(folder / "summary.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gf-model", type=Path, required=True)
    args = parser.parse_args()
    report(args.run, args.models, args.output, args.gf_model)
