"""Evaluate missing held-out measurements for the frozen 68-call target-only prefix."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from pathlib import Path

from experiments.report_serdes_seven import fmt
from experiments.run_pdk_delta_transfer import domains, holdout_episode
from experiments.run_serdes_seven import d, freeze, read
from experiments.serdes_budget_checkpoints import checkpoint_locks, checkpoint_results
from experiments.serdes_phase_measure import BOUNDED_RX, assess


def evaluate(previous, output, gf_model, workers):
    old_protocol, old_lock, old_summary = [read(previous / f"{file}.json") for file in
                                           ("protocol", "locked", "summary")]
    domain = domains(gf_model)[old_protocol["domain"]]
    if old_protocol["rx_policy"] != BOUNDED_RX or d.file_hash(domain.model) != old_protocol["model_sha256"]:
        raise ValueError("Historical trial used a different simulator model or RX policy")
    if d.file_hash(d.link.simulator()[0]) != old_protocol["simulator_sha256"]:
        raise ValueError("Historical trial used a different ngspice binary")
    runs = [read(previous / "runs" / f"{seed}-target_only.json") for seed in old_protocol["seeds"]]
    designs, rows = checkpoint_locks(runs)
    old_finals = {r["seed"]: r["design"] for r in old_lock["runs"] if r["arm"] == "target_only"}
    if any(r["design"] != old_finals[r["seed"]] for r in rows if r["budget"] == 96):
        raise ValueError("Reconstructed 96-call design differs from published lock")
    holdout = old_protocol["holdout"]
    freeze(output / "locked.json", dict(designs=designs, rows=rows, holdout=holdout,
                                      input_protocol=d.file_hash(previous / "protocol.json"),
                                      trial_hashes={str(r["seed"]): d.file_hash(previous / "runs" /
                                                   f"{r['seed']}-target_only.json") for r in runs}))
    archived = {(r["channel"], r["design"]): r for r in old_summary["measurements"]}

    def one(job):
        slot, key = job
        if job in archived:
            return archived[job]
        path = output / "holdout" / f"{slot:03d}-{key}.json"
        if path.exists():
            return read(path)
        row = dict(design=key, **holdout_episode(domain, designs[key], holdout["root"], slot, BOUNDED_RX,
                                                stress=slot in holdout["stress_slots"]))
        d.write_json(path, row)
        return row

    jobs = [(i, key) for i in range(holdout["channels"]) for key in designs]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        episodes = list(pool.map(one, jobs))
    if [(r["channel"], r["design"]) for r in episodes] != jobs:
        raise ValueError("Held-out cache has a different design or channel sequence")
    for row in episodes:
        frames = row["packets"]
        if all("invalid" not in p for p in frames):
            if assess(frames[:3], frames[3:], (BOUNDED_RX,))[BOUNDED_RX] != row["measurement"]:
                raise ValueError("Held-out score differs from preserved phase curves")
    results = checkpoint_results(rows, episodes, {r["seed"]: r for r in old_summary["initial_reference"]},
                                 holdout["channels"])
    added = len(set(jobs) - set(archived))
    d.write_json(output / "summary.json", dict(results, reused=len(jobs)-added, added=added,
                                                new_spice=7*added, episodes=episodes))
    lines = ["# 타깃 전용 GF180 TX의 68회·96회 비교", "",
             "기존 seed 101–105에서 해당 예산까지 완료한 긴 검사로 TX를 확정했다. "
             "두 예산에 같은 독립 RC/RLC 채널과 512비트 패킷을 적용했다.", "",
             "| 타깃 SPICE | 완전 통과 | 채널 통과 | TX pJ/bit | 초기 대비 절감 중앙값 | "
             "96회 제어군 이하 에너지 |", "|---:|---:|---:|---:|---:|---:|"]
    for r in results["aggregate"]:
        reduction = "—" if r["median_reduction"] is None else f"{100*r['median_reduction']:.2f}%"
        lines.append(f"| {r['budget']} | {r['qualified']}/{r['seeds']} | {r['passed']}/{16*r['seeds']} | "
                     f"{fmt(r['tx_pj_bit'])} | {reduction} | "
                     f"{r['energy_no_higher_than_control96']}/{r['common_qualified_with_control96']} |")
    lines += ["", f"기존 기록 {len(jobs)-added}개와 신규 설계–채널 기록 {added}개를 사용했다. "
              f"추가 독립 검증 비용은 SPICE {7*added}회다.", ""]
    (output / "BASELINE_KO.md").write_text("\n".join(lines))
    print(results["aggregate"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gf-model", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args.previous, args.output, args.gf_model, args.workers)
