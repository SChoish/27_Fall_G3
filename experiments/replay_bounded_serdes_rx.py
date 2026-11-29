"""Re-score frozen PTM and GF180 designs with bounded quadratic RX."""
import argparse
from pathlib import Path

from experiments.report_serdes_seven import fmt
from experiments.run_pdk_delta_transfer import TARGET
from experiments.run_serdes_seven import d, mean, read
from experiments.serdes_anchor_search import EARLY, responses
from experiments.serdes_phase_measure import BOUNDED_RX, PRIMARY_RX, QUADRATIC_RX_POLICIES, assess


def evaluate(folder, pdk):
    raw = read(folder / "summary.json")
    locks = read(folder / "locked.json")
    if pdk:
        records = raw["measurements"]
    else:
        records = raw["holdout_rows"]
    by_case = {}
    for r in records:
        if pdk:
            probes, payloads = r["packets"][:3], r["packets"][3:]
            archived = r["measurement"]
        else:
            probes, payloads = r["probe"], r["validation"]
            archived = r["methods"][PRIMARY_RX]
        if any("invalid" in p for p in probes + payloads):
            old = new = archived
        else:
            scores = assess(probes, payloads, QUADRATIC_RX_POLICIES)
            old, new = [scores[policy] for policy in QUADRATIC_RX_POLICIES]
            if (old != archived or old["probes"] != new["probes"] or
                    old["training_tx_pj_link"] != new["training_tx_pj_link"] or
                    old["energy"] != new["energy"] or not 16 <= new["code"] <= 48):
                raise ValueError("Replay changed the stored legacy policy, measurement inputs, or energy")
        by_case[r["design"], r["channel"]] = old, new
    results = {}
    for r in locks["runs"]:
        m, seed = r["arm"], r["seed"]
        cases = [by_case[r["design"], i] for i in range(16)]
        quality = [r["development_pass"] and all(pair[k]["all_pass"] for pair in cases) for k in range(2)]
        results.setdefault(m, []).append(dict(
            seed=seed, design=r["design"], legacy=quality[0], bounded=quality[1],
            energy=mean(pair[0]["energy"] for pair in cases if pair[0]["energy"] is not None),
            recovered=[dict(channel=i, legacy=old.get("code"), bounded=new.get("code"))
                       for i, (old, new) in enumerate(cases) if not old["all_pass"] and new["all_pass"]],
            newly_failed=[i for i, (old, new) in enumerate(cases) if old["all_pass"] and not new["all_pass"]],
        ))
    base = {r["seed"]: r for r in results.get(TARGET, [])}
    comparisons = {}
    for m, rows in results.items():
        changes = [r["energy"] - base[r["seed"]]["energy"] for r in rows
                   if r["seed"] in base and r["bounded"] and base[r["seed"]]["bounded"]]
        comparisons[m] = dict(legacy=sum(r["legacy"] for r in rows), bounded=sum(r["bounded"] for r in rows),
                              common=len(changes), delta=mean(changes))
    initial = initial_rule_choices(folder, TARGET if pdk else EARLY, results[TARGET if pdk else EARLY])
    if not pdk:
        return dict(methods=comparisons, per_seed=results, initial_rule_choices=initial)
    motions = {}
    for r in results["contrast"]:
        seed = r["seed"]
        original = read(folder / "runs" / f"{seed}-{TARGET}.json")
        transfer = read(folder / "runs" / f"{seed}-contrast.json")
        a, b = [x["trace"][8:] for x in (original, transfer)]
        motions[seed] = dict(proposals_changed=sum(x["design"] != y["design"] for x, y in zip(a, b)),
                             final_identical=r["design"] == base[seed]["design"])
    return dict(methods=comparisons, per_seed=results, contrast_motion=motions, initial_rule_choices=initial)


def initial_rule_choices(folder, method, seeds):
    """Apply the alternative rule to the same already measured first eight points."""
    runs = [read(path) for path in (folder / "runs").glob("*.json")]
    measured = {tuple(c["design"]): c["measurement"] for run in runs for c in run["validation"]}
    result = []
    for row in seeds:
        seed = row["seed"]
        run = read(folder / "runs" / f"{seed}-{method}.json")
        points = run["trace"][:8]
        first = run["validation"][0]["design"]
        eligible = [(i, r) for i, r in enumerate(points, 1) if r["measurement"]["feasible"]]
        if not eligible:
            eligible = [(i, r) for i, r in enumerate(points, 1) if r["measurement"]["labels"] is not None]
        def key(item):
            y = responses(item[1]["measurement"])
            return -min(y[1:]), y[0]
        index, alternative = min(eligible, key=key)
        outcome = measured.get(tuple(alternative["design"]))
        result.append(dict(seed=seed, actual=next(i for i, x in enumerate(points, 1) if x["design"] == first),
                           max_slack=index, same=first == alternative["design"],
                           old_long_pass=None if outcome is None else outcome["feasible"]))
    return result


def report(ptm, pdk, out):
    old = {name: evaluate(path, name == "gf180") for name, path in (("ptm", ptm), ("gf180", pdk))}
    lines = ["# 동결된 TX의 포물선 RX 선택 범위 재채점", "",
             "기존 개발·설계 선택 기록과 보관한 독립 파형을 그대로 사용했다. "
             "세 관측 코드 16·32·48에서 적합한 꼭짓점을 그 범위로 제한했다. "
             "신규 SPICE 호출은 0회이며, 이 표는 개발부터 범위를 제한해 다시 탐색하는 비교와 구분한다.", "",
             "| 모델·방법 | 기존 완전 통과 | 범위 제한 완전 통과 | 타깃 전용 대비 Δ TX pJ/bit (공동 완전 통과) |",
             "|---|---:|---:|---:|"]
    for domain, panel in old.items():
        for name, row in panel["methods"].items():
            paired = "—" if not row["common"] or name == TARGET else f"{fmt(row['delta'], sign=True)} ({row['common']}쌍)"
            lines.append(f"| {domain} · {name} | {row['legacy']}/5 | {row['bounded']}/5 | {paired} |")
    gf = old["gf180"]
    moves = gf["contrast_motion"]
    changed = sum(r["proposals_changed"] for r in moves.values())
    same = sum(r["final_identical"] for r in moves.values())
    recovered = [c for m in (TARGET, "contrast") for r in gf["per_seed"][m] for c in r["recovered"]]
    codes = sorted({c["legacy"] for c in recovered})
    lines += ["", f"GF180 타깃 전용과 대조학습에서 회복된 {len(recovered)}건의 기존 코드는 "
              f"{', '.join(map(str, codes))}이었다. 대조학습은 초기 이후 제안 {changed}/50개를 바꿨고, "
              f"최종 TX는 {same}/5 seed가 같았다.", ""]
    lines += ["## 기존 초기 선택 규칙 대조", "",
              "기존 짧은 실측 8점에서 최악 정규화 품질 여유를 최대로 하는 초기점과 실제로 고른 초기점을 대조했다.", "",
              "| 모델 | 두 규칙이 같은 초기점을 고른 seed | 다른 초기점의 기존 긴 실측 |",
              "|---|---:|---:|"]
    for domain, panel in old.items():
        rows = panel["initial_rule_choices"]
        same = sum(r["same"] for r in rows)
        measured = sum(not r["same"] and r["old_long_pass"] is not None for r in rows)
        lines.append(f"| {domain} | {same}/{len(rows)} | {measured}/{len(rows)-same} |")
    lines += ["", "이 대조는 후보 정체와 보관한 긴 실측의 범위를 보여준다. "
              "새 일정 비교는 첫 긴 검증 시점과 초기점 선택 규칙을 각각 고정한 대응 설계가 필요하다.", ""]
    out.mkdir(parents=True, exist_ok=True)
    (out / "REPLAY_KO.md").write_text("\n".join(lines))
    d.write_json(out / "replay.json", old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ptm", type=Path, required=True)
    parser.add_argument("--pdk", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.ptm, args.pdk, args.output)
