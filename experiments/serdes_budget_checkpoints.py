"""Compare SerDes designs locked on the measurements available at each budget."""
import numpy as np

from experiments.run_serdes_seven import fingerprint, mean, rank


CHECKPOINTS = {68: 13, 96: 18}


def checkpoint_locks(runs, budgets=CHECKPOINTS):
    designs, rows = {}, []
    for run in runs:
        for budget in budgets:
            ledger = {c["cumulative_calls"]: c["after_search"] for c in run["validation"] if "cumulative_calls" in c}
            stop = ledger[budget] if ledger else CHECKPOINTS[budget]
            checks = [c for c in run["validation"] if c["after_search"] <= stop]
            counts = [len(r["measurement"]["packets"]) for r in run["trace"][:stop] + checks]
            if not checks or sum(counts) != budget or checks[-1]["after_search"] != stop:
                raise ValueError("Development ledger does not match the checkpoint budget")
            winner = min(checks, key=rank)
            key = fingerprint(winner["design"])
            designs[key] = winner["design"]
            rows.append(dict(seed=run["seed"], arm=run["arm"], budget=budget, design=key,
                             chosen_after_search=winner["after_search"],
                             development_pass=winner["measurement"]["feasible"]))
    return designs, rows


def checkpoint_results(rows, episodes, reference, channels):
    by_design = {}
    for episode in episodes:
        key = episode["design"]
        panel = by_design.setdefault(key, {})
        slot = episode["channel"]
        if slot in panel:
            raise ValueError("Duplicated design/channel episode")
        panel[slot] = episode["measurement"]
    per_seed = []
    for r in rows:
        panel = by_design[r["design"]]
        if set(panel) != set(range(channels)):
            raise ValueError("Incomplete independent panel at a budget checkpoint")
        passed = sum(result["all_pass"] for result in panel.values())
        energy = mean(result["energy"] for result in panel.values() if result["energy"] is not None)
        per_seed.append(dict(r, channel_pass=passed, tx_pj_bit=energy,
                             qualified=r["development_pass"] and passed == channels))
    methods = {}
    final_control = {r["seed"]: r for r in per_seed if r["arm"] == "target_only" and r["budget"] == 96}
    for r in per_seed:
        methods.setdefault((r["budget"], r["arm"]), []).append(r)
    summary = []
    for (budget, method), group in sorted(methods.items()):
        feasible = [r for r in group if r["qualified"]]
        matched = [r for r in feasible if final_control[r["seed"]]["qualified"]]
        reductions = [1 - r["tx_pj_bit"] / reference[r["seed"]]["tx_pj_bit"] for r in feasible
                      if reference[r["seed"]]["all_pass"] and reference[r["seed"]]["development_pass"]]
        summary.append(dict(budget=budget, method=method, seeds=len(group), qualified=len(feasible),
                            passed=sum(r["channel_pass"] for r in group),
                            tx_pj_bit=mean(r["tx_pj_bit"] for r in feasible),
                            initial_reference_pairs=len(reductions),
                            median_reduction=float(np.median(reductions)) if reductions else None,
                            energy_no_higher_than_control96=sum(
                                r["tx_pj_bit"] <= final_control[r["seed"]]["tx_pj_bit"] + 1e-9 for r in matched),
                            common_qualified_with_control96=len(matched)))
    result = dict(aggregate=summary, per_seed=per_seed)
    if (68, "contrast") in methods:
        group = {(r["arm"], r["seed"]): r for r in per_seed if r["budget"] == 68}
        pairs = []
        for seed, reference in final_control.items():
            control, transfer = [group[arm, seed] for arm in ("target_only", "contrast")]
            reaches = [r["qualified"] and reference["qualified"] and
                       r["tx_pj_bit"] <= reference["tx_pj_bit"] + 1e-9 for r in (control, transfer)]
            common = control["qualified"] and transfer["qualified"]
            pairs.append(dict(seed=seed, control68_reaches_control96=reaches[0],
                              transfer68_reaches_control96=reaches[1],
                              transfer_minus_control68=transfer["tx_pj_bit"] - control["tx_pj_bit"] if common else None))
        result["paired68"] = pairs
    return result
