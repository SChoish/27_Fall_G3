"""Compare frozen source delta models to target-only sizing on a new PDK/TX."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl
from pathlib import Path
from subprocess import TimeoutExpired
from time import perf_counter

import numpy as np
import torch

from experiments.collect_tx_deltas import development, domains, initial
from experiments.run_serdes_seven import Development, fingerprint, freeze, mean, paired_vs, rank, read
from experiments.serdes_anchor_search import EARLY, SCHEDULES, AnchorSearch
from experiments.serdes_budget_checkpoints import CHECKPOINTS, checkpoint_locks, checkpoint_results
from experiments.serdes_phase_measure import BOUNDED_RX, PRIMARY_RX, QUADRATIC_RX_POLICIES, assess
from experiments.train_tx_deltas import MODES
from experiments.tx_delta_graph import PacketDeltaPredictor, SharedDelta
from experiments.tx_pdk_three_lane import cases_for, curve, d, packet, simulate


TARGET = "target_only"
METHODS = (TARGET, *MODES)
LANE_CASES = (("search", 64, (3,)), ("validation", 128, (4, 5)))
STRESS_SLOTS = (2, 3)
STRESS_HOLDOUT = tuple(range(8, 16))


def development_layout(root, indices, stress_root=None):
    if stress_root is None:
        return [(root, i, False) for i in indices]
    return [(root, indices[0], False), (root, indices[-1], False),
            (stress_root, 0, True), (stress_root, 1, True)]


def development_frames(domain, layout):
    stages = {}
    for stage, bits, payloads in LANE_CASES:
        cases = []
        for root, index, stress in layout:
            suite = cases_for(domain, root, index, bits, stress=stress)
            if stress:
                suite[3] = replace(suite[3], correlated=True)
            selected = (4, 6) if stress and stage == "validation" else payloads
            cases.extend([(*suite[:3], suite[k]) for k in selected])
        stages[stage] = cases
    return stages


class PDKMeter(Development):
    def __init__(self, out, domain, root, indices, pool, rx_policy=PRIMARY_RX, *, stress_root=None):
        super().__init__(out, root, indices, pool)
        self.domain = domain
        self.rx_policy = rx_policy
        self.stress_slots = STRESS_SLOTS if stress_root is not None else ()
        self.cases = development_frames(domain, development_layout(root, indices, stress_root))

    def packet(self, stage, design_id, design, index, cases):
        result_path = self.folder / stage / f"{design_id}-{index}.json"
        if result_path.exists():
            result = read(result_path)
            if result["design"] != design or result["payload_seed"] != cases[-1].seed:
                raise ValueError("Cached PDK packet belongs to a different measurement")
            if result.get("rx_policy", PRIMARY_RX) != self.rx_policy:
                raise ValueError("Cached PDK packet was scored with a different RX policy")
            return result
        try:
            result = packet(self.domain, design, cases, self.rx_policy, lane_margins=bool(self.stress_slots))
        except (RuntimeError, ValueError, TimeoutExpired) as error:
            result = dict(payload_seed=cases[-1].seed, invalid=str(error)[-1500:])
        result["design"] = design
        result["rx_policy"] = self.rx_policy
        d.write_json(result_path, result)
        return result


def stress_order(trace, slots):
    failures = {i: sum(not r["measurement"]["packets"][i].get("all_pass", False) for r in trace[:8]) for i in slots}
    return tuple(sorted(slots, key=lambda i: (-failures[i], i)))


def screened_search(meter, design, remaining, *, first_slot=None):
    slots = meter.stress_slots
    if first_slot is not None:
        slots = (first_slot,)
        first = meter.evaluate("search", design, slots=slots)
        if not first["feasible"] or remaining == 1:
            return dict(labels=None, feasible=False, packets=first["packets"], packet_slots=list(slots),
                        screen_reason="budget" if first["feasible"] else "stress")
        slots = meter.stress_slots
    stress = meter.evaluate("search", design, slots=slots)
    if stress["feasible"] and remaining >= 4:
        return meter.evaluate("search", design)
    return dict(labels=None, feasible=False, packets=stress["packets"], packet_slots=list(slots),
                screen_reason="budget" if stress["feasible"] else "stress")


def run_trial(folder, domain, seed, arm, meter, source, cost, *, proactive_center=False, linear_directions=False,
              calibrated_directions=False, backtrack_directions=False, guard_source_margin=False,
              stress_screen=False, serial_stress_screen=False):
    path = folder / f"{seed}-{arm}.json"
    if path.exists():
        return read(path)
    started = perf_counter()
    proposal_time = selection_time = 0.
    optimizer = AnchorSearch(seed, source, stress_slots=meter.stress_slots,
                             proactive_center=proactive_center, linear_directions=linear_directions,
                             calibrated_directions=calibrated_directions, backtrack_directions=backtrack_directions,
                             guard_source_margin=guard_source_margin)
    starts = initial(domain, seed)
    trace, checks = [], []
    short_calls, first_stress_slot = 0, None
    for stop in SCHEDULES[EARLY]:
        while short_calls < 4 * stop:
            initializing = len(trace) < len(starts)
            if initializing:
                design = starts[len(trace)].tolist()
                point = domain.encode(design)
            else:
                t = perf_counter()
                point = optimizer.ask(trace, checks)
                proposal_time += perf_counter() - t
                design = domain.decode(point).tolist()
            if (stress_screen or serial_stress_screen) and not initializing:
                measured = screened_search(meter, design, 4 * stop - short_calls, first_slot=first_stress_slot)
            else:
                measured = meter.evaluate("search", design)
            short_calls += len(measured["packets"])
            trace.append(dict(design=design, point=point.tolist(), measurement=measured))
            if not initializing:
                optimizer.observe_short(trace)
        t = perf_counter()
        candidate = optimizer.validate(trace, checks)
        selection_time += perf_counter() - t
        check = dict(design=candidate, after_search=len(trace), measurement=meter.evaluate("validation", candidate))
        if stress_screen or serial_stress_screen:
            check["cumulative_calls"] = short_calls + sum(len(c["measurement"]["packets"]) for c in [*checks, check])
        if serial_stress_screen and first_stress_slot is None:
            first_stress_slot = stress_order(trace, meter.stress_slots)[0]
        checks.append(check)
        optimizer.observe_long(trace, checks)
    accounting = [sum(len(r["measurement"]["packets"]) for r in rows) for rows in (trace, checks)]
    if accounting != [72, 24]:
        raise ValueError("Unexpected target budget")
    result = dict(seed=seed, arm=arm, trace=trace, validation=checks, selected=min(checks, key=rank),
                  decisions=optimizer.decisions, source_measurements=cost, logical_target_calls=96,
                  timing=dict(proposals_seconds=proposal_time, shortlist_seconds=selection_time,
                              wall_seconds=perf_counter()-started))
    d.write_json(path, result)
    print(f"{domain.name} {seed} {arm} locked dev_pass={result['selected']['measurement']['feasible']}", flush=True)
    return result


def load_models(folder, domain, targets, methods, device, *, proactive_center=False, forbidden_roots=()):
    used = [method for method in methods if method != TARGET]
    if not used:
        return {}, 0, {}
    if folder is None:
        raise ValueError("Source weights are required for learned comparison arms")
    meta = read(folder / "protocol.json")
    direct = meta.get("response_margin") == "center_lane"
    if direct != proactive_center:
        raise ValueError("Source margin labels do not match the selected transfer policy")
    if direct and (meta["response_root"] in forbidden_roots or not meta["measurement_protocol_sha256"]):
        raise ValueError("Source labels must be measured in an independent stress panel")
    seen = set(meta["train_domains"] + meta["validation_domains"])
    if any(p == domain.process or t == domain.topology for p, t in (name.split("_", 1) for name in seen)):
        raise ValueError("Source fit exposed the held-out process or TX topology")
    models, hashes = {}, {}
    for method in used:
        path = folder / method / "weights.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint["mode"] != method:
            raise ValueError("Source checkpoint belongs to another comparison arm")
        net = SharedDelta(use_edges=method != "set_mlp")
        net.load_state_dict(checkpoint["state"])
        models[method] = PacketDeltaPredictor(net, domain, targets, device)
        hashes[method] = d.file_hash(path)
    provenance = {"domains": sorted(seen), "weights": hashes, "protocol": d.file_hash(folder / "protocol.json")}
    if direct:
        provenance.update(response_margin="center_lane", response_root=meta["response_root"])
    return models, meta["source_transients"], provenance


def holdout_episode(domain, design, root, slot, rx_policy=PRIMARY_RX, *, stress=False):
    cases = cases_for(domain, root, slot, 512, stress=stress)
    waves = []
    for case in cases:
        try:
            waves.append(curve(simulate(domain, design, case), case))
        except (RuntimeError, ValueError, TimeoutExpired) as error:
            waves.append({"invalid": str(error)[-1500:], "bits": case.bits, "seed": case.seed})
    if any("invalid" in wave for wave in waves):
        measured = dict(all_pass=False, energy=None, reason="invalid_transient")
    else:
        measured = assess(waves[:3], waves[3:], (rx_policy,))[rx_policy]
    return dict(channel=slot, packets=waves, measurement=measured)


def final_report(locks, episodes, methods):
    groups = {key: [r["measurement"] for r in episodes if r["design"] == key] for key in locks["designs"]}
    per_design = {key: dict(passed=sum(r["all_pass"] for r in rows),
                            all_pass=all(r["all_pass"] for r in rows),
                            tx_pj_bit=mean(r["energy"] for r in rows if r["energy"] is not None))
                  for key, rows in groups.items()}
    per_seed = [dict(row, **per_design[row["design"]]) for row in locks["runs"]]
    reference = {r["seed"]: dict(r, **per_design[r["design"]]) for r in locks["initial"]}
    aggregate = {}
    for arm in methods:
        rows = [r for r in per_seed if r["arm"] == arm]
        qualified = [r for r in rows if r["all_pass"] and r["development_pass"]]
        improvement = [1 - r["tx_pj_bit"] / reference[r["seed"]]["tx_pj_bit"] for r in qualified
                       if reference[r["seed"]]["all_pass"] and reference[r["seed"]]["development_pass"]]
        aggregate[arm] = dict(qualified_seeds=len(qualified), dev_pass=sum(r["development_pass"] for r in rows),
                              channel_pass=sum(r["passed"] for r in rows),
                              qualified_tx_pj_bit=mean(r["tx_pj_bit"] for r in qualified),
                              initial_reference_pairs=len(improvement),
                              median_initial_energy_reduction=float(np.median(improvement)) if improvement else None)
    return dict(methods=aggregate, per_seed=per_seed, initial_reference=list(reference.values()),
                paired_vs_target=paired_vs(per_seed, TARGET), physical_holdout_transients=7*len(episodes))


def run(args):
    domain = domains(args.gf_model)[args.domain]
    root, indices = development()
    if args.holdout_seed == root or len(set(args.seeds)) != len(args.seeds) or len(set(args.methods)) != len(args.methods):
        raise ValueError("Expected unique methods and seeds and disjoint holdout")
    stress = args.stress_development_seed is not None
    if stress and (args.rx_policy != BOUNDED_RX or args.stress_development_seed in (root, args.holdout_seed)):
        raise ValueError("Crosstalk recovery requires bounded RX and separate development and holdout roots")
    if args.early_center and (not stress or set(args.methods) != {TARGET, "contrast"}):
        raise ValueError("Early center transfer requires a matched target-only and contrastive stress comparison")
    calibrated = args.calibrated_directions or args.backtrack_directions
    directions = args.linear_directions or calibrated
    if directions and not args.early_center:
        raise ValueError("Matched linear directions require --early-center")
    if args.guard_source_margin and not directions:
        raise ValueError("The source margin guard requires a linear direction mode")
    if (args.stress_screen or args.serial_stress_screen) and not args.linear_directions:
        raise ValueError("Stress screening requires --linear-directions")
    layout = development_layout(root, indices, args.stress_development_seed)
    test_cases = [frames[-1] for frames in development_frames(domain, layout)["search"]]
    models, cost, provenance = load_models(args.models, domain, test_cases, args.methods, args.device,
                                          proactive_center=args.early_center,
                                          forbidden_roots=(root, args.stress_development_seed, args.holdout_seed))
    code = ["experiments/run_pdk_delta_transfer.py", "experiments/serdes_anchor_search.py",
            "experiments/tx_pdk_three_lane.py", "experiments/collect_tx_deltas.py",
            "experiments/train_tx_deltas.py", "experiments/tx_delta_graph.py",
            "experiments/run_serdes_seven.py", "experiments/serdes_phase_measure.py",
            "experiments/analyze_phase_feedback.py", "experiments/run_phase_feedback.py"]
    protocol = dict(domain=domain.name, sizing=list(domain.names), low=domain.low.tolist(),
                    high=domain.high.tolist(), model_sha256=d.file_hash(domain.model),
                    methods=args.methods, seeds=args.seeds, development=dict(root=root, indices=indices),
                    holdout=dict(root=args.holdout_seed, channels=16, bits=512, packets_per_channel=4),
                    source=provenance, source_measurements=cost,
                    rx_policy=args.rx_policy,
                    code={file: d.file_hash(file) for file in code},
                    simulator_sha256=d.file_hash(d.link.simulator()[0]))
    if stress:
        protocol["development"]["layout"] = [list(case) for case in layout]
        protocol["holdout"]["stress_slots"] = list(STRESS_HOLDOUT)
    if args.early_center:
        protocol["center_transfer"] = "proactive"
        protocol["budget_checkpoints"] = list(CHECKPOINTS)
        protocol["code"]["experiments/serdes_budget_checkpoints.py"] = d.file_hash(
            "experiments/serdes_budget_checkpoints.py")
    if args.backtrack_directions:
        protocol["candidate_generation"] = "backtracking_linear_directions"
    elif calibrated:
        protocol["candidate_generation"] = "calibrated_linear_directions"
    elif directions:
        protocol["candidate_generation"] = "constrained_linear_directions"
    if args.guard_source_margin:
        protocol["source_margin_guard"] = "target_and_source_residual_minimum"
    if args.serial_stress_screen:
        protocol["search_budget_allocation"] = "serial_stress_first"
    elif args.stress_screen:
        protocol["search_budget_allocation"] = "stress_first"
    freeze(args.output / "protocol.json", protocol)
    work = [(seed, arm) for seed in args.seeds for arm in args.methods]
    with ThreadPoolExecutor(max_workers=args.workers) as spice:
        meter = PDKMeter(args.output / "dev", domain, root, indices, spice, args.rx_policy,
                         stress_root=args.stress_development_seed)
        # Each arm shares immutable source weights. Its ridge adapter is local to the run.
        with ThreadPoolExecutor(max_workers=len(work)) as optimizers:
            runs = list(optimizers.map(
                lambda item: run_trial(args.output / "runs", domain, *item, meter, models.get(item[1]),
                                       cost if item[1] != TARGET else 0, proactive_center=args.early_center,
                                       linear_directions=directions, calibrated_directions=calibrated,
                                       backtrack_directions=args.backtrack_directions,
                                       guard_source_margin=args.guard_source_margin, stress_screen=args.stress_screen,
                                       serial_stress_screen=args.serial_stress_screen), work))

    locks = {"designs": {}, "runs": [], "initial": []}
    for r in runs:
        for kind, selected in (("runs", r["selected"]), ("initial", r["validation"][0])):
            if kind == "initial" and r["arm"] != TARGET:
                continue
            design = selected["design"]
            key = fingerprint(design)
            locks["designs"][key] = design
            tag = dict(seed=r["seed"], design=key, development_pass=selected["measurement"]["feasible"])
            locks[kind].append(dict(tag, arm=r["arm"]) if kind == "runs" else tag)
    if args.early_center:
        checkpoint_designs, locks["checkpoints"] = checkpoint_locks(runs)
        locks["designs"].update(checkpoint_designs)
    freeze(args.output / "locked.json", locks)
    if args.development_only:
        return

    def evaluate(job):
        i, key = job
        path = args.output / "holdout" / f"{i:03d}-{key}.json"
        if path.exists():
            return read(path)
        row = dict(design=key, **holdout_episode(domain, locks["designs"][key], args.holdout_seed, i,
                                                 args.rx_policy, stress=stress and i in STRESS_HOLDOUT))
        d.write_json(path, row)
        return row

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        episodes = list(pool.map(evaluate, [(i, k) for i in range(16) for k in locks["designs"]]))
    results = final_report(locks, episodes, args.methods)
    if args.early_center:
        references = {r["seed"]: r for r in results["initial_reference"]}
        results["budget_checkpoints"] = checkpoint_results(locks["checkpoints"], episodes, references, 16)
    results.update(measurements=episodes, source_measurements=cost, logical_target_measurements=len(runs)*96,
                   physical_target_measurements=sum(len(list((args.output/"dev"/k).glob("*.json")))
                                                    for k, _, _ in LANE_CASES))
    d.write_json(args.output / "summary.json", results)
    print(results["methods"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gf-model", type=Path, required=True)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--domain", default="gf180_split")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[81, 82, 83, 84, 85])
    parser.add_argument("--holdout-seed", type=int, default=49124)
    parser.add_argument("--rx-policy", choices=QUADRATIC_RX_POLICIES, default=PRIMARY_RX)
    parser.add_argument("--stress-development-seed", type=int)
    parser.add_argument("--early-center", action="store_true")
    direction = parser.add_mutually_exclusive_group()
    direction.add_argument("--linear-directions", action="store_true",
                           help="Add energy-minimizing steps subject to local margin constraints")
    direction.add_argument("--calibrated-directions", action="store_true",
                           help="Calibrate the total length of constrained steps against short target measurements")
    direction.add_argument("--backtrack-directions", action="store_true",
                           help="Add one measured half-step after an energy-saving step fails the stress margin")
    parser.add_argument("--guard-source-margin", action="store_true",
                        help="Use the lower stress-center prediction from the target and source-residual fits")
    screening = parser.add_mutually_exclusive_group()
    screening.add_argument("--stress-screen", action="store_true",
                           help="Use both stress packets first and reallocate calls saved by failing designs")
    screening.add_argument("--serial-stress-screen", action="store_true",
                           help="Measure one stress packet at a time and use the initial failures to set their order")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--development-only", action="store_true")
    opts = parser.parse_args()
    if opts.workers < 1 or min(opts.seeds) < 0 or opts.holdout_seed < 0 or TARGET not in opts.methods:
        parser.error("Use positive workers, nonnegative seeds and a target-only control")
    if opts.stress_development_seed is not None and opts.stress_development_seed < 0:
        parser.error("Use a nonnegative stress development seed")
    torch.set_num_threads(1)
    opts.output.mkdir(parents=True, exist_ok=True)
    with (opts.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(opts)
