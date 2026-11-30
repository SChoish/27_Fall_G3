"""Bounded and resumable non-BO SKY130 to GF180 transfer experiments."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from subprocess import TimeoutExpired
from time import time

import numpy as np
import torch

from experiments.collect_tx_deltas import development, domains, initial
from experiments.run_pdk_delta_transfer import PDKMeter, development_frames, development_layout, load_models
from experiments.run_serdes_seven import fingerprint, freeze, mean, rank, read
from experiments.serdes_anchor_search import AnchorSearch
from experiments.serdes_phase_measure import BOUNDED_RX, assess
from experiments.tx_pdk_three_lane import cases_for, curve, d, simulate


CONTROL = "target_only"
VARIANTS = ("aligned_energy", "aligned_joint", "graph_joint")
BUDGETS = (68, 80, 84, 96)
PANELS = {"tune": (49158, 49160), "confirm": (49159, 49161)}
TUNE_SEEDS = (201, 202, 203)
CONFIRM_SEEDS = range(241, 265)


def condition_vector(context, nominal_vdd):
    lane = context["lane0"]
    return np.array([lane["vdd"] / nominal_vdd, lane["rate_gbps"] / .4,
                     lane["capacitance_pf"] / .1, lane["resistance_ohm"] / 30,
                     context["coupling_pf"] / .05, 3 * (lane["inductance_nh"] > 0)])


class AlignedSource:
    """Local source slopes in shared log-width roles, with topology-specific nuisance axes."""
    def __init__(self, dataset, source_protocol, target, targets):
        specs = source_protocol["domains"]
        groups = {}
        for row in dataset["examples"]:
            spec = specs[row["domain"]]
            if spec["process"] == target.process or spec["topology"] == target.topology:
                raise ValueError("The aligned prior saw the target process or topology")
            groups.setdefault((row["domain"], row["condition"]), []).append(row)
        target_context = np.stack([condition_vector(asdict(case.context), target.nominal_vdd) for case in targets])
        self.groups = []
        for (domain, slot), rows in sorted(groups.items()):
            spec = specs[domain]
            src, dst = zip(*[(i, target.names.index(name)) for i, name in enumerate(spec["names"])
                             if name in target.names])
            limits = np.log(np.asarray(spec["width_min"]))
            span = np.log(np.asarray(spec["width_max"])) - limits
            a = (np.log(np.asarray([r["a"] for r in rows])) - limits) / span
            b = (np.log(np.asarray([r["b"] for r in rows])) - limits) / span
            y = np.asarray([r["delta"] for r in rows])
            context = source_protocol["cases"][domain][slot][-1]["context"]
            distance = np.sum((target_context - condition_vector(context, 1.8)) ** 2, axis=1)
            self.groups.append((a, b - a, y, src, dst, np.exp(-.5 * distance)))

    def __call__(self, anchor, points):
        outputs = np.zeros((len(points), 4, 3))
        total = np.zeros(4)
        move = points - anchor
        for a, dx, y, src, dst, match in self.groups:
            distance = np.linalg.norm(a[:, src] - anchor[list(dst)], axis=1)
            locality = 1 / (1 + (distance / .3) ** 2)
            locality /= locality.sum()
            gram = dx.T @ (locality[:, None] * dx) + .0001 * np.eye(dx.shape[1])
            beta = np.linalg.solve(gram, dx.T @ (locality[:, None] * y))
            outputs += (move[:, dst] @ beta[list(src)])[:, None, :] * match[None, :, None]
            total += match
        outputs /= np.maximum(total[None, :, None], 1e-12)
        return np.c_[outputs[:, :, 0].mean(axis=1), outputs[:, :, 1:].reshape(len(points), -1)]


def run_development(domain, meter, seed, variant, source):
    """Share the 40-call initialization and charge every eight-call promotion."""
    optimizer = AnchorSearch(seed, source, stress_slots=meter.stress_slots, proactive_center=True,
                             linear_directions=True, source_energy_only=variant == "aligned_energy")
    trace, checks = [], []
    calls = 0

    def short(design, point, *, update):
        measurement = meter.evaluate("search", design)
        trace.append(dict(design=design, point=np.asarray(point).tolist(), measurement=measurement))
        if update:
            optimizer.observe_short(trace)
        return len(measurement["packets"])

    def promote(design):
        measurement = meter.evaluate("validation", design)
        spent = len(measurement["packets"])
        row = dict(design=design, measurement=measurement, after_search=len(trace), calls=calls + spent)
        checks.append(row)
        optimizer.observe_long(trace, checks)
        return spent

    for design in initial(domain, seed):
        calls += short(design.tolist(), domain.encode(design), update=False)
    calls += promote(optimizer.validate(trace, checks))
    while calls < 96:
        remaining = 96 - calls
        if remaining == 8:
            calls += promote(optimizer.validate(trace, checks))
            continue
        point = optimizer.ask(trace, checks)
        design = domain.decode(point).tolist()
        calls += short(design, point, update=True)
        latest = trace[-1]["measurement"]
        incumbent = optimizer.best_long(checks)
        anchor = None if incumbent is None else trace[optimizer.index(trace, incumbent["design"])]["measurement"]
        improves = anchor is None or anchor["labels"] is None or latest.get("energy", np.inf) <= .995 * anchor["energy"]
        if latest["feasible"] and improves and calls + 8 <= 96:
            calls += promote(design)
    if calls != 96:
        raise RuntimeError(f"Invalid budget {calls}")
    locks = {str(budget): min((row for row in checks if row["calls"] <= budget), key=rank)
             for budget in BUDGETS}
    return dict(seed=seed, variant=variant, short=trace, long=checks, checkpoints=locks,
                decisions=optimizer.decisions, logical_target_calls=calls)


def evaluate_channel(domain, design, root, slot):
    packets, retries = [], []
    for case in cases_for(domain, root, slot, 512, stress=slot >= 8):
        try:
            packet = curve(simulate(domain, design, case), case)
        except (RuntimeError, ValueError, TimeoutExpired) as error:
            retries.append(dict(seed=case.seed, first_error=str(error)[-500:]))
            try:
                packet = curve(simulate(domain, design, case, gear=True), case)
                retries[-1]["valid"] = True
            except (RuntimeError, ValueError, TimeoutExpired) as error:
                retries[-1]["valid"] = False
                packet = dict(invalid=str(error)[-1000:], seed=case.seed, bits=case.bits)
        packets.append(packet)
    valid = all("invalid" not in packet for packet in packets)
    measured = assess(packets[:3], packets[3:], (BOUNDED_RX,))[BOUNDED_RX] if valid else None
    return dict(measurement=measured, retries=retries, physical_calls=len(packets) + len(retries))


def run_case(run_dir, phase, seed, variant, domain, model_dir, measurement_dir, workers):
    phase_dir = run_dir / phase
    path = phase_dir / "trials" / f"{seed}-{variant}.json"
    result_path = phase_dir / "results" / path.name
    if result_path.is_file():
        return read(result_path)
    stress, panel = PANELS[phase]
    root, indices = development()
    if path.is_file():
        trial = read(path)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            meter = PDKMeter(phase_dir / "dev", domain, root, indices, pool, BOUNDED_RX, stress_root=stress)
            targets = [frames[-1] for frames in meter.cases["search"]]
            source = None
            if variant == "graph_joint":
                source = load_models(model_dir, domain, targets, ("contrast",), "cpu", proactive_center=True,
                                     forbidden_roots=(root, stress, panel))[0]["contrast"]
            elif variant != CONTROL:
                meta = read(measurement_dir / "protocol.json")
                data = read(measurement_dir / "dataset.json")
                if meta["development_root"] in (root, stress, panel) or meta["response_margin"] != "center_lane":
                    raise ValueError("Source labels and target panels must be independent")
                if data["protocol_sha256"] != d.file_hash(measurement_dir / "protocol.json"):
                    raise ValueError("Source data and its measurement protocol differ")
                source = AlignedSource(data, meta, domain, targets)
            trial = run_development(domain, meter, seed, variant, source)
        d.write_json(path, trial)
    locks = trial["checkpoints"]
    designs = {fingerprint(row["design"]): row["design"] for row in locks.values() if row["measurement"]["feasible"]}

    def check(job):
        key, slot = job
        cache = phase_dir / "holdout" / f"{key}-{slot:02d}.json"
        if not cache.is_file():
            d.write_json(cache, evaluate_channel(domain, designs[key], panel, slot))
        return read(cache)

    jobs = [(key, slot) for key in designs for slot in range(16)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        scores = dict(zip(jobs, pool.map(check, jobs)))
    result = dict(seed=seed, variant=variant, checkpoints={})
    for budget, row in locks.items():
        key = fingerprint(row["design"])
        records = [scores[key, slot] for slot in range(16)] if key in designs else []
        counts = sum(bool(x["measurement"] and x["measurement"]["all_pass"]) for x in records)
        energy = mean(x["measurement"]["energy"] for x in records if x["measurement"] is not None)
        result["checkpoints"][budget] = dict(
            design=key, calls=row["calls"], channel_pass=counts, qualified=counts == 16,
            tx_pj_bit=energy, numerical_failures=sum(x["measurement"] is None for x in records),
            retries=sum(len(x["retries"]) for x in records))
    d.write_json(result_path, result)
    print(f"{phase} {seed} {variant} {result['checkpoints']['96']}", flush=True)
    return result


def paired_scores(control, transfer):
    """Estimate energy effects on joint passes and report reliability separately."""
    ref = control["checkpoints"]["96"]
    early = {}
    for trial in (control, transfer):
        early[trial["variant"]] = next((row["calls"] for row in trial["checkpoints"].values()
                                       if ref["qualified"] and row["qualified"] and
                                       row["tx_pj_bit"] <= ref["tx_pj_bit"] + 1e-9), None)
    cv, tv = control["checkpoints"], transfer["checkpoints"]
    return dict(early=early, passed={str(b): [cv[str(b)]["qualified"], tv[str(b)]["qualified"]] for b in BUDGETS},
                energy_ratio={str(b): tv[str(b)]["tx_pj_bit"] / cv[str(b)]["tx_pj_bit"]
                              for b in BUDGETS if cv[str(b)]["qualified"] and tv[str(b)]["qualified"]})


def choose_variant(results, seeds):
    rows = []
    for variant in VARIANTS:
        scores = [paired_scores(results[s, CONTROL], results[s, variant]) for s in seeds]
        qualified = sum(score["passed"]["96"][1] for score in scores)
        earlier = sum((score["early"][variant] or 97) < (score["early"][CONTROL] or 97) for score in scores)
        ratios = [score["energy_ratio"]["96"] for score in scores if "96" in score["energy_ratio"]]
        rows.append(dict(variant=variant, qualified=qualified, earlier=earlier,
                         median_energy_ratio=median(ratios) if ratios else None))
    winner = min(rows, key=lambda row: (-row["qualified"], -row["earlier"],
                                        row["median_energy_ratio"] if row["median_energy_ratio"] is not None else np.inf))
    return dict(selected=winner["variant"], tuning_seeds=list(seeds), scores=rows)


def phase_results(output, phase):
    rows = [read(path) for path in (output / phase / "results").glob("*.json")]
    return {(r["seed"], r["variant"]): r for r in rows}


def campaign(args):
    inputs = (args.models / "protocol.json", args.models / "contrast" / "weights.pt",
              args.measurements / "protocol.json", args.measurements / "dataset.json", args.gf_model)
    code = [Path(__file__), Path(__file__).with_name("serdes_anchor_search.py"),
            Path(__file__).with_name("tx_pdk_three_lane.py")]
    freeze(args.output / "protocol.json", dict(
        inputs={p.name if p != inputs[2] else "measurement/protocol.json": d.file_hash(p) for p in inputs},
        code={p.name: d.file_hash(p) for p in code}, panels={k: list(v) for k, v in PANELS.items()},
        simulator=d.file_hash(Path(d.link.simulator()[0])), budgets=list(BUDGETS), duration=args.seconds))
    clock = args.output / "clock.json"
    if not clock.is_file():
        d.write_json(clock, dict(start=time()))
    started = read(clock)["start"]
    deadline = started + args.seconds
    model = domains(args.gf_model)["gf180_split"]
    selection = args.output / "selection.json"
    completed = 0
    while time() < deadline and (args.max_trials is None or completed < args.max_trials):
        tune = phase_results(args.output, "tune")
        common = [seed for seed in TUNE_SEEDS if all((seed, arm) in tune for arm in (CONTROL, *VARIANTS))]
        if not selection.is_file() and common and (len(common) == len(TUNE_SEEDS) or time() >= started + .42 * args.seconds):
            d.write_json(selection, choose_variant(tune, common))
        if selection.is_file():
            phase, variants, seeds = "confirm", (CONTROL, read(selection)["selected"]), CONFIRM_SEEDS
        else:
            phase, variants, seeds = "tune", (CONTROL, *VARIANTS), TUNE_SEEDS
        results = phase_results(args.output, phase)
        job = next(((seed, variant) for seed in seeds for variant in variants if (seed, variant) not in results), None)
        if job is None:
            break
        run_case(args.output, phase, *job, model, args.models, args.measurements, args.workers)
        completed += 1
        report(args.output, started, deadline)


def report(output, started, deadline):
    selection_path = output / "selection.json"
    chosen = read(selection_path) if selection_path.is_file() else None
    results = phase_results(output, "confirm")
    selected = chosen["selected"] if chosen else None
    paired = {str(s): paired_scores(results[s, CONTROL], results[s, selected]) for s in CONFIRM_SEEDS
              if (s, CONTROL) in results and (s, selected) in results}
    d.write_json(output / "status.json", dict(
        started=datetime.fromtimestamp(started, timezone.utc).isoformat(),
        deadline=datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
        generated=datetime.now(timezone.utc).isoformat(), selection=chosen,
        tuning_completed=len(phase_results(output, "tune")), confirmation_completed=len(results),
        confirmation_pairs=paired))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gf-model", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=int, default=72000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-trials", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    campaign(args)
