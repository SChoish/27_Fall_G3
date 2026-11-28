"""Paired 96-transient TX sizing on the 108-MOS SerDes with fixed RX calibration."""
import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
from threading import Lock

import numpy as np
import scipy
import torch

from experiments.run_phase_sizing import init, pick_channels
from experiments.run_three_lane import HIGH_DRIVE
from experiments.serdes_phase_measure import (
    LANES, MARGIN_MIN, OVERSHOOT_MAX, PRIMARY_RX, PROBE_BITS, RX_POLICIES,
    development_cases, development_packet, holdout_episode, d,
)
from experiments.serdes_phase_search import (
    ARMS, INITIAL_COUNT, TRANSFER, Search, SourceModels, labels, source_panel,
)


ROOT = Path(__file__).resolve().parents[1]
DEV_MODEL = ROOT / "implementation_results/20261125_phase_feedback/dev_model.json"
SEARCH_STEPS = 18
SHORTLIST = 3
SEEDS = (21, 22, 23)
HOLDOUT_SEED = 49108
HOLDOUT_CHANNELS = 16
SOURCE_CALLS = {name: 200 if name in TRANSFER else 0 for name in ARMS}
SEARCH_BUDGET = 72
CHECK_BUDGET = 24


def read(path):
    return json.loads(path.read_text())


def freeze(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f"Incompatible experiment record: {path}")
    d.write_json(path, value)


def fingerprint(design):
    return hashlib.sha256(np.asarray(design, dtype="<f8").tobytes()).hexdigest()


def mean(values):
    values = list(values)
    return float(np.mean(values)) if values else None


class Development:
    def __init__(self, folder, root, channels, executor):
        self.folder, self.executor = folder, executor
        self.cases = {
            stage: [frame for index in channels
                    for frame in development_cases(root, index, stage)]
            for stage in ("search", "validation")
        }
        self.futures, self.lock = {}, Lock()
        self.new_calls = 0

    def packet(self, stage, design_id, design, index, cases):
        path = self.folder / stage / f"{design_id}-{index}.json"
        if path.exists():
            result = read(path)
            if result["design"] != design or result["payload_seed"] != cases[-1].seed:
                raise ValueError(f"Invalid cached measurement: {path}")
            return result
        try:
            stats = development_packet(design, cases)
        except ValueError as error:
            if str(error) != "Invalid transmitter waveform":
                raise
            stats = {"invalid": str(error), "payload_seed": cases[-1].seed}
        result = dict(stats, design=design)
        d.write_json(path, result)
        with self.lock:
            self.new_calls += 1
        return result

    def evaluate(self, stage, design):
        design_id = fingerprint(design)
        key = stage, design_id
        with self.lock:
            owner = key not in self.futures
            receipt = self.futures.setdefault(key, Future())
        if not owner:
            return receipt.result()
        try:
            jobs = [self.executor.submit(self.packet, stage, design_id, design, i, cases)
                    for i, cases in enumerate(self.cases[stage])]
            packets = [job.result() for job in jobs]
            invalid = any("invalid" in p for p in packets)
            if invalid:
                result = dict(labels=None, feasible=False, packets=packets)
            else:
                energy = mean(p["energy"] for p in packets)
                margin, overshoot = min(p["margin"] for p in packets), max(p["overshoot"] for p in packets)
                target = labels(energy, margin, overshoot)
                feasible = all(p["all_pass"] for p in packets)
                if feasible != bool(max(target[1:]) <= 0):
                    raise ValueError("Packet pass and physical constraints disagree")
                result = dict(labels=target, energy=energy, feasible=feasible, packets=packets)
            receipt.set_result(result)
            return result
        except BaseException as error:
            receipt.set_exception(error)
            raise


def rank(row):
    target = row["measurement"]["labels"]
    return (max(0., max(target[1:])), target[0]) if target is not None else (np.inf, np.inf)


def slack_rank(row):
    target = row["measurement"]["labels"]
    return max(target[1:]) if target is not None else np.inf


def run_arm(folder, seed, arm, meter, models):
    path = folder / f"{seed}-{arm}.json"
    if path.exists():
        return read(path)
    start = init(seed)
    if len(start) != INITIAL_COUNT:
        raise ValueError("Unexpected common initial design count")
    optimizer = Search(arm, seed, models)
    trace = []
    for step in range(SEARCH_STEPS):
        if step < INITIAL_COUNT:
            design = start[step].tolist()
            point = np.clip(d.encode(design), 0, 1)
        else:
            point = optimizer.ask()
            design = d.decode(point).tolist()
        measured = meter.evaluate("search", design)
        optimizer.observe(point, measured["labels"])
        trace.append(dict(design=design, point=point.tolist(), measurement=measured))

    ordered = sorted(trace, key=rank)
    slack = min(trace, key=slack_rank)
    shortlist = list(dict.fromkeys(tuple(row["design"]) for row in [*ordered[:2], slack, *ordered]))
    shortlist = [list(vec) for vec in shortlist[:SHORTLIST]]
    checks = [dict(design=x, measurement=meter.evaluate("validation", x)) for x in shortlist]
    selected = min(checks, key=rank)
    accounting = dict(search=sum(len(r["measurement"]["packets"]) for r in trace),
                      validation=sum(len(r["measurement"]["packets"]) for r in checks))
    if accounting != {"search": SEARCH_BUDGET, "validation": CHECK_BUDGET}:
        raise ValueError(f"Budget differs for {seed} {arm}: {accounting}")
    result = dict(seed=seed, arm=arm, trace=trace, validation=checks, selected=selected,
                  decisions=optimizer.decisions, target_calls=accounting, source_calls=SOURCE_CALLS[arm])
    d.write_json(path, result)
    print(f"{seed} {arm} locked dev_pass={selected['measurement']['feasible']} "
          f"energy={selected['measurement'].get('energy')}", flush=True)
    return result


def evaluate_holdout(designs, out, workers):
    def evaluate(job):
        key, index = job
        path = out / f"{index:03d}-{key}.json"
        if path.exists():
            return read(path)
        row = dict(design=key, **holdout_episode(designs[key], HOLDOUT_SEED, index))
        d.write_json(path, row)
        return row

    jobs = [(key, i) for i in range(HOLDOUT_CHANNELS) for key in designs]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(evaluate, jobs))
    return rows


def summarize(locks, episodes):
    by_design = {}
    for key in locks["designs"]:
        rows = [r for r in episodes if r["design"] == key]
        if sorted(r["channel"] for r in rows) != list(range(HOLDOUT_CHANNELS)):
            raise ValueError("Incomplete independent panel")
        grouped = {}
        for name in RX_POLICIES:
            stats = [r["methods"][name] for r in rows]
            passed = [s["all_pass"] for s in stats]
            group = dict(passed=sum(passed), rc_pass=sum(passed[::2]), rlc_pass=sum(passed[1::2]),
                         all_pass=all(passed), tx_pj_bit=mean(s["energy"] for s in stats),
                         passed_channel_tx_pj_bit=mean(s["energy"] for s in stats if s["all_pass"]),
                         training_bits_per_lane=stats[0]["training_bits_per_lane"],
                         training_tx_pj_link=mean(s["training_tx_pj_link"] for s in stats))
            grouped[name] = group
        if len({v["tx_pj_bit"] for v in grouped.values()}) != 1:
            raise ValueError("Passive RX policy altered TX payload energy")
        by_design[key] = grouped

    per_seed = [dict(seed=item["seed"], arm=item["arm"], design=item["design"],
                     development_pass=item["development_pass"],
                     **by_design[item["design"]][PRIMARY_RX]) for item in locks["runs"]]
    methods = {}
    for arm in ARMS:
        subset = [row for row in per_seed if row["arm"] == arm]
        qualified = [r for r in subset if r["development_pass"] and r["all_pass"]]
        methods[arm] = dict(seeds=len(subset), development_pass_seeds=sum(r["development_pass"] for r in subset),
                            holdout_all_pass_seeds=sum(r["all_pass"] for r in subset),
                            qualified_seeds=len(qualified), channel_pass=sum(r["passed"] for r in subset),
                            qualified_tx_pj_bit=mean(r["tx_pj_bit"] for r in qualified),
                            all_design_tx_pj_bit=mean(r["tx_pj_bit"] for r in subset),
                            target_calls_per_seed=SEARCH_BUDGET + CHECK_BUDGET,
                            source_measurements=SOURCE_CALLS[arm])
    return dict(methods=methods, per_seed=per_seed, by_design=by_design, baseline=by_design[locks["baseline"]])


def execute(args):
    torch.set_num_threads(1)
    binary, env = d.link.simulator()
    x_source, y_source, source = source_panel()
    dev = read(DEV_MODEL)
    channels = pick_channels(dev["bank"])
    if len(set(channels)) != 4 or dev["dev_seed"] == HOLDOUT_SEED:
        raise ValueError("Expected four separate development channels and a fresh holdout seed")
    dependencies = [
        *sorted((ROOT / "experiments").glob("serdes*.py")),
        *sorted((ROOT / "experiments/serdes_baselines").glob("*.py")),
        Path(__file__), DEV_MODEL, Path(d.__file__),
        *(ROOT / "experiments" / name for name in (
            "constrained_search.py", "d2d_three_lane.py", "run_phase_feedback.py",
            "analyze_phase_feedback.py", "run_phase_sizing.py", "run_three_lane.py",
            "run_d2d_archive.py", "robust_search_ablation.py")),
        *(d.LINK_ROOT / name for name in ("link.py", "coupled_link.py", "assets/45nm_bulk.txt")),
    ]
    proto = dict(
        arms=list(ARMS), seeds=list(SEEDS), source=source, source_measurements=SOURCE_CALLS,
        dev=dict(seed=dev["dev_seed"], channels=channels, initial_points=INITIAL_COUNT,
                 search_designs=SEARCH_STEPS, validation_designs=SHORTLIST,
                 search_calls=SEARCH_BUDGET, validation_calls=CHECK_BUDGET,
                 search_payload_bits=64, validation_payload_bits=128, probes_per_transient=3),
        holdout=dict(seed=HOLDOUT_SEED, channels=HOLDOUT_CHANNELS, payload_bits=512,
                     payload_packets=4, physical_calls_per_episode=7),
        primary_rx=PRIMARY_RX, rx_policies=list(RX_POLICIES), probe_bits=PROBE_BITS,
        lanes=LANES, devices=108, variables=list(d.NAMES),
        limits=dict(aperture_margin=MARGIN_MIN, errors=0, overshoot=OVERSHOOT_MAX),
        simulator=dict(sha256=d.file_hash(binary),
                       version=subprocess.check_output([binary, "--version"], env=env, text=True).strip()),
        versions=dict(numpy=np.__version__, scipy=scipy.__version__, torch=torch.__version__),
        code={str(p.relative_to(ROOT)): d.file_hash(p) for p in dependencies},
    )
    out = args.output
    freeze(out / "protocol.json", proto)
    models = SourceModels(x_source, y_source)
    jobs = [(seed, arm) for seed in SEEDS for arm in ARMS]
    with ThreadPoolExecutor(max_workers=args.workers) as spice:
        dev_meter = Development(out / "dev", dev["dev_seed"], channels, spice)
        with ThreadPoolExecutor(max_workers=len(jobs)) as search:
            runs = list(search.map(lambda job: run_arm(out / "runs", *job, dev_meter, models), jobs))
    for seed in SEEDS:
        for run in (r for r in runs if r["seed"] == seed):
            if [r["design"] for r in run["trace"][:INITIAL_COUNT]] != [x.tolist() for x in init(seed)]:
                raise ValueError("Common initial points differ across methods")
    designs = {}
    selections = []
    for row in runs:
        chosen = row["selected"]
        key = fingerprint(chosen["design"])
        designs[key] = chosen["design"]
        selections.append(dict(seed=row["seed"], arm=row["arm"], design=key,
                               development_pass=chosen["measurement"]["feasible"]))
    baseline = fingerprint(HIGH_DRIVE)
    designs[baseline] = HIGH_DRIVE
    locks = dict(designs=designs, runs=selections, baseline=baseline, protocol_sha256=d.file_hash(out / "protocol.json"))
    freeze(out / "locked.json", locks)
    print(f"Locked {len(runs)} trajectories and the high-drive reference on {len(designs)} distinct designs.", flush=True)
    if args.development_only:
        return
    episodes = evaluate_holdout(designs, out / "holdout", args.workers)
    summary = summarize(locks, episodes)
    unique_dev_calls = sum(len(list((out / "dev" / stage).glob("*.json")))
                           for stage in ("search", "validation"))
    summary.update(locked_sha256=d.file_hash(out / "locked.json"),
                   physical_development_transients=unique_dev_calls,
                   logical_development_transients=len(runs) * (SEARCH_BUDGET + CHECK_BUDGET),
                   physical_holdout_transients=len(episodes) * 7,
                   source_archive_transients=200, holdout_channels=HOLDOUT_CHANNELS,
                   selection_policy=PRIMARY_RX, holdout_rows=episodes)
    d.write_json(out / "summary.json", summary)
    print(json.dumps(summary["methods"], indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args)


if __name__ == "__main__":
    main()
