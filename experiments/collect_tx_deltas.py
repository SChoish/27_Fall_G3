"""Acquire paired, local, symmetric sizing changes with real ngspice measurements."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path
from subprocess import TimeoutExpired
from time import perf_counter

import numpy as np

from experiments.run_phase_sizing import pick_channels
from experiments.run_phase_feedback import d
from experiments.tx_pdk_three_lane import PROCESSES, SKY_MODEL, TOPOLOGIES, TXDomain, cases_for, packet


ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "implementation_results/20261125_phase_feedback/dev_model.json"
SOURCE_DOMAINS = ("sky130_base", "sky130_deeper", "gf180_base", "gf180_split")
SOURCE_SEED = 46110
LOG_STEP = .06


def domains(gf_model):
    return {f"{process}_{topology}": TXDomain(process, topology, SKY_MODEL if process == "sky130" else gf_model)
            for process in PROCESSES for topology in TOPOLOGIES}


def development():
    dev = json.loads(DEV.read_text())
    return dev["dev_seed"], pick_channels(dev["bank"])


def initial(domain, seed):
    rng = np.random.default_rng(seed)
    stronger = [1.8, 7.5, 3.5, 2.2, 2.8, 3.]
    economy = [.85, 3.2, 1.5, 2., 1.6, 7.]
    if domain.topology != "base":
        stronger.append(5.5)
        economy.append(3.)
    return [domain.reference(), domain.reference(True), np.asarray(stronger), np.asarray(economy),
            *(domain.decode(v) for v in rng.uniform(size=(4, len(domain.names))))]


def design_id(design):
    return hashlib.sha256(np.asarray(design, dtype="<f8").tobytes()).hexdigest()


def proposal_directions(dimension, rng):
    basis = np.eye(dimension)
    union = [a + sign * b for i, a in enumerate(basis) for b in basis[i + 1:] for sign in (-1, 1)]
    return (basis[rng.permutation(dimension)], np.asarray(union)[rng.permutation(len(union))])


def collection_plan(domain, seed):
    centers = initial(domain, seed)
    used = set(map(design_id, centers))
    ratio = np.log(domain.high / domain.low)
    plan = []
    for anchor, design in enumerate(centers):
        rng = np.random.default_rng([seed, anchor, 96])
        center = domain.encode(design)
        paired = []
        for pool in proposal_directions(len(domain.names), rng):
            accepted = 0
            for vec in pool:
                delta = vec * LOG_STEP / ratio
                active = np.abs(delta) > 0
                allowed = np.minimum(center[active], 1 - center[active]) / np.abs(delta[active])
                shrink = min(1., allowed.min())
                if shrink < .2:
                    continue
                new = [domain.decode(np.clip(center + sign * shrink * delta, 0., 1.)) for sign in (-1, 1)]
                keys = {design_id(x) for x in new}
                if len(keys) != 2 or used & keys:
                    continue
                used.update(keys)
                paired.append(dict(direction=vec.tolist(), log_step=float(LOG_STEP * shrink),
                                   negative=new[0].tolist(), positive=new[1].tolist()))
                accepted += 1
                if accepted == 2:
                    break
        if len(paired) != 4:
            raise ValueError(f"Fewer than four valid central perturbations for {domain.name} anchor {anchor}")
        plan.append(dict(anchor=anchor, center=design.tolist(), directions=paired))
    return plan


def freeze(path, value):
    if path.exists() and json.loads(path.read_text()) != value:
        raise ValueError(f"Source measurement protocol changed: {path}")
    d.write_json(path, value)


def measure(out, domain, design, cases, pool):
    fingerprint = design_id(design)
    path = out / "measurements" / domain.name / f"{fingerprint}.json"
    if path.exists():
        value = json.loads(path.read_text())
        if value["design"] != list(design):
            raise ValueError(f"Design key mismatch: {path}")
        return value
    begin = perf_counter()
    def evaluate(frames):
        try:
            return packet(domain, design, frames)
        except (RuntimeError, ValueError, TimeoutExpired) as error:
            return dict(payload_seed=frames[-1].seed, invalid=str(error)[-1600:])
    result = list(pool.map(evaluate, cases))
    data = dict(design=list(design), packets=result, transient_count=len(result), seconds=perf_counter() - begin)
    d.write_json(path, data)
    return data


def outputs(case):
    return [float(np.log(case["energy"])), (case["margin"] - .08) / .08, (.20 - case["overshoot"]) / .20]


def acquire(args):
    configured = domains(args.gf_model)
    root, indices = development()
    plans = {name: collection_plan(configured[name], SOURCE_SEED) for name in SOURCE_DOMAINS}
    all_cases = {}
    for name, domain in configured.items():
        suites = [cases_for(domain, root, i, 64) for i in indices]
        all_cases[name] = [(*cases[:3], cases[3]) for cases in suites]
    bin_path, _ = d.link.simulator()
    provenance = {name: dict(process=domain.process, topology=domain.topology,
                             width_min=domain.low.tolist(), width_max=domain.high.tolist(),
                             names=list(domain.names), coarse_latency_ui=domain.coarse_latency_ui,
                             model_sha256=d.file_hash(domain.model))
                  for name, domain in configured.items()}
    contract = dict(domains=provenance, source_domains=list(SOURCE_DOMAINS), seed=SOURCE_SEED,
                    source_log_step=LOG_STEP, development_root=root, channels=indices,
                    cases={name: [[asdict(case) for case in frames] for frames in bank]
                           for name, bank in all_cases.items()},
                    simulator_sha256=d.file_hash(bin_path), code_sha256={
                        f: d.file_hash(ROOT / f) for f in ("experiments/collect_tx_deltas.py",
                                                          "experiments/tx_pdk_three_lane.py",
                                                          "experiments/serdes_phase_measure.py")},
                    plans=plans)
    out = args.output
    freeze(out / "protocol.json", contract)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        ports = {}
        for name, domain in configured.items():
            ports[name] = []
            for high in (False, True):
                measured = measure(out, domain, domain.reference(high).tolist(), all_cases[name], pool)
                packets = measured["packets"]
                good = [p for p in packets if "invalid" not in p]
                ports[name].append(dict(high_drive=high, measurement=design_id(measured["design"]),
                                        passes=sum(p["all_pass"] for p in good), valid=len(good),
                                        worst_margin=min((p["margin"] for p in good), default=None)))
                print(f"{name} {'high' if high else 'nominal'} passes={ports[name][-1]['passes']}/4", flush=True)
        d.write_json(out / "ports.json", ports)
        if args.ports_only:
            return
        examples = []
        accounting = {}
        for name, plan in plans.items():
            updated = set()
            domain = configured[name]
            for anchor in plan:
                center = measure(out, domain, anchor["center"], all_cases[name], pool)
                updated.add(design_id(center["design"]))
                for move in anchor["directions"]:
                    for side in ("negative", "positive"):
                        end = measure(out, domain, move[side], all_cases[name], pool)
                        updated.add(design_id(end["design"]))
                        for k, (base, dest) in enumerate(zip(center["packets"], end["packets"])):
                            if "invalid" in base or "invalid" in dest:
                                continue
                            a, b = outputs(base), outputs(dest)
                            examples.append(dict(domain=name, anchor=anchor["anchor"], condition=k,
                                                 a=center["design"], b=end["design"], base=a, end=b,
                                                 delta=(np.asarray(b) - a).tolist(),
                                                 a_pass=base["all_pass"], b_pass=dest["all_pass"],
                                                 errors=[base["errors"], dest["errors"]]))
                print(f"{name} anchor {anchor['anchor']} complete", flush=True)
            accounting[name] = len(updated) * 4
    d.write_json(out / "dataset.json", dict(examples=examples, physical_source_measurements=accounting,
                                           port_checks_additional=4 * 2 * (len(configured) - len(plans)),
                                           protocol_sha256=d.file_hash(out / "protocol.json")))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gf-model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--ports-only", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        acquire(args)


if __name__ == "__main__":
    main()
