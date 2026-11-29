"""Train and evaluate local circuit-change predictors from real paired measurements."""
import argparse
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.collect_tx_deltas import center_frames, domains
from experiments.run_phase_feedback import d
from experiments.tx_delta_graph import SharedDelta, batch_graphs, circuit_graph
from experiments.tx_pdk_three_lane import cases_for


MODES = ("regression", "contrast", "shuffled", "set_mlp")
NEUTRAL = np.array([np.log(1.005), .002 / .08])


def orient(examples):
    flipped = [dict(row, a=row["b"], b=row["a"], base=row["end"], end=row["base"],
                    delta=(-np.array(row["delta"])).tolist(), a_pass=row["b_pass"], b_pass=row["a_pass"],
                    **({"errors": row["errors"][::-1]} if "errors" in row else {}))
               for row in examples]
    return [*examples, *flipped]


def eligible_neighbors(rows, scale, shuffled, rng):
    y = np.array([r["delta"] for r in rows])
    signs = np.sign(y[:, :2]).astype(int)
    signs[np.abs(y[:, :2]) < NEUTRAL] = 0
    process = np.array([r["domain"] for r in rows])
    condition = np.array([r["condition"] for r in rows])
    endpoints = [frozenset((tuple(r["a"]), tuple(r["b"]))) for r in rows]
    result = []
    for i in range(len(rows)):
        mask = (process != process[i]) & (condition == condition[i])
        indices = np.flatnonzero(mask)
        valid = np.array([j for j in indices if not endpoints[j] & endpoints[i]], dtype=int)
        if not len(valid) or 0 in signs[i]:
            result.append(())
            continue
        similar = valid[(signs[valid] == signs[i]).all(axis=1)]
        opposite = valid[signs[valid, 1] == -signs[i, 1]]
        if not len(similar) or not len(opposite):
            result.append(())
            continue
        distance = np.sum(((y[similar] - y[i]) / scale) ** 2, axis=1)
        positive = int(similar[np.argmin(distance)])
        if shuffled:
            choices = np.setdiff1d(valid, opposite)
            positive = int(rng.choice(choices))
        negatives = rng.choice(opposite, size=min(2, len(opposite)), replace=False)
        result.append((positive, *negatives.tolist()))
    return result


class GraphExamples:
    def __init__(self, measurement, protocol, configured):
        self.measurement = measurement
        self.cases = {}
        self.graphs = {}
        for name in {r["domain"] for r in measurement}:
            domain = configured[name]
            if d.file_hash(domain.model) != protocol["domains"][name]["model_sha256"]:
                raise ValueError(f"Netlist device model changed for {name}")
            root, slots = protocol["development_root"], protocol["channels"]
            if protocol.get("response_margin") == "center_lane":
                self.cases[name] = [frames[-1] for frames in center_frames(domain, root, slots)]
            else:
                self.cases[name] = [cases_for(domain, root, i, 64)[3] for i in slots]
        for row in measurement:
            name, condition = row["domain"], row["condition"]
            for side in ("a", "b"):
                design = tuple(row[side])
                key = name, condition, design
                if key not in self.graphs:
                    self.graphs[key] = circuit_graph(configured[name], design, self.cases[name][condition])

    def batches(self, indices, device):
        selected = [self.measurement[i] for i in indices]
        return [
            batch_graphs([self.graphs[r["domain"], r["condition"], tuple(r[side])] for r in selected], device)
            for side in ("a", "b")
        ]


def validation_metrics(rows, predictions, scale):
    actual = np.array([r["delta"] for r in rows])
    base = np.array([r["base"] for r in rows])
    target_pass = np.array([r["b_pass"] for r in rows], dtype=bool)
    forecasts = base + predictions
    predicted_pass = (forecasts[:, 1:] >= 0).all(axis=1)
    error = (predictions - actual) / scale
    failing = int((~target_pass).sum())
    miss = int((predicted_pass & ~target_pass).sum())
    subsets = defaultdict(list)
    for i, row in enumerate(rows):
        subsets[row["domain"], row["anchor"], row["condition"]].append(i)
    chosen = []
    for group in subsets.values():
        g = np.array(group)
        violation = np.maximum(0., -forecasts[g, 1:].min(axis=1))
        chosen.append(g[np.lexsort((forecasts[g, 0], violation))[0]])
    negative = actual[:, 1] < -NEUTRAL[1]
    return dict(
        false_pass=miss, failed_examples=failing, false_pass_rate=float(miss / max(failing, 1)),
        mse=float(np.mean(error ** 2)), top_pick_pass_rate=float(target_pass[chosen].mean()),
        margin_drop_mae_vvdd=float(np.mean(np.abs(predictions[negative, 1] - actual[negative, 1])) * .08)
        if negative.any() else None,
        examples=len(rows), ranked_groups=len(subsets),
    )


@torch.no_grad()
def evaluate(model, examples, device, scale):
    model.eval()
    predicted = []
    for start in range(0, len(examples.measurement), 64):
        batch = range(start, min(start + 64, len(examples.measurement)))
        a, b = examples.batches(batch, device)
        predicted.append(model.difference(a, b)[0].cpu().numpy())
    return validation_metrics(examples.measurement, np.concatenate(predicted), scale)


def contrast_loss(reps, selected, pos):
    losses = []
    for anchor, others in selected:
        logits = reps[pos[anchor]] @ reps[[pos[j] for j in others]].T / .2
        losses.append(-F.log_softmax(logits, dim=0)[0])
    return torch.stack(losses).mean() if losses else reps.sum() * 0


def train(train_set, validation, args, mode, folder):
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = SharedDelta(use_edges=mode != "set_mlp").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    y = np.array([r["delta"] for r in train_set.measurement], dtype=np.float32)
    scale = np.maximum(np.std(y, axis=0), 1e-4)
    dy = torch.from_numpy(y).to(device)
    sy = torch.from_numpy(scale).to(device)
    use_contrast = mode in ("contrast", "shuffled")
    neighbors = eligible_neighbors(train_set.measurement, scale, mode == "shuffled", rng) if use_contrast else []
    best, epochs = None, []
    folder.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = rng.permutation(len(y))
        for start in range(0, len(y), 64):
            batch = permutation[start:start + 64].tolist()
            selected = [(i, neighbors[i]) for i in batch if neighbors[i]] if use_contrast else []
            merged = list(dict.fromkeys([*batch, *(j for _, group in selected for j in group)]))
            pos = {value: i for i, value in enumerate(merged)}
            a, b = train_set.batches(merged, device)
            delta, reps = model.difference(a, b)
            loss = F.huber_loss(delta[:len(batch)] / sy, dy[batch] / sy)
            if selected:
                loss = loss + .1 * contrast_loss(reps, selected, pos)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 10 == 0 or epoch == args.epochs:
            score = evaluate(model, validation, device, scale)
            epochs.append(dict(epoch=epoch, **score))
            rank = score["false_pass_rate"], score["mse"]
            if best is None or rank < best:
                best = rank
                temporary = folder / "weights.tmp"
                torch.save(dict(state=model.state_dict(), mode=mode, epoch=epoch,
                                scale=scale.tolist(), validation=score), temporary)
                temporary.replace(folder / "weights.pt")
            d.write_json(folder / "validation.json", epochs)
            print(f"{mode} epoch {epoch} false-pass={score['false_pass_rate']:.4f} "
                  f"delta-mse={score['mse']:.4f}", flush=True)
    return {"positive_neighbors": sum(bool(p) for p in neighbors), "epochs": args.epochs}


def prepare(dataset, protocol, args):
    included = set(args.train_domains or protocol["source_domains"])
    if not included <= set(protocol["source_domains"]):
        raise ValueError("Selected training domains are outside the measured source bank")
    if args.holdout_domain:
        if args.holdout_domain not in protocol["source_domains"]:
            raise ValueError("Unknown source validation domain")
        included.discard(args.holdout_domain)
        train_rows = [r for r in dataset if r["domain"] in included]
        val_rows = [r for r in dataset if r["domain"] == args.holdout_domain]
    else:
        # For a simultaneous new-PDK/new-topology target, choose checkpoints using
        # entire source-anchor groups. No labels from a held-out process enter selection.
        train_rows = [r for r in dataset if r["domain"] in included and r["anchor"] not in (2, 6)]
        val_rows = [r for r in dataset if r["domain"] in included and r["anchor"] in (2, 6)]
    if not train_rows or not val_rows:
        raise ValueError("Empty source training or validation split")
    if any(r["domain"] == args.forbid_domain for r in train_rows + val_rows):
        raise ValueError("Independent target labels entered source fitting")
    return train_rows, val_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("--gf-model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-domains", nargs="+")
    p.add_argument("--holdout-domain")
    p.add_argument("--forbid-domain")
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES[:3])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=46111)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    protocol_path, dataset_path = args.dataset / "protocol.json", args.dataset / "dataset.json"
    protocol, data = [json.loads(f.read_text()) for f in (protocol_path, dataset_path)]
    if data["protocol_sha256"] != d.file_hash(protocol_path):
        raise ValueError("Measurements and planning protocol disagree")
    if args.epochs < 1:
        p.error("epochs must be positive")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    configured = domains(args.gf_model)
    training, validation = prepare(data["examples"], protocol, args)
    source_train, source_dev = [sorted(set(r["domain"] for r in g)) for g in (training, validation)]
    code = (Path(__file__), Path(__file__).with_name("tx_delta_graph.py"),
            Path(__file__).with_name("tx_pdk_three_lane.py"))
    meta = dict(seed=args.seed, data_sha256=d.file_hash(dataset_path), train_domains=source_train,
                validation_domains=source_dev, domain_holdout=args.holdout_domain, forbid=args.forbid_domain,
                source_transients=sum(data["physical_source_measurements"][name]
                                      for name in set(source_train + source_dev)),
                torch=torch.__version__, device=args.device, epochs=args.epochs, modes=args.modes,
                training_pairs=len(training), validation_pairs=len(validation),
                code_sha256={f.name: d.file_hash(f) for f in code})
    if protocol.get("response_margin") == "center_lane":
        meta.update(response_margin="center_lane", response_root=protocol["development_root"],
                    measurement_protocol_sha256=d.file_hash(protocol_path))
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = args.output / "protocol.json"
        if manifest.exists() and json.loads(manifest.read_text()) != meta:
            raise ValueError("Existing fit differs from the source data, architecture or protocol")
        d.write_json(manifest, meta)
        training = GraphExamples(orient(training), protocol, configured)
        validation = GraphExamples(validation, protocol, configured)
        results = {}
        for mode in args.modes:
            folder = args.output / mode
            done = folder / "complete.json"
            if done.exists():
                result = json.loads(done.read_text())
                for name, expected in result["files"].items():
                    if d.file_hash(folder / name) != expected:
                        raise ValueError(f"Completed fit changed: {folder / name}")
            else:
                result = train(training, validation, args, mode, folder)
                result["files"] = {name: d.file_hash(folder / name) for name in ("weights.pt", "validation.json")}
                d.write_json(done, result)
            results[mode] = result
        d.write_json(args.output / "summary.json", results)


if __name__ == "__main__":
    main()
