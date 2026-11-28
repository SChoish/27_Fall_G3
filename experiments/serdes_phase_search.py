"""Budget-matched optimizers for the shared six-coordinate SerDes TX."""
import json

import numpy as np
import torch
from torch import nn

from experiments.constrained_search import ConstrainedSearch
from experiments.robust_search_ablation import new_suites
from experiments.run_d2d_archive import SOURCE, archive_records
from experiments.serdes_baselines.blind_width_policy import rank_candidates
from experiments.serdes_baselines.published_dnnopt import mlp, select_dnnopt
from experiments.serdes_baselines.published_kato import NeuralGP, select_kato
from experiments.serdes_baselines.published_scbo import select_scbo
from experiments.serdes_phase_measure import MARGIN_MIN, OVERSHOOT_MAX, d
from experiments.serdes_response_search import ENERGY_TRANSFER_ARM, EnergyTransferBO


ARMS = ("constrained_search", "scbo", "dnnopt", "kato", "mlp200",
        "random_templates", "retrieved")
TRANSFER = ARMS[3:]
INITIAL_COUNT = 8
SOURCE_SEED = 49050
N_SOURCE = 50


def labels(energy, margin, overshoot):
    return [np.log(energy), 1 - margin / MARGIN_MIN, overshoot / OVERSHOOT_MAX - 1]


def source_panel():
    records, hashes = archive_records(new_suites("d2d")[0])
    if len(records) != 115:
        raise ValueError("Expected the frozen 115-design archive")
    idx = np.random.default_rng(SOURCE_SEED).choice(len(records), N_SOURCE, replace=False)
    selected = [records[i] for i in sorted(idx)]
    if any(len(r["oracle"]["cases"]) != 4 or not r["oracle"]["valid"] for r in selected):
        raise ValueError("Every source design must have four valid measurements")
    x = np.stack([d.encode(r["x"]) for r in selected]).clip(0, 1)
    y = np.array([labels(np.mean([c["energy_pj_bit"] for c in cases]),
                         min(min(c["margins"]) for c in cases),
                         max(c["overshoot_fraction"] for c in cases))
                  for cases in (r["oracle"]["cases"] for r in selected)])
    protocol = SOURCE / "protocol.json"
    metadata = dict(indices=sorted(idx.tolist()), designs=[r["x"] for r in selected],
                    labels=y.tolist(), archive_inputs=hashes,
                    archive_protocol_sha256=d.file_hash(protocol),
                    archive_simulator_sha256=json.loads(protocol.read_text())["binary_sha256"],
                    designs_available=len(records), measurements_per_design=4)
    return x, y, metadata


class SourceModels:
    def __init__(self, x, y):
        rng = np.random.default_rng(SOURCE_SEED)
        self.gp = NeuralGP(x, y, rng, steps=95)
        self.net = mlp(rng, (x.shape[1], 64, 64, y.shape[1]), nn.SiLU)
        self.center, self.scale = y.mean(0), y.std(0).clip(.02)
        tx = torch.from_numpy(x)
        targets = torch.from_numpy((y - self.center) / self.scale)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=.006, weight_decay=.012)
        for _ in range(180):
            batch = rng.integers(len(x), size=32)
            loss = (self.net(tx[batch]) - targets[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.net.requires_grad_(False)
        ranked = np.lexsort((y[:, 0], np.maximum(y[:, 1:], 0).max(axis=1)))
        self.anchors = {
            "random_templates": x[rng.choice(len(x), 3, replace=False)],
            "retrieved": x[ranked[:3]],
        }

    def predict(self, points):
        with torch.no_grad():
            return self.center + self.scale * self.net(torch.from_numpy(points)).numpy()

    def prior(self, observed, candidates, labels, _kernel):
        old, new = self.predict(observed), self.predict(candidates)
        intercept = (labels[:INITIAL_COUNT] - old[:INITIAL_COUNT]).mean(axis=0)
        return old + intercept, new + intercept

    def local_builder(self, anchors):
        def generate(x, y, lower, upper, radius, rng):
            center = x[np.argmin(y[:, 0] + 4 * np.maximum(y[:, 1:], 0).sum(axis=1))]
            midpoint = len(radius) // 2
            donors = anchors[np.arange(len(radius) - midpoint) % len(anchors)]
            origins = np.vstack((np.broadcast_to(center, (midpoint, x.shape[1])), donors))
            candidates = rng.uniform(np.maximum(lower, origins - radius),
                                     np.minimum(upper, origins + radius))
            candidates[midpoint:midpoint + len(anchors)] = anchors
            return candidates
        return generate


class Search:
    def __init__(self, arm, seed, models, energy_source=None):
        self.arm, self.seed, self.models = arm, seed, models
        self.bo = None
        if arm == ARMS[0]:
            self.bo = ConstrainedSearch(len(d.NAMES), 2, seed)
        elif arm == ENERGY_TRANSFER_ARM:
            self.bo = EnergyTransferBO(len(d.NAMES), 2, seed, energy_source)
        self.points, self.values, self.decisions = [], [], []

    def ask(self):
        n = len(self.points)
        rng = np.random.default_rng([self.seed, n, 49110])
        x, y = np.asarray(self.points), np.asarray(self.values)
        if self.bo is not None:
            proposal, decision = self.bo.ask(), {"radius": self.bo.radius}
            if self.arm == ENERGY_TRANSFER_ARM:
                decision["source_energy_weight"] = self.bo.source_energy_weight
        elif self.arm == "scbo":
            proposal, decision = select_scbo(x, y, rng, self.decisions, initial_count=INITIAL_COUNT)
        elif self.arm == "dnnopt":
            proposal, decision = select_dnnopt(x, y, rng, self.decisions)
        elif self.arm == "kato":
            proposal, decision = select_kato(self.models.gp, x, y, rng, self.decisions,
                                             initial_count=INITIAL_COUNT)
        else:
            anchors = self.models.anchors.get(self.arm)
            local = self.models.local_builder(anchors) if anchors is not None else None
            proposal = rank_candidates(x, y, np.zeros(x.shape[1]), np.ones(x.shape[1]), rng,
                                       calibrated=self.models.prior, local_builder=local)
            decision = {}
        if not np.isfinite(proposal).all() or np.any((proposal < 0) | (proposal > 1)):
            raise ValueError(f"{self.arm} returned an invalid normalized vector")
        if self.bo is None and np.any(np.all(np.abs(x - proposal) < 1e-9, axis=1)):
            proposal = rng.uniform(0, 1, size=x.shape[1])
            decision["duplicate_fallback"] = True
        self.decisions.append(decision)
        return proposal

    def observe(self, point, value):
        self.points.append(point)
        observed = np.array(value) if value is not None else np.array([2., 10., 10.])
        self.values.append(observed)
        if self.bo is not None:
            if value is None:
                self.bo.observe(point)
            else:
                self.bo.observe(point, float(np.exp(value[0])), observed[1:])
