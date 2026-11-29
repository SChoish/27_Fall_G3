"""Local measured-response search with transferable sizing directions."""

import numpy as np
from scipy.spatial.distance import cdist

from experiments.serdes_response_search import responses


ARMS = ("direction_search", "direction_transfer")
BRACKET_ARMS = ("bracket_search", "bracket_transfer")


def unit_directions(vectors):
    length = np.abs(vectors).max(axis=1)
    return np.divide(vectors, length[:, None], out=np.zeros_like(vectors),
                     where=length[:, None] > 1e-10)


class SourceDirections:
    """Retrieve local energy-decreasing displacements from measured source pairs."""

    def __init__(self, source_roles, target_roles, points, log_energy):
        source_roles, target_roles = tuple(source_roles), tuple(target_roles)
        shared = [role for role in target_roles if role in source_roles]
        if not shared or len(set(source_roles)) != len(source_roles) or len(set(target_roles)) != len(target_roles):
            raise ValueError("Expected unique sizing roles with at least one shared role")
        self.target_columns = [target_roles.index(role) for role in shared]
        self.dimension = len(target_roles)
        energy = np.asarray(log_energy)
        source_points = np.asarray(points, dtype=float)
        points = source_points[:, [source_roles.index(role) for role in shared]]
        if energy.shape != (len(points),) or not np.isfinite(energy).all() or not np.isfinite(points).all():
            raise ValueError("Expected one finite log energy per source sizing")
        start, end = np.nonzero(energy[:, None] - energy[None, :] > .001)
        delta = points[end] - points[start]
        distance = np.linalg.norm(delta, axis=1)
        nearby = (distance > 1e-5) & (distance <= .65)
        unmatched = [i for i, role in enumerate(source_roles) if role not in shared]
        if unmatched:
            other_change = source_points[end][:, unmatched] - source_points[start][:, unmatched]
            nearby &= (np.abs(other_change) <= .05).all(axis=1)
        self.origins = points[start[nearby]]
        self.directions = unit_directions(delta[nearby])
        self.gain = (energy[start[nearby]] - energy[end[nearby]]) / distance[nearby]

    def propose(self, anchor, count=8):
        distance = np.linalg.norm(self.origins - anchor[self.target_columns], axis=1)
        supported = np.flatnonzero(distance <= .65)
        rank = self.gain[supported] / (1 + (distance[supported] / .25) ** 2)
        ordered = supported[np.argsort(-rank, kind="stable")]
        vectors = self.directions[ordered]
        # Collinear source pairs should not take multiple proposal slots.
        _, indices = np.unique(vectors.round(8), axis=0, return_index=True)
        selected = vectors[np.sort(indices)[:count]]
        result = np.zeros((len(selected), self.dimension))
        result[:, self.target_columns] = selected
        return result


def local_gradient(points, outputs, index):
    dx, dy = points - points[index], outputs - outputs[index]
    weight = (1 + (np.linalg.norm(dx, axis=1) / .35) ** 2) ** -2
    lhs = dx.T @ (weight[:, None] * dx) + .025 * np.eye(points.shape[1])
    return np.linalg.solve(lhs, dx.T @ (weight[:, None] * dy))


def bounded_steps(anchor, directions, slopes, quality, radius):
    """First box or linearized constraint boundary along each ray."""
    box = np.full(directions.shape, np.inf)
    np.divide(np.where(directions > 0, 1 - anchor, anchor), np.abs(directions),
              out=box, where=np.abs(directions) > 1e-10)
    if quality.max() <= 0:
        # Keep a small reserve where possible. A scarce reserve may not decrease.
        limit = np.maximum(quality, -.05)
    else:
        # Permit moves along a violated boundary during feasibility recovery.
        limit = np.maximum(quality, 0)
    edge = np.full(slopes.shape, np.inf)
    np.divide(limit - quality, slopes, out=edge, where=slopes > 1e-10)
    geometric = np.minimum(radius, box.min(axis=1))
    return np.minimum(geometric, .90 * edge.min(axis=1)), geometric


def estimated_long_rows(trace, checks):
    valid = [row for row in trace if row["measurement"]["labels"] is not None]
    if not valid:
        return valid, np.empty((0, 0)), np.empty((0, 0))
    short = np.array([responses(row["measurement"], 1) for row in valid])
    indices = {tuple(row["design"]): i for i, row in enumerate(valid)}
    measured = {indices[tuple(check["design"])]: responses(check["measurement"], 2)
                for check in checks if check["measurement"]["labels"] is not None
                and tuple(check["design"]) in indices}
    corrected = short.copy()
    if measured:
        delta = np.stack([value - short[i] for i, value in measured.items()])
        shift = delta.sum(axis=0) / (len(delta) + 1)
        shift[1:] = np.maximum(shift[1:], 0)
        corrected += shift
        for i, value in measured.items():
            corrected[i] = value
    # A simulator-invalid long check may not serve as the predicted feasible anchor.
    for check in checks:
        i = indices.get(tuple(check["design"]))
        if i is not None and check["measurement"]["labels"] is None:
            corrected[i, 1:] = np.inf
    return valid, short, corrected


def quality_rank(y):
    return np.maximum(0, y[:, 1:].max(axis=1))


class DirectionSearch:
    def __init__(self, seed, source=None):
        self.seed, self.source = seed, source
        self.decisions = []
        self.radius = .20
        self.source_wins = 0
        self.source_visits = 0

    def observe(self, trace):
        previous = self.decisions[-1]
        if "anchor_step" not in previous:
            return
        old, new = (trace[i]["measurement"]["labels"] for i in (previous["anchor_step"] - 1, -1))
        gain = False
        if new is not None:
            old_violation, new_violation = (max(0., max(y[1:])) for y in (old, new))
            gain = (new_violation < old_violation - .01
                    or (old_violation == new_violation == 0 and new[0] < old[0] - .002))
        previous["measured_improvement"] = bool(gain)
        self.radius = float(np.clip(self.radius * (1.18 if gain else .72), .035, .27))
        if previous["direction"] == "source":
            self.source_visits += 1
            self.source_wins += int(gain)

    def ask(self, trace, checks, *, include_source=True):
        rng = np.random.default_rng([self.seed, len(trace), 7031])
        history = np.array([row["point"] for row in trace])
        valid, short, corrected = estimated_long_rows(trace, checks)
        if len(valid) < 3 or not np.isfinite(corrected).all(axis=1).any():
            self.decisions.append({"search_observations": len(trace), "direction": "global"})
            return rng.random(history.shape[1])
        points = np.array([row["point"] for row in valid])
        anchor_index = np.lexsort((corrected[:, 0], quality_rank(corrected)))[0]
        anchor, estimate = points[anchor_index], corrected[anchor_index]
        gradient = local_gradient(points, short, anchor_index)
        worsening = gradient[:, 1 + int(np.argmax(estimate[1:]))]
        down_energy, down_quality = unit_directions(np.stack((-gradient[:, 0], -worsening)))
        axes = np.eye(len(anchor))
        directions = np.vstack((down_energy, down_quality, down_energy + .75 * down_quality, axes, -axes))
        target_count = len(directions)
        if include_source and self.source is not None:
            directions = np.vstack((directions, self.source.propose(anchor)))
        directions = unit_directions(directions)
        slopes = directions @ gradient
        step, geometric = bounded_steps(anchor, directions, slopes[:, 1:], estimate[1:], self.radius)
        length = np.stack((step, step * .50)).ravel()
        index = np.tile(np.arange(len(directions)), 2)
        pool = (anchor + directions[index] * length[:, None]).clip(0, 1)
        novel = cdist(pool, history, metric="chebyshev").min(axis=1) > 1e-5
        guarded = bool(novel.any())
        if not guarded:
            # Conflicting local constraint slopes can block every ray. Measure a
            # small step to update them without locking an unmeasured design.
            index = np.arange(len(directions))
            pool = (anchor + directions * np.minimum(geometric, .04)[:, None]).clip(0, 1)
            novel = cdist(pool, history, metric="chebyshev").min(axis=1) > 1e-5
        if not novel.any():
            self.decisions.append({"search_observations": len(trace), "direction": "global"})
            return rng.random(history.shape[1])
        pool, index = pool[novel], index[novel]
        predictions = estimate + (pool - anchor) @ gradient
        source_move = index >= target_count
        trust = min(1.25, 2 * (1 + self.source_wins) / (2 + self.source_visits))
        energy_gain = estimate[0] - predictions[:, 0]
        score = predictions[:, 0] - source_move * (trust - 1) * np.maximum(0, energy_gain)
        violation = quality_rank(predictions)
        anchor_violation = max(0., estimate[1:].max())
        violation -= source_move * (min(1., trust) - 1) * np.maximum(0, anchor_violation - violation)
        choice = int(np.lexsort((score, np.round(violation, 10)))[0])
        anchor_step = next(i for i, row in enumerate(trace, 1) if row is valid[anchor_index])
        self.decisions.append(dict(
            search_observations=len(trace), validation_observations=len(checks),
            anchor_step=anchor_step, radius=self.radius, direction="source" if source_move[choice] else "target",
            source_candidates=int(source_move.sum()), source_trust=trust, guarded=guarded,
            step=float(np.abs(pool[choice] - anchor).max()),
            predicted_log_energy_gain=float(energy_gain[choice]),
            predicted_worst_constraint=float(predictions[choice, 1:].max()),
        ))
        return pool[choice]

    def validate(self, trace, checks):
        already_checked = {tuple(check["design"]) for check in checks}
        valid, _, corrected = estimated_long_rows(trace, checks)
        options = np.array([i for i, row in enumerate(valid) if tuple(row["design"]) not in already_checked],
                           dtype=int)
        if not len(options):
            return next(row["design"] for row in trace if tuple(row["design"]) not in already_checked)
        estimates = corrected[options]
        if len(checks) == 2 and not any(check["measurement"]["feasible"] for check in checks):
            choice = np.argmin(estimates[:, 1:].max(axis=1))
        else:
            choice = np.lexsort((estimates[:, 0], quality_rank(estimates)))[0]
        return valid[options[choice]]["design"]


def qualify_step(feasible, rejected, radius, distance):
    """Interpolate each measured constraint to keep reserve on the passing side."""
    rise = rejected - feasible
    limit = np.full_like(rise, np.inf)
    np.divide(-feasible, rise, out=limit, where=rise > 0)
    return min(.60 * float(limit.min()), .65, radius / distance)


class BracketDirectionSearch(DirectionSearch):
    """Prefer measured design pairs and refine each failing move along its own ray."""

    def __init__(self, seed, source=None):
        super().__init__(seed, source)
        self.radius = .10
        self.failed_ray = None

    def observe(self, trace):
        super().observe(trace)
        self.radius = min(self.radius, .18)
        decision = self.decisions[-1]
        self.failed_ray = None
        if "anchor_step" in decision:
            anchor = decision["anchor_step"] - 1
            if trace[anchor]["measurement"]["feasible"] and not trace[-1]["measurement"]["feasible"]:
                self.failed_ray = (anchor, len(trace) - 1)

    def bracket(self, trace, anchor, endpoint):
        a, b = (np.asarray(trace[i]["point"]) for i in (anchor, endpoint))
        distance = np.abs(b - a).max()
        if distance <= 1e-8:
            return a, 0.
        good, bad = (trace[i]["measurement"] for i in (anchor, endpoint))
        if bad["labels"] is None:
            fraction = min(.25, self.radius / distance)
        else:
            short_a, short_b = (np.sinh(responses(row, 1)[1:]) for row in (good, bad))
            fraction = qualify_step(short_a, short_b, self.radius, distance)
        return a + fraction * (b - a), fraction

    def ask(self, trace, checks):
        history = np.array([row["point"] for row in trace])
        valid, short, corrected = estimated_long_rows(trace, checks)
        trace_index = {id(row): i for i, row in enumerate(trace)}
        points = np.array([row["point"] for row in valid])
        rejected = {tuple(check["design"]) for check in checks if not check["measurement"]["feasible"]}
        passed = [i for i, row in enumerate(valid) if row["measurement"]["feasible"]
                  and tuple(row["design"]) not in rejected]
        if not passed:
            # Recover feasibility with the target-only local direction routine.
            return super().ask(trace, checks, include_source=False)

        if self.failed_ray is not None:
            anchor, failed = self.failed_ray
            if tuple(trace[anchor]["design"]) not in rejected:
                point, _ = self.bracket(trace, anchor, failed)
                if np.abs(history - point).max(axis=1).min() > .007:
                    return self.record(trace, checks, point, anchor, "refine", failed)

        anchor = min(passed, key=lambda i: (max(0., corrected[i, 1:].max()), corrected[i, 0]))
        root = trace_index[id(valid[anchor])]
        bank = self.source.propose(points[anchor]) if self.source is not None else np.empty((0, points.shape[1]))
        target_energy = short[anchor, 0]
        donors = []
        for i in np.flatnonzero(short[:, 0] < target_energy - .002):
            donor = trace_index[id(valid[i])]
            point, fraction = self.bracket(trace, root, donor)
            if np.abs(history - point).max(axis=1).min() <= .007:
                continue
            displacement = point - points[anchor]
            alignment = max(0., float(np.max(bank @ displacement /
                              (np.linalg.norm(bank, axis=1) * np.linalg.norm(displacement)),
                              initial=0.)))
            gain = fraction * (target_energy - short[i, 0])
            donors.append((point, donor, gain, alignment))
        if donors:
            trust = (1 + self.source_wins) / (2 + self.source_visits)
            ordinary = max(range(len(donors)), key=lambda i: donors[i][2])
            chosen = max(range(len(donors)), key=lambda i: donors[i][2] * (1 + trust * donors[i][3]))
            point, donor, gain, alignment = donors[chosen]
            kind = "source" if chosen != ordinary else "target"
            return self.record(trace, checks, point, root, kind, donor,
                               log_energy_gain=float(gain), source_alignment=float(alignment))

        # Every known lowering ray was exhausted. Probe one short coordinate
        # move using the measured local energy/constraint changes to rank axes.
        gradient = local_gradient(points, short, anchor)
        axes = np.vstack((np.eye(points.shape[1]), -np.eye(points.shape[1])))
        trial = np.clip(points[anchor] + min(self.radius, .04) * axes, 0, 1)
        novel = cdist(trial, history, metric="chebyshev").min(axis=1) > 1e-5
        if not novel.any():
            return super().ask(trace, checks, include_source=False)
        trial = trial[novel]
        score = corrected[anchor] + (trial - points[anchor]) @ gradient
        choice = int(np.lexsort((score[:, 0], quality_rank(score)))[0])
        return self.record(trace, checks, trial[choice], root, "target", None)

    def record(self, trace, checks, point, anchor, direction, endpoint, **details):
        self.decisions.append(dict(search_observations=len(trace), validation_observations=len(checks),
                                   anchor_step=anchor + 1, endpoint_step=None if endpoint is None else endpoint + 1,
                                   direction=direction, radius=self.radius,
                                   step=float(np.abs(point - trace[anchor]["point"]).max()), **details))
        return point
