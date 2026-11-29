"""Budgeted local change prediction around a long-validated SerDes design."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import qmc


EARLY, LATE = "long_anchor_early", "long_anchor_late"
SCHEDULES = {EARLY: (8, 13, 18), LATE: (12, 15, 18)}
MIN_MARGIN, MAX_OVERSHOOT = .08, .20
MIN_RADIUS, INIT_RADIUS, MAX_RADIUS = .025, .10, .18
PENALTY = np.array([.01 / MIN_MARGIN, .01 / MAX_OVERSHOOT]) / INIT_RADIUS


def responses(measurement):
    if measurement["labels"] is None:
        return None
    packets = measurement["packets"]
    energy = np.mean([np.log(p["energy"]) for p in packets])
    quality = [(p["margin"] / MIN_MARGIN - 1, 1 - p["overshoot"] / MAX_OVERSHOOT) for p in packets]
    return np.r_[energy, np.asarray(quality).ravel()]


def closest_rank(y):
    slack = y[:, 1:].min(axis=1)
    return np.lexsort((-slack, y[:, 0], np.maximum(0., -slack)))


def local_fit(dx, dy):
    weight = 1 / (1 + (np.max(np.abs(dx), axis=1) / .10) ** 2)
    weight /= weight.sum()
    scale = np.maximum(np.std(dy, axis=0), .02)
    gram = dx.T @ (weight[:, None] * dx) + .01 * np.eye(dx.shape[1])
    rhs = dx.T @ (weight[:, None] * dy / scale)
    return np.linalg.solve(gram, rhs) * scale


def candidates(anchor, radius, history, rng, retries=(), reserves=()):
    dim = len(anchor)
    axes = np.concatenate((np.eye(dim), -np.eye(dim)))
    axis_sets = rng.choice(dim, size=(24, 1))
    other = (axis_sets + rng.integers(1, dim, size=axis_sets.shape)) % dim
    pairs = np.zeros((len(axis_sets), dim))
    columns = np.hstack((axis_sets, other))
    np.put_along_axis(pairs, columns, rng.choice([-1., 1.], size=columns.shape), axis=1)
    sobol = qmc.Sobol(dim, scramble=True, seed=int(rng.integers(2**32))).random_base2(6) * 2 - 1
    sobol /= np.abs(sobol).max(axis=1)[:, None]
    directions = np.vstack((axes, pairs, sobol))
    steps = np.vstack((directions, .5 * directions, .75 * sobol))
    extra = [np.asarray(x) for x in (*retries, *reserves) if np.max(np.abs(x - anchor)) <= radius + 1e-12]
    points = np.clip(np.vstack((*extra, anchor + radius * steps)), 0., 1.)
    _, unique = np.unique(points.round(10), axis=0, return_index=True)
    points = points[np.sort(unique)]
    return points[cdist(points, history, metric="chebyshev").min(axis=1) > 1e-7]


def repeat_quality(short):
    """Development measurement order is two long payloads per short channel."""
    return np.repeat(short.reshape(-1, 2), 2, axis=0)


def long_prediction(short_dx, long_center, penalty, distances):
    n = len(short_dx)
    changes = np.repeat(short_dx[:, 1:].reshape(n, -1, 2), 2, axis=1)
    quality = long_center[1:].reshape(-1, 2) + changes - distances[:, None, None] * penalty
    return np.c_[long_center[0] + short_dx[:, 0], quality.reshape(n, -1)]


class ChangeMixer:
    """Mix source and target predictions separately for energy, margin and overshoot."""
    def __init__(self, dimension):
        self.groups = np.r_[0, np.tile([1, 2], (dimension - 1) // 2)]
        self.loss = np.zeros((2, 3))
        self.n = 0

    def observe(self, truth, estimates, anchor, scale):
        errors = []
        for guessed in estimates:
            cost = np.square((guessed - truth) / scale)
            false_pass = (anchor + truth < 0) & (anchor + guessed >= 0)
            cost[(self.groups != 0) & false_pass] *= 3
            errors.append([cost[self.groups == i].mean() for i in range(3)])
        self.loss += np.asarray(errors)
        self.n += 1

    def weights(self):
        if self.n < 3:
            return np.zeros(3)
        mean_error = self.loss / self.n
        return np.clip((mean_error[0] - mean_error[1]) / (mean_error[0] + .1), 0, 1)

    def initialize(self, dx, dy, prior, anchor):
        scale = np.maximum(np.std(dy, axis=0), .02)
        for point in np.flatnonzero(np.max(np.abs(dx), axis=1) > 1e-10):
            mask = np.arange(len(dx)) != point
            t0 = dx[point] @ local_fit(dx[mask], dy[mask])
            t1 = prior[point] + dx[point] @ local_fit(dx[mask], dy[mask] - prior[mask])
            self.observe(dy[point], (t0, t1), anchor, scale)


class AnchorSearch:
    def __init__(self, seed, source=None):
        self.seed, self.source = seed, source
        self.radius = INIT_RADIUS
        self.penalty = np.broadcast_to(PENALTY, (8, 2)).copy()
        self.retry = []
        self.decisions = []
        self.mixer = ChangeMixer(9)
        self.initialized_mixer = False
        self.pending = None

    @staticmethod
    def best_long(checks):
        passing = [r for r in checks if r["measurement"]["feasible"]]
        return min(passing, key=lambda r: r["measurement"]["energy"], default=None)

    @staticmethod
    def index(trace, design):
        return next(i for i, row in enumerate(trace) if row["design"] == design)

    def center(self, trace, checks, numbers, measured):
        best = self.best_long(checks)
        if best is not None:
            index = self.index(trace, best["design"])
            if numbers[index] is not None:
                return index, responses(best["measurement"])
        if len(measured):
            return int(measured[closest_rank(np.stack([numbers[i] for i in measured]))[0]]), None
        return 0, None

    def ask(self, trace, checks):
        rng = np.random.default_rng([self.seed, len(trace), 915])
        history = np.array([row["point"] for row in trace])
        numbers = [responses(row["measurement"]) for row in trace]
        measured = np.array([i for i, n in enumerate(numbers) if n is not None], dtype=int)
        index, longer = self.center(trace, checks, numbers, measured)
        a = history[index]
        passing = [r for r in checks if r["measurement"]["feasible"] and r["design"] != trace[index]["design"]]
        reserves = [(a + history[self.index(trace, r["design"])]) / 2 for r in passing]
        pool = candidates(a, self.radius, history, rng, self.retry, reserves)
        if not len(pool):
            raise ValueError("Local candidate set exhausted")
        weights = np.zeros(3)
        pending = None
        if len(measured) < 3:
            pick = 0
            estimate = None
        else:
            center = numbers[index]
            obs = np.stack([numbers[i] for i in measured])
            dx, dy = history[measured] - a, obs - center
            steps = pool - a
            t0 = steps @ local_fit(dx, dy)
            t1 = t0
            if self.source is not None:
                posterior = self.source(a, history[measured])
                if not self.initialized_mixer:
                    self.mixer.initialize(dx, dy, posterior, center)
                    self.initialized_mixer = True
                t1 = self.source(a, pool) + steps @ local_fit(dx, dy - posterior)
                weights = self.mixer.weights()
            delta = t0 + (t1 - t0) * weights[self.mixer.groups]
            distances = np.max(np.abs(steps), axis=1)
            projected = center + delta if longer is None else long_prediction(delta, longer, self.penalty, distances)
            pick = int(closest_rank(projected)[0])
            estimate = float(projected[pick, 1:].min())
            if self.source is not None:
                pending = (center, (t0[pick], t1[pick]), np.maximum(np.std(dy, axis=0), .02))
        self.pending = pending
        self.decisions.append(dict(observed=len(trace), long_observations=len(checks), anchor=index + 1,
                                   anchor_is_long_pass=longer is not None, radius=self.radius,
                                   distance=float(np.max(np.abs(pool[pick] - a))),
                                   predicted_worst_slack=estimate, weights=weights.tolist()))
        return pool[pick]

    def observe_short(self, trace):
        row = trace[-1]
        decision = self.decisions[-1]
        anchor = np.asarray(trace[decision["anchor"] - 1]["point"])
        point = np.asarray(row["point"])
        actual = responses(row["measurement"])
        if self.pending is not None and actual is not None:
            center, guesses, scale = self.pending
            self.mixer.observe(actual - center, guesses, center, scale)
        decision["short_pass"] = row["measurement"]["feasible"]
        decision["observed_worst_slack"] = None if actual is None else float(actual[1:].min())
        self.pending = None
        self.retry = [anchor + .5 * (point - anchor)] if not row["measurement"]["feasible"] else []

    def validate(self, trace, checks):
        done = {tuple(row["design"]) for row in checks}
        available = [i for i, r in enumerate(trace) if tuple(r["design"]) not in done]
        valid = [i for i in available if trace[i]["measurement"]["labels"] is not None]
        if not valid:
            return trace[available[0]]["design"]
        passing = [i for i in valid if trace[i]["measurement"]["feasible"]]
        pool = passing or valid
        numbers = np.stack([responses(trace[i]["measurement"]) for i in pool])
        best = self.best_long(checks)
        if best is not None:
            index = self.index(trace, best["design"])
            short_center = responses(trace[index]["measurement"])
            if short_center is not None:
                a = np.asarray(trace[index]["point"])
                distance = np.max(np.abs(np.asarray([trace[i]["point"] for i in pool]) - a), axis=1)
                numbers = long_prediction(numbers - short_center, responses(best["measurement"]), self.penalty, distance)
        return trace[pool[closest_rank(numbers)[0]]]["design"]

    def observe_long(self, trace, checks):
        old = self.best_long(checks[:-1])
        row = checks[-1]
        new = row["measurement"]
        current = trace[self.index(trace, row["design"])]
        reserve_updated = False
        if old is not None:
            anchor = trace[self.index(trace, old["design"])]
            a, b = [np.asarray(t["point"]) for t in (anchor, current)]
            distance = np.max(np.abs(b - a))
            sv = [responses(t["measurement"]) for t in (anchor, current)]
            lv = [responses(t["measurement"]) for t in (old, row)]
            if all(v is not None for v in sv + lv) and distance > 1e-10:
                optimistic = repeat_quality((sv[1] - sv[0])[1:]) - (lv[1] - lv[0])[1:].reshape(8, 2)
                self.penalty = np.maximum(self.penalty, optimistic / distance)
                reserve_updated = True
        improved = bool(old is not None and new["feasible"] and new["energy"] < old["measurement"]["energy"])
        radius = self.radius
        if improved or not new["feasible"]:
            self.radius = float(np.clip(radius * (1.2 if improved else .5), MIN_RADIUS, MAX_RADIUS))
        if old is not None and not new["feasible"] and distance > 1e-10:
            self.retry = [a + min(.5, self.radius / distance) * (b - a)]
        row["anchor_update"] = dict(previous_design=None if old is None else old["design"],
                                    radius_before=radius, radius_after=self.radius,
                                    reserve_updated=reserve_updated, improved=improved,
                                    penalty=self.penalty.tolist())
