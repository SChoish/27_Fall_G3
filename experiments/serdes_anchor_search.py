"""Budgeted local change prediction around a long-validated SerDes design."""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from scipy.stats import qmc


EARLY, LATE = "long_anchor_early", "long_anchor_late"
SCHEDULES = {EARLY: (8, 13, 18), LATE: (12, 15, 18)}
MIN_MARGIN, MAX_OVERSHOOT = .08, .20
MIN_RADIUS, INIT_RADIUS, MAX_RADIUS = .025, .10, .18
PENALTY = np.array([.01 / MIN_MARGIN, .01 / MAX_OVERSHOOT]) / INIT_RADIUS
CENTER_RESERVE = .02 / MIN_MARGIN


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


def candidates(anchor, radius, history, rng, retries=(), reserves=(), *, total_radius=None):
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
    if total_radius is not None:
        moves = points - anchor
        scale = np.minimum(1., total_radius / np.maximum(np.abs(moves).sum(axis=1), 1e-12))
        points = anchor + scale[:, None] * moves
    _, unique = np.unique(points.round(10), axis=0, return_index=True)
    points = points[np.sort(unique)]
    return points[cdist(points, history, metric="chebyshev").min(axis=1) > 1e-7]


def repeat_quality(short, width=2):
    """Development measurement order is two long payloads per short channel."""
    return np.repeat(short.reshape(-1, width), 2, axis=0)


def long_prediction(short_dx, long_center, penalty, distances):
    n = len(short_dx)
    width = penalty.shape[1]
    changes = np.repeat(short_dx[:, 1:].reshape(n, -1, width), 2, axis=1)
    quality = long_center[1:].reshape(-1, width) + changes - distances[:, None, None] * penalty
    return np.c_[long_center[0] + short_dx[:, 0], quality.reshape(n, -1)]


def constrained_move(anchor, radius, gradients, slack, penalty, *, total_radius=None):
    """Minimize log-energy change; t bounds the infinity norm of the move."""
    dimension = len(anchor)
    identity = np.eye(dimension)
    bounds = list(zip(np.maximum(-anchor, -radius), np.minimum(1 - anchor, radius)))
    bounds.append((0., radius))
    norm_constraints = np.c_[np.vstack((identity, -identity)), -np.ones(2 * dimension)]
    quality_constraints = np.c_[-gradients[:, 1:].T, penalty]
    objective = np.r_[gradients[:, 0], 0.]
    constraints = np.vstack((quality_constraints, norm_constraints))
    limits = np.r_[slack, np.zeros(2 * dimension)]
    if total_radius is not None:
        # u_i bounds |step_i| so simultaneous width changes consume one budget.
        constraints = np.pad(constraints, ((0, 0), (0, dimension)))
        abs_bounds = np.c_[np.vstack((identity, -identity)), np.zeros(2 * dimension),
                           -np.vstack((identity, identity))]
        constraints = np.vstack((constraints, abs_bounds, np.r_[np.zeros(dimension + 1), np.ones(dimension)]))
        limits = np.r_[limits, np.zeros(2 * dimension), total_radius]
        bounds += [(0., total_radius)] * dimension
        objective = np.r_[objective, np.zeros(dimension)]
    fit = linprog(objective, A_ub=constraints, b_ub=limits, bounds=bounds, method="highs")
    if fit.success and fit.fun < -1e-8:
        return fit.x[:dimension]
    return None


class ChangeMixer:
    """Mix source and target predictions separately for energy, margin and overshoot."""
    def __init__(self, dimension, groups=None):
        self.groups = np.r_[0, np.tile([1, 2], (dimension - 1) // 2)] if groups is None else groups
        self.loss = np.zeros((2, self.groups.max() + 1))
        self.n = 0

    def observe(self, truth, estimates, anchor, scale):
        errors = []
        for guessed in estimates:
            cost = np.square((guessed - truth) / scale)
            false_pass = (anchor + truth < 0) & (anchor + guessed >= 0)
            cost[(self.groups != 0) & false_pass] *= 3
            errors.append([cost[self.groups == i].mean() for i in range(self.loss.shape[1])])
        self.loss += np.asarray(errors)
        self.n += 1

    def weights(self):
        if self.n < 3:
            return np.zeros(self.loss.shape[1])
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
    def __init__(self, seed, source=None, *, stress_slots=(), proactive_center=False, linear_directions=False,
                 calibrated_directions=False, backtrack_directions=False, guard_source_margin=False,
                 source_energy_only=False):
        self.seed, self.source = seed, source
        self.radius = INIT_RADIUS
        self.stress_slots = tuple(stress_slots)
        self.proactive_center = proactive_center
        self.linear_directions = linear_directions
        self.calibrated_directions = calibrated_directions
        self.backtrack_directions = backtrack_directions
        self.guard_source_margin = guard_source_margin
        self.source_energy_only = source_energy_only
        self.direction_radius = INIT_RADIUS
        self.direction_pending = None
        self.backtrack_move = None
        self.recovery = False
        penalty = PENALTY if not self.stress_slots else np.r_[PENALTY, PENALTY[0]]
        self.penalty = np.broadcast_to(penalty, (8, len(penalty))).copy()
        self.retry = []
        self.decisions = []
        groups = None
        if self.stress_slots:
            labels = [(1, 2, 3 if i in self.stress_slots else 1) for i in range(4)]
            groups = np.r_[0, np.asarray(labels).ravel()]
        self.mixer = ChangeMixer(9, groups)
        self.initialized_mixer = False
        self.pending = None

    def response(self, measurement):
        y = responses(measurement)
        if y is None or not self.stress_slots:
            return y
        lanes = np.asarray([p["lane_margins"] for p in measurement["packets"]])
        center = lanes[:, 0] / MIN_MARGIN - 1
        quality = y[1:].reshape(-1, 2)
        stress = self.stress_packets(len(lanes))
        quality[stress, 0] = lanes[stress, 1:].min(axis=1) / MIN_MARGIN - 1
        return np.r_[y[0], np.c_[quality, center].ravel()]

    def stress_packets(self, count):
        repeats = count // 4
        return [i * repeats + j for i in self.stress_slots for j in range(repeats)]

    def stress_columns(self, width):
        return [3 + 3 * i for i in self.stress_packets((width - 1) // 3)]

    def guarded(self, predicted):
        if not self.stress_slots:
            return predicted
        values = predicted.copy()
        values[:, self.stress_columns(values.shape[1])] -= CENTER_RESERVE
        return values

    def stress_failed(self, values):
        return bool(values is not None and self.stress_slots and
                    min(values[self.stress_columns(len(values))]) < 0.)

    def stress_margin(self, measurement):
        if "packet_slots" in measurement:
            return min((p["lane_margins"][0] for p in measurement["packets"] if "lane_margins" in p), default=None)
        values = self.response(measurement)
        if values is not None and self.stress_slots:
            return float(MIN_MARGIN * (1 + min(values[self.stress_columns(len(values))])))
        return None

    def short_requirement(self, short_center):
        reserve = short_center - self.guarded(short_center[None, :])[0]
        return np.clip(short_center[1:], 0., reserve[1:])

    def source_delta(self, anchor, points):
        prior = self.source(anchor, points)
        if not self.stress_slots:
            return prior
        quality = prior[:, 1:].reshape(len(points), 4, 2)
        # The margin column is the worst lane for recovery-only fits and the
        # center lane for proactive fits. Only the center score can use it.
        return np.c_[prior[:, 0], np.concatenate((quality, quality[:, :, :1]), axis=2).reshape(len(points), -1)]

    def pick(self, projected, center_energy):
        if not self.recovery:
            return int(closest_rank(self.guarded(projected))[0])
        center_slack = projected[:, self.stress_columns(projected.shape[1])].min(axis=1)
        eligible = (projected[:, 0] <= center_energy) & (projected[:, 1:].min(axis=1) >= 0.)
        pool = np.flatnonzero(eligible) if eligible.any() else np.arange(len(projected))
        order = np.lexsort((projected[pool, 0], -center_slack[pool]))
        return int(pool[order[0]])

    def combine_changes(self, target, adapted, weights, *, guard=False):
        delta = target + (adapted - target) * weights
        if guard:
            cols = self.stress_columns(delta.shape[1])
            delta[:, cols] = np.minimum(target[:, cols], adapted[:, cols])
        return delta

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
                return index, self.response(best["measurement"])
        if len(measured):
            scores = self.guarded(np.stack([numbers[i] for i in measured]))
            return int(measured[closest_rank(scores)[0]]), None
        return 0, None

    def direction_candidates(self, anchor, history, gradients, long_center, predict_source, weights,
                             short_center=None):
        if predict_source is not None and weights.any():
            axes = .01 * np.eye(len(anchor))
            lower = np.maximum(anchor - axes, 0.)
            upper = np.minimum(anchor + axes, 1.)
            prior = predict_source(np.vstack((lower, upper)))
            below, above = np.split(prior, 2)
            prior_gradient = (above - below) / np.diag(upper - lower)[:, None]
            gradients = gradients + prior_gradient * weights
        long_gradients = np.column_stack((gradients[:, 0], np.repeat(
            gradients[:, 1:].reshape(len(anchor), 4, -1), 2, axis=1).reshape(len(anchor), -1)))
        slack = self.guarded(long_center[None, :])[0, 1:]
        penalty = self.penalty.ravel()
        total_radius = None
        if self.calibrated_directions:
            long_gradients = np.column_stack((long_gradients, gradients[:, 1:]))
            # Do not demand the reserve on a short anchor that already falls inside it.
            short_slack = short_center[1:] - self.short_requirement(short_center)
            slack = np.r_[slack, short_slack]
            penalty = np.r_[penalty, np.zeros(len(short_slack))]
            total_radius = min(self.direction_radius, self.radius)
        step = constrained_move(anchor, self.radius, long_gradients, slack, penalty, total_radius=total_radius)
        if step is None:
            return np.empty((0, len(anchor)))
        points = np.clip(anchor + np.array([[1.], [.5]]) * step, 0., 1.)
        return points[cdist(points, history, metric="chebyshev").min(axis=1) > 1e-7]

    def ask(self, trace, checks):
        rng = np.random.default_rng([self.seed, len(trace), 915])
        history = np.array([row["point"] for row in trace])
        numbers = [self.response(row["measurement"]) for row in trace]
        measured = np.array([i for i, n in enumerate(numbers) if n is not None], dtype=int)
        index, longer = self.center(trace, checks, numbers, measured)
        a = history[index]
        passing = [r for r in checks if r["measurement"]["feasible"] and r["design"] != trace[index]["design"]]
        reserves = [(a + history[self.index(trace, r["design"])]) / 2 for r in passing]
        backtrack = None
        if self.backtrack_move is not None and self.recovery and longer is not None:
            origin, trial = self.backtrack_move
            if (np.array_equal(origin, a) and np.max(np.abs(trial - a)) <= self.radius + 1e-12 and
                    np.min(np.max(np.abs(history - trial), axis=1)) > 1e-7):
                backtrack = trial
                reserves.insert(0, trial)
        self.backtrack_move = None
        calibrated = self.calibrated_directions and longer is not None and not self.recovery
        total_radius = min(self.direction_radius, self.radius) if calibrated else None
        pool = candidates(a, self.radius, history, rng, self.retry, reserves, total_radius=total_radius)
        if not len(pool):
            raise ValueError("Local candidate set exhausted")
        weights = np.zeros(self.mixer.loss.shape[1])
        pending = None
        bank_size = len(pool)
        use_source = self.source is not None and (
            not self.stress_slots or self.recovery != self.proactive_center)
        guard = self.guard_source_margin and use_source and len(measured) >= 3
        if len(measured) < 3:
            pick = 0
            estimate = None
        else:
            center = numbers[index]
            obs = np.stack([numbers[i] for i in measured])
            dx, dy = history[measured] - a, obs - center
            target_fit = local_fit(dx, dy)
            residual_fit = target_fit
            source_prediction = None
            if use_source:
                def source_prediction(points):
                    return self.source_delta(a, points)

                posterior = source_prediction(history[measured])
                if not self.initialized_mixer:
                    self.mixer.initialize(dx, dy, posterior, center)
                    self.initialized_mixer = True
                residual_fit = local_fit(dx, dy - posterior)
                weights = self.mixer.weights()
                if self.stress_slots:
                    weights[1:3] = 0.
                    if not self.linear_directions:
                        weights[0] = 0.
                    if self.source_energy_only:
                        weights[3] = 0.
            response_weights = weights[self.mixer.groups]
            blended_fit = target_fit + (residual_fit - target_fit) * response_weights
            if self.linear_directions and longer is not None and not self.recovery:
                proposals = self.direction_candidates(a, history, blended_fit, longer,
                                                     source_prediction, response_weights, center)
                if len(proposals):
                    novel = cdist(proposals, pool, metric="chebyshev").min(axis=1) > 1e-7
                    pool = np.vstack((pool, proposals[novel]))
            steps = pool - a
            t0 = steps @ target_fit
            t1 = t0 if source_prediction is None else source_prediction(pool) + steps @ residual_fit
            delta = self.combine_changes(t0, t1, response_weights, guard=guard)
            distances = np.max(np.abs(steps), axis=1)
            projected = center + delta if longer is None else long_prediction(delta, longer, self.penalty, distances)
            if backtrack is not None:
                pick = int(np.argmin(np.max(np.abs(pool - backtrack), axis=1)))
            elif calibrated:
                short_slack = center[1:] + delta[:, 1:] - self.short_requirement(center)
                short_slack[np.abs(short_slack) < 1e-10] = 0.
                pick = int(closest_rank(np.c_[self.guarded(projected), short_slack])[0])
            else:
                pick = self.pick(projected, center[0] if longer is None else longer[0])
            estimate = float(projected[pick, 1:].min())
            if calibrated:
                self.direction_pending = (center[0], delta[pick, 0])
            if use_source:
                pending = (center, (t0[pick], t1[pick]), np.maximum(np.std(dy, axis=0), .02))
        self.pending = pending
        self.decisions.append(dict(observed=len(trace), long_observations=len(checks), anchor=index + 1,
                                   anchor_is_long_pass=longer is not None, radius=self.radius,
                                   distance=float(np.max(np.abs(pool[pick] - a))),
                                   predicted_worst_slack=estimate, weights=weights.tolist()))
        if self.linear_directions:
            self.decisions[-1].update(direction_candidates=len(pool) - bank_size,
                                      direction_selected=int(pick) >= bank_size)
        if self.calibrated_directions:
            self.decisions[-1].update(direction_l1_budget=total_radius,
                                      step_l1=float(np.abs(pool[pick] - a).sum()))
        if self.backtrack_directions:
            self.decisions[-1]["backtracked"] = backtrack is not None
        if self.guard_source_margin:
            self.decisions[-1]["source_margin_guarded"] = guard
        if self.stress_slots:
            self.decisions[-1]["center_recovery"] = self.recovery
            if len(measured) >= 3:
                columns = self.stress_columns(projected.shape[1])
                self.decisions[-1]["predicted_stress_center_margin"] = float(
                    MIN_MARGIN * (1 + min(projected[pick, columns])))
        return pool[pick]

    def observe_direction(self, actual, decision, short_pass):
        anchor_energy, predicted = self.direction_pending
        ratio = (actual[0] - anchor_energy) / predicted if actual is not None and predicted < -1e-8 else None
        if not short_pass or ratio is None or ratio < .25:
            self.direction_radius = max(MIN_RADIUS, .5 * decision["direction_l1_budget"])
        elif ratio >= .75 and decision["step_l1"] >= .8 * decision["direction_l1_budget"]:
            self.direction_radius = min(MAX_RADIUS, 1.25 * decision["direction_l1_budget"])
        decision["direction_energy_ratio"] = ratio
        decision["direction_radius_after_short"] = self.direction_radius
        self.direction_pending = None

    def observe_short(self, trace):
        row = trace[-1]
        decision = self.decisions[-1]
        anchor = np.asarray(trace[decision["anchor"] - 1]["point"])
        point = np.asarray(row["point"])
        actual = self.response(row["measurement"])
        if self.pending is not None and actual is not None:
            center, guesses, scale = self.pending
            self.mixer.observe(actual - center, guesses, center, scale)
        decision["short_pass"] = row["measurement"]["feasible"]
        decision["observed_worst_slack"] = None if actual is None else float(actual[1:].min())
        if self.direction_pending is not None:
            if (self.backtrack_directions and self.stress_failed(actual) and
                    actual[0] < self.direction_pending[0]):
                self.backtrack_move = (anchor, (anchor + point) / 2)
            self.observe_direction(actual, decision, decision["short_pass"])
        self.pending = None
        measurement = row["measurement"]
        margin = self.stress_margin(measurement)
        self.recovery = (margin is not None and margin < MIN_MARGIN) if "packet_slots" in measurement \
            else self.stress_failed(actual)
        short_failed = not measurement["feasible"] and measurement.get("screen_reason") != "budget"
        self.retry = [anchor + .5 * (point - anchor)] if short_failed and not self.recovery else []
        if self.stress_slots:
            decision["observed_stress_center_margin"] = margin

    def validate(self, trace, checks):
        done = {tuple(row["design"]) for row in checks}
        available = [i for i, r in enumerate(trace) if tuple(r["design"]) not in done and
                     "packet_slots" not in r["measurement"]]
        valid = [i for i in available if trace[i]["measurement"]["labels"] is not None]
        if not valid:
            return trace[available[0]]["design"]
        passing = [i for i in valid if trace[i]["measurement"]["feasible"]]
        pool = passing or valid
        numbers = np.stack([self.response(trace[i]["measurement"]) for i in pool])
        best = self.best_long(checks)
        if best is not None:
            index = self.index(trace, best["design"])
            short_center = self.response(trace[index]["measurement"])
            if short_center is not None:
                a = np.asarray(trace[index]["point"])
                distance = np.max(np.abs(np.asarray([trace[i]["point"] for i in pool]) - a), axis=1)
                numbers = long_prediction(numbers - short_center, self.response(best["measurement"]), self.penalty, distance)
        return trace[pool[closest_rank(self.guarded(numbers))[0]]]["design"]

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
            sv = [self.response(t["measurement"]) for t in (anchor, current)]
            lv = [self.response(t["measurement"]) for t in (old, row)]
            if all(v is not None for v in sv + lv) and distance > 1e-10:
                width = self.penalty.shape[1]
                optimistic = (repeat_quality((sv[1] - sv[0])[1:], width) -
                              (lv[1] - lv[0])[1:].reshape(-1, width))
                self.penalty = np.maximum(self.penalty, optimistic / distance)
                reserve_updated = True
        improved = bool(old is not None and new["feasible"] and new["energy"] < old["measurement"]["energy"])
        radius = self.radius
        if improved or not new["feasible"]:
            self.radius = float(np.clip(radius * (1.2 if improved else .5), MIN_RADIUS, MAX_RADIUS))
        self.recovery |= self.stress_failed(self.response(new))
        if self.recovery:
            self.retry = []
        elif old is not None and not new["feasible"] and distance > 1e-10:
            self.retry = [a + min(.5, self.radius / distance) * (b - a)]
        row["anchor_update"] = dict(previous_design=None if old is None else old["design"],
                                    radius_before=radius, radius_after=self.radius,
                                    reserve_updated=reserve_updated, improved=improved,
                                    penalty=self.penalty.tolist())
