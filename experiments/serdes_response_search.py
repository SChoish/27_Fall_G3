"""Constrained search with condition-wise responses and sequential long checks."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import log_ndtr, ndtr

from experiments.constrained_search import ConstrainedSearch, Surrogate
from experiments.serdes_phase_measure import MARGIN_MIN, OVERSHOOT_MAX


ARMS = ("response_search", "response_transfer")
ENERGY_TRANSFER_ARM = "energy_transfer_bo"
VALIDATE_AFTER = (12, 15, 18)


def responses(measurement, packets_per_channel):
    if measurement["labels"] is None:
        return None
    packets = measurement["packets"]
    margins = np.array([1 - p["margin"] / MARGIN_MIN for p in packets])
    overshoot = np.array([p["overshoot"] / OVERSHOOT_MAX - 1 for p in packets])
    quality = np.stack((margins, overshoot), axis=1)
    worst = quality.reshape(-1, packets_per_channel, 2).max(axis=1)
    return np.r_[measurement["labels"][0], np.arcsinh(worst.ravel())]


class SourceResponse:
    """A prior on shared sizing roles in normalized coordinates.

    Callers assign the same role name only to electrically corresponding knobs.
    Unmatched target knobs remain dimensions of the target model.
    """

    def __init__(self, source_roles, target_roles, x, y):
        roles = [role for role in target_roles if role in source_roles]
        if not roles or len(set(source_roles)) != len(source_roles) or len(set(target_roles)) != len(target_roles):
            raise ValueError("Expected unique role names and at least one shared role")
        self.target_columns = [target_roles.index(role) for role in roles]
        source_columns = [source_roles.index(role) for role in roles]
        self.x = x[:, source_columns]
        self.y = np.c_[y[:, 0], np.arcsinh(y[:, 1:])]
        self.center = np.median(self.y, axis=0)
        self.model = Surrogate(self.x, self.y, .32)

    def predict(self, points, width):
        shared = points[:, self.target_columns]
        mean, _ = self.model.predict(shared)
        distance = cdist(shared, self.x).min(axis=1)
        support = np.exp(-.5 * (distance / .25) ** 2)
        changes = support[:, None] * (mean - self.center)
        return changes[:, [0, *([1, 2] * ((width - 1) // 2))]]


def transfer_weights(x, y, source, radius):
    """Estimate per-response weights using only out-of-fold target predictions."""
    if len(x) < 6:
        return np.zeros(y.shape[1])
    target_pred = np.empty_like(y)
    transfer_pred = np.empty_like(y)
    fold = np.arange(len(x)) % 3
    for i in range(3):
        train, test = fold != i, fold == i
        target_pred[test], _ = Surrogate(x[train], y[train], radius).predict(x[test])
        residual = y[train] - source[train]
        pred, _ = Surrogate(x[train], residual, radius).predict(x[test])
        transfer_pred[test] = pred + source[test]
    error = y - target_pred
    change = transfer_pred - target_pred
    penalty = .15 * np.square(error).sum(axis=0) + 1e-8
    return np.clip((error * change).sum(axis=0) / (np.square(change).sum(axis=0) + penalty), 0, 1)


class EnergyTransferBO(ConstrainedSearch):
    """Use a source prior only for the predicted mean of target log energy."""

    def __init__(self, dimension, constraint_count, seed, source):
        super().__init__(dimension, constraint_count, seed)
        if source is None:
            raise ValueError("Energy transfer requires a source energy model")
        self.source = source
        self.source_energy_weight = 0.

    def predict(self, x, y, candidates):
        mean, std = super().predict(x, y, candidates)
        energy = y[:, :1]
        prior = self.source.predict(x, 1)
        self.source_energy_weight = float(transfer_weights(x, energy, prior, self.radius)[0])
        if self.source_energy_weight > 0:
            residual, _ = Surrogate(x, energy - prior, self.radius).predict(candidates)
            transferred = residual[:, 0] + self.source.predict(candidates, 1)[:, 0]
            mean[:, 0] += self.source_energy_weight * (transferred - mean[:, 0])
        return mean, std


def validation_adjustment(trace, checks, width):
    # Margin discrepancy observed in the original development archive. The
    # original holdout is not used. Two pseudo-observations shrink early updates.
    prior = np.array([0., *([np.arcsinh(.40), 0.] * ((width - 1) // 2))])
    if not checks:
        return prior
    short = {tuple(row["design"]): responses(row["measurement"], 1) for row in trace}
    differences = [responses(check["measurement"], 2) - short[tuple(check["design"])]
                   for check in checks if check["measurement"]["labels"] is not None
                   and short[tuple(check["design"])] is not None]
    return (2 * prior + np.sum(differences, axis=0)) / (2 + len(differences))


def quality_log_score(mean, deviation):
    # Use the least promising constraint. Do not multiply correlated packets.
    return log_ndtr(np.min(-mean[:, 1:] / deviation[:, 1:], axis=1))


def acquisition(mean, deviation, best):
    quality = quality_log_score(mean, deviation)
    if best is None:
        return quality - .35 * mean[:, 0]
    gain = best - mean[:, 0]
    z = gain / deviation[:, 0]
    ei = gain * ndtr(z) + deviation[:, 0] * np.exp(-.5 * z ** 2) / np.sqrt(2 * np.pi)
    return np.log(np.maximum(ei, 1e-12)) + quality


def candidates(rng, history, x, y, reserve, radius):
    dimension = history.shape[1]
    passed = np.max(y[:, 1:], axis=1) <= 0
    corrected = y + reserve
    quality = np.maximum(0, corrected[:, 1:].max(axis=1))
    ranking = np.lexsort((y[:, 0], quality))
    elites = np.unique(np.r_[ranking[:3], np.flatnonzero(passed)[np.argsort(y[passed, 0])[:2]]])
    bases = x[rng.choice(elites, 2048)]
    step = np.where(rng.random((len(bases), 1)) < .6, radius, radius * .35)
    axes = rng.random(bases.shape) < min(1., 3 / dimension)
    axes[np.arange(len(bases)), rng.integers(dimension, size=len(bases))] = True
    local = np.clip(bases + axes * rng.uniform(-1, 1, bases.shape) * step, 0, 1)

    # Probe energy-saving directions that cross an observed quality boundary.
    start, end = np.nonzero(
        passed[:, None] & (~passed[None, :]) & (y[:, 0, None] > y[None, :, 0])
    )
    t = np.array([.2, .4, .6, .8])[None, :, None]
    bridge = ((1 - t) * x[start, None, :] + t * x[end, None, :]).reshape(-1, dimension)
    pool = np.vstack((local, bridge, rng.random((256, dimension))))
    return pool[cdist(pool, history, metric="chebyshev").min(axis=1) > 1e-5]


def best_validation(checks):
    return min((check["measurement"]["labels"][0] for check in checks
                if check["measurement"]["feasible"]), default=None)


class ResponseSearch:
    def __init__(self, seed, source=None):
        self.seed, self.source = seed, source
        self.decisions = []

    def ask(self, trace, checks):
        rng = np.random.default_rng([self.seed, len(trace), 6713])
        history = np.array([row["point"] for row in trace])
        valid = [i for i, row in enumerate(trace) if row["measurement"]["labels"] is not None]
        if len(valid) < 3:
            self.decisions.append({"search_observations": len(trace), "fallback": "random"})
            return rng.random(history.shape[1])

        x = history[valid]
        y = np.array([responses(trace[i]["measurement"], 1) for i in valid])
        reserve = validation_adjustment(trace, checks, y.shape[1])
        radius = max(.08, .26 - .018 * (len(trace) - 8))
        pool = candidates(rng, history, x, y, reserve, radius)
        model = Surrogate(x, y, radius)
        mean, std = model.predict(pool)
        weight = np.zeros(y.shape[1])
        if self.source is not None:
            prior = self.source.predict(x, y.shape[1])
            weight = transfer_weights(x, y, prior, radius)
            other_mean, other_std = Surrogate(x, y - prior, radius).predict(pool)
            other_mean += self.source.predict(pool, y.shape[1])
            variance = (1 - weight) * std ** 2 + weight * other_std ** 2
            variance += weight * (1 - weight) * (mean - other_mean) ** 2
            std = np.sqrt(variance)
            mean = (1 - weight) * mean + weight * other_mean

        qualified = y[(y[:, 1:] + reserve[1:]).max(axis=1) <= 0, 0] + reserve[0]
        incumbent = best_validation(checks)
        if incumbent is None and len(qualified):
            incumbent = float(qualified.min())
        mean += reserve
        std[:, 1:] = np.hypot(std[:, 1:], .22)
        scores = acquisition(mean, std, incumbent)
        pick = int(np.argmax(scores))
        self.decisions.append(dict(search_observations=len(trace), validation_observations=len(checks),
                                   radius=radius, source_weights=weight.tolist(),
                                   predicted_long_log_energy=float(mean[pick, 0]),
                                   predicted_long_worst_residual=float(np.sinh(mean[pick, 1:]).max())))
        return pool[pick]

    def validate(self, trace, checks):
        checked = {tuple(row["design"]) for row in checks}
        available = [row for row in trace if tuple(row["design"]) not in checked]
        valid = [row for row in available if row["measurement"]["labels"] is not None]
        if not valid:
            return available[0]["design"]
        y = np.array([responses(row["measurement"], 1) for row in valid])
        predicted = y + validation_adjustment(trace, checks, y.shape[1])
        incumbent = best_validation(checks)
        if len(checks) == len(VALIDATE_AFTER) - 1 and incumbent is None:
            chosen = np.argmin(predicted[:, 1:].max(axis=1))
        else:
            chosen = np.argmax(acquisition(predicted, np.broadcast_to(
                [.05, *([.22] * (y.shape[1] - 1))], y.shape), incumbent))
        return valid[chosen]["design"]
