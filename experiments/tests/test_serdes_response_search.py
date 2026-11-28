import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from experiments.constrained_search import ConstrainedSearch
from experiments.run_serdes_seven import run_arm
from experiments.serdes_phase_measure import d
from experiments.serdes_phase_search import labels
from experiments.serdes_response_search import (
    ENERGY_TRANSFER_ARM, VALIDATE_AFTER, EnergyTransferBO, SourceResponse, responses,
    transfer_weights, validation_adjustment,
)


class SyntheticMeter:
    """A deterministic oracle where long packets require greater drive."""

    def __init__(self):
        self.stages = []

    def evaluate(self, stage, design):
        self.stages.append(stage)
        point = np.asarray(d.encode(design))
        energy = .08 + .23 * point[2] + .03 * point[1]
        margin = .32 * (point[2] - .4) + .08 * point[1]
        losses = [0., .012, .024, .036]
        if stage == "validation":
            losses = [loss + extra for loss in losses for extra in (.02, .03)]
        overshoot = .05
        packets = [dict(margin=margin - loss, overshoot=overshoot) for loss in losses]
        target = labels(energy, min(p["margin"] for p in packets), overshoot)
        return dict(labels=target, feasible=bool(max(target[1:]) <= 0), energy=energy, packets=packets)


class ResponseSearchTests(TestCase):
    def test_long_packets_are_grouped_by_channel_and_only_paired_deltas_update_reserve(self):
        meter = SyntheticMeter()
        design = d.decode([.8, .8, .9, .4, .5, .2]).tolist()
        short = meter.evaluate("search", design)
        long = meter.evaluate("validation", design)
        trace = [dict(design=design, measurement=short)]
        checks = [dict(design=design, measurement=long)]
        self.assertEqual(responses(long, 2).shape, (9,))
        np.testing.assert_allclose(np.sinh(responses(long, 2)[1::2]),
                                   [1 - p["margin"] / .08 for p in long["packets"][1::2]])
        reserve = validation_adjustment(trace, [], 9)
        updated = validation_adjustment(trace, checks, 9)
        np.testing.assert_allclose(3 * updated - 2 * reserve,
                                   responses(long, 2) - responses(short, 1))

    def test_bad_source_is_rejected_by_target_predictions(self):
        x = np.random.default_rng(7).uniform(size=(18, 6))
        signal = np.sin(9 * x[:, 0])[:, None]
        target = np.zeros_like(signal)
        np.testing.assert_array_equal(transfer_weights(x, target, signal, .32), [0.])
        self.assertGreater(transfer_weights(x, signal, signal, .32)[0], .5)

    def test_new_target_knob_does_not_change_source_prediction(self):
        u = np.linspace(0., 1., 8)
        source_points = np.stack((u, u ** 2), axis=1)
        source_values = np.stack((u, u ** 2, -u), axis=1)
        source = SourceResponse(("output", "enable"), ("new_tap", "enable", "output"),
                                source_points, source_values)
        predicted = source.predict(np.array([[.25, .5, .6], [.85, .5, .6], [.25, .1, .9]]), 9)
        np.testing.assert_allclose(predicted[0], predicted[1])
        self.assertFalse(np.allclose(predicted[0], predicted[2]))

    def test_matched_budget_and_long_check_feedback_use_normal_runner(self):
        rng = np.random.default_rng(4)
        x = rng.uniform(size=(50, len(d.NAMES)))
        y = np.array([SyntheticMeter().evaluate("search", d.decode(p))["labels"] for p in x])
        source = SourceResponse(d.NAMES, d.NAMES, x, y)
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ("response_search", "response_transfer"):
                meter = SyntheticMeter()
                run = run_arm(Path(tmp), 31, arm, meter, None, source)
                self.assertEqual(run["target_calls"], {"search": 72, "validation": 24})
                self.assertEqual([row["after_search"] for row in run["validation"]], list(VALIDATE_AFTER))
                self.assertEqual(len({tuple(row["design"]) for row in run["trace"]}), 18)
                self.assertEqual(len({tuple(row["design"]) for row in run["validation"]}), 3)
                self.assertEqual(run["decisions"][4]["validation_observations"], 1)
                self.assertEqual(run["decisions"][7]["validation_observations"], 2)
                self.assertTrue(run["selected"]["measurement"]["feasible"])

    def test_energy_transfer_changes_only_energy_mean(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(size=(18, 2))
        candidates = rng.uniform(size=(20, 2))
        source_x = rng.uniform(size=(100, 2))
        source_y = np.sin(9 * source_x[:, :1])
        source = SourceResponse(("a", "b"), ("a", "b"), source_x, source_y)
        target = np.c_[np.sin(9 * x[:, 0]), x[:, 1] - .6, .2 - x[:, 0]]
        base = ConstrainedSearch(2, 2, 11)
        new = EnergyTransferBO(2, 2, 11, source)
        mean, std = base.predict(x, target, candidates)
        changed, unchanged_std = new.predict(x, target, candidates)
        self.assertGreater(new.source_energy_weight, 0.)
        self.assertFalse(np.allclose(mean[:, 0], changed[:, 0]))
        np.testing.assert_array_equal(mean[:, 1:], changed[:, 1:])
        np.testing.assert_array_equal(std, unchanged_std)
        # Before a feasible incumbent exists, the inherited acquisition only uses quality.
        np.testing.assert_array_equal(base.acquisition(mean, std, [0., 1., 1.]),
                                      new.acquisition(changed, unchanged_std, [0., 1., 1.]))

    def test_energy_transfer_matches_bo_schedule(self):
        rng = np.random.default_rng(4)
        x = rng.uniform(size=(50, len(d.NAMES)))
        y = np.array([SyntheticMeter().evaluate("search", d.decode(p))["labels"][:1] for p in x])
        source = SourceResponse(d.NAMES, d.NAMES, x, y)
        with tempfile.TemporaryDirectory() as tmp:
            traces = []
            for arm in ("constrained_search", ENERGY_TRANSFER_ARM):
                meter = SyntheticMeter()
                run = run_arm(Path(tmp), 31, arm, meter, None, energy_source=source)
                self.assertEqual(meter.stages, ["search"] * 18 + ["validation"] * 3)
                self.assertEqual(run["target_calls"], {"search": 72, "validation": 24})
                self.assertEqual(run["source_calls"], 200 if arm == ENERGY_TRANSFER_ARM else 0)
                traces.append(run["trace"][:8])
            self.assertEqual(*traces)
            self.assertTrue(all(0 <= row["source_energy_weight"] <= 1
                                for row in run["decisions"]))
