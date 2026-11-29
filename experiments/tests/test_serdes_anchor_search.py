import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np

from experiments.run_serdes_seven import run_arm
from experiments.serdes_anchor_search import EARLY, LATE, SCHEDULES, AnchorSearch, ChangeMixer, long_prediction
from experiments.tests.test_serdes_response_search import SyntheticMeter


class PacketMeter(SyntheticMeter):
    def evaluate(self, stage, design):
        result = super().evaluate(stage, design)
        for packet in result["packets"]:
            packet["energy"] = result["energy"]
        return result


class AnchorSearchTests(TestCase):
    def test_each_short_change_adjusts_its_two_long_payloads(self):
        dx = np.array([[.1, .2, .3, .4, .5, .6, .7, .8, .9]])
        long_center = np.arange(17) / 20
        margin = np.tile([1.25, .5], (8, 1))
        result = long_prediction(dx, long_center, margin, np.array([.1]))[0]
        quality = (result - long_center)[1:].reshape(-1, 2)
        expected = np.repeat(dx[0, 1:].reshape(4, 2), 2, axis=0) - .1 * margin
        self.assertAlmostEqual(result[0], .1)
        np.testing.assert_allclose(quality, expected)

    def test_adaptation_uses_source_only_on_improved_quantities(self):
        mixer = ChangeMixer(3)
        actual = np.array([-.05, -.12, .06])
        target = np.array([.01, -.10, .04])
        source = np.array([-.05, .12, .06])
        for _ in range(3):
            mixer.observe(actual, (target, source), np.array([0., .05, .05]), np.ones(3))
        weights = mixer.weights()
        self.assertGreater(weights[0], 0.)
        self.assertEqual(weights[1], 0.)
        self.assertGreater(weights[2], 0.)

    def test_failed_long_packet_cannot_replace_anchor(self):
        a, b = [.5] * 6, [.55] * 6
        first = dict(energy=.2, feasible=True, labels=[0., 0.], packets=[
            dict(energy=.2, margin=.09, overshoot=.1)] * 8)
        failed = dict(energy=.18, feasible=False, labels=[0., 0.], packets=[
            dict(energy=.18, margin=.075, overshoot=.1)] * 8)
        short = dict(first, packets=first["packets"][:4])
        trace = [dict(design=x, point=x, measurement=short) for x in (a, b)]
        checks = [dict(design=x, measurement=measurement) for x, measurement in ((a, first), (b, failed))]
        search = AnchorSearch(70)
        before = search.penalty.copy()
        search.observe_long(trace, checks)
        self.assertEqual(search.best_long(checks)["design"], a)
        self.assertEqual(search.radius, .05)
        self.assertTrue(np.all(search.penalty >= before))
        np.testing.assert_allclose(search.retry[0], [.525] * 6)

    def test_matched_budget_uses_the_configured_long_schedule(self):
        with tempfile.TemporaryDirectory() as folder:
            prefix = []
            for arm in (EARLY, LATE):
                meter = PacketMeter()
                result = run_arm(Path(folder), 70, arm, meter, None)
                self.assertEqual(result["target_calls"], {"search": 72, "validation": 24})
                self.assertEqual([row["after_search"] for row in result["validation"]], list(SCHEDULES[arm]))
                seen = []
                for check in result["validation"]:
                    seen.append(check)
                    winners = [r["measurement"]["energy"] for r in seen if r["measurement"]["feasible"]]
                    best = AnchorSearch.best_long(seen)
                    if winners:
                        self.assertEqual(best["measurement"]["energy"], min(winners))
                    else:
                        self.assertIsNone(best)
                for decision in result["decisions"]:
                    self.assertLessEqual(decision["distance"], decision["radius"] + 1e-12)
                prefix.append(result["trace"][:8])
            self.assertEqual(*prefix)
