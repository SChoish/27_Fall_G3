from pathlib import Path
import tempfile
from unittest import TestCase

import numpy as np

from experiments.run_serdes_seven import run_arm
from experiments.serdes_direction_search import (
    BracketDirectionSearch, SourceDirections, bounded_steps, estimated_long_rows, qualify_step,
)
from experiments.serdes_phase_measure import d
from experiments.tests.test_serdes_response_search import SyntheticMeter


class DirectionTests(TestCase):
    def test_source_vectors_use_matching_roles_and_hold_omitted_knobs_fixed(self):
        source = np.array([[.60, .50], [.30, .50], [.15, .90]])
        bank = SourceDirections(("output", "unmatched"), ("new_tap", "output"),
                                source, np.array([0., -.2, -.6]))
        np.testing.assert_array_equal(bank.propose(np.array([.3, .6])), [[0., -1.]])

    def test_linearized_bound_leaves_reserve_and_respects_box(self):
        direction = np.array([[1., 0.], [-1., 0.], [0., 1.]])
        slopes = np.array([[.4, -.2], [0., .2], [.5, 0.]])
        bound, _ = bounded_steps(np.array([.85, .3]), direction, slopes, np.array([-.1, -.01]), .4)
        np.testing.assert_allclose(bound, [.1125, 0., .09])
        self.assertTrue(((np.array([-.1, -.01]) + bound[:, None] * slopes) <= 0).all())

    def test_long_results_override_the_same_short_measurement(self):
        meter = SyntheticMeter()
        design = d.decode([.6, .3, .8, .3, .5, .2]).tolist()
        trace = [dict(design=design, measurement=meter.evaluate("search", design))]
        check = dict(design=design, measurement=meter.evaluate("validation", design))
        _, short, corrected = estimated_long_rows(trace, [check])
        self.assertGreater(corrected[0, 1], short[0, 1])
        check["measurement"]["labels"] = None
        _, _, corrected = estimated_long_rows(trace, [check])
        self.assertTrue(np.isinf(corrected[:, 1:]).all())

    def test_bracket_uses_first_crossing_and_keeps_reserve(self):
        passing = np.array([-.40, -.15, -.80])
        failed = np.array([.60, .60, -.90])
        # The second constraint crosses at .2, before the first at .4.
        fraction = qualify_step(passing, failed, radius=.2, distance=.5)
        self.assertAlmostEqual(fraction, .12)
        np.testing.assert_allclose(passing + fraction * (failed - passing), [-.28, -.06, -.812])

    def test_failure_shrinks_the_same_measured_ray(self):
        meter = SyntheticMeter()
        good = np.array([.5, .5, .8, .5, .5, .5])
        bad = np.array([.5, .5, .4, .5, .5, .5])
        def row(point):
            design = d.decode(point).tolist()
            return dict(point=point.tolist(), design=design, measurement=meter.evaluate("search", design))
        trace = [row(good), row(bad)]
        method = BracketDirectionSearch(41)
        method.record(trace[:1], [], bad, 0, "source", None)
        method.observe(trace)
        proposal = method.ask(trace, [])
        self.assertEqual(method.decisions[-1]["direction"], "refine")
        self.assertEqual(method.decisions[-1]["endpoint_step"], 2)
        np.testing.assert_array_equal(proposal[[0, 1, 3, 4, 5]], good[[0, 1, 3, 4, 5]])
        self.assertTrue(bad[2] < proposal[2] < good[2])
        self.assertLessEqual(good[2] - proposal[2], .072 + 1e-12)

    def test_two_modes_use_normal_runner_and_the_same_budget(self):
        rng = np.random.default_rng(4)
        x = rng.uniform(size=(50, len(d.NAMES)))
        energy = np.array([SyntheticMeter().evaluate("search", d.decode(p))["labels"][0] for p in x])
        bank = SourceDirections(d.NAMES, d.NAMES, x, energy)
        with tempfile.TemporaryDirectory() as temp:
            trials = []
            for arm in ("direction_search", "direction_transfer", "bracket_search", "bracket_transfer"):
                meter = SyntheticMeter()
                result = run_arm(Path(temp), 41, arm, meter, None, source_directions=bank)
                trials.append(result)
                self.assertEqual(result["target_calls"], {"search": 72, "validation": 24})
                self.assertEqual([row["after_search"] for row in result["validation"]], [12, 15, 18])
                self.assertEqual(len({tuple(row["design"]) for row in result["trace"]}), 18)
                self.assertTrue(result["selected"]["measurement"]["feasible"])
                self.assertEqual(result["source_calls"], 200 if arm.endswith("_transfer") else 0)
            self.assertTrue(all(result["trace"][:8] == trials[0]["trace"][:8] for result in trials))
            self.assertTrue(any(row.get("source_candidates", 0) > 0 for row in trials[1]["decisions"]))
