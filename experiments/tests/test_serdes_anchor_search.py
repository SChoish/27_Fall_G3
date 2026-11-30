import tempfile
from pathlib import Path
from unittest import TestCase
from types import SimpleNamespace

import numpy as np

from experiments.collect_tx_deltas import outputs
from experiments.run_serdes_seven import fingerprint, run_arm
from experiments.run_pdk_delta_transfer import development_frames, development_layout, screened_search, stress_order
from experiments.serdes_anchor_search import (
    EARLY, LATE, SCHEDULES, AnchorSearch, ChangeMixer, constrained_move, long_prediction,
)
from experiments.serdes_budget_checkpoints import checkpoint_locks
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

    def test_constrained_direction_spends_margin_reserve_without_crossing_floor(self):
        # Shrinking the first control saves more energy, but consumes margin.
        anchor = np.array([.5, .5])
        gradients = np.array([[2., 1.], [1., 0.]])
        move = constrained_move(anchor, .1, gradients, np.array([.07]), np.array([.2]))
        np.testing.assert_allclose(move, [-.05, -.1], atol=1e-10)

    def test_source_derivatives_use_legal_one_sided_points_at_bounds(self):
        search = AnchorSearch(70, stress_slots=(2, 3), linear_directions=True)
        anchor = np.array([0., 1.])
        history = anchor[None, :]
        gradients = np.zeros((2, 13))
        gradients[:, 0] = [-1., 0.]
        long_center = np.ones(25)
        weights = np.r_[1., np.zeros(12)]

        def source(points):
            self.assertTrue(((points >= 0.) & (points <= 1.)).all())
            delta = np.zeros((len(points), 13))
            delta[:, 0] = (points - anchor) @ np.array([2., 1.])
            return delta

        points = search.direction_candidates(anchor, history, gradients, long_center, source, weights)
        np.testing.assert_allclose(points, [[0., .9], [0., .95]], atol=1e-10)

    def test_calibrated_direction_respects_joint_width_budget_and_short_packet(self):
        search = AnchorSearch(70, stress_slots=(2, 3), linear_directions=True, calibrated_directions=True)
        anchor = np.array([.5, .5])
        gradients = np.zeros((2, 13))
        gradients[:, 0] = [2., 1.]
        gradients[0, 9] = 1.
        short = np.ones(13)
        short[9] = .29  # Only .04 slack left after the .25 reserve.
        points = search.direction_candidates(anchor, anchor[None, :], gradients, np.ones(25), None,
                                             np.zeros(13), short)
        np.testing.assert_allclose(points - anchor, [[-.04, -.06], [-.02, -.03]], atol=1e-10)

    def test_calibrated_direction_shrinks_on_short_failure_with_correct_energy(self):
        search = AnchorSearch(70, linear_directions=True, calibrated_directions=True)
        search.direction_pending = (1., -.1)
        decision = dict(step_l1=.1, direction_l1_budget=.1)
        search.observe_direction(np.array([.9]), decision, False)
        self.assertEqual(search.direction_radius, .05)
        self.assertAlmostEqual(decision["direction_energy_ratio"], 1.)
        search.direction_pending = (1., -.1)
        search.observe_direction(np.array([.9]), dict(step_l1=.05, direction_l1_budget=.05), True)
        self.assertEqual(search.direction_radius, .0625)

    def test_backtracking_uses_one_half_step_after_an_energy_saving_stress_failure(self):
        search = AnchorSearch(70, stress_slots=(2, 3), proactive_center=True, linear_directions=True,
                              calibrated_directions=True, backtrack_directions=True)
        anchor, trial = [.5] * 7, [.4, *([.5] * 6)]
        good = dict(energy=2., margin=.15, overshoot=.1, lane_margins=[.15, .2, .2])
        failed = dict(good, energy=1.9, margin=.04, lane_margins=[.04, .2, .2])
        short = dict(labels=[0., 0.], feasible=True, energy=2., packets=[good] * 4)
        long = dict(short, packets=[good] * 8)
        trace = [dict(design=x, point=x, measurement=short) for x in (anchor, [.7] * 7, [.3] * 7)]
        trace.append(dict(design=trial, point=trial, measurement=dict(short, feasible=False, packets=[failed] * 4)))
        search.direction_pending = (np.log(2.), np.log(.95))
        search.decisions.append(dict(anchor=1, step_l1=.1, direction_l1_budget=.1))
        search.observe_short(trace)
        point = search.ask(trace, [dict(design=anchor, measurement=long)])
        np.testing.assert_allclose(point, [.45, *([.5] * 6)], atol=1e-12)
        self.assertTrue(search.decisions[-1]["backtracked"])
        self.assertIsNone(search.backtrack_move)

    def test_source_guard_only_lowers_stress_center_predictions(self):
        search = AnchorSearch(70, stress_slots=(2, 3))
        target = np.zeros((2, 13))
        adapted = np.ones_like(target)
        adapted[0, 9] = -.6
        weights = np.r_[.5, np.zeros(12)]
        guarded = search.combine_changes(target, adapted, weights, guard=True)
        self.assertEqual(guarded[0, 9], -.6)
        self.assertEqual(guarded[1, 9], 0.)
        np.testing.assert_allclose(guarded[:, 0], .5)
        np.testing.assert_allclose(guarded[:, [1, 2, 3, 10, 11]], 0.)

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

    def test_stress_failure_triggers_center_recovery(self):
        search = AnchorSearch(70, stress_slots=(2, 3))
        anchor, candidate = [.5] * 7, [.55] * 7
        packet = dict(energy=2., margin=.13, overshoot=.1, lane_margins=[.13, .2, .2])
        rows = [dict(packet) for _ in range(4)]
        rows[2].update(margin=.06, lane_margins=[.06, .2, .2])
        search.decisions.append({"anchor": 1})
        search.observe_short([dict(point=anchor), dict(point=candidate, measurement=dict(
            labels=[0., 0.], feasible=False, packets=rows))])
        self.assertTrue(search.recovery)
        self.assertEqual(search.retry, [])
        self.assertEqual(search.stress_columns(13), [9, 12])
        self.assertEqual(search.stress_columns(25), [15, 18, 21, 24])
        y = np.full((3, 13), .5)
        y[:, 0] = [.05, -.05, -.1]
        y[:, 9] = [.9, .4, .2]
        self.assertEqual(search.pick(y, 0.), 1)

    def test_development_stress_uses_correlated_rc_and_rlc(self):
        domain = SimpleNamespace(nominal_vdd=3.3, coarse_latency_ui=1.)
        layout = development_layout(49101, [12, 11, 14, 9], 49131)
        frames = development_frames(domain, layout)
        self.assertEqual(len(frames["search"]), 4)
        self.assertEqual(len(frames["validation"]), 8)
        stress = [row[-1] for row in frames["search"][2:]]
        self.assertEqual([p.context.lane0.inductance_nh > 0 for p in stress], [False, True])
        for packet in stress + [row[-1] for row in frames["validation"][4:]]:
            self.assertTrue(packet.correlated)
            self.assertTrue(2.24 <= packet.context.lane0.rate_gbps <= 2.38)
            self.assertTrue(.085 <= packet.context.coupling_pf <= .105)

    def test_budget_checkpoint_uses_only_completed_long_checks(self):
        runs = [{
            "seed": 5, "arm": "target_only",
            "trace": [{"measurement": {"packets": [None] * 4}}] * 18,
            "validation": [
                dict(after_search=step, design=[float(step)], measurement=dict(
                    labels=[energy, 0., 0.], packets=[None] * 8, feasible=True))
                for step, energy in zip((8, 13, 18), (.2, .1, 0.))
            ],
        }]
        _, checkpoints = checkpoint_locks(runs)
        self.assertEqual([(r["budget"], r["design"]) for r in checkpoints],
                         [(68, fingerprint([13.])), (96, fingerprint([18.]))])

    def test_stress_screen_skips_normal_packets_and_preserves_the_measured_margin(self):
        packet = dict(energy=2., lane_margins=[.06, .1, .1])
        meter = SimpleNamespace(stress_slots=(2, 3))
        calls = []

        def evaluate(stage, design, *, slots=None):
            calls.append(slots)
            return dict(feasible=False, packets=[packet, packet])

        meter.evaluate = evaluate
        measured = screened_search(meter, [1.], remaining=4)
        self.assertEqual(calls, [(2, 3)])
        self.assertIsNone(measured["labels"])
        self.assertEqual(measured["screen_reason"], "stress")
        self.assertEqual(AnchorSearch(70, stress_slots=(2, 3)).stress_margin(measured), .06)

    def test_stress_screen_checkpoint_uses_calls_instead_of_design_count(self):
        def row(calls):
            return dict(measurement=dict(packets=[None] * calls))

        def check(stop, cumulative_calls, energy):
            return dict(design=[energy], after_search=stop, cumulative_calls=cumulative_calls,
                        measurement=dict(labels=[energy, 0., 0.], feasible=True, packets=[None] * 8))

        run = dict(seed=2, arm="target_only", trace=[row(4)] * 8 + [row(2)] * 4 + [row(4)] * 8,
                   validation=[check(8, 40, 3.), check(15, 68, 2.), check(20, 96, 1.)])
        _, checkpoints = checkpoint_locks([run])
        self.assertEqual([r["chosen_after_search"] for r in checkpoints], [15, 20])

    def test_serial_stress_screen_learns_first_slot_and_stops_after_its_failure(self):
        packets = [dict(all_pass=True)] * 3 + [dict(all_pass=False)]
        trace = [dict(measurement=dict(packets=packets)) for _ in range(8)]
        order = stress_order(trace, (2, 3))
        self.assertEqual(order, (3, 2))
        meter = SimpleNamespace(stress_slots=(2, 3))
        calls = []

        def evaluate(stage, design, *, slots=None):
            calls.append(slots)
            return dict(feasible=False, packets=[packets[i] for i in slots])

        meter.evaluate = evaluate
        row = screened_search(meter, [1.], 3, first_slot=order[0])
        self.assertEqual(calls, [(3,)])
        self.assertEqual(row["packet_slots"], [3])
        self.assertEqual(row["screen_reason"], "stress")

    def test_source_center_label_uses_victim_lane(self):
        packet = dict(energy=.25, margin=.06, lane_margins=[.12, .06, .16], overshoot=.1)
        self.assertAlmostEqual(outputs(packet, center=True)[1], .5)
        self.assertAlmostEqual(outputs(packet)[1], -.25)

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
