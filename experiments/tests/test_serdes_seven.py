from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from experiments import serdes_phase_measure as measure


class SharedCalibrationTests(TestCase):
    def test_quadratic_can_be_bounded_using_the_same_three_observations(self):
        for vertex, old, new in ((8, 8, 16), (40, 40, 40), (56, 56, 48)):
            with self.subTest(vertex=vertex):
                margins = np.tile(.32 - .00008 * (measure.CODES - vertex)**2, (3, 1))
                probes = [dict(bits=64, energy=.2, margin=margins)] * 3
                packet = dict(bits=512, energy=.22, margin=margins,
                              errors=np.zeros((3, 13), dtype=int), overshoot=.1)
                scores = measure.assess(probes, [packet], measure.QUADRATIC_RX_POLICIES)
                extrapolated, bounded = [scores[policy] for policy in measure.QUADRATIC_RX_POLICIES]
                self.assertEqual((extrapolated["code"], bounded["code"]), (old, new))
                self.assertEqual(extrapolated["probes"], bounded["probes"])
                self.assertEqual(bounded["probes"], [16, 32, 48])
                self.assertEqual(extrapolated["training_tx_pj_link"], bounded["training_tx_pj_link"])
                self.assertEqual(bounded["training_bits_per_lane"], 192)

    def test_joined_transient_passes_each_lane_stream_to_matching_time_window(self):
        cases = measure.development_cases(49101, 12, "validation")[0]
        ui = cases[0].context.lane0.ui
        offsets = np.r_[0, np.cumsum([c.bits + measure.GUARD_BITS for c in cases[:-1]])]
        raw = np.array([[16 * ui, 0.], [17 * ui, 1.]])

        def fake_transient(_, packed):
            left = packed.payload()
            right = replace(packed, third=True).payload()
            self.assertEqual(packed.bits, 3 * 64 + 128 + 3 * measure.GUARD_BITS)
            for case, offset in zip(cases, offsets):
                region = slice(offset, offset + case.bits)
                np.testing.assert_array_equal(left[:, region], case.payload())
                np.testing.assert_array_equal(right[:, region], replace(case, third=True).payload())
            return raw

        def fake_curve(shifted, case):
            index = cases.index(case)
            np.testing.assert_allclose(shifted[:, 0], raw[:, 0] - offsets[index] * ui)
            return case.seed

        with patch.object(measure, "transient", side_effect=fake_transient) as run, \
                patch.object(measure, "curve", side_effect=fake_curve):
            self.assertEqual(measure.joined_packet([1., 4., 2., 2., 2., 5.], cases),
                             [case.seed for case in cases])
        run.assert_called_once()

    def test_probe_cost_is_shared_and_validation_cannot_change_calibration(self):
        margins = np.tile(.3 - .0002 * (measure.CODES - 40.)**2, (3, 1))
        probes = [dict(bits=64, energy=.2, margin=margins)] * 3
        valid = dict(bits=512, energy=.22, margin=np.full((3, 13), .1),
                     errors=np.zeros((3, 13), dtype=int), overshoot=.1)
        a = measure.assess(probes, [valid])
        b = measure.assess(probes, [dict(valid, margin=np.zeros((3, 13)))])
        self.assertEqual(a["quadratic"]["code"], b["quadratic"]["code"])
        self.assertEqual(a["quadratic"]["code"], 40)
        self.assertTrue(a["quadratic"]["all_pass"])
        self.assertFalse(b["quadratic"]["all_pass"])
        self.assertAlmostEqual(a["quadratic"]["training_tx_pj_link"], 115.2)
        self.assertEqual(a["grid"]["training_tx_pj_link"], a["quadratic"]["training_tx_pj_link"])
        self.assertEqual(a["fixed32"]["training_tx_pj_link"], 0)
        self.assertEqual({row["energy"] for row in a.values()}, {.22})
