"""Independent model and signed window checks must catch altered outputs."""

import unittest

import numpy as np
from test_launch_flow_study import exercise

from research_launch_flow_tape import exposure
from research_launch_flow_verify import validate, window


class Validate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = exercise(True)

    def test_full_fit_and_control_then_corrupted_predictions(self):
        s = self.s
        result = validate(s.train, s.scores, s.model, s.start, s.stop)
        self.assertEqual(result["checked"], 192)
        self.assertEqual(result["weights"], 16)
        self.assertLess(result["max_weight_error"], 1e-10)
        for key in (
            "rank",
            "all_rank",
            "expected",
            "flow",
            "prior_win",
            "plain_p_fill",
            "refit",
            "plain_low",
        ):
            z = {**s.scores, key: s.scores[key].copy()}
            z[key][0] += 1
            self.assertRaises(
                ValueError, validate, s.train, z, s.model, s.start, s.stop
            )

    def test_corrupt_calibration_and_censoring(self):
        s = self.s
        m = {**s.model, "shift": s.model["shift"].copy()}
        m["shift"][0, 0] += 0.01
        self.assertRaises(ValueError, validate, s.train, s.scores, m, s.start, s.stop)
        z = {**s.scores, "net": s.scores["net"].copy()}
        z["net"][-1] = 0.0
        self.assertRaises(ValueError, validate, s.train, z, s.model, s.start, s.stop)

    def test_volume_balance_matches_aggregate_and_disallows_holes(self):
        z = np.tile(np.asarray([200.0, 155.0, 45.0, 7.0, 1.0]), (91, 2, 1))
        z[60, 1] = [100.0, 55.0, 45.0, 17.0, 2.0]
        np.testing.assert_allclose(window(z, 80), exposure(z, 80))
        z[79] = np.nan
        self.assertTrue(np.isfinite(window(z, 80)).all())
        z[78] = np.nan
        self.assertTrue(np.isnan(window(z, 80)).all())
