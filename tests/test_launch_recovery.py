import unittest

import numpy as np

from research_launch_panel import COLUMNS
from research_launch_paths import (
    LIMIT,
    LOST,
    PROTECT,
    STOP,
    TRAIL,
    WINDOW,
    paths,
    rates,
)
from research_launch_recovery import pressure, setup, tape_choice


def bars():
    x = np.ones((WINDOW, 1, 9))
    x[:, :, :4] = 100.0
    return x


class Recovery(unittest.TestCase):
    def test_profit_is_trigger_not_a_guaranteed_fill(self):
        x = bars()
        x[1, 0, 3] = 101.5
        x[2, 0, 3] = 100 * rates(1)[2] / rates(1)[3]
        x[4, 0, 0] = 99.0
        self.assertEqual(paths(x, np.array([100.0]))["why"][0], LIMIT)
        r = paths(x, np.array([100.0]), protect=True)
        self.assertEqual(r["why"][0], PROTECT)
        self.assertEqual(r["exit"][0], 4)
        self.assertLess(r["net"][0], 0.0)
        x[4:10] = np.nan
        r = paths(x, np.array([100.0]), protect=True)
        self.assertEqual(r["why"][0], LOST)
        self.assertEqual(r["net"][0], -1.0)

    def test_priority_and_delay(self):
        x = bars()
        ref = np.array([100.0])
        for peak, close, why in [
            (101.0, 100.0, LIMIT),
            (102.0, 97.5, STOP),
            (103.0, 100.0, TRAIL),
            (102.0, 100.0, PROTECT),
        ]:
            x[3, 0, 3] = peak
            x[4, 0, 3] = close
            r = paths(x, ref, lag=3, protect=True)
            self.assertEqual(r["why"][0], why)
            if why != LIMIT:
                self.assertEqual(r["exit"][0], 8)
        self.assertEqual(paths(x, ref, lag=3)["why"][0], LIMIT)

    def test_recovery_thresholds_and_order(self):
        features = np.zeros((5, len(COLUMNS)))
        names = np.array(["A", "B", "C", "D", "E"])
        volume = np.array([1.0, 2.0, 2.0, 2.0, 3.0])
        for f, value in [
            ("r4h", -0.03),
            ("residual_4h", -0.025),
            ("turnover_change", 0.1),
            ("r1h", -0.005),
            ("flow_change", 0.01),
            ("r15m", 0.0025),
            ("flow_15m", 0.05),
        ]:
            features[:, COLUMNS.index(f)] = value
        features[3, COLUMNS.index("flow_change")] = 0.02
        features[4, COLUMNS.index("r1h")] = 0.00751
        self.assertEqual(setup(features, names, volume), [3, 1, 2, 0])
        for field in ("r15m", "flow_change", "flow_15m", "turnover_change"):
            altered = features.copy()
            altered[:, COLUMNS.index(field)] = 0.0
            self.assertEqual(setup(altered, names, volume), [])

    def test_depth_never_infers_missing_as_balance(self):
        self.assertTrue(pressure([0.0, 20.0, 10]))
        for row in ([np.nan, np.nan, 0], [0.1, 105.0, 9], [-0.1, 45.0, 12]):
            self.assertFalse(pressure(row))

    def test_depth_coverage_control_and_frozen_rank(self):
        from research_launch_recovery import select

        d = {
            "tick": np.array([0, 0, 48, 96, 144]),
            "rank": np.array([2, 1, 1, 1, 1]),
            "scored": np.array([1, 1, 1, 1, 0], bool),
            "fixed": np.array([0, 1, 0, 1, 0]),
        }
        depth = np.array(
            [[0.0, 1.0, 10], [-0.01, 1.0, 10], [np.nan, np.nan, 1], [0.4, 1.0, 12]],
            float,
        )
        self.assertEqual(select(d, depth, "recovery"), {0: [1, 0]})
        self.assertEqual(select(d, depth, "available"), {0: [1, 0], 48: [2]})
        self.assertEqual(select(d, depth, "neither"), {0: [1, 0], 48: [2], 96: [3]})
        self.assertEqual(select(d, depth, "fixed"), {0: [1], 96: [3]})
        self.assertEqual(select(d, depth, "stress"), select(d, depth, "recovery"))
        with self.assertRaises(ValueError):
            select(d, depth, "bad")

    def test_lookups_are_exact(self):
        self.assertEqual(tape_choice(0).name, "study")
        self.assertEqual(str(tape_choice(-29).parent), "prior11")
        self.assertEqual(str(tape_choice(103).parent), "stub10")
        with self.assertRaises(ValueError):
            tape_choice(-1)
