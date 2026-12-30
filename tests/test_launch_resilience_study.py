"""Causality and abstention are visible in the complete historical reports."""

import unittest

import numpy as np

from research_launch_day_source import DAY, origin
from research_launch_resilience_fit import intervals, rolling
from research_launch_resilience_study import cuts, samples


def scenario():
    start = origin("2024-07-21")
    t = np.array([a for a, _ in intervals(start)] + [start, start + 6, start + DAY])
    z = {
        "tick": t,
        "asset": np.zeros(len(t), int),
        "local_rank": np.ones(len(t), int),
        "regime": np.ones(len(t), int),
        "group": np.full(len(t), 3),
        "net": np.array([0.02, 0.02, 0.02, -0.01, 0.10, -0.04, np.nan]),
        "event": np.array([1.0, 1.0, 1.0, -1.0, 1.0, -1.0, np.nan]),
        "fill": np.array([1.0] * 6 + [np.nan]),
        "change": np.array([0.03] * 6 + [np.nan]),
    }
    return start, z


class Study(unittest.TestCase):
    def test_same_day_predictions_cannot_use_today_or_future_outcomes(self):
        start, z = scenario()
        a, models = rolling(z, start, start + 2 * DAY)
        z["net"][4:6] = -0.99
        b, _ = rolling(z, start, start + 2 * DAY)
        for key in a:
            np.testing.assert_equal(a[key][:2], b[key][:2], err_msg=key)
        self.assertNotEqual(a["expected"][-1], b["expected"][-1])
        self.assertEqual(models["block_rows"].shape, (2, 4))
        self.assertEqual(models["p_win"].shape, (2, 6))
        self.assertEqual(models["allowed"][0], 1)

    def test_unknown_edge_does_not_count_as_failure_or_success(self):
        start, z = scenario()
        pred, _ = rolling(z, start, start + 2 * DAY)
        s = {**{k: v[4:] for k, v in z.items()}, **pred}
        q = samples(s, np.ones(3, bool))
        self.assertEqual((q["rows"], q["known"], q["wins"], q["filled"]), (3, 2, 1, 2))
        self.assertAlmostEqual(q["win"], 0.5)
        self.assertAlmostEqual(q["p_win"], 0.75)
        self.assertIsNone(samples(s, np.zeros(3, bool))["p_hit"])

    def test_empty_clock_stays_visible_and_bad_inputs_fail(self):
        start, z = scenario()
        pred, m = rolling(z, start, start + 2 * DAY)
        s = {**{k: v[4:] for k, v in z.items()}, **pred}
        c = [
            {
                "tick": t,
                "eligible": int(t in s["tick"]),
                "edge": int(t + 144 > start + 2 * DAY),
                "local_ranked": int(t in s["tick"]),
                "regime": 1,
            }
            for t in range(start, start + 2 * DAY, 6)
        ]
        docs = cuts(c, s, m, start, start + 2 * DAY)
        self.assertEqual(len(docs), 96)
        self.assertEqual(sum(r["raw_ranked"] for r in docs), 3)
        self.assertEqual(docs[3]["ranked"], 0)
        c[0]["tick"] += 6
        self.assertRaises(ValueError, cuts, c, s, m, start, start + 2 * DAY)
