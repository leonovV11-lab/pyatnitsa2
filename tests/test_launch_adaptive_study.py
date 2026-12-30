import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_launch_adaptive_features import NAMES
from test_launch_adaptive_label import G

from research_launch_adaptive_data import WARM_COUNT
from research_launch_adaptive_features import LIFE, STEP
from research_launch_adaptive_fit import REFIT
from research_launch_adaptive_study import export, run
from research_launch_day_source import DAY
from research_launch_okx_source import START


def tape():
    y = np.arange(WARM_COUNT + DAY)[:, None]
    price = np.exp(0.0002 * y * np.array([0.5, 0.1, -0.2]) + np.sin(y / 90.0) * 0.007)
    p = np.tile([1.0, 1.0, 1.0, 1.0, 30000.0, 30000.0, 1.0], (len(y), 3, 1))
    p[:, :, :4] = price[:, :, None]
    p[:, :, 5] = price * p[:, :, 4]
    return p


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = run(START, NAMES, (G,) * 3, tape())

    def test_common_clock_and_outcomes(self):
        s = self.base
        self.assertEqual(len(s.cuts), DAY // STEP)
        self.assertEqual(len(s.model["tick"]), DAY // REFIT)
        y = s.scores
        w = y["tick"] + LIFE > START + DAY
        self.assertEqual(w.sum(), 3 * (LIFE // STEP - 1))
        self.assertTrue(np.array_equal(w, np.isnan(y["net"])))
        self.assertTrue(np.all(y["tick"] >= y["refit"]))
        self.assertTrue(np.all(y["tick"] - y["refit"] < REFIT))
        self.assertEqual(s.books["rank"].summary()["days"], 1)
        self.assertGreater(s.books["rank"].summary()["bought"], 0)

    def test_future_mutation_cannot_change_current_order_or_past_cash(self):
        raw = tape()
        j = DAY // 2
        raw[WARM_COUNT + j :, 0, :4] *= 0.7
        raw[WARM_COUNT + j :, 0, 5] *= 0.7
        other = run(START, NAMES, (G,) * 3, raw)
        for k in ("up", "expected", "rank", "median", "p_win", "p_fill", "x", "limit"):
            y = self.base.scores
            use = y["tick"] <= START + j
            n = use.sum()
            np.testing.assert_array_equal(y[k][use], other.scores[k][:n])
        for k, b in self.base.books.items():
            np.testing.assert_array_equal(
                b.curve[: j + 1], other.books[k].curve[: j + 1]
            )
            self.assertEqual(
                [x for x in b.orders if x["tick"] < START + j],
                [x for x in other.books[k].orders if x["tick"] < START + j],
            )
        # The first path ends immediately *before* the changed bar.
        np.testing.assert_array_equal(
            other.scores["change"][:3], self.base.scores["change"][:3]
        )
        self.assertNotEqual(other.scores["change"][3], self.base.scores["change"][3])

    def test_last_hour_position_affects_cash_but_not_accuracy(self):
        from test_launch_adaptive_book import finish, frame, make, q, scores

        from research_launch_adaptive_study import performance

        b = make()
        while b.next < b.stop - 18:
            b.step(q(b.next), scores(), frame())
        b.step(q(b.next), scores(pick=1), frame())
        acc = finish(b)
        self.assertLess(acc["cash"], 1000.0)
        self.assertEqual(acc["closed"], 1)
        qa = performance(
            b,
            {
                "tick": np.array([b.stop - 18]),
                "asset": np.array([0]),
                "net": np.array([np.nan]),
                "change": np.array([np.nan]),
            },
        )
        self.assertEqual(qa["resolved"], 0)
        self.assertEqual(qa["eligible_orders"], 0)
        self.assertEqual(qa["truncated_candidates"], 1)
        self.assertIsNone(qa["actual_win"])
        self.assertIsNone(qa["estimated_fill"])

    def test_outputs_export_once_without_pickles(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp) / "demo"
            doc = export(d, self.base, {"market": {}}, "sample")
            self.assertTrue((d / "summary.json").exists())
            self.assertEqual(doc, json.loads((d / "summary.json").read_bytes()))
            with np.load(d / "forecasts.npz", allow_pickle=False) as f:
                self.assertEqual(tuple(f["names"]), NAMES)
                self.assertEqual(f["tick"].shape, (144,))
            self.assertEqual(doc["quality"]["all"]["count"], 144)
            self.assertEqual(doc["quality"]["all"]["edge"], 69)
            self.assertRaises(ValueError, export, d, self.base, {}, "sample")
        self.assertRaises(ValueError, run, START, NAMES, (G,) * 3, tape()[:-1])
