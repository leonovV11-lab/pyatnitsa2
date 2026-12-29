"""Past-only state, shared calendar and sealed out-of-time OKX results."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_launch_okx_book import config

from research_launch_day_source import DAY
from research_launch_okx_book import POLICIES
from research_launch_okx_fills import HORIZON
from research_launch_okx_source import START, WARM
from research_launch_okx_study import export, replay


def inputs():
    names = ("A", "BTC", "C")
    n = START + DAY - WARM
    a = np.ones((n, 3, 7))
    a[:, :, :4] = 10.0
    a[:, :, 4] = 2000.0
    a[:, :, 5] = 20000.0
    return names, config(3)[1], a


class Walk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = inputs()
        cls.replayed = replay(*cls.data)

    def test_forecasts_right_edge_and_prior_only(self):
        r = self.replayed
        z = r.scores
        self.assertEqual(len(z["tick"]), 24 * 3)
        self.assertTrue(np.all(z["times"] <= z["tick"][:, None] - HORIZON))
        self.assertEqual(int(np.isfinite(z["change"]).sum()), 19 * 3)
        self.assertEqual(len(r.ceiling), 4)
        self.assertEqual(len(r.history["tick"]), (84 * 6 + 19) * 3)
        for k in POLICIES:
            self.assertEqual(r.books[k].summary()["days"], 1)
        self.assertEqual(r.books["analog"].summary()["orders"], 0)
        self.assertEqual(r.books["forced"].summary()["orders"], 12)
        self.assertLess(r.books["forced"].summary()["final"], 1000.0)

    def test_future_mutation_excluded_from_ranks_and_reserves(self):
        names, g, z = inputs()
        edge = START - WARM + 12 * 12
        z[edge:, :, :4] *= 2
        z[edge:, :, 5] *= 2
        q = replay(names, g, z)
        before = self.replayed.scores["tick"] <= START + 144
        for k in [
            "price",
            "score",
            "times",
            "symbols",
            "up",
            "high",
            "low",
            "rank",
            "liquid",
            "carry",
            "p_win",
            "old",
            "recent",
        ]:
            np.testing.assert_array_equal(
                self.replayed.scores[k][before], q.scores[k][before]
            )
        self.assertFalse(
            np.array_equal(
                self.replayed.scores["change"][before], q.scores["change"][before]
            )
        )
        self.assertEqual(
            q.books["forced"].orders[6]["reserve"],
            self.replayed.books["forced"].orders[6]["reserve"],
        )
        self.assertNotEqual(
            q.books["forced"].orders[6]["status"],
            self.replayed.books["forced"].orders[6]["status"],
        )

    def test_audit_outputs_count_and_no_overwrite(self):
        with TemporaryDirectory() as t:
            p = Path(t) / "test"
            info = export(p, self.replayed, {"market": {}})
            self.assertEqual(info, json.loads((p / "summary.json").read_bytes()))
            self.assertEqual(info["quality"]["all"]["count"], 72)
            self.assertEqual(info["quality"]["all"]["known"], 57)
            self.assertEqual(info["quality"]["eligible_assets"], 3)
            self.assertEqual(info["bounds"]["days"], 1)
            self.assertRaises(ValueError, export, p, self.replayed, {"market": {}})
            self.assertTrue((p / "deals.csv").exists())
            self.assertTrue((p / "training.npz").exists())

    def test_missing_clock_rejected(self):
        n, g, x = inputs()
        self.assertRaises(ValueError, replay, n, g, x[:-1])
