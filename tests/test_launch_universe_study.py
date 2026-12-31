"""Frozen gates, annual partitions and shared capital."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research_launch_universe_book import Book
from research_launch_universe_cash import ANNUAL
from research_launch_universe_features import AFTER, DAY, HOUR, LOOKBACK, START, Tile
from research_launch_universe_fit import CALIBRATE
from research_launch_universe_study import (
    aggregate,
    estimate,
    export,
    skill,
    step,
    volume,
)


class Calibrated(unittest.TestCase):
    def test_reliability_counts_and_frozen_allowlist(self):
        z = {
            "tick": np.array([START] * 3),
            "group": np.array([31, 15, 0]),
            "change": np.array([1.0, 2.0, np.nan]),
            "p_up": np.full(3, 0.6),
            "low": np.zeros(3),
            "high": np.full(3, 1.5),
            "net": np.array([0.05, 0.0, np.nan]),
            "fill": np.array([1.0, 0.0, np.nan]),
            "expected": np.ones(3),
            "p_win": np.array([0.7, 0.6, 0.5]),
            "history": np.array([24] * 3),
        }
        stats = aggregate([skill(z)])
        self.assertEqual(stats["all"]["rows"], 3)
        self.assertEqual(stats["all"]["settled"], 2)
        self.assertEqual(stats["all"]["scored"], 1)
        self.assertEqual(stats["all"]["win"], 1)
        self.assertAlmostEqual(stats["all"]["brier"], 0.09)
        self.assertEqual(stats["leaders"]["wins"], 1)
        self.assertEqual(stats["all"]["inside80"], 0.5)
        self.assertEqual(stats["allowed"]["rows"], 1)

    def test_labels_remain_separate_from_account(self):
        names = tuple([f"A{j:02d}-USDT" for j in range(20)] + ["BTC-USDT"])
        a = np.tile(
            [100.0, 101.0, 99.0, 100.0, 10000.0, 1000000.0],
            (LOOKBACK + DAY + AFTER, len(names), 1),
        )
        a[LOOKBACK - HOUR : LOOKBACK, :, 3] = 100.1
        a[LOOKBACK - HOUR : LOOKBACK, 1, 4:6] *= 10
        tile = Tile(START, START + DAY, names, a)
        prior: dict[str, np.ndarray] = {k: np.ones(528) for k in CALIBRATE}
        prior["tick"] = np.arange(START - 528 * HOUR, START, HOUR)
        prior["group"] = np.full(528, 31)
        z, cuts, h = estimate(tile, prior)
        self.assertEqual(len(z["tick"]), 24 * 21)
        self.assertEqual(cuts[0]["leader"], 1)
        self.assertEqual(cuts[0]["allowed"], 1)
        self.assertNotIn("net", set(h) - set(CALIBRATE))
        accounts = {k: Book("universe", k, names, START, START + DAY) for k in ANNUAL}
        z["net"][:] = -999.0
        z["change"][:] = 999.0
        step(tile, z, cuts, accounts)
        self.assertEqual(accounts["gate"].summary()["bought"], 1)
        self.assertEqual(accounts["btc"].summary()["orders"], 1)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            doc = export(out, "universe", "a" * 64, accounts, {}, [])
            self.assertEqual(doc["accounts"]["gate"]["days"], 1)
            self.assertEqual(doc["first_tick"], START)
            self.assertEqual(json.loads((out / "summary.json").read_bytes()), doc)
            self.assertIn("orders.csv", doc["sha256"])

    def test_annual_upper_is_generous_and_not_a_strategy(self):
        self.assertGreaterEqual(volume(123456.0)["max_sales"], 1234.56)
        self.assertTrue(volume(123456.0)["excluded"])
        self.assertFalse(volume(1e20)["excluded"])
