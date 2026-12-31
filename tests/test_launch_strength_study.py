"""End-to-end, offline simulation of rolling cross-sections and isolated controls."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_launch_day_source import origin
from research_launch_panel import read_npz
from research_launch_strength_features import HISTORY, STEP
from research_launch_strength_study import DATES, experiment, run, stream
from research_launch_universe_cash import profile
from research_launch_universe_features import DAY

NAMES = ("AAA-USDT", "BTC-USDT") + tuple(f"C{i:02}-USDT" for i in range(18))
T = origin("2024-12-01")


def data(count=8, change=None):
    for k in range(-HISTORY, count):
        x = np.ones((STEP, len(NAMES), 6))
        px = np.full(len(NAMES), 100 * 1.01 ** (min(k + 1, 0) / 4))
        px[0] = 100 * 1.03 ** (min(k + 1, 0) / 4)
        if k >= 0 and change is not None:
            px[0] = change
        x[:, :, :4] = px[None, :, None]
        x[:, :, 4] = 40000 / px[None, :]
        x[:, :, 5] = 40000
        yield T + k * STEP, x


def simulate(p, g, t=T, n=8):
    return experiment("past", "f" * 64, NAMES, t, t + n * STEP, g, p)


class Replay(unittest.TestCase):
    def test_sessions_horizons_and_costs(self):
        self.assertEqual(
            {k: (b - a) // DAY for k, (a, b) in DATES.items()},
            {"year": 365, "past": 181, "next": 167},
        )
        self.assertEqual(profile("strength", "persistent").lifetime, 7 * DAY)
        self.assertEqual(profile("strength", "one_day").lifetime, DAY)
        self.assertTrue(profile("strength", "protect").impulse)
        self.assertEqual(profile("strength", "zero").fee, 0)
        self.assertEqual(profile("strength", "stress").impact, 0.003)
        self.assertEqual(profile("strength", "late").lag, 2)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample"
            z = simulate(p, data(32), n=32)
            self.assertEqual((z["primary"], z["pairs"]), ("persistent", 20))
            self.assertEqual(len(z["accounts"]), 10)
            self.assertEqual(z["accounts"]["btc"]["bought"], 1)
            self.assertLess(z["accounts"]["persistent"]["final"], 1000)
            self.assertGreater(
                z["accounts"]["zero"]["final"], z["accounts"]["persistent"]["final"]
            )
            self.assertEqual(z["accounts"]["persistent"]["hit"], 0)
            self.assertGreaterEqual(z["quality"]["exposure"]["persistent"], 7)
            with (p / "deals.csv").open() as f:
                trades = list(csv.DictReader(f))
            self.assertEqual(
                next(int(r["trigger"]) for r in trades if r["policy"] == "persistent"),
                T + 7 * DAY,
            )
            self.assertEqual(
                next(int(r["trigger"]) for r in trades if r["policy"] == "one_day"),
                T + DAY,
            )
            self.assertEqual(read_npz(p / "panel.npz")["liquid"].shape, (32, 20))
            self.assertRaises(ValueError, simulate, p, data())

    def test_future_cannot_change_the_first_slate_or_preallocated_amount(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "normal", Path(tmp) / "shock"
            simulate(a, data())
            simulate(b, data(change=90))

            def first(p, key):
                with (p / (key + ".csv")).open() as f:
                    return next(csv.DictReader(f))

            cut = first(a, "cuts")
            self.assertEqual(cut["persistent"], "AAA-USDT")
            self.assertEqual(cut, first(b, "cuts"))
            self.assertEqual(
                first(a, "orders")["reserve"], first(b, "orders")["reserve"]
            )
            self.assertEqual(first(a, "orders")["status"], "bought")
            self.assertEqual(first(b, "orders")["status"], "guard")

    def test_missing_step_early_eof_and_wrong_aggregation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self.assertRaises(ValueError, simulate, p / "short", data(7))
            self.assertRaises(ValueError, simulate, p / "extra", data(9))
            self.assertRaises(ValueError, simulate, p / "offset", data(), T + STEP)
            with patch("research_launch_strength_study.read_seal", return_value={}):
                self.assertRaises(ValueError, run, "past", p, "0" * 64, p / "old")

    def test_utc8_moscow_boundary_and_absent_symbol(self):
        start = T - HISTORY * STEP
        calls = []

        def archive(root, tag, pin, series):
            calls.append((tag, series))
            x = np.zeros((DAY, 2, 6))
            # Only the alignment matters in this test.
            x[:, :, 0] = np.arange(DAY).reshape(-1, 1)
            return ("AAA-USDT", "OUTSIDE-USDT"), x

        pins = {f"2024-11-{i:02}.npz": "f" * 64 for i in range(17, 20)}
        with patch("research_launch_strength_study.day", archive):
            steps = list(
                stream(
                    Path("."), {"sha256": pins}, "past", NAMES, start, start + 4 * STEP
                )
            )
        self.assertEqual(calls, [("2024-11-17", "past"), ("2024-11-18", "past")])
        self.assertEqual([t for t, x in steps], [start + i * STEP for i in range(4)])
        x = np.concatenate([z for _, z in steps])
        np.testing.assert_array_equal(x[:, 0, 0], (np.arange(DAY) + 60) % DAY)
        self.assertTrue(np.isnan(x[:, 1:, :]).all())


if __name__ == "__main__":
    unittest.main()
