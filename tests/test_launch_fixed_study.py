"""The fixed-budget analysis cannot recycle future cash or drop a silent day."""

from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import research_launch_fixed_study as study
from research_launch_universe_book import stamp_origin

START = stamp_origin() + 20000 * 288
NAMES = ("ONE-USDT", "TWO-USDT")


def tape():
    x = np.ones((576, 2, 6), float)
    x[:, :, 4:] = 50000
    return x


def signal(offset, idx=0, hour=600000.0):
    return study.Alert(START + offset, idx, 1.0, hour)


class TestFixedDaily(unittest.TestCase):
    def test_cutoffs_depth_order_and_cash(self):
        x = tape()
        x[:220, 1, 4:] = 0
        books, recs = study.daily(
            START,
            NAMES,
            x,
            {
                START: [signal(0), signal(0, 1)],
                START + 204: [signal(204)],
                START + 205: [signal(205, 1)],
                START + 276: [signal(276)],
            },
        )
        self.assertEqual(len(recs), 20)
        for a in recs:
            key = a["policy"]
            if a["tick"] == START and a["symbol"] == NAMES[1]:
                self.assertEqual(
                    a["status"], "small" if key in ("ready", "depth") else "bought"
                )
            if a["tick"] == START + 204:
                self.assertEqual(a["status"], "bought")
            if a["tick"] == START + 205:
                self.assertEqual(
                    a["status"], "late" if key in ("window", "ready") else "bought"
                )
            if a["tick"] == START + 276:
                self.assertEqual(a["status"], "late")
                self.assertEqual((a["upper"], a["order"]), (0.0, -1))
        for b in books.values():
            self.assertEqual(len(b.curve), 289)
            self.assertLess(b.cash, 1000.0)
            self.assertFalse(b.held)
            self.assertEqual(b.skipped, 0)

    def test_hindsight_does_not_choose_reservation_or_fill(self):
        left = tape()
        right = tape()
        right[293:328, 0, :4] = 3.0
        right[293:328, 0, 5] *= 3.0
        a, ra = study.daily(START, NAMES, left, {START: [signal(0)]})
        b, rb = study.daily(START, NAMES, right, {START: [signal(0)]})
        self.assertEqual(a["ready"].orders, b["ready"].orders)
        self.assertEqual(a["ready"].fills[0], b["ready"].fills[0])
        self.assertLess(ra[0]["upper"], rb[0]["upper"])
        self.assertAlmostEqual(ra[0]["upper"], 1e-8)

    def test_day_begins_at_zero_positions_including_no_signals(self):
        x = tape()
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "fresh"

            def play():
                return study.simulate(
                    p,
                    "past",
                    NAMES,
                    START,
                    START + 576,
                    [(START, 288, x), (START + 288, 288, x)],
                    {START: [signal(0)]},
                    "a" * 64,
                    "b" * 64,
                    None,
                )

            doc = play()
            self.assertEqual(doc["quality"]["immediate"], 1)
            for info in doc["accounts"].values():
                self.assertEqual((info["days"], info["hit"], info["flat"]), (2, 0, 1))
                self.assertEqual(info["upper_excluded"], 2)
                self.assertLess(info["mean"], 0)
            with np.load(p / "equity.npz", allow_pickle=False) as q:
                self.assertEqual(q["ready"].shape, (2, 289))
                self.assertEqual(q["ready"][0, 0], q["ready"][1, 0])
                self.assertTrue((q["base"][1, :] == 1000).all())
            for name, sha in doc["sha256"].items():
                self.assertEqual(
                    hashlib.sha256((p / name).read_bytes()).hexdigest(), sha
                )
            with (p / "days.csv").open() as h:
                data = list(csv.DictReader(h))
            self.assertEqual(len(data), 8)
            self.assertEqual(data[-1]["start"], "1000.0")
            with self.assertRaises(ValueError):
                play()

    def test_inconsistent_or_missing_context(self):
        bad = tape()
        bad[30, 0, 5] = np.nan
        for raw in (bad, tape()[:575]):
            with self.assertRaises(ValueError):
                study.daily(START, NAMES, raw, {START: [signal(0)]})
        with self.assertRaises(ValueError):
            study.daily(START, NAMES, tape(), {START: [signal(0, hour=111.0)]})

    def test_sealed_decisions_no_leakage(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            body = (
                "tick,symbol,kind,reference,hour,origin,rank\n"
                f"{START},{NAMES[0]},immediate,1.0,600000,{START},1\n"
                f"{START + 1},{NAMES[0]},reclaim,1.0,600000,{START},1\n"
            ).encode()
            table = p / "decisions.csv"
            table.write_bytes(body)
            doc = {
                "study": "timeout",
                "previous_sha256": "a" * 64,
                "first_tick": START,
                "stop_tick": START + 288,
                "pairs": len(NAMES),
                "quality": {
                    "series": "past",
                    "slices": 288,
                    "immediate": 1,
                    "reclaim": 1,
                },
                "sha256": {"decisions.csv": hashlib.sha256(body).hexdigest()},
            }

            def feed():
                src = json.dumps(doc).encode()
                (p / "summary.json").write_bytes(src)
                return study.alerts(
                    p,
                    hashlib.sha256(src).hexdigest(),
                    "past",
                    "a" * 64,
                    None,
                    START,
                    START + 288,
                    NAMES,
                )

            self.assertEqual(feed(), {START: [signal(0)]})
            table.write_bytes(body + b"\n")
            with self.assertRaises(ValueError):
                feed()
            table.write_bytes(body)
            doc["quality"]["series"] = "year"
            with self.assertRaises(ValueError):
                feed()
