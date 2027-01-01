"""Check the evidence boundary, chronology and classification of hindsight only."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_launch_day_source import origin
from research_launch_day_study import file_hash
from research_launch_oracle_study import alerts, classify, simulate

FIRST = origin("2024-09-10")


class EvidenceTest(unittest.TestCase):
    def test_strict_outcomes(self):
        self.assertEqual(classify(0.0, 1049.999), "excluded")
        self.assertEqual(classify(8.0, 1050.0), "unknown")
        self.assertEqual(classify(50.001, None), "possible")
        for p, b in (
            (50.0, 1049.0),
            (0.0, None),
            (50.0, None),
            (-0.1, 1000.0),
            (0.0, float("nan")),
        ):
            with self.assertRaises(ValueError):
                classify(p, b)

    def test_output_atomic_and_sorted(self):
        names = ("X-USDT",)
        x = np.ones((864, 1, 6))
        x[:, :, 4:] = 40000
        x[291, 0, :4] = 1.3
        x[291, 0, 5] = 52000
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "one"
            s = simulate(
                out,
                "earlier",
                names,
                FIRST,
                FIRST + 576,
                [(FIRST, x[:576]), (FIRST + 288, x[288:])],
                {FIRST: [(0, 0)]},
                {"extra": "b" * 64},
                "a" * 64,
            )
            self.assertEqual(s["sha256"]["paths.csv"], file_hash(out / "paths.csv"))
            with (out / "days.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 8)
            self.assertEqual(
                [r["status"] for r in rows[:4]],
                ["possible", "possible", "excluded", "possible"],
            )
            self.assertTrue(all(r["status"] == "excluded" for r in rows[4:]))
            with (out / "weights.csv").open() as f:
                weights = list(csv.DictReader(f))
            self.assertEqual(len(weights), 5)
            self.assertEqual(len(weights[0]), 291)
            self.assertEqual(float(weights[-1]["f288"]), 1)
            with self.assertRaises(ValueError):
                simulate(
                    out, "earlier", names, FIRST, FIRST + 288, [], {}, {}, "a" * 64
                )

    def test_missed_day_or_unconfirmed_alert(self):
        with tempfile.TemporaryDirectory() as folder:
            here = Path(folder)
            with self.assertRaises(ValueError):
                simulate(
                    here / "out",
                    "earlier",
                    ("X-USDT",),
                    FIRST,
                    FIRST + 288,
                    [],
                    {},
                    {},
                    "a" * 64,
                )
            with (
                patch(
                    "research_launch_oracle_study.read_json",
                    return_value={
                        "study": "lag",
                        "primary": "lag",
                        "quality": {"series": "earlier"},
                        "first_tick": FIRST,
                        "stop_tick": FIRST + 288,
                        "pairs": 1,
                        "previous_sha256": {"extra": "changed"},
                    },
                ),
                self.assertRaises(ValueError),
            ):
                alerts(
                    here,
                    "pin",
                    "earlier",
                    ("X-USDT",),
                    FIRST,
                    FIRST + 288,
                    {"extra": "pinned"},
                )
