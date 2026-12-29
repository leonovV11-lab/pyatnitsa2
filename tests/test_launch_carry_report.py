"""No fabricated observations in the human-readable time slice."""

import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_carry_report import checked, selection, validate


class Audit(unittest.TestCase):
    def test_future_gap_and_unobserved_edge(self):
        x = {
            "tick": np.array([0, 0, 12, 12]),
            "asset": np.array([0, 1, 0, 1]),
            "names": np.array(["AUSDT", "BUSDT"]),
            "price": np.array([3.0, 1.0, 3.0, 2.0]),
            "rank": np.array([0, 1, 1, 2]),
            "ret24": np.array([0.5, np.nan, np.nan, np.nan]),
        }
        rows = list(selection(x, 0, 24, 288))
        self.assertEqual(
            [z["condition"] for z in rows],
            ["observed", "missing", "censored", "censored"],
        )
        self.assertEqual(rows[0]["ret24"], 0.5)
        self.assertEqual(rows[1]["ret24"], "")
        self.assertEqual(rows[0]["symbol"], "AUSDT")
        self.assertEqual(len(list(selection(x, 12, 24, 288))), 2)

    def test_validate_endpoint_quotes_and_reject_changed_labels(self):
        start = 0
        stop = 26 * 12
        x = {
            "tick": np.arange(26) * 12,
            "asset": np.zeros(26, dtype=int),
            "names": np.array(["AUSDT"]),
            "price": np.r_[np.ones(24), [2.0, 4.0]],
            "rank": np.ones(26, dtype=int),
            "ret24": np.r_[[1.0, 3.0, 0.05], np.full(23, np.nan)],
        }
        self.assertEqual(validate(x, start, stop), 2)
        x["ret24"][1] = 2.0
        self.assertRaises(ValueError, validate, x, start, stop)
        x["ret24"][1] = 3.0
        x["ret24"][-1] = 0.0
        self.assertRaises(ValueError, validate, x, start, stop)

    def test_read_hash_against_known_file(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "days.csv"
            p.write_bytes(b"test")
            pin = sha256(b"test").hexdigest()
            self.assertEqual(checked(Path(d), "days.csv", {"days.csv": pin}), p)
            p.write_bytes(b"change")
            self.assertRaises(
                ValueError, checked, Path(d), "days.csv", {"days.csv": pin}
            )
            self.assertRaises(ValueError, checked, Path(d), "../test", {})
