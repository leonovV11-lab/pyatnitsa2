"""Published rates, settlement dates, no use before the archive embargo."""

import csv
import gzip
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_barrier_rates import DAY, SHIFT, SOURCE, assemble, available, load
from research_launch_okx_source import TICK_MS, sha


def samples():
    # Complete UTC+8 days with one, four or eight hours between settlements.
    first = (SOURCE + SHIFT) // DAY + 1
    events = []
    for k, rate in enumerate([0.0001, 0.0002, -0.0003, 0.05, 0.09, 0.03, 0.01]):
        for h in range(0, 24, 8):
            events.append(("BTC", ((first + k) * DAY - SHIFT + 12 * h) * TICK_MS, rate))
    for k in range(7):
        for h in range(24):
            if (k, h) != (1, 7):
                events.append(
                    ("ETH", ((first + k) * DAY - SHIFT + 12 * h) * TICK_MS, 0.0001)
                )
    return first, events


class RateCheck(unittest.TestCase):
    def test_three_full_days_delay_and_market_alignment(self):
        first, rows = samples()
        z = assemble(rows, ("BTC", "ETH", "SOL"))
        cutoff = (first + 6) * DAY - SHIFT
        r = available(
            z, np.array([cutoff - 1, cutoff, cutoff, cutoff]), np.array([0, 0, 1, 2])
        )
        self.assertAlmostEqual(r[0, 0], 6.0)
        self.assertTrue(np.isnan(r[0, 1]))
        np.testing.assert_allclose(r[1], [-9.0, 0.0, -13.5], atol=1e-10)
        self.assertAlmostEqual(r[2, 0], 24.0)
        self.assertTrue(np.isnan(r[2, 1:]).all())
        self.assertTrue(np.isnan(r[3]).all())
        self.assertRaises(ValueError, available, z, np.array([cutoff]), np.array([-1]))

    def test_duplicate_shifted_rate_or_malformed_inputs_are_rejected(self):
        _, rows = samples()
        for bad in [
            rows[0],
            ("BTC", rows[0][1] + 1000, 0.1),
            ("SOL", rows[0][1], float("nan")),
        ]:
            self.assertRaises(ValueError, assemble, [*rows, bad], ("BTC", "ETH", "SOL"))
        self.assertRaises(ValueError, assemble, rows, ("BTC", "BTC"))

    def test_pinned_file_is_checked_before_reading(self):
        _, rows = samples()
        f = io.StringIO()
        w = csv.writer(f)
        w.writerow(("coin", "ts_ms", "rate"))
        w.writerows(rows)
        data = gzip.compress(f.getvalue().encode(), mtime=0)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "events.csv.gz"
            p.write_bytes(data)
            x = load(p, sha(data), ("BTC", "ETH"))
            self.assertEqual(x.usable, 13)
            self.assertRaises(ValueError, load, p, "a" * 64, ("BTC", "ETH"))
