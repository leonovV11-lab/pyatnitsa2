"""Calling the ranker more often cannot change historical midnight inputs."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_clock import CLOCK, prove, read, store
from research_launch_horizon import TICKS
from research_launch_panel import STEP, WEEK
from research_launch_transfer import sample


def tape():
    n = 3
    x = np.broadcast_to(
        np.array([10.0, 10.0, 10.0, 10.0, 1000.0, 10000.0, 70.0, 500.0, 5000.0]),
        (2 * WEEK, n, 9),
    ).copy()
    return ("BTCUSDT", "ETHUSDT", "XRPUSDT"), np.arange(n), x


class MoreOften(unittest.TestCase):
    def test_nested_past_observations(self):
        names, ids, x = tape()
        d = sample(1, names, ids, x)
        f = sample(1, names, ids, x, clock=CLOCK)
        self.assertEqual(len(CLOCK), 30)
        self.assertEqual(CLOCK[0], 0)
        self.assertEqual(CLOCK[-1], 1392)
        self.assertEqual(len(f[0]["tick"]), 90)
        np.testing.assert_array_equal(np.unique(f[0]["tick"]), CLOCK)
        self.assertEqual(prove(f, d), 15)
        f[0]["features"][0, 0] += 0.1
        with self.assertRaises(AssertionError):
            prove(f, d)

    def test_adjoining_calendar_catalog_cannot_add_prices(self):
        from research_launch_clock import check_prices

        old = {"ids": np.array([0, 1, 3]), "marks": np.full((WEEK, 3), np.nan)}
        old["marks"][:, 0] = 3.0
        old["marks"][:, 2] = 4.0
        a = old["marks"][:, [0, 2]]
        check_prices(np.array([0, 3]), a, old)
        old["marks"][-1, 1] = 3.0
        with self.assertRaises(ValueError):
            check_prices(np.array([0, 3]), a, old)

    def test_current_bar_is_not_a_feature(self):
        names, ids, x = tape()
        a, b, c = sample(1, names, ids, x, clock=CLOCK)
        for t in (STEP, 576, 1392):
            z = x.copy()
            z[WEEK + t :, :, :4] *= 2
            z[WEEK + t :, :, 5] *= 2
            r, s, u = sample(1, names, ids, z, clock=CLOCK)
            m = a["tick"] <= t
            n = r["tick"] <= t
            self.assertTrue((b["entry_cap"][a["tick"] == t] > 0).all())
            self.assertTrue((s["entry_cap"][r["tick"] == t] == 0).all())
            for k in (
                "tick",
                "asset",
                "features",
                "turnover",
                "reference",
                "background",
                "momentum",
            ):
                np.testing.assert_array_equal(a[k][m], r[k][n])
            np.testing.assert_array_equal(b["flow"][m], s["flow"][n])
            np.testing.assert_array_equal(
                c["spot"][: 1 + t // STEP], u["spot"][: 1 + t // STEP]
            )

    def test_storage_rejects_changed_support(self):
        names, ids, x = tape()
        data = sample(1, names, ids, x, clock=CLOCK)
        mid = sample(1, names, ids, x)
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            pin = store(p, 1, data, mid)
            prove(read(p, 1, pin), mid)
            self.assertEqual(pin["midnight"], len(TICKS) * 3)
            f = p / "support" / "week_1.npz"
            f.write_bytes(f.read_bytes() + b"!")
            with self.assertRaises(ValueError):
                read(p, 1, pin)
