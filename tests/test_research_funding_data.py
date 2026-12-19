"""Settled funding belongs to the past and never becomes spendable cash."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from research_breadth_data import BAR, DATES, HOUR, WEEK, digest, midnight
from research_funding_data import (
    DAY_MS,
    HOUR_MS,
    UNIT,
    Archive,
    align,
    load,
    pack,
    project,
    save,
    snapshot,
)


def sample():
    start = midnight(DATES[2])
    end = midnight(DATES[3])
    symbols = ("BTC", "ETH", "CAT", "DOG")
    rows = {
        "BTC": [
            (start * 1000 - i * 8 * HOUR_MS, -0.0001, None) for i in range(24, 0, -1)
        ],
        "ETH": [(start * 1000, -0.004, 120.0)],
        "CAT": [],
        "DOG": [(end * 1000 - 1, 0.00005, 0.1)],
    }
    return pack(start, end, symbols, rows)


class TestAlignment(unittest.TestCase):
    def setUp(self):
        self.t = midnight(DATES[2]) * 1000
        self.cut = np.array([self.t], dtype=np.int64)
        self.times = self.t + np.arange(-168, 9, 8, dtype=np.int64) * HOUR_MS
        self.values = np.arange(1, len(self.times) + 1, dtype=np.int64) * 10**6
        self.prices = np.arange(1, len(self.times) + 1, dtype=float) * 4.0

    def rates(self, present):
        return align(
            self.times[present], self.values[present], self.prices[present], self.cut
        )[0]

    def test_exact_half_open_boundaries_and_last_available_mark(self):
        a = self.rates(slice(None))
        self.assertAlmostEqual(a[0], (19 + 20 + 21) / 1e6)
        self.assertAlmostEqual(a[1], (16 + 17 + 18) / 1e6)
        self.assertAlmostEqual(a[2], sum(range(1, 19)) / 6e6)
        self.assertEqual(a[3], 84)
        self.values[-2:] = -900_000_000
        self.prices[-2:] = 1e6
        np.testing.assert_array_equal(self.rates(slice(None)), a)
        self.assertTrue(np.isnan(self.rates(slice(1, None))).all())

    def test_faster_cadence_may_not_conceal_a_gap(self):
        t = self.t + np.arange(-168, 0, 4) * HOUR_MS
        ones = np.ones(len(t), dtype=np.int64)
        for mask, usable in [
            (np.ones(len(t), bool), True),
            (np.arange(len(t)) != 10, True),
            (~np.isin(np.arange(len(t)), [10, 11]), False),
            (np.arange(len(t)) > 2, False),
            (np.arange(len(t)) < 40, False),
            (np.zeros(len(t), bool), False),
        ]:
            row = align(t[mask], ones[mask], ones[mask].astype(float), self.cut)[0]
            self.assertEqual(bool(np.isfinite(row[0])), usable)
        self.assertAlmostEqual(
            align(t, ones, ones.astype(float), self.cut)[0, 0], 6 / UNIT
        )

    def test_mark_missing_keeps_rate_and_extra_lag_is_causal(self):
        a = sample()
        start = project(a, 1)
        self.assertEqual(start.shape, ((a.end - a.first) // BAR, 4, 4))
        self.assertAlmostEqual(start[0, 0, 0], -0.0003)
        self.assertTrue(np.isnan(start[0, 0, 3]))
        self.assertTrue(np.isnan(start[:, 1:]).all())
        slow = project(a, 13)
        np.testing.assert_array_equal(slow[2:], start[:-2])
        with self.assertRaises(ValueError):
            project(a, 0)

    def test_mixed_intervals_match_direct_sum_on_many_cutoffs(self):
        offsets = np.resize(np.array([1, 4, 4, 8]), 300)
        t = self.t + np.cumsum(offsets) * HOUR_MS + 1
        values = np.arange(300, dtype=np.int64) - 172
        marks = np.arange(300, dtype=float) + 5
        now = np.arange(t[30], t[-2], 6 * HOUR_MS, dtype=np.int64)
        out = align(t, values, marks, now)
        for i, stamp in enumerate(now):
            take = (t >= stamp - 7 * DAY_MS) & (t < stamp)
            if np.isfinite(out[i, 0]):
                self.assertEqual(
                    out[i, 0], values[take & (t >= stamp - DAY_MS)].sum() / UNIT
                )
                self.assertEqual(
                    out[i, 1],
                    values[
                        take & (t >= stamp - 2 * DAY_MS) & (t < stamp - DAY_MS)
                    ].sum()
                    / UNIT,
                )
                self.assertEqual(
                    out[i, 2], values[take & (t < stamp - DAY_MS)].sum() / (6 * UNIT)
                )
                self.assertEqual(out[i, 3], marks[take][-1])
        self.assertGreater(int(np.isfinite(out[:, 0]).sum()), 100)


class ArchiveChecks(unittest.TestCase):
    def test_ranges_identifiers_and_event_order(self):
        a = sample()
        self.assertIsInstance(a, Archive)
        self.assertFalse(a.rates.flags.writeable)
        for bad in (
            {"first": a.first + HOUR},
            {"end": a.end - WEEK * BAR - 1},
            {"names": ("BTC", "ETH", "CAT", "CAT")},
            {"names": ("ETH", "BTC", "CAT", "DOG")},
            {"offsets": np.array([0, 24, 16, 25, 26])},
            {"stamps": np.sort(a.stamps)[::-1]},
            {"rates": a.rates * 0 + UNIT},
            {"marks": a.marks * 0},
            {"marks": np.full_like(a.marks, np.inf)},
            {"stamps": a.stamps + HOUR_MS},
        ):
            with self.assertRaises(ValueError):
                replace(a, **bad)
        ts = a.stamps.copy()
        ts[2] = ts[1]
        with self.assertRaises(ValueError):
            replace(a, stamps=ts)

    def test_identity_precision_and_bounds(self):
        a = sample()
        empty = {k: [] for k in a.names}
        with self.assertRaises(ValueError):
            pack(a.first, a.end, a.names, {})
        for row in (
            (a.end * 1000, 0.0, None),
            (a.first * 1000, 1e-14, None),
            (a.first * 1000, float("nan"), None),
            (a.first * 1000, 0.01, -20),
            (a.first * 1000, 0.01, float("nan")),
            (a.first * 1000 - 8 * DAY_MS - 1, 0.01, None),
        ):
            with self.assertRaises(ValueError):
                pack(a.first, a.end, a.names, {**empty, "ETH": [row]})

    def test_offline_snapshot_is_immutable_and_year_bound(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            f = root / "rates2.npz"
            v = sample()
            save(v, f)
            f.with_suffix(".json").write_text(json.dumps({"sha": digest(f)}))
            r = load(root, 2)
            self.assertEqual(snapshot(root, 2), digest(f))
            np.testing.assert_array_equal(r.stamps, v.stamps)
            np.testing.assert_array_equal(r.marks, v.marks)
            with self.assertRaises(FileExistsError):
                save(v, f)
            f.write_bytes(f.read_bytes() + b"0")
            with self.assertRaises(ValueError):
                load(root, 2)
            with self.assertRaises(ValueError):
                snapshot(root, 1)
