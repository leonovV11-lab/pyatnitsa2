"""Only closed observation windows may choose a new listing."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from research_events_data import (
    HOUR,
    STAGES,
    WEEK,
    Launch,
    decode,
    eligible,
    encode,
    grid,
    plans,
    read,
    save,
    spec,
)

START = STAGES["test"][0]


def listing(symbol="AAA", shift=0, quote=2_000_000.0, first=START):
    x = np.full((42, 12), np.nan)
    x[:, :7] = [100, 110, 90, 100, quote / 100, quote, 0.6 * quote]
    return Launch(symbol, first + shift * HOUR, x)


class InputTest(unittest.TestCase):
    def test_round_trip_and_source_binding(self):
        start, end = STAGES["test"]
        a = listing(first=start)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "archive.json"
            save(path, [a], "test", "bybit", "1" * 64)
            other = read(path, "test", "bybit")
            self.assertEqual(len(other), 1)
            np.testing.assert_array_equal(other[0].x, a.x)
            self.assertFalse(other[0].x.flags.writeable)
            for step, venue in [("test", "binance"), ("development", "bybit")]:
                with self.assertRaises(ValueError):
                    read(path, step, venue)
            with self.assertRaises(ValueError):
                save(path, [a, a], "test", "bybit", "1" * 64)
            with self.assertRaises(ValueError):
                save(path, [replace(a, first=end)], "test", "bybit", "1" * 64)

    def test_bad_inputs(self):
        a = listing()
        for attr, k in [("symbol", "../A"), ("first", 1), ("first", True)]:
            with self.assertRaises(ValueError):
                replace(a, **{attr: k})
        for i, k in [(0, 0), (0, 111), (2, 101), (4, 1), (5, 0), (6, 2_000_001), (9, 50), (8, -1)]:
            x = a.x.copy()
            x[1, i] = k
            with self.assertRaises(ValueError):
                replace(a, x=x)

    def test_clock_and_grid(self):
        self.assertEqual([int((b - a) / WEEK) for a, b in STAGES.values()], [208, 104, 100])
        rules = list(grid())
        self.assertEqual(len(rules), len(set(rules)))
        self.assertGreater(len(rules), 1000)
        for rule in rules:
            self.assertEqual(decode(encode(rule)), rule)
        for key, bad in [
            ("observe", 3),
            ("hold", -24),
            ("seats", 16),
            ("family", "magic"),
            ("strict", 2),
            ("minimum", 0),
        ]:
            with self.assertRaises(ValueError):
                replace(spec(), **{key: bad})

    def test_strict_flow_boundary(self):
        a = listing()
        x = a.x.copy()
        x[0, 6] = 1120000
        x[1, 6] = 1160000
        x[1, 3] = 102
        x[1, 4] = 2e6 / 102
        r = replace(spec(), family="reclaim", strict=1)
        self.assertTrue(eligible(replace(a, x=x), r))
        y = x.copy()
        y[1, 6] -= 0.1
        self.assertFalse(eligible(replace(a, x=y), r))

    def test_no_phantom_launch(self):
        with self.assertRaises(ValueError):
            a = listing()
            replace(a, x=np.full_like(a.x, np.nan))

    def test_ignore_unobserved_future_for_every_family(self):
        a = listing()
        for n in (2, 4, 8, 12):
            x = a.x.copy()
            x[n:] = np.nan
            b = replace(a, x=x)
            for r in grid():
                if r.observe == n:
                    self.assertEqual(eligible(a, r), eligible(b, r))
        self.assertTrue(eligible(a, spec()))
        x = a.x.copy()
        x[1] = np.nan
        self.assertFalse(eligible(replace(a, x=x), spec()))
        self.assertFalse(eligible(listing(quote=9000.0), spec()))

    def test_sorting_includes_only_known_volume(self):
        a, b, c = listing("AAA"), listing("BBB", quote=3_000_000.0), listing("CCC", shift=1)
        plan = plans([c, b, a], spec(), START, 1)
        self.assertEqual([e.symbol for e in plan[0]], ["BBB", "AAA", "CCC"])
        self.assertFalse(plans([listing(shift=163)], spec(), START, 1)[0])
        with self.assertRaises(ValueError):
            plans([a, a], spec(), START, 1)
        with self.assertRaises(ValueError):
            plans([a], spec(), HOUR, 1)
