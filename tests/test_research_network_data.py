"""Verify causality of price and external market inputs."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from research_network_data import (
    DATA,
    WARM,
    Rule,
    Tape,
    changes,
    features,
    grid,
    load,
    save,
)


def fixture(weeks=3, venue="bybit"):
    days = WARM + 7 * weeks
    n = 1 if venue == "bitstamp" else 2
    raw = np.full((days, 24, n, 3), 100.0)
    raw[:, :, :, 2] = 2000000
    external = np.tile((1 + np.arange(days, dtype=float))[:, None], (1, 4))
    if n == 1:
        external[:, :3] = np.nan
    return Tape(venue, DATA["test"][1], raw, external)


def rising():
    p = fixture()
    x = p.hourly.copy()
    x[:, :, :, :2] = np.arange(100, 100 + len(x))[:, None, None, None]
    return replace(p, hourly=x)


def spec():
    return Rule(20, 100, 2, 2, True)


class DataTest(unittest.TestCase):
    def test_calendar_and_grid(self):
        rules = list(grid())
        self.assertEqual(len(set(rules)), len(rules))
        self.assertEqual(len(rules), 60)
        self.assertEqual([(b - a) // 604800 for _, a, b in DATA.values()], [156, 104, 154, 154, 260])
        for bad in ({"fast": 21}, {"slow": 10}, {"need": 4}, {"need": 1, "exit_on_flow": True}):
            with self.assertRaises(ValueError):
                replace(spec(), **bad)

    def test_future_changes_do_not_change_today(self):
        p = rising()
        for lag in (4, 8):
            ref = features(p, lag)
            t = 4
            x = p.hourly.copy()
            x[WARM + t, 3:, :, :2] = 1000.0
            x[WARM + t, 3:, :, 2] = 357.0
            x[WARM + t + 1 :, :, :, 2] = 250.0
            x[WARM + t + 1 :, :, :, :2] = 2.0
            ext = p.external.copy()
            ext[WARM + t - lag + 1 :] = 1.0
            alt = features(replace(p, hourly=x, external=ext), lag)
            for key in ("price", "turnover", "votes", "fee", "stable"):
                np.testing.assert_array_equal(getattr(ref, key)[: t + 1], getattr(alt, key)[: t + 1])
            for mode in ("full", "fee", "stable", "price", "passive"):
                z = changes(spec(), ref, mode)
                other = changes(spec(), alt, mode)
                for a, b in zip(z, other, strict=True):
                    np.testing.assert_array_equal(a[: t + 1], b[: t + 1])
            self.assertTrue((ref.votes == 4).all())
            self.assertTrue((ref.turnover[t + 1] != alt.turnover[t + 1]).all())
            self.assertTrue(changes(spec(), ref, "full")[0][t].all())

    def test_missing_data_does_not_veto_unrelated_control(self):
        p = rising()
        ext = p.external.copy()
        ext[WARM - 4, :3] = np.nan
        f = features(replace(p, external=ext), 4)
        self.assertFalse(changes(spec(), f, "full")[0][0].any())
        self.assertTrue(changes(spec(), f, "full")[1][0].all())
        self.assertTrue(changes(spec(), f, "price")[0][0].all())
        self.assertTrue(changes(spec(), f, "fee")[0][0].all())
        ext = p.external.copy()
        ext[:, -1] = np.nan
        f = features(replace(p, external=ext), 4)
        self.assertTrue(changes(spec(), f, "stable")[0][0].all())
        self.assertFalse(changes(spec(), f, "full")[0][0].any())
        with self.assertRaises(ValueError):
            features(p, 0)
        with self.assertRaises(ValueError):
            changes(spec(), f, "other")

    def test_invalid_prices_and_input_digests(self):
        p = fixture()
        for col, val in [(0, 0.0), (1, -1.0), (2, -1.0), (2, np.nan)]:
            x = p.hourly.copy()
            x[-1, 0, 0, col] = val
            with self.assertRaises(ValueError):
                replace(p, hourly=x)
        with self.assertRaises(ValueError):
            replace(p, first=p.first + 3600)
        with tempfile.TemporaryDirectory() as name:
            file = Path(name)
            with self.assertRaises(ValueError):
                save(file, "test", p, {})
            p = fixture(154)
            save(file, "test", p, {"source": "1" * 64})
            other = load(file, "test")
            np.testing.assert_array_equal(other.hourly, p.hourly)
            self.assertFalse(other.external.flags.writeable)
            f = file / "test.npz"
            f.write_bytes(f.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                load(file, "test")
