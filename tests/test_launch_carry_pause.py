"""A market-wide absence of observations is not the loss of one instrument."""

import unittest

import numpy as np

from research_launch_carry_book import Book
from research_launch_carry_pause import Pause
from research_launch_carry_rank import Ranking
from research_launch_day_source import origin

T = origin("2018-01-01")
NAMES = ("ALTUSDT", "BTCUSDT")


def snap(h):
    px = np.full(2, 100.0)
    idx = np.arange(2)
    return Ranking(
        T + 12 * h,
        NAMES,
        px,
        px * 1e4,
        px * 2e4,
        idx,
        px,
        px,
        px,
        px,
        1.0,
        0.1,
        True,
        idx,
        idx,
    )


def bars():
    z = np.ones((12, 2, 9))
    z[:, :, :4] = 100.0
    z[:, :, 4] = 10000.0
    z[:, :, 5] = 1000000.0
    return z


class PauseControl(unittest.TestCase):
    def test_same_before_shutdown_different_temporal_assumptions(self):
        b, p = Book("btc", T), Pause("btc", T)
        for x in (b, p):
            x.step(snap(0), bars())
        self.assertEqual(b.curve, p.curve)
        for h in range(1, 26):
            for x in (b, p):
                x.step(snap(h), np.full_like(bars(), np.nan))
        self.assertFalse(b.held)
        self.assertIn(1, p.held)
        self.assertAlmostEqual(p.curve[12], p.curve[-1])
        p.step(snap(26), bars(), last=True)
        self.assertFalse(p.held)
        self.assertEqual(p.fills[-1]["status"], "sold")
        self.assertEqual(p.paused, 300)
        self.assertGreater(p.cash, b.cash)

    def test_an_isolated_gap_still_reaches_the_limit(self):
        p = Pause("btc", T)
        p.step(snap(0), bars())
        for h in range(1, 25):
            z = bars()
            z[:, 1] = np.nan
            p.step(snap(h), z)
        self.assertFalse(p.held)
        self.assertEqual(p.fills[-1]["reason"], "stale")
        self.assertEqual(p.fills[-1]["end_tick"], T + 12 + 288)
        self.assertEqual(p.paused, 0)

    def test_partial_clock_is_causal_and_terminal_remains_a_write_off(self):
        p = Pause("btc", T)
        p.step(snap(0), bars())
        for h in range(1, 24):
            z = bars()
            z[:, 1] = np.nan
            p.step(snap(h), z)
        z = bars()
        z[:, 1] = np.nan
        z[11] = np.nan
        p.step(snap(24), z)
        self.assertEqual(p.paused, 1)
        self.assertIn(1, p.held)
        p.step(snap(25), np.full_like(z, np.nan), last=True)
        self.assertFalse(p.held)
        self.assertEqual(p.fills[-1]["reason"], "terminal")
