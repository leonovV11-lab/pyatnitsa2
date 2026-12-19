import unittest
from decimal import Decimal

import numpy as np

from research_spot_portfolio import (
    BUY_QUOTE,
    CLOSE,
    QUOTE,
    Decision,
    Tape,
    Terms,
    midnight,
)
from research_spot_rebound import schedules


def shock_market(n=24):
    s = ("BTCUSDT",) + tuple(f"ALT{i}USDT" for i in range(n-1))
    grid = np.full((8, 110, n), 100.)
    grid[QUOTE] = 5e6
    grid[BUY_QUOTE] = grid[QUOTE]*.5
    grid[CLOSE, 89] = np.linspace(90., 96., n)
    grid[CLOSE, 90] = grid[CLOSE, 89]+1
    grid[CLOSE, 91:] = 92.
    grid[BUY_QUOTE, 90] *= 1.1
    term = Terms(*map(Decimal, ("0.01", "0.001", "0.001", "10000", "5")))
    return Tape(midnight("2020-01-06"), s, (term,)*n, grid)


class ReboundTests(unittest.TestCase):
    def test_capitulation_uses_previous_close_and_fixed_life(self):
        tape = shock_market()
        out = schedules(tape, 89, 98, {})
        self.assertEqual(out["deep"][89], Decision((), ()))
        for key in ("deep", "resilient"):
            path = out[key]
            self.assertTrue(path[90].buy)
            self.assertEqual(path[91].keep, path[90].buy)
            self.assertEqual(path[92].keep, path[90].buy)
            self.assertEqual(path[93], Decision((), ()))
        self.assertNotEqual(out["deep"][90].buy, out["resilient"][90].buy)
        self.assertEqual(out["bounce"][90].buy, ())
        self.assertTrue(out["bounce"][91].buy)
        self.assertEqual(out["btc_bounce"][90].buy, (0,))
        tape.bars[CLOSE, 90:] = 200.
        self.assertEqual(schedules(tape, 89, 98, {})["deep"][90], out["deep"][90])

    def test_no_sparse_shock_and_no_recovery_without_buyers(self):
        self.assertFalse(schedules(shock_market(19), 89, 93, {})["deep"][90].buy)
        tape = shock_market()
        tape.bars[BUY_QUOTE, 90] = tape.bars[BUY_QUOTE, 89]
        self.assertFalse(schedules(tape, 89, 93, {})["bounce"][91].buy)

    def test_regime_change_flushes_membership_even_for_same_coin(self):
        tape = shock_market()
        tape.bars[CLOSE, 90, 0] = 110
        trend = {91: Decision((1,), tuple(range(24)))}
        out = schedules(tape, 89, 98, trend)
        self.assertEqual(out["deep"][91], Decision((), ()))
        self.assertEqual(out["mixed_deep"][91], Decision((1,), ()))
        self.assertEqual(out["mixed_deep"][92], Decision((), ()))
