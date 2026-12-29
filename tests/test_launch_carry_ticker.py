"""A confirmed 1:1 rename must not act as liquidation or copy old prices."""

import unittest
from dataclasses import replace

import numpy as np
from test_launch_carry_book import market, rank

from research_launch_carry_ticker import RESUME, SNAPSHOT, SUSPEND, Ticker
from research_launch_day_source import origin

T = origin("2019-11-28")
NAMES = ("BCHABCUSDT", "BCHUSDT", "BTCUSDT", *tuple(f"T{i:02d}USDT" for i in range(17)))


def view(h):
    return replace(rank(h, targets=(0,) if h < 5 else ()), names=NAMES, tick=T + h * 12)


def frame(h):
    z = market()
    if h < 13:
        z[:, 1] = np.nan
    else:
        z[:, 1] = market(125)[:, 1]
    if h >= 5:
        z[:, 0] = np.nan
    return z


class RenameTest(unittest.TestCase):
    def test_cost_basis_mark_and_proceeds(self):
        self.assertEqual((SUSPEND, SNAPSHOT, RESUME), (T + 60, T + 84, T + 156))
        b = Ticker("carry", T)
        for h in range(7):
            b.step(view(h), frame(h))
        p = b.held[0]
        old = b.curve[-1], b.cash, p.remain, p.unit_cost, p.seen
        for h in range(7, 13):
            b.step(view(h), frame(h))
        self.assertEqual(list(b.held), [1])
        p = b.held[1]
        self.assertEqual((b.curve[-1], b.cash, p.remain, p.unit_cost, p.seen), old)
        self.assertEqual(len(b.actions), 1)
        self.assertEqual(b.actions[0]["lots"], p.remain)
        self.assertEqual(len(b.fills), 1)
        for h in range(13, 48):
            b.step(view(h), frame(h), last=h == 47)
        self.assertGreater(b.cash, 1000)
        self.assertEqual(len(b.deals), 1)
        self.assertEqual(b.deals[0]["symbol"], "BCHUSDT")
        self.assertEqual([f["symbol"] for f in b.fills], ["BCHABCUSDT", "BCHUSDT"])
        self.assertEqual(b.fills[-1]["status"], "sold")
        self.assertEqual(b.fills[0]["lots"], b.fills[-1]["lots"])

    def test_evidence_of_trades_in_suspension_rejected(self):
        b = Ticker("carry", T)
        for h in range(5):
            b.step(view(h), frame(h))
        self.assertRaises(ValueError, b.step, view(5), market())

    def test_no_change_outside_known_event(self):
        b = Ticker("carry", T + 288)
        for h in range(24):
            b.step(replace(view(h), tick=T + 288 + h * 12), market(), last=h == 23)
        self.assertFalse(b.actions)
        self.assertEqual(b.deals[0]["symbol"], "BCHABCUSDT")

    def test_cannot_overwrite_a_second_position(self):
        b = Ticker("carry", T)
        for h in range(7):
            b.step(view(h), frame(h))
        b.held[1] = b.held[0]
        self.assertRaises(ValueError, b.step, view(7), frame(7))
