"""A risk overlay cannot see the next close or finance a simultaneous entry."""

import unittest

import numpy as np

from research_launch_carry_exposure import Watch, dominates
from research_launch_carry_rank import Ranking
from research_launch_day_source import origin

T = origin("2026-12-01")
NAMES = ("AAAUSDT", "BBBUSDT", "BTCUSDT")


def item(h, px, roster=(0,), qty=1e4):
    p = np.full(3, px)
    i = np.asarray(roster, int)
    a = np.arange(3)
    r = Ranking(
        T + h * 12, NAMES, p, p * 1e4, p * 2e4, a, p, p, p, p, 1.0, 0.1, True, i, a
    )
    z = np.ones((12, 3, 9))
    z[:, :, :4] = px
    z[:, :, 4] = qty
    z[:, :, 5] = qty * px
    return r, z


class Exposure(unittest.TestCase):
    def test_no_repurchase_or_same_hour_trim(self):
        a = Watch("carry", T, True)
        a.step(*item(0, 100.0))
        a.step(*item(1, 104.0))
        a.step(*item(2, 200.0))
        self.assertEqual(len(a.fills), 1)
        self.assertGreater(a.largest, 0.17)
        a.step(*item(3, 200.0))
        self.assertEqual(a.fills[-1]["reason"], "excess")
        self.assertEqual(a.fills[-1]["end_tick"], T + 38)
        self.assertAlmostEqual((a.curve[-1] - a.cash) / a.curve[-1], 0.1, 7)
        a.step(*item(4, 100.0))
        self.assertEqual(len(a.fills), 2)
        a.step(*item(5, 100.0), last=True)
        self.assertFalse(a.held)
        self.assertEqual(len(a.deals), 1)
        self.assertAlmostEqual(a.deals[0]["pnl"], a.cash - 1000.0)

    def test_pending_partial_does_not_sell_twice(self):
        a = Watch("screened", T, True)
        a.step(*item(0, 100.0))
        a.step(*item(1, 300.0))
        a.step(*item(2, 300.0, qty=1.0))
        a.step(*item(3, 300.0, qty=1.0))
        self.assertEqual(len(a.notices), 1)
        self.assertEqual(len(a.fills), 13)
        self.assertAlmostEqual(sum(f["units"] for f in a.fills[1:]), 0.12)
        self.assertEqual({f["notice_tick"] for f in a.fills[1:]}, {T + 24})
        a.step(*item(4, 150.0), last=True)
        self.assertFalse(a.pending)
        self.assertEqual(a.fills[-1]["reason"], "terminal")
        self.assertEqual(len(a.fills), 14)
        self.assertAlmostEqual(
            sum(f["units"] for f in a.fills[1:]), a.fills[0]["units"]
        )

    def test_unadjusted_control_and_no_discretionary_switch(self):
        a = Watch("carry", T, False)
        for h in range(24):
            a.step(*item(h, 300.0 if h else 100.0), last=h == 23)
        self.assertEqual(len(a.fills), 2)
        self.assertGreater(a.largest, 0.2)
        self.assertEqual(len(a.daily_risk), 1)
        a0 = {"final": 990.0, "drawdown": -0.2, "hit": 1}
        self.assertFalse(dominates(a0, a0))
        self.assertTrue(dominates({**a0, "drawdown": -0.1}, a0))
        self.assertFalse(dominates({**a0, "final": 1100.0, "hit": 0}, a0))
