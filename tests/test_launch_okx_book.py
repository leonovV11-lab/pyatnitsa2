"""One clock, precommitted cash and realistic fund release."""

import unittest
from dataclasses import replace

import numpy as np
from test_launch_okx_fills import bars

from research_launch_day_trade import BASE
from research_launch_okx_book import Account
from research_launch_okx_fills import Grid, outcome
from research_launch_okx_model import View
from research_launch_okx_source import START, active


def config(n=20):
    names = tuple(f"A{j:02d}" for j in range(n))
    item = replace(active()["BTC"], lot="0.01", minimum="0.1", tick="0.01")
    return names, tuple(Grid.from_item(item) for _ in names)


def view(h, n=20):
    names = config(n)[0]
    return View(
        START + h * 12,
        names,
        np.arange(n),
        np.full(n, 10.0),
        np.full(n, 1e6),
        np.full(n, 24e6),
        np.ones(n),
        np.zeros((n, 7)),
        0.5,
    )


def market(h, n=20):
    a = bars(11 if h % 6 == 5 else 10)[:12]
    return np.repeat(a[:, None, :], n, 1)


class Balances(unittest.TestCase):
    def test_day_matches_terminal_label_and_dust(self):
        b = Account("analog", *config())
        for h in range(24):
            b.step(view(h), [0] if h == 0 else [], market(h), last=h == 23)
        s = b.summary()
        ref = outcome(
            config()[1][0],
            10.0,
            100.0,
            np.concatenate([market(i)[:, 0] for i in range(6)]),
            BASE,
        )
        self.assertAlmostEqual(s["final"], 1000 + ref.pnl)
        self.assertEqual(s["bought"], 1)
        self.assertEqual(len(b.curve), 289)
        self.assertEqual(s["won"], 1)
        self.assertAlmostEqual(s["dust"], ref.dust)
        self.assertEqual(b.fills[0]["end"], START + 2)
        self.assertEqual(b.fills[1]["end"], START + 67)
        self.assertEqual(s["hit"], 0)

    def test_reservations_fixed_before_fills_and_sale_cannot_refund_same_slot(self):
        b = Account("analog", *config())
        a = market(0)
        a[1, 0, :] = np.nan
        b.step(view(0), list(range(9)), a)
        self.assertEqual(len(b.orders), 9)
        self.assertEqual(len(b.held), 8)
        self.assertEqual(sum(z["reserve"] for z in b.orders), 900)
        self.assertAlmostEqual(b.orders[-1]["reserve"], 100)
        self.assertRaises(ValueError, b.step, view(1), [0], market(1))
        self.assertRaises(ValueError, b.step, view(2), [], market(2))

    def test_six_wallets_are_only_one_budget_no_same_asset_and_cap_16(self):
        b = Account("hourly", *config())
        b.step(view(0), list(range(9)), market(0))
        self.assertEqual(len(b.held), 9)
        b.step(view(1), [0, *range(9, 17)], market(1))
        self.assertEqual(len(b.held), 16)
        self.assertEqual(len(b.orders), 16)
        self.assertAlmostEqual(sum(q["reserve"] for q in b.orders), 16 * 100 / 6)
        self.assertEqual(len({q["symbol"] for q in b.orders}), 16)
        for h in range(2, 24):
            b.step(view(h), [], market(h), last=h == 23)
        self.assertEqual(b.summary()["peak_open"], 16)
        self.assertEqual(b.summary()["days"], 1)

    def test_hourly_marks_cross_midnight_and_writeoff_is_reconciled(self):
        b = Account("hourly", *config())
        for h in range(48):
            a = market(0 if h == 23 else h)
            if h == 28:
                a[6:, 0, :] = np.nan
            b.step(view(h), [0] if h == 23 else [], a, last=h == 47)
        self.assertEqual(b.days[0]["open"], 1)
        self.assertEqual(b.days[1]["start"], b.days[0]["end"])
        self.assertGreater(b.days[1]["writeoff"], 0.0)
        self.assertEqual(b.summary()["writeoffs"], 1)
        self.assertAlmostEqual(b.summary()["final"], 1000 + b.fills[0]["cash"])
        self.assertEqual(b.fills[-1]["status"], "writeoff")

    def test_missing_budget_and_duplicate_assets(self):
        b = Account("analog", *config())
        self.assertRaises(ValueError, b.step, view(0), [0, 0], market(0))
        self.assertRaises(ValueError, b.step, view(0), list(range(10)), market(0))
        self.assertRaises(ValueError, b.step, view(0), [20], market(0))
        self.assertRaises(ValueError, b.summary)
