"""Execution sensitivities never modify the original model or its history."""

import unittest
from decimal import Decimal

import numpy as np
from test_launch_okx_book import config, market, view

from research_launch_okx_book import Account
from research_launch_okx_checks import (
    TickAudit,
    alternatives,
    audit_trades,
    strict_grids,
)
from research_launch_okx_fills import Grid
from research_launch_okx_source import active


class Sensitivity(unittest.TestCase):
    def test_only_increase_exchange_minimum_and_never_use_smaller_tick(self):
        x = active()
        names = tuple(x)
        a = tuple(Grid.from_item(i) for i in x.values())
        b = strict_grids(names, a)
        self.assertEqual(
            sum(u.minimum > v.minimum for u, v in zip(b, a, strict=True)), 11
        )
        self.assertTrue(
            all(
                u.minimum >= v.minimum and u.tick == v.tick and u.lot == v.lot
                for u, v in zip(b, a, strict=True)
            )
        )
        self.assertEqual(b[names.index("ATOM")].tick, Decimal(".001"))
        self.assertEqual(b[names.index("STRN")].minimum, a[names.index("STRN")].minimum)

    def test_future_print_not_back_applied_and_inactive_print_ignored(self):
        x = TickAudit("analog", *config())
        n = Account("analog", *config())
        z = market(0)
        z[9, 1, 1] = 10.001
        z[9, 1, 6] = 0
        z[9, 0, 1] = 10.001
        for b in (x, n):
            b.step(view(0), [0], z)
        self.assertEqual(x.curve, n.curve)
        self.assertEqual(x.fills, n.fills)
        self.assertEqual(x.grids[0].tick, Decimal(".001"))
        self.assertEqual(x.grids[1].tick, Decimal(".01"))
        self.assertEqual(n.grids[0].tick, Decimal(".01"))
        self.assertEqual(len(x.events), 1)
        self.assertEqual(x.events[0]["after"], view(1).tick)

    def test_fee_check_runs_on_same_budget(self):
        x = active()
        names = tuple(x)
        a = tuple(Grid.from_item(i) for i in x.values())
        books = alternatives(names, a)
        self.assertEqual(books["free"].costs.fee, 0.0)
        self.assertEqual(books["delay"].costs.lag, 3)
        self.assertEqual(len(books), 5)
        self.assertTrue(all(b.policy == "analog" for b in books.values()))

    def test_realized_win_rate_is_per_fill_not_per_forecast(self):
        b = Account("analog", *config())
        for h in range(24):
            z = market(h)
            if h == 0:
                z[1, 1, :] = np.nan
            b.step(view(h), [0, 1] if h == 0 else [], z, last=h == 23)
        scores = {
            "tick": np.array([view(0).tick] * 2),
            "asset": np.array([0, 1]),
            "p_win": np.array([0.6, 0.4]),
            "p_fill": np.array([0.7, 0.5]),
            "expected": np.array([0.02, 0.01]),
        }
        z = audit_trades(b, scores)
        self.assertEqual(z["predicted_win"], 0.6)
        self.assertEqual(z["actual_win"], 1.0)
        self.assertEqual(z["actual_fill"], 0.5)
        self.assertAlmostEqual(z["predicted_pnl"], 3.0)
