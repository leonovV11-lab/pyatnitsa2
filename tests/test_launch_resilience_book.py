"""Capital-scaled decisions, market eligibility and no outcome input."""

import unittest
from decimal import Decimal

import numpy as np

from research_launch_adaptive_data import WARM_COUNT
from research_launch_day_source import DAY, origin
from research_launch_flow_controls import at
from research_launch_flow_history import Panel
from research_launch_okx_fills import Grid
from research_launch_resilience_book import Resilient, decisions, replay, restrict


def setup():
    t = origin("2023-07-21")
    names = ("A", "B", "BTC")
    g = Grid(Decimal(".00001"), Decimal(".00001"), 2)
    a = np.tile(
        [100.0, 101.0, 99.0, 100.0, 10000.0, 1000000.0, 1.0], (WARM_COUNT + DAY, 3, 1)
    )
    p = Panel(t, t + DAY, names, (g,) * 3, a, {})
    z = {
        "tick": np.full(3, t),
        "asset": np.arange(3),
        "price": np.full(3, 100.0),
        "hour": np.full(3, 300000.0),
        "limit": np.full(3, 300.0),
        "trail": np.full(3, 0.02),
        "beta": np.ones(3),
        "x": np.ones((3, 13)),
        "refit": np.full(3, t),
        "regime": np.ones(3, int),
        "allowed": np.ones(3, int),
    }
    for k in ("rank", "local_rank", "raw_rank"):
        z[k] = np.array([0, 2, 1])
    for k in ("expected", "p_hit", "p_fill", "p_win"):
        z[k] = np.array([0.1, 0.05, 0.04])
    return p, z


class Planning(unittest.TestCase):
    def test_same_two_ranked_assets_scale_with_nav_only_when_permitted(self):
        p, z = setup()
        q, sl = at(z, p.start, p.names)
        d = decisions(z, "stable", sl)
        for policy, value in (("stable", 120.0), ("fixed", 100.0)):
            b = Resilient(policy, p.names, p.grids, p.start, p.stop)
            b.curve[-1] = 1200.0
            self.assertEqual(b.plan(q, d), [(2, value, 1), (1, value, 2)])
            b.cash = 80.0
            self.assertEqual(b.plan(q, d), [(2, 80.0, 1)])
        self.assertRaises(
            ValueError, Resilient, "other", p.names, p.grids, p.start, p.stop
        )

    def test_refused_orders_are_not_replaced_and_cap_is_not_debt(self):
        p, z = setup()
        z["limit"][2] = 5.0
        q, sl = at(z, p.start, p.names)
        b = Resilient("raw", p.names, p.grids, p.start, p.stop)
        self.assertEqual(b.plan(q, decisions(z, "raw", sl)), [(1, 100.0, 2)])
        z["rank"][0] = 3
        self.assertRaises(ValueError, b.plan, q, decisions(z, "stable", sl))

    def test_portfolio_reader_is_independent_of_future_outcomes(self):
        p, z = setup()
        books = replay(p.start, p.stop, [p], z, p.names)
        self.assertEqual(books["stable"].summary()["bought"], 2)
        z["net"] = np.full(3, -1.0)
        z["event"] = np.ones(3)
        self.assertNotIn("net", restrict(z))
        self.assertNotIn("event", restrict(z))
        again = replay(p.start, p.stop, [p], z, p.names)
        self.assertEqual(again["stable"].curve, books["stable"].curve)
        z["allowed"][:] = 0
        self.assertRaises(ValueError, replay, p.start, p.stop, [p], z, p.names)
        z["rank"][:] = 0
        books = replay(p.start, p.stop, [p], z, p.names)
        self.assertEqual(books["stable"].summary()["final"], 1000.0)
        self.assertEqual(books["raw"].summary()["bought"], 2)
        self.assertRaises(ValueError, replay, p.start, p.stop + DAY, [p], z, p.names)
