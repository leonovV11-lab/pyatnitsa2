"""The ledger must take the same decisions even without any outcome fields."""

import unittest
from decimal import Decimal

import numpy as np

from research_launch_adaptive_data import WARM_COUNT
from research_launch_barrier_event import ARMS
from research_launch_barrier_scores import METHODS
from research_launch_barrier_study import replay, samples, select
from research_launch_day_source import DAY
from research_launch_flow_history import Panel
from research_launch_okx_fills import Grid
from research_launch_okx_source import START


def scenario():
    g = Grid(Decimal("0.00001"), Decimal("0.00001"), 1)
    names = ("A", "B", "C")
    bars = np.tile(
        [100.0, 101.0, 99.0, 100.0, 5000.0, 500000.0, 1.0], (WARM_COUNT + DAY, 3, 1)
    )
    panel = Panel(START, START + DAY, names, (g,) * 3, bars, {})
    x = {
        "tick": np.full(3, START),
        "asset": np.arange(3),
        "price": np.full(3, 100.0),
        "hour": np.full(3, 10000.0),
        "limit": np.full(3, 100.0),
        "trail": np.full(3, 0.02),
        "beta": np.ones(3),
        "x": np.ones((3, 13)),
        "refit": np.full(3, START),
    }
    for name in METHODS:
        p = "" if name == "main" else name + "_"
        for k, v in {
            "p_win": [0.65, 0.55, 0.45],
            "p_fill": [0.95, 0.8, 0.6],
            "p_hit": [0.5, 0.3, 0.2],
            "score": [1.0, 1.0, -1.0],
            "expected": [0.01, 0.01, -0.01],
            "rank": [1, 2, 0],
            "all_rank": [1, 2, 3],
        }.items():
            x[p + k] = np.array(v)
    return panel, x


class Portfolio(unittest.TestCase):
    def test_predictions_alone_determine_plans_and_daily_cash(self):
        p, z = scenario()
        books, cuts = replay(p.start, p.stop, [p], z, p.names)
        self.assertEqual(tuple(books), ARMS)
        self.assertEqual(len(cuts), 48)
        self.assertEqual(sum(r["ranked"] for r in cuts), 2)
        self.assertEqual(sum(r["edge"] for r in cuts), 23)
        a = books["main"]
        self.assertEqual([e["symbol"] for e in a.orders], ["A-USDT", "B-USDT"])
        self.assertEqual(a.summary()["bought"], 2)
        self.assertLess(books["stress"].summary()["final"], a.summary()["final"])
        z.update(net=np.ones(3), fill=np.zeros(3), event=-np.ones(3))
        self.assertNotIn("event", select(z))
        b, _ = replay(p.start, p.stop, [p], z, p.names)
        self.assertEqual(a.days, b["main"].days)
        self.assertEqual(a.orders, b["main"].orders)

    def test_break_ties_by_asset_and_check_rank_before_spending(self):
        p, z = scenario()
        for field, value in (
            ("rank", [2, 1, 0]),
            ("all_rank", [1, 3, 2]),
            ("score", [0.9, 1.0, -1.0]),
            ("refit", [START + 1] * 3),
            ("asset", [1, 0, 2]),
            ("p_hit", [0.6, -0.01, 0.7]),
        ):
            data = {**z, field: np.array(value)}
            with self.subTest(field=field), self.assertRaises(ValueError):
                replay(p.start, p.stop, [p], data, p.names)

    def test_positions_survive_transition_and_missing_part_fails(self):
        p, z = scenario()
        z["tick"][:] = p.stop - 6
        second = Panel(p.stop, p.stop + DAY, p.names, p.grids, p.raw, {})
        self.assertRaises(ValueError, replay, p.start, second.stop, [p], z, p.names)
        b, _ = replay(p.start, second.stop, [p, second], z, p.names)
        a = b["main"]
        self.assertEqual(len(a.days), 2)
        self.assertEqual(a.summary()["exit_time"], 2)
        self.assertEqual(len(a.curve), DAY * 2 + 1)

    def test_events_wins_and_unknown_future_are_distinct(self):
        p, z = scenario()
        z.update(
            net=np.array([-0.004, 0.0, np.nan]),
            fill=np.array([1.0, 0.0, np.nan]),
            event=np.array([1.0, np.nan, np.nan]),
            prior_hit=np.full(3, 0.1),
            prior_win=np.full(3, 0.1),
            prior_fill=np.full(3, 0.1),
            conditional=np.full(3, 0.03),
        )
        m = samples(z, np.ones(3, bool), p.stop)
        self.assertEqual((m["rows"], m["known"], m["filled"]), (3, 2, 1))
        self.assertEqual((m["hit"], m["win"], m["fill"]), (1.0, 0.0, 0.5))
        self.assertAlmostEqual(m["hit_brier"], 0.25)
        self.assertAlmostEqual(m["win_brier"], 0.65**2)
        self.assertIsNone(samples(z, z["asset"] == 2, p.stop)["win"])
