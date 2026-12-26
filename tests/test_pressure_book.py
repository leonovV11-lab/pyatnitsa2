import unittest

import numpy as np
import pandas as pd

from pressure_policy import DAY, HORIZON, MSK, WEEK
from research_pressure_book import Mode, replay
from research_pressure_data import DATA_START, Market
from research_pressure_execution import Costs

T = DATA_START + DAY - MSK
E = T + 2 * WEEK


def market():
    bars = np.array([[100.0, 100.0, 100.0, 100.0, 10, 1000]] * ((E - DATA_START) // 60))
    return Market(bars, np.empty((0, 6)), np.empty(0))


def idea(t, asset="BTC", **extra):
    d = {
        "asset": asset,
        "stamp": t,
        "reference": 100.0,
        "distance": 0.02,
        "turnover": 1e6,
        "pressure": 2.0,
        "group": 0,
        "eligible": True,
        "admitted": True,
        "event_risk": False,
        "adjusted": 0.01,
    }
    return {**d, **extra}


class BookTests(unittest.TestCase):
    def test_one_budget_idle_week_and_full_cost_identity(self):
        book = replay(
            pd.DataFrame([idea(T)]), {"BTC": market()}, Mode("primary"), start=T, end=E
        )
        self.assertEqual(len(book.trades), 1)
        self.assertEqual(len(book.weeks), 2)
        self.assertEqual(len(book.fills), 2)
        self.assertEqual(book.weeks[1]["return_pct"], 0)
        t = book.trades[0]
        self.assertLess(t["pnl"], 0)
        self.assertAlmostEqual(1000 + float(t["pnl"]), book.weeks[-1]["end_nav"])
        self.assertAlmostEqual(t["gross"] - t["fees"] - t["impact"], t["pnl"])
        self.assertTrue((book.nav > 0).all())

    def test_mark_to_market_week_boundary_and_final_no_leak(self):
        x = market()
        cut = T + WEEK
        offset = (cut - DATA_START) // 60
        x.minute[offset - 2 : offset + 2, :4] = 102.0
        frame = pd.DataFrame([idea(cut - 1800), idea(E - HORIZON)])
        book = replay(
            frame, {"BTC": x}, Mode("primary", Costs(0, 0, 1)), start=T, end=E
        )
        self.assertEqual(len(book.trades), 1)
        self.assertEqual(book.weeks[0]["open"], 1)
        self.assertGreater(book.weeks[0]["end_nav"], 1000)
        self.assertEqual(book.weeks[1]["start_nav"], book.weeks[0]["end_nav"])
        self.assertAlmostEqual(book.weeks[1]["end_nav"], 1000)
        self.assertEqual(book.states["study_end"], 1)

    def test_no_future_substitution_when_first_choice_cannot_fill(self):
        markets = {s: market() for s in ("BTC", "ETH", "SOL")}
        markets["BTC"].minute[(T - DATA_START) // 60 + 1, 4:] = 0.0
        frame = pd.DataFrame(
            [idea(T, a) for a in ("BTC", "SOL", "ETH")] + [idea(T + 1800, "ETH")]
        )
        book = replay(frame, markets, Mode("primary"), start=T, end=E)
        self.assertEqual([t["asset"] for t in book.trades], ["ETH"])
        self.assertEqual(book.states["wave"], 1)
        self.assertEqual(book.states["already_held"], 1)
        self.assertEqual(book.states["inactive"], 1)

    def test_holds_when_trade_evidence_or_event_filter_blocks(self):
        frame = pd.DataFrame([idea(T, admitted=False), idea(T + 1800, event_risk=True)])
        book = replay(frame, {"BTC": market()}, Mode("p", veto=True), start=T, end=E)
        self.assertEqual(len(book.trades), 0)
        self.assertTrue((book.nav == 1000).all())

    def test_flat_same_day_headroom_and_no_reallocation_of_future_pnl(self):
        frame = pd.DataFrame([idea(T + i * 1800, asset=f"A{i}") for i in range(7)])
        markets = {s: market() for s in frame.asset}
        book = replay(frame, markets, Mode("primary"), start=T, end=E)
        self.assertLessEqual(sum(t["risk"] for t in book.trades), 15 + 1e-7)
        self.assertLessEqual(max(book.used), 1.0)
        self.assertLessEqual(max(book.slots), 5)

    def test_partial_transfer_cannot_produce_a_weekly_hit(self):
        from research_pressure_metrics import summarize

        b = replay(
            pd.DataFrame([idea(T)]),
            {"BTC": market()},
            Mode("primary"),
            start=T,
            end=T + 5 * DAY,
        )
        self.assertEqual(b.weeks, [])
        self.assertEqual(len(b.nav), 7201)
        self.assertRaises(ValueError, summarize, b)

    def test_reject_outcomes_passed_as_inputs(self):
        frame = pd.DataFrame([idea(T, actual6h=0.6)])
        self.assertRaises(
            ValueError,
            replay,
            frame,
            {"BTC": market()},
            Mode("primary"),
            start=T,
            end=E,
        )
