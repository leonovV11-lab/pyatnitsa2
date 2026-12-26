import unittest

from research_crossspot_book import Candidate, portfolio, run_daily
from research_crossspot_signals import DAY, SELL, START, WEEK, Forecast, Idea, Realised


def ticket(
    asset,
    stamp=START,
    taker=0.6,
    hold=5,
    sell=101.0,
    edge=0.001,
    mark=100.0,
    tag="time",
):
    signal = Idea(asset, stamp, 100.0, 500000.0, -0.01, 0.0, 0.5, taker, 0.002, 0)
    result = Realised(
        tag, stamp + 60, stamp + 60 + hold * 60, 100.0, sell, (mark * SELL,) * hold
    )
    forecast = Forecast(100, 24, 0.5, 0.5, 0.0, 0.01, edge, -0.01, 0.001, 0.01)
    return Candidate(signal, forecast, result)


def play(items, *, gate=True):
    return portfolio(items, gate=gate, start=START, end=START + WEEK)


class PortfolioTests(unittest.TestCase):
    def test_last_31_minutes_exclude_fills_even_if_issued_earlier(self):
        end = START + WEEK
        a = ticket("BTCUSDT", stamp=end - 33 * 60)
        b = ticket("ETHUSDT", stamp=end - 32 * 60)
        self.assertEqual(play([a, b]).states, ["bought", "boundary"])
        self.assertEqual(play([a, b], gate=False).states, ["bought", "boundary"])

    def test_single_cash_balance_never_counts_rejections_as_profit(self):
        decisions = [ticket("BTCUSDT", edge=-0.001)]
        primary = play(decisions)
        self.assertEqual(primary.summary["purchases"], 0)
        self.assertEqual(primary.summary["wins_5pct"], 0)
        self.assertEqual(primary.nav[-1], 1000.0)
        self.assertEqual(primary.states, ["no_edge"])
        raw = play(decisions, gate=False)
        self.assertEqual(len(raw.trades), 1)
        self.assertEqual(raw.trades[0]["exit"], "time")
        self.assertGreater(raw.nav[-1], 1000.0)
        self.assertAlmostEqual(raw.nav[-1], 1000.0 + raw.trades[0]["pnl"])
        self.assertEqual(primary.summary["win_rate"], None)

    def test_same_clock_rank_cap_common_move_and_duplicates(self):
        rows = [
            ticket("ETHUSDT"),
            ticket("BTCUSDT", taker=0.9),
            ticket("SOLUSDT"),
            ticket("BTCUSDT", START + 60),
        ]
        x = play(rows)
        self.assertEqual(x.states, ["bought", "bought", "budget", "held"])
        self.assertEqual([s["asset"] for s in x.trades], ["BTCUSDT", "ETHUSDT"])
        self.assertLessEqual(sum(s["cost"] for s in x.trades), 300.0 + 1e-9)
        self.assertAlmostEqual(sum(s["cost"] for s in x.trades), 300.0, places=4)
        self.assertGreaterEqual(x.cash.min(), 0.0)
        self.assertEqual(x.summary["peak_positions"], 2)
        with self.assertRaises(ValueError):
            play(rows + rows[:1])

    def test_future_outcome_does_not_select_higher_realised_return(self):
        def choices(sale):
            return [
                t["asset"]
                for t in play(
                    [
                        ticket("BTCUSDT", sell=sale),
                        ticket("ETHUSDT"),
                        ticket("ZUSDT", sell=180.0),
                    ]
                ).trades
            ]

        self.assertEqual(choices(90.0), choices(120.0))
        self.assertEqual(choices(120.0), ["BTCUSDT", "ETHUSDT"])

    def test_boundary_mark_previous_close_at_monday_and_transfer(self):
        boundary = START + WEEK
        e = ticket("BTCUSDT", stamp=boundary - 360, hold=5, sell=98.0, mark=101.0)
        book = portfolio([e], gate=True, start=START, end=START + 2 * WEEK)
        self.assertGreater(book.weeks[0]["return_pct"], 0.0)
        self.assertEqual(book.weeks[1]["start_nav"], book.weeks[0]["end_nav"])
        self.assertLess(book.weeks[1]["return_pct"], 0.0)
        self.assertLess(book.summary["return_pct"], 0.0)
        self.assertEqual(book.weeks[0]["open"], 1)
        self.assertEqual(book.weeks[1]["entries"], 0)
        self.assertEqual(len(book.days), 14)

    def test_daily_loss_and_recovery_without_resetting_capital(self):
        rows = [
            ticket("XUSDT", sell=80.0),
            ticket("YUSDT", START + 600),
            ticket("ZUSDT", START + DAY),
        ]
        x = play(rows)
        self.assertEqual(x.states, ["bought", "budget", "bought"])
        self.assertLess(x.days[1]["start_nav"], 1000.0)
        self.assertLess(x.trades[1]["cost"], 200.0)

    def test_maturity_and_lookup_independent_of_input_order(self):
        prior = []
        for i in range(1, 25):
            for j in range(3):
                source = ticket(str(j) + "AUSDT", START - i * DAY, sell=102.0)
                prior.append((source.idea, source.outcome))
        x = ticket("ZUSDT", START - 60, sell=80.0)
        now = ticket("ZUSDT", START)
        records = prior + [(x.idea, x.outcome), (now.idea, now.outcome)]
        candidates, cohorts = run_daily(records, START, START + WEEK)
        self.assertEqual(candidates[0].forecast.count, 72)
        self.assertEqual(candidates[0].forecast.p_win, 1.0)
        self.assertTrue(candidates[0].forecast.accepted)
        self.assertEqual(len(cohorts), 56)
        x2, _ = run_daily(records[::-1], START, START + WEEK)
        self.assertEqual(candidates, x2)
