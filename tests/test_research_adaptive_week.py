import unittest
from dataclasses import replace
from decimal import Decimal as D

import numpy as np

from market import InstrumentRules
from research_adaptive_week import CASES, FULL, simulate_week, veto
from research_hourly_replay import describe
from research_hourly_signals import (
    WEEK_HOURS,
    Conditions,
    Drivers,
    Signal,
    screens,
    validate,
)
from research_pullback import BTC, HOUR

START = 1_704_661_200  # Monday 2024-01-08 00:00 Moscow
N = WEEK_HOURS
ALTS = [f"A{i}/USDT" for i in range(6)]
A = ALTS[0]
EMPTY = Drivers([], [], [])


def at(hour):
    return START + hour * HOUR


def candle(price, volume=2000):
    return [price, price + 1, price - 1, price, volume, price * volume, price * volume * 0.6]


def bars():
    data = np.empty((2 * N, 8))
    data[:, 0] = np.arange(at(-N), at(N), HOUR)
    data[:, 1:] = candle(100)
    return data


def ideas(hour, symbols):
    return [Signal(s, at(hour), 100, 1, .03, True, False) for s in symbols]


def report(t):
    return {"time": t, "forecast_time": t - 86400, "kind": "cpi_mom", "unit": "pct",
            "expected": .2, "actual": .3, "url": "https://example.invalid/release",
            "forecast_url": "https://example.invalid/consensus"}


class HourlyTests(unittest.TestCase):
    def test_publication_delay_and_missing_intervals(self):
        t = at(-1)  # 20:00 UTC
        release = at(88) + 1800
        data = Drivers([[t, 105], [t - 86400, 100]], [[t, 800000, 100000]], [report(release)])
        self.assertEqual(data.at(START - 1), Conditions())
        self.assertAlmostEqual(data.at(START).oi_change, .05)
        self.assertEqual(data.at(at(4) - 1).long_sales, 800000)
        self.assertEqual(data.at(at(4)), Conditions())
        self.assertIsNone(data.at(release + HOUR - 1).surprise)
        self.assertEqual(data.at(release + HOUR).surprise, 1)
        self.assertIsNone(data.at(release + 25 * HOUR).surprise)

    def test_invalid_or_late_data(self):
        t = at(-1)
        for oi in ([[t, 0]], [[t + 1, 100]], [[t, 100], [t, 101]]):
            with self.assertRaises(ValueError):
                Drivers(oi, [], [])
        for change in ({"forecast_time": t}, {"forecast_url": ""}, {"url": ""}, {"unit": "bps"}):
            with self.assertRaises(ValueError):
                Drivers([], [], [dict(report(t), **change)])

    def test_veto_keeps_exact_interest_and_btc_thresholds(self):
        t = at(-1)
        level = Drivers([[t - 86400, 100], [t, 104]], [], []).at(START)
        self.assertFalse(veto(FULL, level, 97.5 / 100 - 1))
        self.assertEqual(veto(FULL, level, 97.49 / 100 - 1), "btc_drawdown")
        self.assertEqual(veto(FULL, Conditions(.0401), -.01), "rising_interest_in_decline")

    def test_breakout_uses_only_completed_candles(self):
        panel = {BTC: bars(), A: bars()}
        panel[A][N - 1, 1:] = [100, 103, 99, 102, 6000, 606000, 363600]
        prior = screens({s: rows[:N] for s, rows in panel.items()})
        signal, = prior[START]
        self.assertTrue(signal.accumulation and signal.burst)
        self.assertEqual((signal.price, signal.time), (102, START))
        panel[A][N:, 1:] = candle(70, 9000)
        panel[BTC][N:, 1:] = candle(130)
        validate(panel, at(-N), at(N))
        self.assertEqual({t: v for t, v in screens(panel).items() if t <= START}, prior)
        panel[A][N, 0] -= HOUR
        with self.assertRaises(ValueError):
            validate(panel, at(-N), at(N))

    def test_retest_needs_an_earlier_breakout_and_expires(self):
        panel = {BTC: bars(), A: bars()}
        panel[A][N - 1, 1:] = [100, 103, 99, 102, 6000, 606000, 363600]
        panel[A][N + 1, 1:] = candle(101.3)
        panel[A][N + 8, 1:] = candle(101.3)
        orders = screens(panel, retests=True)
        self.assertNotIn(START, orders)
        self.assertTrue(orders[at(2)][0].retest)
        self.assertNotIn(at(9), orders)
        panel[A][N - 1, 1:] = candle(100)
        self.assertNotIn(at(2), screens(panel, retests=True))


class AdaptiveWeekTests(unittest.TestCase):
    def setUp(self):
        self.panel = {s: bars() for s in [BTC, *ALTS]}
        self.rules = {s: InstrumentRules("binance", s, s.replace("/", ""), s.split("/")[0],
                                         "USDT", D(".01"), D(".001"), D(".001"), None) for s in ALTS}

    def week(self, orders, strategy=FULL, data=EMPTY):
        signals = {at(h): ideas(h, symbols) for h, symbols in orders.items()}
        validate(self.panel, at(-N), at(N))
        return simulate_week(self.panel, self.rules, signals, data, START, strategy)

    def test_empty_week_and_chronology(self):
        idle = self.week({})
        self.assertEqual((idle["entries"], idle["net"], idle["return_pct"], idle["hit"]), (0, 0, 0, False))
        for start in (at(1), at(N), at(-N)):
            with self.assertRaises(ValueError):
                simulate_week(self.panel, self.rules, {}, EMPTY, start, FULL)
        with self.assertRaises(ValueError):
            simulate_week(self.panel, self.rules, {START: ideas(1, [A])}, EMPTY, START, FULL)

    def test_summary_keeps_empty_weeks_and_rejects_gaps(self):
        idle = self.week({})
        filled = {**self.week({0: [A]}), "start": at(N)}
        result = describe([idle, filled])
        self.assertEqual(result["empty"], 1)
        self.assertAlmostEqual(result["average"], filled["return_pct"]/2)
        with self.assertRaises(ValueError):
            describe([filled, idle])

    def test_patient_exit_ignores_stall_but_retains_expiry_and_stop(self):
        trade, = self.week({0: [A]}, CASES["patient"])["trades"]
        self.assertEqual((trade["reason"], trade["exit"]), ("expiry", at(74)))
        self.panel[A][N + 4, 3] = 90
        trade, = self.week({0: [A]}, CASES["patient"])["trades"]
        self.assertEqual((trade["reason"], trade["exit"]), ("stop", at(6)))

    def test_cancel_on_new_release_or_intervening_low(self):
        blocked = self.week({89: [A]}, data=Drivers([], [], [report(at(88) + 1800)]))
        self.panel[A][N + 1, 3] = 97
        stopped = self.week({0: [A]}, CASES["stress"])
        for week in (blocked, stopped):
            self.assertEqual((week["counts"]["signals"], week["counts"]["cancelled"], week["entries"]), (1, 1, 0))

    def test_four_hour_veto_only_at_publication_and_when_enabled(self):
        t = at(3)
        self.panel[BTC][N + 3, 4] = 99
        interest = Drivers([[t - 86400, 100], [t, 105]], [], [])
        forced = Drivers([], [[t, 800000, 100000]], [])
        for feed, disabled in ((interest, "no_interest"), (forced, "no_liquidations")):
            result = self.week({3: [A]}, data=feed)
            self.assertEqual((result["counts"]["cancelled"], result["entries"]), (1, 0))
            self.assertEqual(self.week({3: [A]}, CASES[disabled], feed)["entries"], 1)

    def test_sizing_uses_the_last_completed_hour(self):
        self.panel[A][N, 1:] = candle(100, 50)
        first, = self.week({0: [A]})["trades"]
        self.panel[A][N + 1, 1:] = candle(100, 1)
        second, = self.week({0: [A]})["trades"]
        self.assertLessEqual(first["paid"], 50)
        self.assertEqual(first["paid"], second["paid"])

    def test_trailing_stop_cannot_trigger_on_its_own_candle(self):
        rows = self.panel[A][N:]
        rows[1, 1:] = [100, 111, 99, 110, 2000, 210000, 120000]
        rows[2, 1:] = candle(110)
        rows[3, 1:] = [110, 111, 107, 108, 2000, 218000, 120000]
        rows[4:, 1:] = candle(106)
        trade, = self.week({0: [A]})["trades"]
        self.assertEqual((trade["entry"], trade["reason"], trade["exit"]), (at(1), "trail", at(5)))

    def test_reuse_waits_for_actual_sale_and_never_borrows(self):
        rows = self.panel[A][N:]
        rows[1, 3] = 96
        rows[3, 1:] = candle(100, 0)  # exit due, no trades
        rows[4:, 1:] = candle(90)
        orders = {0: ALTS[:5], 3: ALTS[5:], 4: ALTS[5:]}
        self.assertEqual(self.week(orders, CASES["no_reuse"])["entries"], 5)
        result = self.week(orders)
        self.assertEqual((result["entries"], result["max_slots"], result["counts"]["reused"]), (6, 5, 1))
        self.assertGreaterEqual(result["min_cash"], 0)
        trades = result["trades"]
        sale, = [t for t in trades if t["symbol"] == A]
        new, = [t for t in trades if t["symbol"] == ALTS[5]]
        self.assertEqual((sale["exit"], new["signal"], new["entry"]), (at(4), at(4), at(5)))
        paid = sum(t["paid"] for t in trades if t["entry"] == at(1))
        self.assertLessEqual(paid, 1000)
        self.assertLessEqual(new["paid"], 1000 - paid + sale["received"])
        self.assertAlmostEqual(sum(t["received"] - t["paid"] for t in trades), result["net"])

    def test_limit_order_reserves_capacity_until_expiry_and_needs_penetration(self):
        strategy = replace(FULL, limit=True)
        # A touch of 99.70 is insufficient. While the bid is outstanding, an
        # unrelated sixth symbol cannot take its place or change the order size.
        self.panel[A][N + 1, 3] = 99.70
        missing = self.week({0: ALTS[:5], 1: ALTS[5:], 2: ALTS[5:]}, strategy)
        self.assertEqual(missing["counts"]["limit_missed"], 1)
        self.assertEqual(missing["counts"]["slots"], 1)
        self.assertEqual(missing["entries"], 5)
        late, = [t for t in missing["trades"] if t["symbol"] == ALTS[5]]
        self.assertEqual(late["signal"], at(2))
        self.panel[A][N + 1, 3] = 99.5
        filled = self.week({0: ALTS[:5], 1: ALTS[5:]}, strategy)
        self.assertEqual(filled["entries"], 5)
        self.assertEqual(filled["counts"]["slots"], 1)
        for symbol in ALTS[1:5]:
            paid = [next(t["paid"] for t in r["trades"] if t["symbol"] == symbol)
                    for r in (missing, filled)]
            self.assertEqual(*paid)

    def test_goal_requires_five_percent_net_on_all_cash_and_liquidity(self):
        for price, count, volume, hit in [(111, 1, 2000, False), (105, 5, 2000, False),
                                          (105.5, 5, 2000, False), (106, 5, 2000, True), (112, 5, 10, False)]:
            for symbol in ALTS[:5]:
                self.panel[symbol][N + 1, 1:] = candle(100, volume)
                self.panel[symbol][N + 2:, 1:] = candle(price)
            result = self.week({0: ALTS[:count]})
            self.assertGreater(result["trades"][0]["net"], 0)
            self.assertAlmostEqual(result["return_pct"], result["net"] / 10)
            self.assertEqual((result["hit"], result["thin"]), (hit, volume == 10))

    def test_stress_delays_entry_and_sale_and_increases_costs(self):
        normal, = self.week({0: [A]})["trades"]
        stress, = self.week({0: [A]}, CASES["stress"])["trades"]
        self.assertEqual((normal["entry"], normal["exit"]), (at(1), at(20)))
        self.assertEqual((stress["entry"], stress["exit"]), (at(2), at(22)))
        self.assertGreater(stress["fees"], normal["fees"])
        self.assertLess(stress["net"], normal["net"])

    def test_week_end_cannot_hide_an_unsold_position(self):
        orders = {N - 3: [A], N - 2: ALTS[1:]}
        trade, = self.week(orders)["trades"]
        self.assertEqual((trade["exit"], trade["reason"]), (at(N - 1), "week_end"))
        self.panel[A][-1, 1:] = candle(100, 0)
        with self.assertRaises(ValueError):
            self.week(orders)
