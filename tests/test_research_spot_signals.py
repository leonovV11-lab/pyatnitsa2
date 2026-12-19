import unittest
from decimal import Decimal as D

import numpy as np

from research_spot_portfolio import (
    CASES,
    CLOSE,
    DAY,
    MORNING,
    Holding,
    Rule,
    Tape,
    Terms,
    midnight,
    purchase,
    sized_amount,
)
from research_spot_signals import CANDIDATES, Screen, decisions, ranked, spread_risk
from research_spot_sources import FOUR_HOURS, flow_change, positioning, validate_daily
from research_spot_study import resample, select, summarize


def synthetic():
    t = midnight("2024-01-01")
    names = ("BTCUSDT", "AAAUSDT", "BBBUSDT", "CCCUSDT", "DDDUSDT", "EEEUSDT")
    rule = Terms(*map(D, (".01", ".001", ".001", "100000", "5")))
    vals = np.ones((8, 126, len(names)))
    px = 100 * np.exp(np.arange(126).reshape(-1, 1)*np.arange(1, 7)*.001)
    vals[:5] = px
    vals[4] = 4e6/px
    vals[5] = 4e6
    vals[6] = 2e6
    vals[7] = px
    return Tape(t, names, (rule,)*len(names), vals)


class RiskSizingTests(unittest.TestCase):
    def test_position_reserve_is_joint_and_skips_unpriced_holdings(self):
        tape = synthetic()
        signal = 96
        rule = Rule(2, sizing="reserve")
        first = sized_amount(tape, rule, {}, D(1000), signal, signal, 1)
        self.assertEqual(first, D(200))
        pos = purchase(1, signal, signal, first, tape, CASES["base"])
        assert isinstance(pos, Holding)
        book = {1: pos}
        cash = D(1000)-pos.debit
        tape.bars[MORNING, signal+1, 1] = float(D(400)/pos.units)
        remaining = sized_amount(tape, rule, book, cash, signal+1, signal+1, 2)
        self.assertGreater(remaining, 0)
        self.assertLessEqual(remaining, D(81))
        tape.bars[MORNING, signal+1, 1] = np.nan
        self.assertEqual(sized_amount(tape, rule, book, cash, signal+1, signal+1, 2), 0)

    def test_scaling_uses_only_closed_history_and_limits_quiet_markets(self):
        tape = synthetic()
        rule = Rule(2, sizing="scale")
        full = sized_amount(tape, rule, {}, D(1000), 96, 95, 1)
        self.assertEqual(full, D(300))
        tape.bars[CLOSE, 71:95:2, 1] *= .8
        limited = sized_amount(tape, rule, {}, D(1000), 96, 95, 1)
        self.assertTrue(0 < limited < full)
        tape.bars[CLOSE, 95:, 1] = 4
        self.assertEqual(limited, sized_amount(tape, rule, {}, D(1000), 96, 95, 1))
        tape.bars[CLOSE, 94, 1] = np.nan
        self.assertEqual(sized_amount(tape, rule, {}, D(1000), 96, 95, 1), 0)


class SignalTests(unittest.TestCase):
    def test_past_signals_invariant_to_future_prices_liquidity_and_delisting(self):
        tape = synthetic()
        start = tape.start + 91*DAY
        end = start+28*DAY
        first = decisions(tape, start, end)
        tape.bars[:, 105:, 1:] = np.nan
        tape.bars[CLOSE, 105:, 0] = 1
        second = decisions(tape, start, end)
        self.assertNotEqual(first, second)
        for key in first:
            earlier = {i: row for i, row in first[key].items() if i <= 105}
            self.assertEqual(earlier, {i: row for i, row in second[key].items() if i <= 105}, key)
        self.assertTrue(first["channel"][105].buy)
        self.assertNotIn(1, second["channel"][106].buy)

    def test_listing_requires_history_and_does_not_confuse_gaps_with_a_new_listing(self):
        tape = synthetic()
        tape.bars[:, :79, 1] = np.nan
        tape.bars[:, 49:79, 2] = np.nan
        opening = tape.start+91*DAY
        debut = decisions(tape, opening, opening+14*DAY)["debut"]
        self.assertNotIn(1, debut[92].buy)
        self.assertIn(1, debut[93].buy)
        self.assertNotIn(2, debut[93].buy)
        tape.bars[:, :96, 3] = np.nan
        series = decisions(tape, opening, opening+28*DAY)["debut"]
        self.assertNotIn(3, series[109].buy)
        self.assertIn(3, series[110].buy)

    def test_short_history_and_misaligned_weeks_fail(self):
        tape = synthetic()
        for day in (84, 88, 123):
            with self.assertRaises(ValueError):
                decisions(tape, tape.start+day*DAY, tape.start+(day+7)*DAY)

    def test_correlation_filter_and_tie_order(self):
        a = np.array([-.10, .15, -.02, .10])
        self.assertEqual(spread_risk((0, 1, 2), np.stack([a, a*3, -a], axis=1)), (0, 2))
        ids = np.array([4, 3, 5, 6])
        self.assertEqual(ranked(ids, np.array([1., 1., 7., np.nan]), np.ones(4, dtype=bool)), (5, 3, 4))
        frame = Screen(synthetic().bars[:, :85], np.full(6, 85), 0)
        self.assertEqual(frame.slow()["durable"].buy, (5, 4, 3))

    def test_unavailable_or_broken_daily_rows_do_not_pass_validation(self):
        valid = np.array([[0, 10, 11, 9, 10, 5, 50, 25, 10]], dtype=float)
        validate_daily(valid, 0, DAY)
        for index, value in ((0, 1), (0, np.nan), (2, 8), (3, 11), (4, np.nan),
                             (5, -1), (6, 80), (7, 51), (8, np.inf), (8, 0)):
            row = valid.copy()
            row[0, index] = value
            with self.assertRaises(ValueError):
                validate_daily(row, 0, DAY)

    def test_taker_share_uses_only_complete_preceding_four_hour_candles(self):
        rows = np.zeros((187, 10))
        rows[:, 0] = np.arange(187)*FOUR_HOURS
        rows[:, 6] = 10
        rows[:168, 9] = 4
        rows[168:, 9] = 6
        when = np.array([186*FOUR_HOURS+3600])
        self.assertAlmostEqual(flow_change(rows, when)[0], .2)
        rows[-1, 9] = 1
        self.assertAlmostEqual(flow_change(rows, when)[0], .2)
        self.assertTrue(np.isnan(flow_change(np.delete(rows, 85, axis=0), when)[0]))
        with self.assertRaises(ValueError):
            flow_change(np.concatenate((rows, rows[-1:])), when)

    def test_metrics_require_observed_values_and_focus_on_coin_open_interest(self):
        grid = np.arange(44)*FOUR_HOURS
        data = np.ones((44, 7))
        data[:, 0] = grid
        data[42] = [grid[42]-300, 2, 4, .5, 1, 8, 20]
        data[43] = [grid[43], 12, 12, 12, 12, 12, 12]
        when = np.array([grid[42]+3600])
        np.testing.assert_allclose(positioning(grid, data, when)[0], np.log([2, .5, 8]))
        data[0, 1] = np.nan
        self.assertTrue(np.isnan(positioning(grid, data, when)[0, 0]))
        data[42, 0] = grid[42]+1
        with self.assertRaises(ValueError):
            positioning(grid, data, when)

    def test_compounding_and_idle_week(self):
        rows = [{"start": i*7*DAY, "net": n, "gross": n, "cost": 0, "pct": pct, "entries": 0,
                 "exits": 0, "exposed": 0, "rejects": 0, "marks": 0, "hit": pct >= 10,
                 "initial_hit": n >= 100, "lost": 0} for i, (n, pct) in enumerate([(100, 10), (0, 0), (-110, -10)])]
        result = {"weeks": rows, "trades": [], "drawdown": 10}
        summary = summarize(result, result, resample(3))
        self.assertEqual(summary["average"], 0)
        self.assertAlmostEqual(summary["total"], -1)
        self.assertLess(summary["geometric"], 0)
        self.assertEqual(summary["hits"], 1)
        self.assertEqual(summary["relative_interval"], [0, 0])

    def test_selection_rejects_lucky_sparse_or_fragile_candidates_and_holdout(self):
        def row(score=.1, count=12, dd=20):
            return {"summary": {"without_best": score, "buys": count, "drawdown": dd}}
        models = {k: {"base": row(), "stress": row(-.1)} for k in CANDIDATES}
        models["leader"]["stress"] = row(count=7)
        models["debut"]["stress"] = row(dd=40)
        results = {"period": "validation", "survivors_only": False, "models": models}
        self.assertIsNone(select(results)["selected"])
        models["channel"]["stress"] = row()
        self.assertEqual(select(results)["selected"], "channel")
        for changed in ({"survivors_only": True}, {"period": "test"}):
            with self.assertRaises(ValueError):
                select(results | changed)
