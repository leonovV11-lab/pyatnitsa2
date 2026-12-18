import unittest
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal as D

import numpy as np

import research_carry as c
from research_carry_replay import switching_reference

# Monday 00:00 Moscow. The first daily scan is three hours later, at midnight UTC.
FIRST = int(datetime(2026, 1, 4, 21, tzinfo=UTC).timestamp())
SCAN = 168
ENTRY = SCAN + 1
ROLLOVER = 165 + 168
RULES = c.Terms(*map(D, (".1", ".1", ".01", ".01", "100", "5", "5")))


def market(weeks=1, rate=.001):
    bars = np.full((165 + 168 * weeks, 17), 100.0)
    bars[:, c.TIME] = FIRST + (np.arange(len(bars)) - 165) * c.HOUR
    bars[:, [c.SV, c.FV]] = 10_000
    bars[:, [c.SQ, c.FQ]] = 1_000_000
    rates = c.funding(bars, [[int(t) * 1000, rate, 100] for t in bars[::8, c.TIME]])
    return c.Market(bars, rates, RULES)


def simulate(panel, policy=c.ROLL):
    end = int(next(iter(panel.values())).bars[-1, c.TIME]) + c.HOUR
    return c.replay(panel, FIRST, end, policy)


class CarryTests(unittest.TestCase):
    def test_aligned_cannot_enter_while_exit_is_already_due(self):
        m = market(weeks=5)
        i = 28*24 + 24
        m.rates[:i-168, 0] *= -2
        rule = c.CASES["aligned"]
        self.assertIsNotNone(c.rank(m, i, c.CASES["reserve"]))
        self.assertLess(c.exit_rate(m, i, rule), 0)
        self.assertIsNone(c.rank(m, i, rule))
        m.rates[i:, 0] = .5
        self.assertIsNone(c.rank(m, i, rule))
        m.rates[i-28*24:i-168, 0] = 0
        self.assertIsNotNone(c.rank(m, i, rule))
        self.assertIsNotNone(c.rank(market(), SCAN, rule))

    def test_hindsight_switching_takes_one_best_rate_per_hour_and_excludes_warmup(self):
        a, b = market(2, -.002), market(2, -.002)
        a.rates[164, 0] = .2
        a.rates[165, 0], b.rates[165, 0] = .003, .001
        b.rates[332, 0] = .004
        panel = {"A": a, "B": b}
        first, second = switching_reference(panel, 2)
        self.assertAlmostEqual(first, 100*((1+.4*.003)*(1+.4*.004)-1))
        self.assertEqual(second, 0)
        with self.assertRaises(ValueError):
            switching_reference(panel, 1)

    def test_reserve_prefers_liquidity_and_keeps_three_quarters_for_margin(self):
        liquid, high_rate = market(2), market(2, .002)
        liquid.bars[:, [c.SQ, c.FQ]] *= 2
        result = simulate({"LOW": liquid, "HIGH": high_rate}, c.CASES["reserve"])
        trade, = result["trades"]
        self.assertEqual(trade["symbol"], "LOW")
        self.assertGreaterEqual(trade["margin"], .75 * trade["principal"])
        self.assertIsNone(c.rank(market(1, -.001), SCAN, c.CASES["reserve"]))

    def test_decision_excludes_current_and_future_prices_volume_and_funding(self):
        m = market()
        score = c.rank(m, SCAN, c.ROLL)
        self.assertIsNotNone(score)
        m.bars[SCAN:, [c.FC, c.SQ, c.FQ]] = 0
        m.rates[SCAN:, 0] = -.1
        self.assertEqual(c.rank(m, SCAN, c.ROLL), score)
        m.bars[SCAN - 1, c.SQ] = 0
        self.assertIsNone(c.rank(m, SCAN, c.ROLL))
        with self.assertRaises(ValueError):
            c.rank(m, SCAN - 1, c.ROLL)

    def test_funding_uses_reported_marks_offsets_and_irregular_intervals(self):
        bars = market().bars[:16]
        start = int(bars[0, c.TIME]) * 1000
        hour = c.HOUR * 1000
        rows = [[start, .001, 101], [start + 4 * hour + 15_000, -.002, None],
                [start + 5 * hour, .003, 102], [start + 13 * hour, -.004, 99],
                [start + 16 * hour, .01, 111]]
        result = c.funding(bars, rows)
        self.assertEqual(np.flatnonzero(result[:, 1]).tolist(), [0, 4, 5, 13])
        self.assertEqual(result[0].tolist(), [.001, 101, 0])
        self.assertEqual(result[4].tolist(), [-.002, 100, 1])
        for invalid in (rows[:1] + rows, rows[:2] + rows[3:],
                        [[start + 15_001, .01, 100], *rows[1:]]):
            with self.assertRaises(ValueError):
                c.funding(bars, invalid)

    def test_settlement_sign_and_ambiguous_open_and_close(self):
        m = market()
        m.rates[ENTRY:, 0] = 0
        m.rates[ENTRY] = .01, 100, 0
        m.rates[ENTRY + 1] = .002, 102, 0
        m.rates[ENTRY + 2] = -.001, 100, 1
        m.rates[-1] = -.003, 101, 0
        result = simulate({"A": m}, c.CASES["weekly"])
        trade, = result["trades"]
        week, = result["weeks"]
        self.assertAlmostEqual(trade["funding"], trade["qty"] * (.204 - .100 - .303))
        # The 20 zero-rate settlements inside the trade still count as events.
        self.assertEqual((week["payments"], week["estimated_marks"]), (23, 1))
        self.assertEqual(week["payments"], trade["payments"])
        m.rates[ENTRY, 0] *= -1
        m.rates[-1, 0] *= -1
        trade, = simulate({"A": m}, c.CASES["weekly"])["trades"]
        self.assertAlmostEqual(trade["funding"], trade["qty"] * (-1 + .204 - .100))

    def test_two_leg_costs_ticks_step_and_collateral_share_one_budget(self):
        m = market()
        pos = c.open_pair("A", m, ENTRY, D(1000), c.ROLL)
        assert pos is not None
        self.assertEqual((pos.spot, pos.short, pos.qty), (D("100.2"), D("99.9"), D("3.98")))
        unit = D("100.2") * D("1.002") + D("99.9") * D(".0006")
        self.assertEqual(pos.margin, D(1000) - pos.qty * unit)
        self.assertGreaterEqual(pos.margin, D(600))
        self.assertGreater((pos.qty + RULES.step) * unit, D(400))
        equity, gross = pos.value(m.bars[ENTRY], RULES, c.ROLL, close=True)
        # Per unit: 0.40 spot spread, 0.20 perp spread, 0.40 + 0.12 fees.
        self.assertEqual((equity, gross), (D(1000) - pos.qty * D("1.12"), 0))
        m.bars[ENTRY + 1, [c.SC, c.FC]] = 110
        self.assertEqual(pos.value(m.bars[ENTRY + 1], RULES, c.ROLL, close=True)[1], 0)
        m.bars[ENTRY + 1, c.FC] = 111
        self.assertEqual(pos.value(m.bars[ENTRY + 1], RULES, c.ROLL, close=True)[1], -pos.qty)

    def test_previous_volume_and_minimums_constrain_both_legs(self):
        m = market()
        m.bars[ENTRY - 1, c.FV] = 123.9
        pos = c.open_pair("A", m, ENTRY, c.BUDGET, c.ROLL)
        assert pos is not None
        self.assertEqual(pos.qty, D("1.23"))
        for name in ("spot_min", "perp_min"):
            rules = replace(RULES, **{name: D(125)})
            self.assertIsNone(c.open_pair("A", replace(m, terms=rules), ENTRY, c.BUDGET, c.ROLL))

    def test_rolling_marks_to_net_exit_once_and_keeps_one_pair(self):
        m = market(2)
        m.rates[ROLLOVER] = .002, 100, 0
        result = simulate({"A": m, "B": market(2, .0005)})
        first, second = result["weeks"]
        trade, = result["trades"]
        self.assertEqual((trade["symbol"], trade["entry"]), ("A", FIRST + 4 * c.HOUR))
        self.assertEqual([w["start"] for w in result["weeks"]], [FIRST, FIRST + c.WEEK])
        self.assertEqual((first["opens"], first["closes"], first["carried"]), (1, 0, True))
        self.assertEqual((second["opens"], second["closes"], second["carried"]), (0, 1, False))
        self.assertEqual(first["end_nav"], second["start_nav"])
        self.assertAlmostEqual(first["cost"], trade["qty"] * 1.12)
        self.assertAlmostEqual(first["funding"], trade["qty"] * 20 * .1)
        self.assertAlmostEqual(second["funding"], trade["qty"] * (21 * .1 + .2))
        self.assertAlmostEqual(second["cost"], 0)
        self.assertAlmostEqual(second["end_nav"], 1000 + trade["net"])

    def test_weekly_reopens_with_only_the_previous_net_proceeds(self):
        result = simulate({"A": market(2)}, c.CASES["weekly"])
        first, second = result["trades"]
        self.assertEqual(first["exit"], FIRST + c.WEEK - c.HOUR)
        self.assertEqual(second["entry"], FIRST + c.WEEK + 4 * c.HOUR)
        self.assertAlmostEqual(second["principal"], 1000 + first["net"])
        self.assertTrue(all(w["cost"] > 0 and not w["carried"] for w in result["weeks"]))

    def test_interim_basis_loss_is_reversed_when_spread_closes(self):
        m = market(2)
        m.bars[ROLLOVER - 1, [c.FH, c.FC]] = 101
        result = simulate({"A": m})
        first, second = result["weeks"]
        trade, = result["trades"]
        self.assertAlmostEqual(first["basis"], -trade["qty"])
        self.assertAlmostEqual(second["basis"], trade["qty"])
        self.assertEqual(trade["basis"], 0)
        self.assertAlmostEqual(first["net"] + second["net"], trade["net"])

    def test_reversal_waits_for_completed_day_and_cannot_exit_a_halted_leg(self):
        m = market()
        m.rates[SCAN, 0] = -.02
        trade, = simulate({"A": m})["trades"]
        self.assertEqual(trade["entry"], FIRST + 4 * c.HOUR)
        self.assertEqual(trade["reason"], "reversal")
        self.assertEqual(trade["exit"], trade["entry"] + c.DAY)
        m.bars[ENTRY + 24, [c.FV, c.FQ]] = 0
        with self.assertRaisesRegex(ValueError, "halt"):
            simulate({"A": m})

    def test_horizon_is_28_days_with_either_execution_delay(self):
        m = market(5)
        for policy in (c.ROLL, c.CASES["stress"]):
            with self.subTest(lag=policy.lag):
                result = simulate({"A": m}, policy)
                first, second = result["trades"]
                self.assertEqual(first["reason"], "horizon")
                self.assertEqual(first["entry"], FIRST + (3 + policy.lag) * c.HOUR)
                self.assertEqual(first["exit"] - first["entry"], 28 * c.DAY)
                self.assertGreater(second["entry"], first["exit"])
                self.assertAlmostEqual(second["principal"], 1000 + first["net"])

    def test_isolated_guard_exits_next_open_and_fails_closed_on_extreme_move(self):
        m = market()
        m.bars[ENTRY + 1, c.MH] = 120
        m.bars[ENTRY + 2, c.MH] = 260
        trade = simulate({"A": m})["trades"][0]
        self.assertEqual((trade["reason"], trade["exit"]), ("margin_guard", FIRST + 6 * c.HOUR))
        m.bars[ENTRY + 1, c.MH] = 260
        with self.assertRaisesRegex(ValueError, "Isolated collateral"):
            simulate({"A": m})

    def test_idle_weeks_and_rejected_entries_keep_full_cash(self):
        m = market(2, -.001)
        result = simulate({"A": m})
        self.assertEqual(result["trades"], [])
        self.assertEqual(len(result["weeks"]), 2)
        for week in result["weeks"]:
            self.assertEqual((week["end_nav"], week["return_pct"], week["hit"]), (1000, 0, False))
        m = market()
        m.bars[ENTRY, [c.SV, c.SQ]] = 0
        week, = simulate({"A": m}, c.CASES["weekly"])["weeks"]
        self.assertEqual((week["rejected"], week["opens"], week["net"]), (1, 0, 0))
