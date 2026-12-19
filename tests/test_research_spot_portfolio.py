"""Offline accounting and timing checks with hand-computed cash flows."""

import math
import unittest
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal as D
from typing import cast

import numpy as np

import research_spot_portfolio as p

# Monday 00:00 Moscow. Day zero is the closed Sunday used for the volume limit.
FIRST = int(datetime(2026, 1, 4, 21, tzinfo=UTC).timestamp())
DAY = 86_400
FILL = 9 * 3600
WEEK = 7 * DAY
TERMS = p.Terms(*map(D, (".1", ".01", ".01", "1000", "5")))
SYMBOLS = ("A", "B", "C", "D")
BUY_A = p.Decision((0,), ())
FLAT = p.Decision((), ())
ONE_SLOT = p.Rule(1)


def market(weeks=1, terms=TERMS):
    bars = np.full((8, 1 + 7 * weeks, len(SYMBOLS)), 100.0)
    bars[p.QUOTE] = 2_000_000
    bars[p.VOLUME] = 20_000
    bars[p.BUY_QUOTE] = 1_000_000
    return p.Tape(FIRST - DAY, SYMBOLS, (terms,) * len(SYMBOLS), bars)


def run_book(tape, signals, rule=ONE_SLOT, scenario="raw"):
    end = tape.start + tape.bars.shape[1] * DAY
    return p.simulate(tape, FIRST, end, rule, signals, p.CASES[scenario])


class SpotOrderTests(unittest.TestCase):
    def test_round_trip_rounds_against_trader_and_charges_both_sides(self):
        tape = market()
        order = p.purchase(0, 1, 1, D(1000), tape, p.CASES["base"])
        assert order is not None
        self.assertEqual(
            (order.raw, order.fill, order.units), (100, D("100.2"), D("9.96"))
        )
        self.assertEqual(order.debit, D("999.987984"))
        credit, price = p.value(order, D(100), TERMS, p.CASES["base"])
        self.assertEqual((price, credit), (D("99.8"), D("992.019984")))
        self.assertEqual(credit - order.debit, D("-7.968"))
        self.assertGreater((order.units + TERMS.step) * D("100.2") * D("1.002"), 1000)

    def test_liquidity_limits_total_debit_before_rounding_quantity(self):
        tape = market()
        tape.bars[p.QUOTE, 0, 0] = 100_100
        capped = p.purchase(0, 1, 1, D(1000), tape, p.CASES["base"])
        assert capped is not None
        self.assertEqual(capped.units, D(".99"))
        self.assertLessEqual(capped.debit, D("100.1"))
        tape = market(terms=replace(TERMS, maximum=D("1.259")))
        limited = p.purchase(0, 1, 1, D(1000), tape, p.CASES["raw"])
        assert limited is not None
        self.assertEqual(limited.units, D("1.25"))

    def test_minimums_and_unavailable_entries_reject_without_spending(self):
        tape = market()
        for field, day in ((p.MORNING, 1), (p.QUOTE, 0)):
            saved = tape.bars[field, day, 0]
            for bad in (0, -1, np.nan, np.inf):
                with self.subTest(field=field, bad=bad):
                    tape.bars[field, day, 0] = bad
                    self.assertIsNone(
                        p.purchase(0, 1, 1, D(1000), tape, p.CASES["raw"])
                    )
            tape.bars[field, day, 0] = saved
        tape.bars[p.QUOTE, 0, 0] = 4999
        self.assertIsNone(p.purchase(0, 1, 1, D(1000), tape, p.CASES["raw"]))
        tape.bars[p.QUOTE, 0, 0] = 5000
        self.assertIsNotNone(p.purchase(0, 1, 1, D(1000), tape, p.CASES["raw"]))
        higher = market(terms=replace(TERMS, minimum=D(".06")))
        self.assertIsNone(p.purchase(0, 1, 1, D(5), higher, p.CASES["raw"]))

    def test_delayed_fill_uses_only_pre_signal_turnover_and_execution_morning(self):
        tape = market()
        costs = p.Fees(D(0), D(0), lag=1)
        tape.bars[p.QUOTE, 0, 0] = 125_000
        tape.bars[p.MORNING, 2, 0] = 125
        before = p.purchase(0, 1, 2, D(1000), tape, costs)
        assert before is not None
        self.assertEqual((before.units, before.debit), (1, 125))
        tape.bars[:, 1:, 0] = np.nan
        tape.bars[p.MORNING, 2, 0] = 125
        self.assertEqual(p.purchase(0, 1, 2, D(1000), tape, costs), before)
        tape.bars[p.QUOTE, 0, 0] = 250_000
        after = p.purchase(0, 1, 2, D(1000), tape, costs)
        assert after is not None
        self.assertEqual(after.units, 2)
        for signal, day, amount in (
            (0, 1, 1000),
            (1, 1, 1000),
            (1, 3, 1000),
            (1, 2, 0),
        ):
            with self.assertRaises(ValueError):
                p.purchase(0, signal, day, D(amount), tape, costs)


class SpotBookTests(unittest.TestCase):
    def test_open_slots_split_remaining_cash_and_release_sale_proceeds_first(self):
        tape = market()
        tape.bars[p.QUOTE, 0, 0] = 100_000
        tape.bars[p.MORNING, 2, 0] = 120
        result = run_book(
            tape,
            {
                1: p.Decision((0, 1, 2, 3), ()),
                2: p.Decision((0, 1, 3), (1, 2)),
            },
            p.Rule(3),
        )
        # A uses only 100. B and C divide the remaining 900. After A sells
        # at 120 it cannot re-enter that morning, so D takes the freed slot.
        a, b, c, d = result["trades"]
        self.assertEqual([x["symbol"] for x in (a, b, c, d)], list(SYMBOLS))
        self.assertEqual([x["debit"] for x in (a, b, c, d)], [100, 450, 450, 120])
        self.assertEqual(a["exit"], d["entry"])
        self.assertEqual(a["credit"], d["debit"])
        (week,) = result["weeks"]
        self.assertEqual(week["holdings"], ["B", "C", "D"])
        self.assertEqual((week["entries"], week["exits"], week["marks"]), (4, 1, 3))
        self.assertEqual(week["end_nav"], 1020)

    def test_rejection_does_not_consume_a_slot_or_the_next_candidates_cash(self):
        tape = market()
        tape.bars[p.MORNING, 1, 0] = np.nan
        tape.bars[p.QUOTE, 0, 1] = 10
        result = run_book(tape, {1: p.Decision((0, 1, 2), ())}, p.Rule(2, once=True))
        (week,) = result["weeks"]
        (trade,) = result["trades"]
        self.assertEqual(
            (week["attempts"], week["rejects"], week["entries"]), (3, 2, 1)
        )
        self.assertEqual((trade["symbol"], trade["debit"]), ("C", 500))
        self.assertEqual(result["daily"], [1000] * 7)

    def test_missing_sale_retries_even_if_later_signal_would_keep_position(self):
        tape = market()
        tape.bars[p.MORNING, 2:4, 0] = [np.nan, 0]
        tape.bars[p.MORNING, 4, 0] = 80
        result = run_book(
            tape,
            {
                1: BUY_A,
                2: p.Decision((1,), ()),
                4: p.Decision((1,), (0,)),
            },
            p.Rule(2),
        )
        sold, current = result["trades"]
        self.assertEqual((sold["kind"], sold["credit"]), ("retry", 400))
        self.assertEqual(sold["exit"], FIRST + 3 * DAY + FILL)
        self.assertEqual((current["entry"], current["debit"]), (sold["exit"], 450))
        (week,) = result["weeks"]
        self.assertEqual((week["unfilled"], week["attempts"], week["exits"]), (2, 2, 1))
        self.assertEqual(result["daily"], [1000] * 3 + [900] * 4)

    def test_unavailable_close_writes_off_holding_and_cancels_pending_exit(self):
        for invalid in (np.nan, np.inf, 0, -5):
            with self.subTest(invalid=invalid):
                tape = market()
                tape.bars[p.MORNING, 2, 0] = np.nan
                tape.bars[p.CLOSE, 2, 0] = invalid
                result = run_book(
                    tape, {1: BUY_A, 2: FLAT, 3: p.Decision((1,), ())}, p.Rule(2)
                )
                lost, remaining = result["trades"]
                self.assertEqual(
                    (lost["kind"], lost["net"], lost["credit"]), ("unpriced", -500, 0)
                )
                self.assertEqual(lost["exit"], FIRST + 2 * DAY - 1)
                self.assertEqual((remaining["symbol"], remaining["debit"]), ("B", 250))
                (week,) = result["weeks"]
                self.assertEqual(
                    (week["lost"], week["unfilled"], week["end_nav"]), (1, 1, 500)
                )
                self.assertEqual(result["drawdown"], 50)

    def test_unpriced_loss_observes_full_cooldown_before_reentry(self):
        tape = market()
        tape.bars[p.CLOSE, 1, 0] = np.nan
        signals = {day: BUY_A for day in range(1, 6)}
        result = run_book(tape, signals, p.Rule(2, cooldown=3))
        lost, replacement = result["trades"]
        self.assertEqual((lost["kind"], lost["net"]), ("unpriced", -500))
        # Days 2, 3 and 4 are blocked even though the next morning has a valid price.
        self.assertEqual(replacement["signal"], FIRST + 4 * DAY)
        self.assertEqual(replacement["entry"], FIRST + 4 * DAY + FILL)
        self.assertEqual(replacement["debit"], 250)
        self.assertEqual(result["weeks"][0]["attempts"], 2)

    def test_full_writeoff_stops_before_a_zero_return_denominator(self):
        tape = market(2)
        tape.bars[p.CLOSE, 7, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "No capital left"):
            run_book(tape, {1: BUY_A})

    def test_missed_last_sale_is_a_terminal_mark_and_not_a_filled_exit(self):
        tape = market()
        tape.bars[p.MORNING, 7, 0] = np.nan
        tape.bars[p.CLOSE, 7, 0] = 90
        result = run_book(tape, {1: BUY_A, 7: FLAT})
        (trade,) = result["trades"]
        (week,) = result["weeks"]
        self.assertEqual((week["unfilled"], week["exits"], week["marks"]), (1, 0, 1))
        self.assertEqual(
            (trade["kind"], trade["credit"], trade["net"]), ("mark", 900, -100)
        )
        self.assertEqual(week["holdings"], ["A"])
        self.assertEqual(result["daily"][-1], 900)

    def test_below_minimum_exit_has_no_fictitious_sale_proceeds(self):
        tape = market()
        tape.bars[p.QUOTE, 0, 0] = 10_000
        tape.bars[p.MORNING, 2, 0] = 40
        result = run_book(tape, {1: BUY_A, 2: FLAT})
        (trade,) = result["trades"]
        (week,) = result["weeks"]
        self.assertEqual(
            (trade["kind"], trade["credit"], trade["net"]), ("dust", 0, -10)
        )
        self.assertEqual((trade["gross"], trade["cost"]), (-6, 4))
        self.assertEqual(
            (week["lost"], week["end_nav"], week["holdings"]), (1, 990, [])
        )

    def test_maximum_age_cooldown_and_once_restrict_reentry(self):
        signals = {1: BUY_A, 3: p.Decision((0,), (0,)), 4: BUY_A, 5: BUY_A, 6: BUY_A}
        rule = p.Rule(1, max_days=2, cooldown=2)
        first, second = run_book(market(), signals, rule)["trades"]
        self.assertEqual(
            (first["kind"], first["exit"]), ("time", FIRST + 2 * DAY + FILL)
        )
        self.assertEqual(
            (second["kind"], second["entry"]), ("mark", FIRST + 5 * DAY + FILL)
        )
        once = run_book(market(), signals, replace(rule, once=True))
        self.assertEqual(once["trades"], [first])

    def test_monday_sale_is_exposure_before_the_fill_even_with_no_new_buys(self):
        tape = market(3)
        tape.bars[p.MORNING, 8, 0] = 90
        result = run_book(tape, {7: BUY_A, 8: FLAT})
        bought, sold, idle = result["weeks"]
        self.assertEqual([row["exposed"] for row in (bought, sold, idle)], [1, 1, 0])
        self.assertEqual((sold["entries"], sold["exits"], sold["pct"]), (0, 1, -10))
        swapped = run_book(tape, {7: BUY_A, 8: p.Decision((1,), ()), 9: FLAT})
        self.assertEqual(swapped["weeks"][1]["exposed"], 2)

    def test_carry_marks_each_week_without_resetting_units_or_return_denominator(self):
        tape = market(2)
        tape.bars[p.CLOSE, 1:8, 0] = 110
        tape.bars[p.CLOSE, 8, 0] = 88
        tape.bars[p.CLOSE, 9:, 0] = 120
        result = run_book(tape, {1: BUY_A, 8: p.Decision((0,), (0,))})
        first, last = result["weeks"]
        (trade,) = result["trades"]
        self.assertEqual(
            (first["entries"], first["marks"], first["exits"], first["exposed"]),
            (1, 0, 0, 7),
        )
        self.assertEqual(
            (last["entries"], last["marks"], last["exits"], last["exposed"]),
            (0, 1, 0, 7),
        )
        self.assertEqual(
            (first["net"], first["end_nav"], last["start_nav"]), (100, 1100, 1100)
        )
        self.assertTrue(first["hit"])
        self.assertAlmostEqual(last["pct"], 100 * 100 / 1100)
        self.assertEqual(
            (last["hit"], last["initial_hit"], last["initial_pct"]), (False, True, 10)
        )
        self.assertEqual(
            (trade["kind"], trade["net"], trade["units"]), ("mark", 200, 10)
        )
        self.assertEqual(trade["exit"], FIRST + 2 * WEEK - 1)
        self.assertEqual(result["drawdown"], 20)

    def test_realized_sale_and_final_net_mark_reconcile_without_double_counting_costs(
        self,
    ):
        tape = market(2)
        tape.bars[p.MORNING, 2, 0] = 110
        tape.bars[p.CLOSE, 8:, 1] = 90
        signals = {1: p.Decision((0, 1), ()), 2: p.Decision((), (1,))}
        result = run_book(tape, signals, p.Rule(2), "base")
        sold, marked = result["trades"]
        self.assertEqual((sold["kind"], sold["net"]), ("rule", 45.7164))
        self.assertEqual((marked["kind"], marked["net"]), ("mark", -53.6844))
        self.assertEqual(result["daily"][-1], 992.032)
        self.assertEqual(result["weeks"][1]["exits"], 0)
        self.assertEqual(result["weeks"][1]["holdings"], ["B"])
        for series in ("weeks", "trades"):
            rows = result[series]
            for field, expected in (("gross", 0), ("net", -7.968), ("cost", 7.968)):
                self.assertAlmostEqual(math.fsum(row[field] for row in rows), expected)

    def test_restart_has_fresh_budget_no_pending_orders_and_no_inherited_once_flag(
        self,
    ):
        tape = market(2)
        tape.bars[p.MORNING, 7, 0] = np.nan
        tape.bars[p.CLOSE, 7, 0] = 80
        signals = {1: BUY_A, 7: FLAT, 8: BUY_A}
        rule = p.Rule(1, once=True)
        continuous = run_book(tape, signals, rule)
        (carried,) = continuous["trades"]
        self.assertEqual(
            (carried["kind"], carried["exit"]), ("retry", FIRST + WEEK + FILL)
        )
        self.assertEqual(continuous["weeks"][1]["start_nav"], 800)
        restarted = p.simulate(
            tape, FIRST + WEEK, FIRST + 2 * WEEK, rule, signals, p.CASES["raw"]
        )
        (current,) = restarted["trades"]
        self.assertEqual((current["kind"], current["debit"]), ("mark", 1000))
        self.assertEqual(current["signal"], FIRST + WEEK)
        self.assertEqual(restarted["daily"], [1000] * 7)
        self.assertEqual(run_book(tape, signals, rule), continuous)

    def test_stress_delays_both_orders_and_uses_no_signal_outside_the_window(self):
        tape = market(2)
        tape.bars[p.MORNING, 8, 0] = 1000
        signals = {7: p.Decision((1,), ()), 8: BUY_A, 9: FLAT, 14: BUY_A}
        result = p.simulate(
            tape, FIRST + WEEK, FIRST + 2 * WEEK, p.Rule(1), signals, p.CASES["stress"]
        )
        (trade,) = result["trades"]
        self.assertEqual((trade["symbol"], trade["signal"]), ("A", FIRST + WEEK))
        self.assertEqual(trade["entry"], FIRST + WEEK + DAY + FILL)
        self.assertEqual(trade["exit"], FIRST + WEEK + 2 * DAY + FILL)
        self.assertEqual(
            (trade["buy"], trade["sell"], trade["units"]), (100.3, 99.7, 9.93)
        )
        self.assertEqual((trade["debit"], trade["credit"]), (999.962916, 986.060916))
        self.assertEqual(result["daily"], [1000] + [986.098] * 6)

    def test_duplicate_invalid_and_non_integer_candidates_fail_before_order_processing(
        self,
    ):
        for invalid in ((0, 0), (-1,), (len(SYMBOLS),), (0.5,), (True,), ("0",)):
            indices = cast(tuple[int, ...], invalid)
            for pick in (p.Decision(indices, ()), p.Decision((), indices)):
                with self.subTest(pick=pick), self.assertRaises(ValueError):
                    run_book(market(), {1: pick})

    def test_invalid_calendar_inputs_and_constraints_are_rejected(self):
        tape = market(2)
        self.assertEqual(p.midnight("2026-01-05"), FIRST)
        self.assertEqual(tape.index(FIRST + 2 * WEEK), 15)
        for start, end in (
            (FIRST + 1, FIRST + WEEK),
            (FIRST, FIRST + WEEK - DAY),
            (FIRST + DAY, FIRST + WEEK + DAY),
            (FIRST, FIRST + 3 * WEEK),
        ):
            with self.assertRaises(ValueError):
                p.simulate(tape, start, end, p.Rule(1), {})
        for invalid in (
            lambda: replace(tape, start=tape.start + 1),
            lambda: replace(tape, symbols=("A", "B", "C", "C")),
            lambda: replace(tape, bars=tape.bars[:7]),
            lambda: replace(TERMS, step=D(0)),
            lambda: replace(TERMS, minimum=D(1001)),
            lambda: p.Rule(0),
            lambda: p.Rule(17),
            lambda: p.Rule(1, cooldown=-1),
            lambda: p.Fees(lag=2),
            lambda: p.Fees(fee=D(1)),
        ):
            with self.assertRaises(ValueError):
                invalid()
