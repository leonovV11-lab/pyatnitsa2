"""Calendar sales and delayed exits on a single spot account."""
import unittest
from decimal import Decimal as D

import numpy as np

from research_spot_portfolio import (
    CASES,
    CLOSE,
    DAY,
    FILL_DELAY,
    MORNING,
    QUOTE,
    Decision,
    Fees,
    Rule,
    Tape,
    Terms,
    midnight,
    simulate,
)
from research_spot_settlement import assess, confirmed_flow, select_policy
from research_spot_sources import Extra

START = midnight("2026-01-05")
BUY = Decision((0,), (0,))
RAW = CASES["raw"]


def market(weeks=2):
    bars = np.full((8, 1+7*weeks, 2), 100.0)
    bars[QUOTE] = 2_000_000
    limits = Terms(*map(D, (".01", ".01", ".01", "1000", "5")))
    return Tape(START-DAY, ("A", "B"), (limits, limits), bars)


def play(tape, mode="threshold", fees=RAW, orders=None):
    end = tape.start + tape.bars.shape[1]*DAY
    if orders is None:
        orders = {i: BUY for i in range(1, tape.index(end))}
    return simulate(tape, START, end, Rule(1), orders, fees, weekly_exit=mode)


class WeeklySettlementTests(unittest.TestCase):
    def test_threshold_orders_use_tomorrow_price_can_lose_and_reset_on_monday(self):
        tape = market()
        tape.bars[CLOSE, 1, 0] = 105
        tape.bars[MORNING, 2, 0] = 94
        tape.bars[MORNING, 7, 0] = 160
        result = play(tape)
        trade, following = result["trades"]
        self.assertEqual(trade["net"], -60)
        self.assertEqual(trade["exit"], START+DAY+FILL_DELAY)
        self.assertEqual(following["entry"], START+7*DAY+FILL_DELAY)
        self.assertEqual(result["weeks"][1]["start_nav"], 940)
        self.assertEqual(result["weeks"][0]["early_signal"], START+DAY)
        stats = assess(result)
        self.assertEqual((stats["early"], stats["settled_hits"], stats["max_gap"]), (1, 0, 2))

    def test_costs_and_intraday_high_prevent_false_early_exits(self):
        tape = market()
        tape.bars[1, 1, 0] = 150
        tape.bars[CLOSE, 1, 0] = 105
        tape.bars[MORNING, 6, 0] = 107
        result = play(tape, fees=CASES["base"])
        self.assertIsNone(result["weeks"][0]["early_signal"])
        self.assertEqual(result["trades"][0]["exit"], START+5*DAY+FILL_DELAY)
        self.assertEqual(assess(result)["settled_hits"], 1)
        self.assertEqual(assess(play(tape, "calendar"))["early"], 0)

    def test_lag_applies_to_entries_and_early_and_calendar_sales(self):
        tape = market()
        tape.bars[CLOSE, 2, 0] = 106
        tape.bars[MORNING, 3, 0] = 130
        tape.bars[MORNING, 4, 0] = 105
        result = play(tape, fees=Fees(D(0), D(0), 1))
        first, second = result["trades"]
        self.assertEqual(first["entry"], START+DAY+FILL_DELAY)
        self.assertEqual(first["exit"], START+3*DAY+FILL_DELAY)
        self.assertEqual(first["net"], 50)
        self.assertEqual(second["entry"], START+8*DAY+FILL_DELAY)
        self.assertEqual(second["exit"], START+13*DAY+FILL_DELAY)
        self.assertEqual(assess(result)["settled_hits"], 1)

    def test_missing_saturday_retries_and_carry_in_or_out_prevents_settlement(self):
        tape = market()
        tape.bars[CLOSE, 6:8, 0] = 106
        tape.bars[MORNING, 6, 0] = np.nan
        tape.bars[MORNING, 7, 0] = 105
        ledger = play(tape, "calendar", orders={1: BUY})
        self.assertEqual(ledger["trades"][0]["kind"], "retry")
        self.assertEqual(assess(ledger)["settled_hits"], 1)
        tape.bars[MORNING, 7, 0] = np.nan
        tape.bars[MORNING, 8, 0] = 112
        ledger = play(tape, "calendar", orders={1: BUY})
        self.assertEqual((ledger["weeks"][0]["holdings"], ledger["weeks"][1]["exits"]), (["A"], 1))
        summary = assess(ledger)
        self.assertEqual((summary["hits"], summary["settled_hits"], summary["unsettled"]), (2, 0, 2))

    def test_hold_marks_are_not_sold_and_idle_and_missing_weeks_remain(self):
        tape = market(3)
        tape.bars[CLOSE, 8:, 0] = 106
        ledger = play(tape, "carry", orders={8: BUY})
        self.assertEqual(ledger["trades"][0]["kind"], "mark")
        summary = assess(ledger)
        self.assertEqual((summary["idle"], summary["hits"], summary["settled_hits"]), (1, 1, 0))
        tape.bars[CLOSE, 10, 0] = np.nan
        impaired = assess(play(tape, "calendar", orders={8: BUY}, fees=CASES["base"]))
        self.assertGreater(impaired["unsettled"], 0)
        self.assertLess(impaired["total"], 0)
        with self.assertRaises(ValueError):
            play(tape, "future")

    def test_order_patch_never_relaxes_original_eligibility_or_uses_a_future_observation(self):
        s = {1: Decision((0, 1), (0, 1)), 2: Decision((1,), ())}
        extra = Extra((1, 0), (0, 1), np.array([[1, 1], [np.nan, .1], [-.1, .1]]),
                      np.zeros((3, 2)), np.zeros((3, 2, 3)))
        selected = confirmed_flow(s, extra)
        self.assertEqual(selected, {1: Decision((0,), (0, 1)), 2: Decision((), ())})
        extra.spot[2] = [1, 1]
        self.assertEqual(confirmed_flow(s, extra)[1], selected[1])
        self.assertEqual(s[1].buy, (0, 1))

    def test_selection_requires_earlier_period_and_both_stressed_and_unstressed_support(self):
        good = {"ex_two": 1, "draw": 30, "entries": 10, "settled_hits": 8}
        rows = {"lower": {"base": good, "stress": dict(good, settled_hits=2)},
                "higher": {"base": good, "stress": dict(good, settled_hits=4)}}
        self.assertEqual(select_policy("validation", rows), "higher")
        with self.assertRaises(ValueError):
            select_policy("test", rows)
        rows["higher"]["stress"]["draw"] = 41
        rows["lower"]["stress"]["ex_two"] = -1
        self.assertIsNone(select_policy("validation", rows))
