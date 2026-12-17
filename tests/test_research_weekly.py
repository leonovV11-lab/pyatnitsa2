import unittest
from dataclasses import replace
from decimal import Decimal as D

from market import InstrumentRules
from research_pullback import BTC, Hour
from research_weekly import BAR, LOOKBACK, WEEK, Leader, select, simulate, summarize

MONDAY = 1704067200


def candle(i, px=100):
    return Hour(MONDAY + i * BAR, px, px + 1, px - 1, px, 100000, 100000 * px)


class RotationTests(unittest.TestCase):
    def setUp(self):
        self.rule = InstrumentRules("okx", BTC, "BTC-USDT", "BTC", "USDT",
                                    D("0.01"), D("0.001"), D("0.001"), None)
        self.tape = [candle(i) for i in range(42)]
        self.idea = Leader(BTC, 1, 100, 0.06)

    def simulate(self, **options):
        return simulate([self.idea], {BTC: self.tape}, {BTC: self.rule}, decision=MONDAY, **options)

    def test_only_earlier_aligned_history_is_allowed(self):
        bars = [candle(i, 100 + i / 10) for i in range(-LOOKBACK, 0)]
        panel = {s: bars for s in [BTC, *(f"ALT{i}/USDT" for i in range(12))]}
        leaders, favorable = select(panel, decision=MONDAY)
        self.assertTrue(favorable)
        self.assertEqual(len(leaders), 5)
        panel[BTC] = bars[1:] + [candle(0)]
        with self.assertRaises(ValueError):
            select(panel, decision=MONDAY)
        with self.assertRaises(ValueError):
            select(panel, decision=MONDAY + 86400)

    def test_target_on_whole_principal_ignores_bar_crossing_monday(self):
        self.tape[40] = candle(40, 110)
        week = self.simulate()
        self.assertFalse(week["hit"])
        self.assertLessEqual(week["deployed"], 200)
        self.assertTrue(self.simulate(benchmark=True)["hit"])
        self.tape[41] = candle(41, 500)
        self.assertEqual(self.simulate(), week)
        self.assertEqual(week["start"], MONDAY - 10800)
        self.assertEqual(week["trades"][0]["exit"], MONDAY + 40 * BAR)

    def test_protective_exit_has_delay_and_does_not_fill_at_stop(self):
        self.tape[1] = replace(candle(1), low=90)
        self.tape[3] = candle(3, 80)
        result = self.simulate()
        trade, = result["trades"]
        self.assertEqual(trade["reason"], "stop")
        self.assertEqual(trade["exit"], MONDAY + 3 * BAR)
        self.assertLess(trade["net"], -35)
        self.assertEqual(result["net"], result["realized"])
        self.assertEqual(self.simulate(stress=True)["trades"][0]["entry"], MONDAY + 2 * BAR)

    def test_no_verified_goal_on_mark_or_insufficient_volume(self):
        self.tape[40] = replace(candle(40, 140), base_volume=0, turnover=0)
        week = self.simulate()
        self.assertGreater(week["return_pct"], 5)
        self.assertEqual(week["realized"], 0)
        self.assertFalse(week["hit"])
        self.tape[40] = replace(candle(40, 140), base_volume=1, turnover=140)
        week = self.simulate()
        self.assertEqual(week["thin"], 1)
        self.assertFalse(week["hit"])

    def test_weekly_stats_preserve_empty_weeks_and_reject_gaps(self):
        week = self.simulate()
        empty = simulate([], {}, {}, decision=MONDAY + WEEK)
        report = summarize([week, empty])
        self.assertEqual((report["weeks"], report["empty"]), (2, 1))
        self.assertEqual(report["avg"], week["return_pct"] / 2)
        with self.assertRaises(ValueError):
            summarize([week, empty, empty])
