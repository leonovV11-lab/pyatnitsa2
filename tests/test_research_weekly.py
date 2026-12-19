import unittest
from dataclasses import replace
from decimal import Decimal as D

from market import InstrumentRules
from research_pullback import BTC, Hour
from research_weekly import BAR, LOOKBACK, WEEK, Leader, select, simulate, summarize
from research_weekly_choice import HISTORY, RULES, replay_choice
from research_weekly_rescan import allocate
from research_weekly_retest import confirm, describe, shortlist

MONDAY = 1704067200


def candle(i, px=100):
    return Hour(MONDAY + i * BAR, px, px + 1, px - 1, px, 100000, 100000 * px)


class RotationTests(unittest.TestCase):
    def test_rescan_retains_first_signals_never_borrows_a_sixth_slot(self):
        first = replace(self.idea, signal_bar=3)
        later = [replace(first, symbol=f"A{i}/USDT", signal_bar=i+2) for i in range(6)]
        offers = allocate([[first], [first, *later], []])
        self.assertEqual(len(offers), 5)
        self.assertEqual(offers[0], first)
        self.assertEqual([o.signal_bar for o in offers], [3, 14, 15, 16, 17])
        self.assertEqual(len({o.symbol for o in offers}), 5)
        self.assertEqual(allocate([[], [], [first]])[0].signal_bar, 27)
        with self.assertRaises(ValueError):
            allocate([[replace(first, signal_bar=13)]])

    def test_choice_never_sees_current_week_or_credits_one_lucky_gain(self):
        models = {rule + "_" + case: {"windows": [
            {"start": MONDAY + i * WEEK, "return_pct": 0.5, "marks": 0, "thin": 0,
             "entries": 2, "hit": False} for i in range(HISTORY + 1)]}
                  for rule in RULES for case in ("base", "stress")}
        models["rebound_base"]["windows"][0]["thin"] = 1
        models["relative_base"]["windows"][-1]["return_pct"] = -10
        decision, = replay_choice(models)
        self.assertEqual(decision["selected"], "relative")
        self.assertEqual(decision["base"]["return_pct"], -10)
        models["relative_stress"]["windows"][0]["return_pct"] = 100
        models["relative_stress"]["windows"][1]["return_pct"] = -20
        decision, = replay_choice(models)
        self.assertEqual(decision["selected"], "cash")
        models["rebound_base"]["windows"][1]["start"] += WEEK
        with self.assertRaises(ValueError):
            replay_choice(models)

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
        self.assertFalse(self.simulate(benchmark=True)["hit"])  # A 10% gross rise misses after costs.
        self.tape[40] = candle(40, 112)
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

    def test_shortlist_can_find_strength_when_bitcoin_falls(self):
        baseline = [candle(i, 100 - i * 0.1) for i in range(-LOOKBACK, 0)]
        panel = {s: baseline for s in [BTC, *(f"ALT{i}/USDT" for i in range(12))]}
        panel["UP/USDT"] = [candle(i, 100 + i * 0.1) for i in range(-LOOKBACK, 0)]
        panel["DOWN/USDT"] = [candle(i, 100 - i * 0.4) for i in range(-LOOKBACK, 0)]
        watch = shortlist(panel, decision=MONDAY)
        self.assertEqual([x.symbol for x in watch["relative"]], ["UP/USDT"])
        self.assertEqual([x.symbol for x in watch["rebound"]], ["DOWN/USDT"])
        panel[BTC] = baseline[1:] + [candle(0)]
        with self.assertRaises(ValueError):
            shortlist(panel, decision=MONDAY)

    def test_fill_follows_confirmation_and_cannot_see_later_prices(self):
        self.tape[1] = replace(candle(1), close=102, high=103)
        orders = confirm([self.idea], {BTC: self.tape}, decision=MONDAY)
        self.assertEqual((orders[0].signal_bar, orders[0].price), (2, 102))
        self.tape[2] = candle(2, 160)
        self.assertEqual(confirm([self.idea], {BTC: self.tape}, decision=MONDAY), orders)
        for delay, index in [(False, 3), (True, 4)]:
            row = simulate(orders, {BTC: self.tape}, {BTC: self.rule}, decision=MONDAY, extra_delay=delay)
            self.assertEqual(row["trades"][0]["entry"], MONDAY + index * BAR)
        self.tape[0] = replace(candle(0), low=91)
        self.assertEqual(confirm([self.idea], {BTC: self.tape}, decision=MONDAY), [])

    def test_no_late_chasing_after_two_days(self):
        self.tape[12] = replace(candle(12), close=102, high=103)
        self.assertFalse(confirm([self.idea], {BTC: self.tape}, decision=MONDAY))

    def test_floor_survives_confirmation_but_not_future_low_of_entry_bar(self):
        self.tape[1] = replace(candle(1), close=102, high=103)
        orders = confirm([self.idea], {BTC: self.tape}, decision=MONDAY)

        def replay(**kw):
            return simulate(orders, {BTC: self.tape}, {BTC: self.rule}, decision=MONDAY, **kw)

        self.tape[2] = replace(candle(2), low=94)
        self.assertEqual(replay()["rejected"], {"invalidated_before_entry": 1})
        self.tape[2] = candle(2)
        self.tape[3] = replace(candle(3), low=90)
        self.assertEqual(replay()["entries"], 1)
        self.assertEqual(replay(extra_delay=True)["rejected"], {"invalidated_before_entry": 1})
        self.tape[3] = candle(3, 92)
        self.assertEqual(replay()["rejected"], {"invalidated_before_entry": 1})

    def test_confirmed_trail_ignores_wicks_but_never_disables_initial_floor(self):
        self.tape[1] = replace(candle(1), high=120)
        self.assertEqual(self.simulate()["trades"][0]["reason"], "stop")
        self.assertEqual(self.simulate(confirmed_trail=True)["trades"][0]["reason"], "week_end")
        self.tape[2] = replace(candle(2), low=85)
        self.assertEqual(self.simulate(confirmed_trail=True)["trades"][0]["reason"], "stop")

    def test_cost_and_delay_controls_are_independent(self):
        regular = self.simulate()
        costly = self.simulate(extra_cost=True)
        slow = self.simulate(extra_delay=True)
        self.assertLess(costly["net"], regular["net"])
        self.assertEqual(slow["net"], regular["net"])
        self.assertEqual(slow["trades"][0]["entry"] - regular["trades"][0]["entry"], BAR)
        with self.assertRaises(ValueError):
            self.simulate(venue="binance")
        idle = simulate([], {}, {}, decision=MONDAY + WEEK)
        metrics = describe([regular, idle])
        self.assertEqual(metrics["mean_ex_best"], regular["return_pct"])
        self.assertFalse(metrics["every_week"])
