import unittest
from dataclasses import replace
from decimal import Decimal as D

from market import InstrumentRules
from research_pullback import HOUR, Hour, Setup, correlated, reclaim, scan
from research_session import Costs, Minute, replay, target_record
from research_walkforward import DAY, HISTORY, SCENARIOS, choose, walk

NOW = 1_800_000_000
SYMBOL = "AAA/USDT"


def setup():
    return Setup(SYMBOL, NOW, 100, 98, 106, 0.05, 2.0, 100_000, True, tuple(range(47)))


def panel_fixture():
    flat = [Hour(NOW - i * HOUR, 100, 101, 99, 100, 2000, 200000) for i in range(48, 0, -1)]
    flat[-1] = replace(flat[-1], high=102, close=101)
    window = {f"B{i}/USDT": flat for i in range(16)}
    window["BTC/USDT"] = flat
    leader = flat.copy()
    leader[-7] = replace(leader[-7], close=105, high=107)
    leader[-1] = replace(leader[-1], high=101.2)
    window[SYMBOL] = leader
    return window


class SelectionTests(unittest.TestCase):
    def test_past_only_selection_and_cash_fallback(self):
        def history(values):
            return [{"start": NOW + i * DAY, "end": NOW + (i + 1) * DAY,
                     "net": value, "marks": [], "realized": value, "entries": 1}
                    for i, value in enumerate(values)]

        stable = {s: history([1.0] * HISTORY) for s in SCENARIOS}
        spike = {s: history([-1.0] * (HISTORY - 1) + [50.0]) for s in SCENARIOS}
        now = NOW + HISTORY * DAY
        self.assertEqual(choose({"a": stable, "b": spike}, now)[:2], ("b", "a"))
        with self.assertRaises(ValueError):
            choose({"a": stable}, now - DAY)
        stable["stress"][-1].update(realized=-20, net=-20)
        self.assertEqual(choose({"a": stable, "b": spike}, now)[1], "cash")
        models = {f"a_{s}_24": {"windows": [*stable[s], {"start": now, "end": now + DAY,
                  "net": 100, "entries": 3}]} for s in SCENARIOS}
        row, = walk(models)
        self.assertEqual((row["selected"], row["selected_pct"], row["recent_pct"]), ("cash", 0.0, 10.0))

    def test_failed_breakdown_requires_price_and_turnover(self):
        panel = panel_fixture()
        leader = panel[SYMBOL]
        leader[-1] = replace(leader[-1], low=98.5, close=100, turnover=300000)
        ideas, _ = reclaim(panel, now=NOW)
        self.assertEqual([x.symbol for x in ideas], [SYMBOL])
        self.assertEqual(ideas[0].target, 107)
        valid = leader[-1]
        for change in ({"turnover": 299999}, {"low": 99}, {"close": 98.9}):
            leader[-1] = replace(valid, **change)
            self.assertFalse(reclaim(panel, now=NOW)[0])
        leader[-1] = replace(valid, start=NOW)
        with self.assertRaises(ValueError):
            reclaim(panel, now=NOW)

    def test_returning_leader_and_weak_market(self):
        panel = panel_fixture()
        ideas, _ = scan(panel, now=NOW)
        self.assertEqual(len(ideas), 1)
        self.assertTrue(ideas[0].recovered)
        panel["BTC/USDT"] = panel["BTC/USDT"].copy()
        panel["BTC/USDT"][-1] = Hour(NOW - HOUR, 100, 100, 90, 92, 2500, 230000)
        self.assertEqual(scan(panel, now=NOW)[0], [])

    def test_rejects_forming_or_missing_data(self):
        panel = panel_fixture()
        for start in (NOW, NOW - 2 * HOUR):
            panel[SYMBOL][-1] = replace(panel[SYMBOL][-1], start=start)
            with self.assertRaises(ValueError):
                scan(panel, now=NOW)
        with self.assertRaises(ValueError):
            replace(panel[SYMBOL][-1], close=float("nan"))
        with self.assertRaises(ValueError):
            Minute(100, 101, 99, float("nan"), 100, 10000)

    def test_concurrent_exposures_compare_overlapping_hours_only(self):
        a = setup()
        b = replace(a, time=NOW + HOUR, returns=(*a.returns[1:], -10000))
        self.assertTrue(correlated(a, b))
        self.assertFalse(correlated(a, replace(b, returns=tuple(-x for x in b.returns))))


class PortfolioTests(unittest.TestCase):
    def setUp(self):
        self.rows = {NOW + i * 60: Minute(100, 100, 100, 100, 1000, 100000) for i in range(366)}
        self.rule = InstrumentRules("okx", SYMBOL, "AAA-USDT", "AAA", "USDT",
                                    D("0.01"), D("0.001"), D("0.001"), None)

    def run_day(self, costs=None):
        return replay([setup()], {SYMBOL: self.rows}, {SYMBOL: self.rule},
                      start=NOW, end=NOW + 24 * HOUR, costs=costs or Costs())

    def test_stop_first_and_sale_after_delay(self):
        self.rows[NOW] = Minute(100, 120, 80, 100, 1000, 100000)
        self.rows[NOW + 60] = Minute(100, 110, 97, 101, 1000, 100000)
        self.rows[NOW + 180] = Minute(97, 97, 97, 97, 1000, 97000)
        result = self.run_day()
        trade, = result["trades"]
        self.assertEqual(trade["reason"], "stop")
        self.assertEqual(trade["entered"], NOW + 60)
        self.assertEqual(trade["closed"], NOW + 180)
        self.assertLess(trade["net"], 0)
        self.assertAlmostEqual(result["return_pct"], trade["net"] / 10)

    def test_costs_and_prior_volume(self):
        base = self.run_day()
        self.assertLess(base["net"], 0)
        self.assertLessEqual(base["peak_committed"], 150)
        self.assertEqual(base["trades"][0]["closed"], NOW + 60 + 6 * HOUR)
        self.rows[NOW] = Minute(100, 100, 100, 100, 1, 100)
        self.assertLessEqual(self.run_day()["peak_committed"], 1)
        self.rows[NOW + 60] = Minute(102, 102, 102, 102, 100, 10200)
        self.assertEqual(self.run_day()["rejected"], {"entry_drift": 1})
        self.assertEqual(self.run_day(Costs(delay=120))["entries"], 1)

    def test_idle_days_and_open_exposure(self):
        idle = replay([], {}, {}, start=NOW, end=NOW + 24 * HOUR)
        self.assertEqual((idle["net"], idle["entries"]), (0, 0))
        at = NOW + 11 * HOUR
        bars = {at + i * 60: Minute(100, 100, 100, 100, 1000 if i < 50 else 0,
                                     100000 if i < 50 else 0) for i in range(60)}
        result = replay([replace(setup(), time=at)], {SYMBOL: bars}, {SYMBOL: self.rule},
                        start=NOW, end=at + HOUR)
        self.assertEqual(result["realized"], 0)
        self.assertTrue(result["marks"][0]["stale"])
        self.assertLess(result["return_pct"], 0)

    def test_capacity_sensitivity_defers_exit_instead_of_dropping_loss(self):
        costs = Costs(participation=D("0.05"))
        with self.assertRaises(ValueError):
            Costs(participation=D(0))
        self.rows[NOW + 60] = Minute(100, 100, 97, 98, 1, 100)
        self.assertEqual(self.run_day(costs)["rejected"], {"insufficient_fill_volume": 1})
        self.rows[NOW + 60] = Minute(100, 100, 97, 98, 1000, 98000)
        self.rows[NOW + 180] = Minute(97, 97, 97, 97, 1, 97)
        self.rows[NOW + 240] = Minute(96, 96, 96, 96, 1000, 96000)
        base = self.run_day()
        self.assertTrue(base["trades"][0]["volume_shortfall"])
        limited = self.run_day(costs)
        self.assertEqual(limited["deferred_sales"], 1)
        trade, = limited["trades"]
        self.assertEqual((trade["closed"], trade["reason"]), (NOW + 240, "stop"))
        self.assertLess(limited["net"], base["net"])

    def test_no_prior_trades_means_no_order(self):
        self.rows[NOW] = Minute(100, 100, 100, 100, 0, 0)
        self.assertEqual(self.run_day()["rejected"], {"no_prior_liquidity": 1})

    def test_goal_uses_all_budget_all_days_and_reports_unverified_gains(self):
        days = [replay([], {}, {}, start=NOW + i * 24 * HOUR, end=NOW + (i + 1) * 24 * HOUR)
                for i in range(5)]
        for day, net in zip(days[1:], [49.99, 50.0, 51.0, 55.0], strict=True):
            day.update(net=net, realized=net, entries=1, trades=[{"volume_shortfall": False}])
        days[3]["trades"][0]["volume_shortfall"] = True
        days[4].update(realized=0, trades=[], marks=[{"net": 55.0}])
        result = target_record(days)
        self.assertEqual((result["n"], result["empty"]), (5, 1))
        self.assertEqual((result["hits"], result["realized_hits"], result["supported_hits"]), (3, 2, 1))
        self.assertAlmostEqual(result["avg"], 4.1198)
        with self.assertRaises(ValueError):
            target_record([days[0], days[2]])
        with self.assertRaises(ValueError):
            target_record(days + days)
