import unittest
from dataclasses import replace
from decimal import Decimal as D

from market import InstrumentRules
from research_factor_replay import _week
from research_pullback import BTC, Hour
from research_weekly import BAR, LOOKBACK, WEEK, Leader
from research_weekly_factors import (
    DAY,
    ETH,
    GROUPS,
    NAMES,
    Candidate,
    Context,
    Outcome,
    candidates,
    choose,
    context,
    evaluate,
    forecasts,
    optimism,
)

MONDAY = 1704067200


def bar(i: int, price: float = 100, volume: float = 10_000) -> Hour:
    return Hour(MONDAY + i * BAR, price, price + 1, price - 1, price, volume, price * volume)


def idea(symbol: str, **values: float) -> Candidate:
    return Candidate(Leader(symbol, 0, 100, 0.06), tuple(values.get(key, 0) for key in NAMES))


class ContextTests(unittest.TestCase):
    def setUp(self):
        self.spot = {sym: [bar(i) for i in range(-LOOKBACK, 0)] for sym in (BTC, ETH)}
        self.derivatives = {
            sym: {"funding": [(MONDAY - i * 28800 + i % 2, rate) for i in range(9, 0, -1)],
                  "close": [(MONDAY, price)]}
            for sym, rate, price in (("BTCUSDT", 0.001, 103), ("ETHUSDT", 0.003, 99))
        }
        self.events = [{"time": MONDAY - 14 * DAY, "change_bps": -25}]

    def test_only_settled_funding_closed_perpetual_and_announced_rates(self):
        btc = self.derivatives["BTCUSDT"]
        btc["funding"].extend([(MONDAY - 3599, 1), (MONDAY, 2)])
        btc["close"].append((MONDAY + BAR, 500))
        self.events.extend({"time": MONDAY + offset, "change_bps": 100}
                           for offset in (-3599, DAY, -20 * DAY))
        known = context(MONDAY, self.spot, self.derivatives, self.events)
        self.assertAlmostEqual(known.funding, 0.002)
        self.assertAlmostEqual(known.basis, 0.01)
        self.assertAlmostEqual(known.rate_change, -12.5)

    def test_missing_duplicate_or_misaligned_derivative_history(self):
        eth = self.derivatives["ETHUSDT"]
        rates = eth["funding"]
        for field, values in (("funding", rates[1:]), ("funding", rates[:-1] + rates[-2:-1]),
                              ("close", [(MONDAY - BAR, 100)]), ("close", eth["close"] * 2)):
            data = {**self.derivatives, "ETHUSDT": {**eth, field: values}}
            with self.subTest(field=field, values=values), self.assertRaises(ValueError):
                context(MONDAY, self.spot, data, self.events)

    def test_stale_unknown_or_missing_rate_decision(self):
        for events in ([], self.events * 2, [{"time": MONDAY - 71 * DAY, "change_bps": 25}],
                       [*self.events, {"time": MONDAY - DAY, "change_bps": None}]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                context(MONDAY, self.spot, self.derivatives, events)


class CandidateTests(unittest.TestCase):
    def setUp(self):
        flat = [bar(i) for i in range(-LOOKBACK, 0)]
        falling = flat[:-1] + [bar(-1, 99)]
        self.benchmarks = {BTC: falling, ETH: flat}
        self.alts = [f"ALT{i}/USDT" for i in range(9)]
        self.history = dict.fromkeys(self.alts, flat[:-1] + [bar(-1, 98.01)])
        self.history[BTC] = falling
        self.flow = {s: [(MONDAY + i * BAR, 100, 75) for i in range(-6, 0)] for s in self.alts}
        self.common = Context(MONDAY, 0.001, -0.003, 25)

    def test_only_liquid_alts_with_beta_adjusted_context(self):
        self.history.update({"USDC/USDT": self.history[BTC], "ALT/BTC": self.history[BTC],
                             "LOW/USDT": [bar(i, volume=1) for i in range(-LOOKBACK, 0)]})
        pool = candidates(self.history, self.flow, self.benchmarks, self.common)
        self.assertEqual([c.idea.symbol for c in pool], self.alts)
        factors = dict(zip(NAMES, pool[0].features, strict=True))
        for name, value in (("relative_7d", -0.0099), ("btc_beta", 2), ("buy_imbalance", 0.5),
                            ("btc_downside", -0.02), ("eth_btc", 2 * (100 / 99 - 1)),
                            ("funding", 0.002), ("basis", -0.006), ("rate_change", 50)):
            self.assertAlmostEqual(factors[name], value, msg=name)
        del self.history[self.alts[0]]
        self.assertFalse(candidates(self.history, self.flow, self.benchmarks, self.common))

    def test_reject_future_candles_and_incomplete_or_impossible_flow(self):
        symbol = self.alts[0]
        rows = self.flow[symbol]
        for bad in (rows[1:], rows[:-1] + [(MONDAY, 100, 75)], rows[:-1] + [(MONDAY - BAR, 100, 101)]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                candidates(self.history, {**self.flow, symbol: bad}, self.benchmarks, self.common)
        self.history[symbol] = self.history[symbol][1:] + [bar(0)]
        with self.assertRaises(ValueError):
            candidates(self.history, self.flow, self.benchmarks, self.common)


class ForecastTests(unittest.TestCase):
    def test_removing_each_group_erases_its_only_signal(self):
        for group, names in GROUPS.items():
            with self.subTest(group=group):
                past = [Outcome(MONDAY - i * WEEK, idea(ETH, **{names[0]: y}), y)
                        for i, y in enumerate([1, -1] * 26, 1)]
                sample = idea("NEW/USDT", **{names[0]: 1})
                scores = forecasts(past, [sample], decision=MONDAY)
                self.assertGreater(scores["full"]["NEW/USDT"], 0)
                self.assertAlmostEqual(scores["no_" + group]["NEW/USDT"], 0)
                self.assertEqual(scores["price_only"]["NEW/USDT"] > 0, group == "price")
                outlier = idea("EXTREME/USDT", **{names[0]: 1e6})
                other = forecasts(past, [sample, outlier], decision=MONDAY)
                self.assertAlmostEqual(other["full"]["NEW/USDT"], scores["full"]["NEW/USDT"])

    def test_distinct_completed_weeks_get_equal_weight_and_asset_history_is_pooled(self):
        past = [Outcome(MONDAY - i * WEEK, idea(ETH), 1) for i in range(1, 52)]
        past.append(Outcome(MONDAY - WEEK, idea("ALT/USDT"), 1))
        pool = [idea(ETH), idea("NEW/USDT")]
        self.assertFalse(any(forecasts(past, pool, decision=MONDAY).values()))
        past.append(Outcome(MONDAY - 52 * WEEK, idea("OTHER/USDT"), -51))
        full = forecasts(past, pool, decision=MONDAY)["full"]
        self.assertAlmostEqual(full["NEW/USDT"], 0)
        self.assertGreater(full[ETH], 0)
        self.assertLess(full[ETH], 1)

    def test_no_current_future_misaligned_or_duplicate_rows(self):
        old = Outcome(MONDAY - WEEK, idea(ETH), 1)
        for when in (MONDAY, MONDAY + WEEK, MONDAY - WEEK - BAR, old.decision):
            with self.subTest(when=when), self.assertRaises(ValueError):
                forecasts([old, replace(old, decision=when)], [idea(ETH)], decision=MONDAY)

    def test_watch_uses_positive_scores_only_and_breaks_ties_before_cap(self):
        pool = [idea(s) for s in "GFEDCBA"]
        selected = choose(pool, dict.fromkeys("ABCDEF", 1) | {"G": 2})
        self.assertEqual([s.symbol for s in selected], list("GABCD"))
        self.assertFalse(choose(pool, {"A": 0, "B": -1}))


class CorrectionTests(unittest.TestCase):
    def test_only_trailing_complete_primary_weeks_can_adjust_downward(self):
        rows = [{"start": MONDAY - i * WEEK - 10800, "marks": 0, "thin": 0, "estimates": {ETH: 0.5},
                 "watch": [ETH], "return_pct": 0.25} for i in range(26, 0, -1)]
        self.assertIsNone(optimism(rows[1:], MONDAY))
        self.assertEqual(optimism(rows, MONDAY), 0.25)
        with self.assertRaises(ValueError):
            optimism(rows, MONDAY - WEEK)
        rows[-1]["return_pct"] = 20
        self.assertEqual(optimism(rows, MONDAY), 0)
        rows[0]["marks"] = 1
        self.assertIsNone(optimism(rows, MONDAY))

    def test_transfer_outcomes_never_enter_the_training_or_calibration_set(self):
        primary = {BTC, ETH} | {f"MAIN{i}/USDT" for i in range(8)}
        extra = {f"NEW{i}/USDT" for i in range(9)}
        rows = [[MONDAY + i * BAR, 100, 101, 99, 100, 10_000, 1_000_000, 500_000]
                for i in range(-LOOKBACK, 42)]
        spot = {s: rows for s in primary | extra}
        rules = {s: InstrumentRules("binance", s, s.replace("/", ""), s.split("/")[0],
                                    "USDT", D("0.01"), D("0.001"), D("0.001"), None) for s in spot}
        futures = {s: {"funding": [(MONDAY-i*28800, 0) for i in range(9, 0, -1)],
                       "close": [(MONDAY, 100)]} for s in ("BTCUSDT", "ETHUSDT")}
        past = [Outcome(MONDAY - i * WEEK, idea(ETH), 1) for i in range(1, 53)]
        shadow = [{"start": MONDAY - i * WEEK - 10800, "marks": 0, "thin": 0, "estimates": {ETH: 2},
                   "watch": [ETH], "return_pct": 0} for i in range(26, 0, -1)]
        result, labels, count, update = _week(MONDAY, {s: rows for s in primary}, spot, rules, futures,
                                              [{"time": MONDAY - DAY, "change_bps": 0}], past, "binance",
                                              extra, True, shadow)
        self.assertEqual(count, 9)
        self.assertEqual({r.candidate.idea.symbol for r in labels}, extra)
        self.assertEqual({r.candidate.idea.symbol for r in update}, primary - {BTC})
        self.assertEqual(set(shadow[-1]["estimates"]), primary - {BTC})
        self.assertEqual(len(result["full"]["watch"]), 5)
        self.assertEqual(result["adjusted"]["watch"], [])
        self.assertEqual(result["adjusted_stress"]["watch"], [])


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.pool = [idea(s) for s in ("FLAT/USDT", "GAP/USDT", ETH)]
        self.rules = {}
        self.tape = {}
        for c in self.pool:
            sym = c.idea.symbol
            self.rules[sym] = InstrumentRules("okx", sym, sym.replace("/", "-"), sym.split("/")[0],
                                              "USDT", D("0.01"), D("0.001"), D("0.001"), None)
            self.tape[sym] = [bar(i) for i in range(42)]
        for sym in ("GAP/USDT", ETH):
            self.tape[sym][1] = replace(bar(1), close=102, high=103)
        self.tape["GAP/USDT"][3:5] = [bar(3, 120), bar(4, 120)]
        self.tape[ETH][40] = bar(40, 105)

    def replay(self, score):
        past = [Outcome(MONDAY - i * WEEK, idea(ETH), 1) for i in range(1, 53)]
        return evaluate(past, {BTC: [bar(i) for i in range(-LOOKBACK, 0)]}, self.pool,
                        self.tape, self.rules, decision=MONDAY, venue="okx", score=score, learn=True)

    def test_unconfirmed_and_rejected_ideas_keep_zero_labels_and_stress_uses_same_watch(self):
        results, labels = self.replay(score=True)
        full, stress = results["full"], results["stress"]
        self.assertEqual(full["watch"], [ETH, "FLAT/USDT", "GAP/USDT"])
        self.assertEqual(stress["watch"], full["watch"])
        self.assertEqual(full["rejected"], {"entry_gap": 1})
        self.assertGreater(full["return_pct"], 0)
        self.assertLess(stress["return_pct"], full["return_pct"])
        self.assertEqual(labels, [Outcome(MONDAY, self.pool[0], 0), Outcome(MONDAY, self.pool[1], 0),
                                  Outcome(MONDAY, self.pool[2], full["return_pct"])])
        self.assertEqual(self.replay(score=False), ({}, labels))
        self.tape[ETH][40] = bar(40, 90)
        changed, _ = self.replay(score=True)
        self.assertEqual(changed["full"]["estimates"], full["estimates"])
        self.assertLess(changed["full"]["return_pct"], 0)

    def test_marked_or_thin_exit_drops_entire_training_week(self):
        for volume in (0, 1):
            self.tape[ETH][40] = bar(40, 105, volume)
            self.assertEqual(self.replay(score=False), ({}, []))
