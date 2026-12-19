import unittest

import numpy as np

from research_spot_forward import (
    VERSION,
    dataset,
    evaluate,
    public_resource,
    weekly_review,
)
from research_spot_portfolio import DAY, FILL_DELAY, midnight
from research_spot_quotes import change
from research_spot_replication import profile
from research_spot_sources import FLOW
from research_spot_study import resample, summarize


def observation(days=11):
    first = midnight("2026-01-05")
    end = first + days*DAY
    series = {}
    rules = {}
    for symbol in FLOW:
        daily = []
        morning = []
        quote = []
        for i in range(-85, days):
            t = first + i*DAY
            price = 100+i
            turnover = price*250000
            daily.append([t, price, price, price, price, 250000, turnover, turnover*.55])
            if i >= 0:
                morning.append([t+FILL_DELAY, price])
            if symbol != "BTCUSDT" and i >= -31:
                quote.append([t, 1, 1, 1, 1, 10, 10, 7 if i >= -3 else 3])
        series[symbol] = {"daily": daily, "morning": morning, "btc": quote}
        rules[symbol] = [.01, .001, .001, 100000, 5]
    return {"first": first, "end": end, "fetched": end+90, "rules": rules, "series": series, "model": VERSION}


class ForwardStudyTests(unittest.TestCase):
    def test_partial_tail_never_counted_as_a_week_or_a_hit(self):
        raw = observation(4)
        for day in raw["series"].values():
            day["daily"][-1][1:5] = [200]*4
            day["daily"][-1][5] /= 200/103
        model = evaluate(raw)["tests"]["btc_flow"]["base"]
        summary = model["summary"]
        self.assertEqual(summary["complete_weeks"], 0)
        self.assertIsNone(summary["completed_return_pct"])
        self.assertEqual(summary["hits"], 0)
        self.assertFalse(summary["met_every_week"])
        self.assertIsNone(summary["worst_week_pct"])
        self.assertEqual(summary["target_pct"], 5)
        self.assertEqual(summary["model_entries"], 2)
        self.assertGreater(summary["estimated_return_pct"], 5)
        self.assertFalse(model["ledger"]["weeks"][-1]["hit"])
        with self.assertRaises(ValueError):
            profile(model["ledger"])

    def test_extension_preserves_the_prior_week_and_may_keep_positions(self):
        original = evaluate(observation(7))
        latest = evaluate(observation())
        for case in ("base", "stress"):
            old = original["tests"]["btc_flow"][case]["ledger"]
            new = latest["tests"]["btc_flow"][case]
            self.assertEqual(new["summary"]["partial_days"], 4)
            self.assertEqual(new["summary"]["complete_weeks"], 1)
            self.assertEqual(old["daily"], new["ledger"]["daily"][:7])
            self.assertEqual(new["ledger"]["weeks"][0]["marks"], 0)
            self.assertGreater(len(new["ledger"]["weeks"][0]["holdings"]), 0)
            with self.assertRaises(ValueError):
                summarize(new["ledger"], new["ledger"], resample(2))

    def test_same_total_does_not_imply_target_every_week_and_idle_days_count(self):
        first = midnight("2026-01-05")
        def replay(levels):
            prev = 1000
            ledger = {"weeks": [], "daily": [], "trades": [], "drawdown": 0}
            for i, nav in enumerate(levels):
                ledger["daily"].extend([nav]*7)
                pct = (nav-prev)*100/prev
                ledger["weeks"].append({"start": first+i*7*DAY, "start_nav": prev, "end_nav": nav,
                                        "pct": pct, "hit": pct >= 5, "exposed": int(nav != prev)})
                prev = nav
            return ledger
        steady = weekly_review(replay([1050, 1102.5, 1157.625]))
        self.assertTrue(steady["met_every_week"])
        self.assertEqual(steady["longest_hit_streak"], 3)
        raw = replay([1157.625]*3)
        spike = weekly_review(raw)
        self.assertFalse(spike["met_every_week"])
        self.assertEqual((spike["hits"], spike["missed"], spike["idle_weeks"]), (1, 2, 2))
        self.assertEqual(spike["completed_return_pct"], steady["completed_return_pct"])
        self.assertEqual(spike["first_missed_week"], first+7*DAY)
        for balance, bad in ((1050, False), (1049.9999999999, True)):
            data = replay([balance])
            data["weeks"][0]["hit"] = bad
            with self.assertRaises(ValueError):
                weekly_review(data)
        for field, value in (("hit", True), ("start_nav", 1300), ("start", first), ("partial_days", 4)):
            data = replay([1050, 1100])
            data["weeks"][1][field] = value
            with self.assertRaises(ValueError):
                weekly_review(data)

    def test_time_and_snapshot_version_checks(self):
        for change_row in ({"fetched": 0}, {"model": "other"}):
            with self.assertRaises(ValueError):
                dataset(observation() | change_row)
        raw = observation()
        raw["series"]["SOLUSDT"]["morning"][0][0] -= 1
        with self.assertRaises(ValueError):
            dataset(raw)
        raw = observation()
        raw["series"]["ETHUSDT"]["daily"].pop()
        with self.assertRaises(ValueError):
            dataset(raw)

    def test_quotes_require_history_and_do_not_create_trades_from_gaps(self):
        raw = observation()
        for v in raw["series"].values():
            v["btc"] = []
        with self.assertRaisesRegex(ValueError, "No liquid"):
            evaluate(raw)
        values = np.ones((31, 2, 2))
        values[:28, :, 1] = .25
        values[-3:, :, 1] = .55
        np.testing.assert_allclose(change(values), [.3, .3])
        with self.assertRaises(ValueError):
            change(values[:-1])

    def test_no_order_or_private_resource(self):
        for name in ("order", "account", "userDataStream", "myTrades"):
            with self.assertRaises(ValueError):
                public_resource(name)
