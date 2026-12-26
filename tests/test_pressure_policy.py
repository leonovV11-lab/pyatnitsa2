import unittest
from dataclasses import replace

import numpy as np

from pressure_policy import (
    Entry,
    Exposure,
    Interest,
    admission,
    allocate,
    assemble,
    bounds,
    calculate,
    fresh_plan,
    outcome_stats,
    risk_event,
    validate_decision,
)


def inputs():
    # 4h range narrows near its upper edge. Last 15m activity rises.
    base = np.array([[100, 101, 99, 100, 1000.0]] * 48)
    base[36:45, 1:4] = [100.40, 99.70, 100.10]
    base[-3:, 0:5] = [100.10, 100.60, 100.10, 100.55, 1700]
    return base


class PressureTests(unittest.TestCase):
    def test_batch_and_single_decisions_match_without_using_a_forming_bar(self):
        x = inputs()
        batch = calculate(np.stack([x, x]), np.stack([x, x]))
        forecast = assemble(x, x, 3600, "ETH/USDT")
        self.assertTrue(forecast.eligible)
        self.assertEqual(forecast.pressure, batch["pressure"][0])
        self.assertEqual(forecast.decision_at, 3600)
        self.assertEqual(forecast.reference, 100.55)
        self.assertTrue(np.all(batch["eligible"]))
        self.assertRaises(ValueError, assemble, x[:-1], x, 3600, "BTC/USDT")
        self.assertRaises(ValueError, assemble, x, x, 3700, "BTC/USDT")
        self.assertRaises(ValueError, assemble, x, x, 3600, "ETH/EUR")
        self.assertRaises(ValueError, validate_decision, 1801)

    def test_refuse_gap_zero_activity_and_downward_benchmark(self):
        btc = inputs()
        for v in (float("nan"), 0):
            x = inputs()
            x[12, 4] = v
            self.assertFalse(assemble(x, btc, 3600, "ETH/USDT").eligible)
        btc[-1, 1:4] = [101, 90, 90]
        self.assertFalse(assemble(inputs(), btc, 3600, "ETH/USDT").eligible)

    def test_same_cost_and_range_checks_for_alert_and_delayed_entry(self):
        x = inputs()
        row = assemble(x, x, 3600, "ETH/USDT")
        idea = row.idea()
        lo, hi = bounds(idea, 0.002)
        self.assertAlmostEqual(lo, 100.55 * 0.995)
        self.assertAlmostEqual(hi, 100.55 * 1.003)
        self.assertFalse(fresh_plan(idea, 98, 99, 0.002))
        self.assertFalse(fresh_plan(idea, 100.4, 101, 0.002))
        self.assertTrue(fresh_plan(idea, 100.49, 100.62, 0.002))
        self.assertFalse(fresh_plan(idea, 100.49, 100.62, 0.04))
        self.assertFalse(fresh_plan(idea, 100.49, 100.48, 0.002))
        self.assertFalse(fresh_plan(idea, float("nan"), 100.49, 0.002))

    def test_completed_outcomes_only_and_equal_day_weight(self):
        day = 86400
        start = 195 * day
        samples = [
            Interest(d * day, 0.01, True, False, False)
            for d in range(140, 193)
            for _ in range(2)
        ]
        base = outcome_stats(samples, start)
        self.assertEqual(base.days, 53)
        self.assertAlmostEqual(base.p_win, 1)
        self.assertTrue(admission(base))
        self.assertFalse(admission(outcome_stats(samples[:30], start)))
        extra = [
            replace(samples[0], matured_at=t, net=-1)
            for t in (0, start - day, start + 1)
        ]
        self.assertEqual(outcome_stats(samples + extra, start), base)
        duplicates = [replace(samples[0], net=-0.01)] * 300
        self.assertGreater(outcome_stats(samples + duplicates, start).mean, 0.009)
        self.assertFalse(
            admission(outcome_stats([replace(x, net=-0.002) for x in samples], start))
        )
        self.assertFalse(admission(replace(base, se=float("nan"))))

    def test_capital_and_daily_risk(self):
        entry = Entry(100, 98, 101, 105, 1_000_000.0)
        exposure = Exposure(1000, 1000, 15, 0, 0)
        size = allocate(entry, exposure, 0.002, 0.0015)
        self.assertGreater(size, 0)
        self.assertLessEqual(size * (100 * 1.002 - 98 * 0.998 * 0.9985), 3.0)
        self.assertEqual(allocate(entry, replace(exposure, risk=0), 0.002, 0.0015), 0)
        self.assertEqual(allocate(entry, replace(exposure, slots=16), 0.002, 0.0015), 0)
        self.assertEqual(allocate(entry, replace(exposure, wave=2), 0.002, 0.0015), 0)
        self.assertEqual(allocate(entry, replace(exposure, free=9), 0.002, 0.0015), 0)
        self.assertEqual(
            allocate(entry, replace(exposure, nav=float("nan")), 0.002, 0.0015), 0
        )

    def test_news_cannot_predict_a_release(self):
        stamps = [1800]
        self.assertFalse(risk_event(1200, stamps))
        self.assertFalse(risk_event(2699, stamps))
        self.assertTrue(risk_event(2700, stamps))
        self.assertFalse(risk_event(8100, stamps))
