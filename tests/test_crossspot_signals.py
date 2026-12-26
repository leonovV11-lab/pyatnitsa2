import unittest

import numpy as np

from research_crossspot_signals import (
    BUY,
    DAY,
    EPOCH,
    SELL,
    Census,
    Idea,
    Sample,
    asset_features,
    events,
    path,
    stats,
)


def bars(n=70):
    return np.array(
        [[100.0, 100.0, 100.0, 100.0, 30.0, 3000.0, 12.0, 18.0, 1800.0]] * n
    )


def tick(i):
    return EPOCH + i * 60


def row(k=16):
    return Idea("XUSDT", tick(k + 1), 100.0, 45000.0, -0.01, 0.0, 0.5, 0.7, 0.005, 5)


class MinuteTests(unittest.TestCase):
    def test_same_time_excluding_self_and_no_use_of_future_moves(self):
        x = bars()
        x[1:16, :4] = 99.0
        panel = Census(len(x))
        for _ in range(30):
            panel.add(asset_features(bars()))
        own = asset_features(x)
        self.assertEqual(events("XUSDT", own, panel, tick(len(x))), [])
        panel.add(own)
        results = events("XUSDT", own, panel, tick(len(x)))
        self.assertEqual(len(results), 1)
        event = results[0]
        self.assertEqual(event.stamp, tick(17))
        self.assertEqual(event.turnover, 45000.0)
        self.assertAlmostEqual(event.peers, 0.0)
        self.assertAlmostEqual(event.change, -0.01)
        self.assertEqual(event.breadth, 0.0)
        x[17:, :4] = 40.0
        self.assertEqual(
            events("XUSDT", asset_features(x), panel, tick(17) + 1), [event]
        )

    def test_missing_quote_or_taker_veto(self):
        for column, value in ((8, 1200.0), (6, 4.0), (3, np.nan)):
            x = bars()
            x[1:16, :4] = 99.0
            x[16, column] = value
            panel = Census(len(x))
            own = asset_features(x)
            for _ in range(35):
                panel.add(asset_features(bars()))
            panel.add(own)
            self.assertEqual(events("XUSDT", own, panel, tick(70)), [])

    def test_entry_delay_and_horizon_and_all_costs(self):
        x = bars()
        x[17, 0] = 111.0
        p = path(row(), x, tick(69))
        self.assertEqual((p.entry_at, p.exit_at), (tick(18), tick(48)))
        self.assertAlmostEqual(p.net, SELL / BUY - 1)
        self.assertEqual(len(p.marks), 30)
        self.assertEqual(p.status, "time")
        self.assertEqual(path(row(), x, tick(48)).status, "boundary")
        self.assertEqual(path(row(), x, tick(49)).status, "boundary")
        self.assertEqual(path(row(), x, tick(50)).status, "time")
        x[18, 0] = 102.0
        self.assertEqual(path(row(), x, tick(69)).status, "outside")
        x[18, 6] = 0
        self.assertEqual(path(row(), x, tick(69)).status, "inactive")

    def test_simultaneous_stop_and_target_and_gap(self):
        x = bars()
        x[18, 1:3] = [105.0, 95.0]
        x[20, :4] = 90.0
        p = path(row(), x, tick(69))
        self.assertEqual((p.exit_at, p.status), (tick(20), "stop"))
        self.assertAlmostEqual(p.net, 90 * SELL / (100 * BUY) - 1)
        x[18, 2] = 100.0
        x[20, :4] = 115.0
        p = path(row(), x, tick(69))
        self.assertEqual((p.exit_at, p.status), (tick(20), "target"))
        self.assertAlmostEqual(p.net, 0.004)
        x[20:22, 6] = 0.0
        self.assertEqual(path(row(), x, tick(69)).exit_at, tick(22))

    def test_unknown_held_price_does_not_disappear(self):
        x = bars()
        x[22:] = np.nan
        p = path(row(), x, tick(69))
        self.assertEqual((p.status, p.net), ("writeoff", -1.0))
        self.assertTrue(p.filled)

    def test_training_uses_only_mature_observations_and_equal_day_weight(self):
        now = 1727643600
        old = Sample(now - DAY - 60, 0.04, 0.033)
        other = Sample(now - 60, -0.01, -0.017)
        s = stats(
            [
                old,
                old,
                old,
                other,
                Sample(now, 0.4, 0.39),
                Sample(now - 28 * DAY - 1, 0.8, 0.79),
            ],
            now,
        )
        self.assertEqual((s.days, s.count), (2, 4))
        assert s.mean is not None and s.p_win is not None
        self.assertAlmostEqual(s.mean, 0.008)
        self.assertAlmostEqual(s.p_win, 0.5)
        self.assertFalse(s.accepted)
        strong = [Sample(now - DAY * i, 0.015, 0.004) for i in range(1, 21)] * 2
        self.assertTrue(stats(strong, now).accepted)
        self.assertFalse(stats(strong[:29], now).accepted)
        self.assertFalse(stats([], now).accepted)
        self.assertFalse(stats([Sample(now - 1, 0.01, 0.002)] * 100, now).accepted)
