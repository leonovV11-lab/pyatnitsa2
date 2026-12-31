"""V27 signals are made once for all columns before seeing the execution bar."""

import unittest

import numpy as np

from research_launch_impulse_features import DAY, apply, outcome, scan

NAMES = ("A-USDT", "B-USDT", "C-USDT", "D-USDT")


def bars(n=4):
    x = np.tile([100.0, 101.0, 99.0, 100.0, 10.0, 1000.0], (DAY + 12, n, 1))
    x[DAY - 3 : DAY, :, :] = [100.0, 103.0, 99.0, 102.0, 40.0, 4000.0]
    return x


def first(x, names=NAMES, last=None):
    prior = {} if last is None else last
    return next(scan(500, names, x, 1, prior))


class Signals(unittest.TestCase):
    def test_same_time_competition_and_rearming(self):
        x = bars()
        x[DAY - 3 : DAY, 3, 4:] *= 2
        recent = {0: 429, 1: 428}
        cut, ev = first(x, last=recent)
        self.assertEqual(
            cut,
            {
                "tick": 500,
                "full": 4,
                "active": 4,
                "live": 4,
                "surge": 4,
                "rising": 4,
                "breakout": 4,
                "upper": 4,
                "eligible": 3,
                "alerts": 2,
            },
        )
        self.assertEqual(
            [(p["symbol"], p["rank"], p["decision"]) for p in ev],
            [
                ("D-USDT", 1, "alert"),
                ("A-USDT", 0, "cooldown"),
                ("B-USDT", 2, "alert"),
                ("C-USDT", 3, "rank"),
            ],
        )
        self.assertEqual(recent, {3: 500, 0: 429, 1: 500})
        self.assertEqual((ev[0]["ratio"], ev[1]["ratio"]), (8.0, 4.0))
        self.assertEqual((ev[0]["day"], ev[1]["hour"]), (309000, 21000))
        self.assertEqual(ev[0]["old_ok"], 0)

    def test_only_prior_bars_and_72_before_three(self):
        x = bars()
        x[DAY - 76, 0, 1] = 300
        x[DAY - 75, 1, 1] = 102
        x[DAY - 4, 2, 1] = 105
        x[DAY - 2, 3, 1] = 400
        x[DAY - 1, 3, 1] = 106
        _, ev = first(x)
        self.assertEqual([p["symbol"] for p in ev], ["A-USDT"])
        x[DAY:] = np.nan
        self.assertEqual(first(x)[1], ev)
        x[DAY - 1, 3, 1] = 105
        self.assertEqual(len(first(x)[1]), 2)
        x[DAY - 1, 3, :4] = 102.0
        self.assertEqual(len(first(x)[1]), 1)

    def test_filters_including_empty_minutes(self):
        x = bars()
        x[0, 0] = np.nan
        x[: DAY - 23, 1, 4:] = 0
        x[DAY - 2, 2, 4:] = 0
        x[DAY - 1, 3, 4:] *= 0.99
        c, ev = first(x)
        self.assertEqual(
            [c[k] for k in ("full", "active", "live", "surge")], [3, 2, 1, 0]
        )
        self.assertFalse(ev)
        x = bars()
        x[0, 0, 5] = 1001
        x[DAY - 1, 1, 3] = 101.99
        x[DAY - 2, 2, 1] = 108.0
        x[: DAY - 24, 2, 4:] = 0.0
        c, ev = first(x)
        self.assertEqual([p["symbol"] for p in ev], ["C-USDT", "D-USDT"])
        self.assertEqual((c["active"], c["surge"], c["rising"]), (4, 3, 2))

    def test_max_two_no_backfill_old_and_clock(self):
        class Sink:
            def __init__(self):
                self.rows = []

            def request(self, *x):
                self.rows.append(x)

        early, old = Sink(), Sink()
        x = bars()
        x[:, 1, 4:] *= 4
        x[:, 2, 4:] *= 6
        c, ev = first(x)
        apply(
            c["tick"],
            ev,
            {s: k for k, s in enumerate(NAMES)},
            {"early": early, "old": old},
        )
        self.assertEqual([r[1] for r in early.rows], [0, 1])
        self.assertEqual([r[1] for r in old.rows], [1])
        self.assertRaises(ValueError, list, scan(500, NAMES, x, 13, {}))
        self.assertRaises(ValueError, list, scan(500, NAMES[::-1], x, 1, {}))

    def test_only_nonoverlapping_observations_used_by_scan(self):
        x = bars()
        x[DAY - 3 : DAY + 6, 0, :] = [100, 106, 99, 105, 45, 4500]
        x[DAY + 1, 0, :] = [106, 120, 99, 119, 50, 5500]
        one = list(scan(500, NAMES, x, 6, {}))
        last = {}
        split = list(scan(500, NAMES, x[: DAY + 3], 3, last)) + list(
            scan(503, NAMES, x[3:], 3, last)
        )
        self.assertEqual(one, split)

    def test_ex_post_closes_do_not_replace_missing_or_stale_observations(self):
        x = bars(1)
        q = np.tile(x[0, 0], (72, 1))
        q[0, :4] = 96.0
        q[10, :4] = 107.0
        q[11, :4] = 105.0
        q[-1, :4] = 108.0
        z = outcome(100.0, q)
        self.assertEqual(z["first"], "down")
        self.assertAlmostEqual(z["one_hour"], 0.05)
        self.assertAlmostEqual(z["six_hours"], 0.08)
        self.assertAlmostEqual(z["best_close"], 0.08)
        self.assertIsNone(outcome(100.0, q[:-1])["six_hours"])
        q[11, 4:] = 0
        self.assertIsNone(outcome(100.0, q)["one_hour"])
        self.assertAlmostEqual(outcome(100.0, q)["six_hours"], 0.08)
        q[30, :] = np.nan
        self.assertIsNone(outcome(100.0, q)["six_hours"])
