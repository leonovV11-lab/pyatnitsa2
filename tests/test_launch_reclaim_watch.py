"""Recoveries are recognised only after a distinct tradable dip and return."""

import unittest

import numpy as np

from research_launch_reclaim_watch import Watch

NAMES = ("A-USDT", "B-USDT", "C-USDT")


def market():
    return np.tile([100.0, 101.0, 99.0, 100.0, 100.0, 10000.0], (12, 3, 1))


def alert(i, ratio=8.0, price=100.0, rank=1):
    return {
        "symbol": NAMES[i],
        "decision": "alert",
        "reference": price,
        "hour": 120000.0,
        "ratio": ratio,
        "rank": rank,
    }


def bar(x, close):
    x[-1, :, 3] = close
    return x


class Confirm(unittest.TestCase):
    def test_visiting_highs_before_a_drop_is_never_entry(self):
        w = Watch(NAMES)
        x = market()
        print0 = w.decide(100, x, [alert(0)])
        self.assertEqual(print0[0]["kind"], "immediate")
        self.assertEqual(w.decide(101, bar(x, 105.0), []), [])
        self.assertEqual(w.decide(102, bar(x, 97.0), []), [])
        self.assertEqual(w.decide(103, bar(x, 99.99), []), [])
        self.assertEqual(
            w.decide(104, bar(x, 102.0), []),
            [
                {
                    "tick": 104,
                    "symbol": NAMES[0],
                    "kind": "reclaim",
                    "reference": 102.0,
                    "hour": 120000.0,
                    "origin": 100,
                    "rank": 1,
                }
            ],
        )
        self.assertEqual(w.decide(105, bar(x, 103.0), []), [])
        self.assertEqual((w.watches[0]["drop"], w.watches[0]["returned"]), (102, 104))

    def test_no_volume_not_confirmation_gap_cancels_and_no_second_try(self):
        w = Watch(NAMES)
        x = market()
        w.decide(0, x, [alert(0), alert(1, 7.0, rank=2)])
        x[-1, 0, 4:] = 0.0
        w.decide(1, bar(x, 90.0), [])
        self.assertEqual(w.watches[0]["drop"], -1)
        x = market()
        x[-1, 0] = np.nan
        x[-2, 1, 4:] = 0.0
        self.assertEqual(w.decide(2, x, []), [])
        self.assertEqual([r["status"] for r in w.watches], ["gap", "liquidity"])
        self.assertEqual(w.decide(3, market(), []), [])

    def test_finish_previous_at_72_then_accept_new(self):
        w = Watch(NAMES)
        w.decide(0, market(), [alert(0)])
        for t in range(1, 72):
            w.decide(t, bar(market(), 96.0), [])
        r = w.decide(72, market(), [alert(0)])
        self.assertEqual(
            [(p["origin"], p["kind"]) for p in r], [(72, "immediate"), (0, "reclaim")]
        )
        w.finish()
        self.assertEqual([p["status"] for p in w.watches], ["reclaim", "censored"])

    def test_rank_is_by_original_volume_strictly_two(self):
        w = Watch(NAMES)
        w.decide(0, market(), [alert(1, 9.0), alert(0, 5.0, rank=2)])
        w.decide(1, bar(market(), 95.0), [alert(2, 9.0)])
        w.decide(2, bar(market(), 95.0), [])
        q = w.decide(3, market(), [])
        self.assertEqual([p["symbol"] for p in q], [NAMES[1], NAMES[2]])
        self.assertEqual(w.watches[1]["status"], "rank")

    def test_no_drop_and_missing_return_and_exact_decimal(self):
        w = Watch(NAMES)
        w.decide(0, market(), [alert(0), alert(1, rank=2)])
        x = market()
        x[-1, 1, 3] = 97.0
        for t in range(1, 73):
            w.decide(t, x, [])
        self.assertEqual([p["status"] for p in w.watches], ["no_drop", "no_return"])
        self.assertRaises(ValueError, w.decide, 74, market(), [])
