"""Agreement and controls share a market but have strictly separate wallets."""

import unittest
from types import SimpleNamespace

import numpy as np

from research_launch_response_fit import SELECTIONS
from research_launch_response_study import advance, books_for, rollup, scorecard
from research_launch_universe_features import DAY, HOUR, LOOKBACK, STOP

NAMES = ("AAA-USDT", "BBB-USDT", "CCC-USDT")


def data(first, duration=DAY):
    n = duration // HOUR
    raw = np.tile(
        [100.0, 100.0, 100.0, 100.0, 1000.0, 100000.0],
        (LOOKBACK + duration, len(NAMES), 1),
    )
    tile = SimpleNamespace(start=first, stop=first + duration, names=NAMES, raw=raw)
    t = np.repeat(first + np.arange(n) * HOUR, 3)
    tape = {
        "tick": t,
        "asset": np.tile(np.arange(3, dtype=np.int32), n),
        "price": np.full(len(t), 100.0),
        "hour": np.full(len(t), 1e5),
        "fill": np.ones(len(t), dtype=np.int8),
        "net": np.full(len(t), -0.008),
    }
    scores = np.tile(
        [[0.03, 0.01, 0.02], [0.1, 0.1, -0.1], [0.002, 0.04, 0.005]], (n, 1)
    )
    return tile, tape, scores


def initialize():
    return books_for(NAMES, STOP, STOP + DAY, False), {k: {} for k in SELECTIONS}


class Study(unittest.TestCase):
    def test_altering_every_outcome_cannot_alter_the_portfolio(self):
        t, z, p = data(STOP)
        l, s = initialize()
        r, h = initialize()
        a, clocks = advance(l, s, t, z, p)
        z["net"][:] = 1.0
        z["fill"][:] = 0
        b, _ = advance(r, h, t, z, p)
        for k in l:
            self.assertEqual(l[k].summary(), r[k].summary())
            self.assertEqual(l[k].orders, r[k].orders)
        for k in SELECTIONS:
            np.testing.assert_array_equal(a[k], b[k])
        self.assertEqual(len(clocks), 24)
        self.assertEqual(list(a["agreement"][:3]), [1, 0, 2])
        self.assertEqual(list(a["median"][:3]), [2, 1, 0])
        self.assertEqual(l["zero"].summary()["net"], 0)
        self.assertLess(l["agreement"].summary()["net"], 0)
        self.assertLess(l["stress"].summary()["net"], l["agreement"].summary()["net"])
        self.assertEqual(l["late"].deals[0]["entry"], STOP + 3)
        self.assertEqual(l["agreement"].deals[0]["entry"], STOP + 2)

    def test_partial_week_does_not_reset_the_book_or_cooldown(self):
        a, s = initialize()
        b, u = initialize()
        advance(a, s, *data(STOP))
        advance(b, u, *data(STOP, 5 * HOUR))
        advance(b, u, *data(STOP + 5 * HOUR, 19 * HOUR))
        self.assertEqual(s, u)
        for name in a:
            self.assertEqual(a[name].days, b[name].days)
            self.assertEqual(a[name].deals, b[name].deals)

    def test_known_labels_are_accounted_only_once(self):
        a, s = initialize()
        t, z, p = data(STOP)
        w, _ = advance(a, s, t, z, p)
        z["net"][:3] = np.nan
        z["fill"][:3] = -1
        stats = rollup([scorecard(z, w)])
        self.assertEqual((stats["all"]["count"], stats["all"]["settled"]), (72, 69))
        self.assertEqual(
            (stats["agreement"]["count"], stats["agreement"]["settled"]), (8, 6)
        )
        self.assertAlmostEqual(stats["agreement"]["actual"], -0.008)
        self.assertAlmostEqual(stats["agreement"]["predicted"], 0.0125)

    def test_no_consensus_no_replacement_signal(self):
        t, z, p = data(STOP)
        a, s = initialize()
        w, _ = advance(a, s, t, z, -np.abs(p))
        m = rollup([scorecard(z, w)])
        self.assertEqual(a["agreement"].summary()["flat"], 1)
        self.assertEqual(a["placebo"].summary()["orders"], 0)
        self.assertGreater(a["rank"].summary()["orders"], 0)
        self.assertIsNone(m["agreement"]["predicted"])
