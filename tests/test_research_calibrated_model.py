"""The calibration target is net profitability at the simulator's prices."""

from __future__ import annotations

import unittest
from decimal import Decimal

from research_calibrated_model import (
    Datum,
    History,
    estimate,
    fill_sample,
    fit_context,
    profile,
    unit_net,
)
from research_forecast_data import FIRST, WEEK
from research_network_book import dispose, trade
from research_relay_cash import Cases


def query(s="ABC", p=0.6, t=FIRST, **extra):
    r = {
        "symbol": s,
        "venue": "binance",
        "stamp": t,
        "asof": t - 1,
        "volatility": 0.09,
        "close": 100,
        "volume": 1e6,
        "volume28": 3e6,
        "p_net": p,
        "eligible": True,
        "momentum7": 0.2,
        "turnover_change": 0.2,
        "btc28_factor": -0.5,
        "breadth": -0.4,
        "status": "local",
        "p_up": 0.65,
    }
    r.update(extra)
    return r


def training(y=0.02, repeat=1, variation=False):
    h = History()
    for i in reversed(range(2, 54)):
        t = FIRST - i * WEEK
        move = y if not variation or i % 2 else -y
        points = []
        for j in range(repeat if i % 2 else 1):
            r = query("AA" + str(j), t=t)
            points.append(Datum(t, profile(r), r["symbol"], move, move - 0.007))
        h.add(t, points)
    return h


class NetForecastTest(unittest.TestCase):
    def test_cost_label_matches_simulator_including_adverse_rounding(self):
        for a, b in (
            (0.00003172, 0.000032),
            (1.0, 1.0071),
            (101.01, 105.51),
            (72105.05, 71980.0),
        ):
            buy = trade(a, Decimal(125), 1e7, Cases["base"])
            self.assertIsNotNone(buy)
            assert buy is not None
            _, credit = dispose(b, buy.qty, Cases["base"])
            self.assertAlmostEqual(
                unit_net(a, b), float(credit / buy.cost - 1), places=14
            )
        self.assertLess(unit_net(1.0, 1.0071), 0)
        for value in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                unit_net(value, 1.0)

    def test_one_calendar_week_one_vote_not_one_vote_per_coin(self):
        a = estimate(fit_context(training(variation=True), FIRST), query())
        b = estimate(fit_context(training(variation=True, repeat=100), FIRST), query())
        for key in ("p_net", "p_up", "mean", "se", "low", "high", "prior_net"):
            self.assertAlmostEqual(a[key], b[key], places=11)
        self.assertGreater(a["se"], 0)
        self.assertGreaterEqual(a["p_up"], a["p_net"])
        self.assertAlmostEqual(a["p_flat"] + a["p_up"] + a["p_down"], 1)
        self.assertEqual(a["low"], -0.02)
        self.assertEqual(a["high"], 0.02)
        self.assertEqual(a["last_label"], FIRST - 2 * WEEK)

    def test_direct_calibration_can_reject_a_high_score(self):
        d = estimate(fit_context(training(-0.02), FIRST), query(p=0.9))
        self.assertEqual(d["p_net"], 0)
        self.assertEqual(d["reason"], "edge")
        self.assertFalse(d["eligible"])
        r = estimate(fit_context(training(0.01), FIRST), query(p=0.25, eligible=False))
        self.assertGreater(r["p_net"], 0.99)
        self.assertTrue(r["eligible"])
        f = estimate(fit_context(training(0.1), FIRST), query(volume=1))
        self.assertEqual(f["reason"], "liquidity")
        self.assertFalse(f["eligible"])

    def test_a_week_with_missed_exit_is_penalized_without_a_made_up_price(self):
        training(0.01)
        t = FIRST - 2 * WEEK
        r = query(t=t - WEEK)
        d = fill_sample(r, 1.0, None)
        self.assertIsNotNone(d)
        assert d is not None
        self.assertIsNone(d.raw)
        self.assertEqual(d.net, -1.0)
        self.assertIsNone(fill_sample(r, None, 2.0))
        d2 = fill_sample(r, 1.0, 1.005)
        assert d2 is not None
        self.assertLess(d2.net, 0)

    def test_incomplete_future_and_duplicate_training_rejected(self):
        h = training()
        t = FIRST - WEEK
        r = query(t=t)
        x = Datum(t, profile(r), "A", 0.01, 0.003)
        with self.assertRaises(ValueError):
            h.add(t, [x, x])
        h.add(t, [x])
        with self.assertRaises(ValueError):
            fit_context(h, FIRST)
        with self.assertRaises(ValueError):
            h.add(t, [x])
        with self.assertRaises(ValueError):
            fit_context(History(), FIRST)
        with self.assertRaises(ValueError):
            estimate(fit_context(training(), FIRST), query(t=FIRST + WEEK))
        with self.assertRaises(ValueError):
            fill_sample(query(venue="okx"), 1.0, 2.0)

    def test_no_future_labels_in_setup_and_no_imputed_forecast(self):
        c = fit_context(training(), FIRST)
        a = estimate(c, query())
        self.assertEqual(a, estimate(c, query(actual=-1, model_net=0.8, selected=True)))
        self.assertIsNone(
            estimate(c, query(status="no_quote", close=None, p_net=None, p_up=None))[
                "p_net"
            ]
        )
        r = estimate(
            c,
            query(
                status="cold",
                volatility=None,
                volume28=None,
                momentum7=None,
                turnover_change=None,
            ),
        )
        self.assertFalse(r["eligible"])
        self.assertIsNotNone(r["p_net"])
