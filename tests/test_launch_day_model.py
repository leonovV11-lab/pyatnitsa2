"""Purge, calibration and decisions must be determined before replay."""

import unittest
from dataclasses import replace

import numpy as np

from research_launch_day_features import FIELDS, context
from research_launch_day_model import (
    Example,
    Forecast,
    Model,
    correct,
    corrections,
    decide,
    fit,
    split,
    training,
)
from research_launch_day_source import STEP
from research_launch_day_trade import BASE, execution, settle


def sample(t, change=0.0, n=20):
    a = np.ones((288, n, 9))
    a[:, :, 4:6] = 40000
    p = context(t, tuple(f"A{i:03d}USDT" for i in range(n)), a)
    b = a[:36].copy()
    b[-6:, :, :4] += change
    b[-6:, :, 5] *= 1 + change
    z = execution(b, p.prices, BASE)
    r = settle(z, p.offers(1000))
    return p, training(p, z, r)


def fx(n, raw=None):
    if raw is None:
        raw = np.ones(n) * 0.03
    return Forecast(
        raw.copy(),
        raw.copy(),
        np.ones(n) * 0.8,
        np.ones(n) * 0.6,
        np.ones(n) * 0.6,
        np.ones(n) * 0.7,
        np.tile([-0.02, 0.01, 0.04], (n, 1)),
    )


class Fit(unittest.TestCase):
    def test_cuts(self):
        p, h = sample(252)
        self.assertIsInstance(h, Example)
        self.assertEqual(h.x.shape, (20, len(FIELDS) + 2))
        ledger = [replace(h, tick=252 + k * STEP) for k in range(576)]
        t = 252 + 576 * STEP
        a, b = split(t, ledger)
        self.assertEqual((len(a), len(b)), (56 * 8, 14 * 8))
        self.assertEqual(a[-1].tick + 9 * STEP, b[0].tick)
        self.assertEqual(b[-1].tick + 9 * STEP, t)
        self.assertRaises(ValueError, split, t, ledger[1:])
        self.assertRaises(ValueError, split, t, ledger[1:] + [ledger[0]])
        self.assertRaises(ValueError, split, t + 1, ledger)
        self.assertRaises(ValueError, split, t, ledger[:-1] + [replace(h, tick=t)])
        # A sentinel in each gap cannot enter training or calibration.
        for k in (448, 575):
            ledger[k] = replace(ledger[k], net=np.full(20, np.nan))
        a, b = split(t, ledger)
        self.assertTrue(all(np.isfinite(x.net).all() for x in a + b))
        self.assertEqual(p.meta["tick"], 252)

    def test_selection_penalty(self):
        _, h = sample(252)
        f = fx(20)
        neg = np.zeros(20)
        neg[:3] = -0.10
        a = corrections([replace(h, net=neg)] * 112, [f] * 112)
        g = correct(f, h.offer, a)
        self.assertTrue((g.net[:3] < 0).all())
        self.assertTrue((g.net[3:] > g.net[:3].mean()).all())
        self.assertTrue((g.win <= 1).all())
        self.assertTrue((g.win >= 0).all())
        self.assertAlmostEqual(g.raw[0], 0.03)

    def test_reserves_and_scores(self):
        p, h = sample(252)
        zero = fx(20, np.full(20, -0.002))
        z = decide(
            p, zero, dict.fromkeys(("adjusted", "stress", "raw", "active"), 1000.0)
        )
        self.assertEqual(len(z["adjusted"]), 0)
        self.assertEqual(len(z["raw"]), 0)
        self.assertEqual(len(z["active"]), 3)
        scores = fx(20)
        a = decide(p, scores, dict.fromkeys(z, 1000.0))
        self.assertEqual(a["adjusted"].tolist(), list(range(9)))
        b = decide(
            p,
            scores,
            {"adjusted": 1000.0, "raw": 1000.0, "stress": 150.0, "active": 1000.0},
        )
        self.assertEqual(len(b["stress"]), 0)
        self.assertEqual(b["adjusted"].tolist(), a["adjusted"].tolist())
        z = decide(p, scores, dict.fromkeys(z, 5000.0))
        self.assertLessEqual(sum(p.offers(5000)[z["adjusted"]]), 4500)
        self.assertTrue(np.array_equal(p.offers(1000), h.offer))
        self.assertEqual(len(decide(p, scores, dict.fromkeys(z, 80.0))["active"]), 0)

    def test_constant_history_and_fixed_probabilities(self):
        p, h = sample(252, n=3)
        t = 252 + 576 * STEP
        model = fit(t, [replace(h, tick=252 + k * STEP) for k in range(576)])
        self.assertIsInstance(model, Model)
        g = model.predict(replace(p, tick=t), p.offers(1000))
        self.assertTrue(np.all(g.net < 0))
        self.assertTrue(np.all(g.win == 0))
        self.assertTrue(np.all(g.fill == 1))
        self.assertTrue(np.all(g.bands == 0))
        self.assertRaises(ValueError, model.predict, p, p.offers(1000))
        self.assertRaises(
            ValueError, model.predict, replace(p, tick=t + 56 * STEP), p.offers(1000)
        )
