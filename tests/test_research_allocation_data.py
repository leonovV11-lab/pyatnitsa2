import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from research_allocation_data import (
    AGE,
    BLOCK,
    CLOSE,
    DATA,
    HIGH,
    LOW,
    WARM,
    WEEK,
    Panel,
    Q,
    Rule,
    decisions,
    features,
    grid,
    load,
    save,
)


def sample(weeks=2):
    bars = np.full((WARM + WEEK * weeks, 3, 10), 100.0)
    bars[:, :, Q] = 1000000.0
    bars[:, :, AGE] = 0.0
    external = np.zeros((len(bars) // 4, 2))
    external[:, 0] = np.linspace(0.0005, 0.0001, len(external))
    external[:, 1] = np.arange(1, len(external) + 1) * 1e5
    return Panel("kucoin", DATA["test"][1], bars, external)


def modified(p, edits):
    x = p.bars.copy()
    for pos, value in edits:
        x[pos] = value
    return replace(p, bars=x)


class AllocationHistory(unittest.TestCase):
    def test_registered_combinations(self):
        self.assertEqual(len(set(grid())), 384)
        self.assertEqual(len(list(grid())), 384)
        self.assertEqual(WEEK * BLOCK, 7 * 86400)
        for key, v in (
            ("method", "future"),
            ("seats", 0),
            ("slow", 22),
            ("policy", "magic"),
            ("regime", "secret"),
        ):
            with self.assertRaises(ValueError):
                replace(next(grid()), **{key: v})

    def test_data_shape_price_and_stamp_requirements(self):
        p = sample()
        for bad in [
            {"first": p.first + BLOCK},
            {"bars": p.bars[1:]},
            {"funding": p.funding[:-1]},
            {"venue": "elsewhere"},
        ]:
            with self.assertRaises(ValueError):
                replace(p, **bad)
        for field, value in (
            (CLOSE, -1),
            (CLOSE, 101),
            (HIGH, 95),
            (LOW, 101),
            (0, 0),
            (Q, -1),
            (AGE, 6),
            (AGE, 1.1),
        ):
            with self.assertRaises(ValueError):
                modified(p, [((1, 1, field), value)])
        with self.assertRaises(ValueError):
            p.bars[0, 0, 0] = 88

    def test_immutable_complete_history(self):
        p = sample(154)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root, "test", p, {"files": 3})
            with self.assertRaises(FileExistsError):
                save(root, "test", p, {})
            with self.assertRaises(ValueError):
                save(root, "development", p, {})
            b = load(root, "test")
            np.testing.assert_equal(b.bars, p.bars)
            dest = root / "test.npz"
            dest.write_bytes(dest.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                load(root, "test")

    def test_moving_features_exclude_current_bar_and_external_cutoff(self):
        p = sample()
        x = p.bars.copy()
        x[WARM:, :, :8] = 200.0
        x[WARM:, :, Q] = 3000000.0
        f = p.funding.copy()
        f[WARM // 4 - 1 :] = [0.02, 1e7]
        p2 = replace(p, bars=x, funding=f)
        a, b = features(p, 2), features(p2, 2)
        for key in a.entries:
            for i in range(3):
                np.testing.assert_equal(a.entries[key][i][0], b.entries[key][i][0])
        np.testing.assert_equal(a.turnover[0], b.turnover[0])
        self.assertEqual(b.turnover[0, 0], 4e6)
        self.assertEqual(b.turnover[1, 0], 6e6)
        for k in a.context:
            np.testing.assert_equal(a.context[k][:4], b.context[k][:4])
        self.assertTrue(a.context["active"][0])
        self.assertTrue(a.context["easing"][0])
        self.assertFalse(b.context["active"][4])
        self.assertTrue(b.entries[50][1][1, 0])
        self.assertFalse(b.entries[50][1][0, 0])
        with self.assertRaises(ValueError):
            features(p, 0)

    def test_tied_rank_and_stale_or_missing_bars(self):
        p = sample()
        x = p.bars.copy()
        x[WARM - 1, :, :8] = 110
        x[WARM - 1, 2, AGE] = 2
        x[WARM - 1, 2, 3:5] = np.nan
        q = replace(p, bars=x)
        a = features(q, 2)
        r = Rule(50, "all", "none", 3, "hold")
        plan = decisions(a, r)
        self.assertEqual(plan.queue[0], (0, 1))
        self.assertTrue(a.entries[50][0][0, 0] and a.entries[50][1][0, 0])
        self.assertFalse(a.entries[50][2][0, 0])
        self.assertEqual(decisions(a, replace(r, method="agree")).queue[0], (0, 1))
        self.assertEqual(decisions(a, replace(r, method="dip")).queue[0], ())
        x = q.bars.copy()
        x[WARM - 3, 0, :] = np.nan
        a = features(replace(q, bars=x), 2)
        self.assertNotIn(0, decisions(a, r).queue[0])
        self.assertTrue(a.leave[50][0, 0])

    def test_missing_external_data_does_not_create_demand(self):
        p = sample()
        f = p.funding.copy()
        f[WARM // 4 - 2] = np.nan
        a = features(replace(p, funding=f), 2)
        self.assertFalse(a.context["active"][0])
        self.assertFalse(a.context["easing"][0])
        self.assertTrue(a.context["none"][0])
