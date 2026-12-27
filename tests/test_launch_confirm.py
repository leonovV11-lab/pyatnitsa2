import unittest

import numpy as np

from research_launch_confirm import (
    LENGTH,
    PHASE,
    STEP,
    WEEK,
    assess,
    gate,
    per_tick,
    rank,
    schedule,
    selected,
    warnings,
)


def bars(n=30):
    x = np.ones((12, n, 9), float)
    x[:, :, 5] = 100.0
    x[:6, :, 8] = 40.0
    x[6:, :, 8] = 51.0
    x[-1, 0, 3] = 1.004
    return x


class Confirmation(unittest.TestCase):
    def test_breadth_and_earlier_bar(self):
        x = bars()
        v = assess(x, np.ones(30))
        self.assertEqual(v["center"], 0.0)
        np.testing.assert_array_equal(np.flatnonzero(v["confirmed"]), [0])
        x[9, 29, 3] = np.nan
        v = assess(x, np.ones(30))
        self.assertFalse(v["valid"][29])
        self.assertTrue(np.isnan(v["center"]))
        self.assertFalse(v["confirmed"].any())
        for invalid in (1.01, 0.975):
            x = bars()
            x[9, 0, 3] = invalid
            self.assertFalse(assess(x, np.ones(30))["confirmed"].any())

    def test_confirm_only_after_demand_improves(self):
        for part, share in [
            (slice(0, 6), 51.0),
            (slice(6, 12), 50.0),
            (slice(0, 6), np.nan),
        ]:
            x = bars()
            x[part, 0, 8] = share
            v = assess(x, np.ones(30))
            self.assertFalse(v["confirmed"].any())
            self.assertTrue(v["valid"][0])
        with self.assertRaises(ValueError):
            assess(np.ones((13, 30, 9)), np.ones(30))

    def test_watch_is_frozen_before_confirmation(self):
        n = 31
        names = np.array([f"A{i:02}" for i in reversed(range(n))])
        p = np.full(n, 0.01)
        p[:3] = 0.5
        eligible = np.ones(n, bool)
        eligible[2] = False
        order = rank(names, eligible, p)
        self.assertEqual(order.tolist(), [1, 0, 30])
        v = np.ones(n, bool)
        v[1] = False
        c = v.copy()
        c[0] = False
        self.assertEqual(
            selected(order, v, c),
            {"watch": [1, 0, 30], "immediate": [1, 0], "delay": [0], "confirm": [30]},
        )
        self.assertEqual(len(rank(names, p > 0.1, p)), 1)
        p[2] = np.nan
        with self.assertRaises(ValueError):
            rank(names, np.ones(n, bool), p)

    def test_gate_weights_ticks_and_counts_misses_as_zero(self):
        r = {
            "tick": np.array([0, 0, 48, 96]),
            "chosen_all": np.array([1, 1, 0, 1], bool),
            "net": np.array([0.0, 0.2, 0.9, -0.06]),
        }
        vals = per_tick(r, "all")
        np.testing.assert_allclose(vals, [0.1, -0.06])
        prior = {k: vals * 4 for k in range(-5, -1)}
        g = gate(0, prior)
        self.assertTrue(g["enabled"])
        self.assertEqual(g["instants"], 32)
        self.assertAlmostEqual(g["mean"], 0.02)
        prior[-2] = []
        self.assertFalse(gate(0, prior)["enabled"])
        prior[-2] = [-0.5] * 6
        self.assertFalse(gate(0, prior)["enabled"])
        prior[-1] = [1.0] * 8
        with self.assertRaises(ValueError):
            gate(0, prior)
        with self.assertRaises(ValueError):
            gate(0, {-5: [np.nan], -4: [], -3: [], -2: []})

    def test_delay_cannot_backfill_and_gate_does_not_use_week_net(self):
        d = {
            "tick": np.array([0, 0, 0, STEP]),
            "valid": np.array([1, 1, 0, 1], bool),
            "rank_all": np.array([3, 2, 1, 1]),
            "rank_tape": np.array([1, 2, 0, 1]),
            "chosen_all": np.array([1, 1, 0, 1], bool),
            "chosen_tape": np.array([1, 1, 0, 0], bool),
        }
        enabled = {"all": True, "tape": False}
        self.assertEqual(schedule(d, "immediate", enabled), {0: [2, 1], STEP: [3]})
        self.assertEqual(schedule(d, "delay", enabled), {6: [1], STEP + 6: [3]})
        self.assertEqual(schedule(d, "confirmed", enabled), {6: [1, 0], STEP + 6: [3]})
        self.assertEqual(schedule(d, "stress", enabled), schedule(d, "gated", enabled))
        self.assertEqual(schedule(d, "tape_gated", enabled), {})
        self.assertEqual(schedule(d, "tape_confirmed", enabled), {6: [0, 1]})
        with self.assertRaises(ValueError):
            schedule(d, "unknown", enabled)

    def test_future_prices_do_not_change_watch_or_confirmation(self):
        n = 30
        names = np.array([f"X{i:02}" for i in range(n)])
        ids = np.arange(n)
        rows = {
            "asset": ids,
            "tick": np.zeros(n, int),
            "names": names,
            "week": 0,
            "eligible": np.ones(n, bool),
            "reference": np.ones(n),
        }
        for k in (
            "early",
            "hit",
            "lead",
            "turnover",
            "why",
            "entry",
            "exit",
            "in_price",
            "out_price",
            "net",
        ):
            rows[k] = np.zeros(n)
        x = np.ones((LENGTH + PHASE, n, 9))
        x[WEEK - 6 : WEEK + PHASE] = bars()
        p = {k: np.linspace(0.9, 0.1, n) for k in ("all", "tape")}
        a = warnings(rows, p, ids, x)
        x[WEEK + PHASE + 4 :, :, 0:4] *= 1.07
        b = warnings(rows, p, ids, x)
        for k in (
            "rank_all",
            "rank_tape",
            "chosen_all",
            "chosen_tape",
            "valid",
            "confirmed",
            "turnover",
            "reference",
        ):
            np.testing.assert_array_equal(a[k], b[k])
        np.testing.assert_array_equal(a["chosen_all"], [True, False, False])
        self.assertAlmostEqual(a["reference"][0], 1.004)
        self.assertEqual(a["turnover"][0], 1200.0)
        self.assertFalse(np.array_equal(a["net"], b["net"]))
        with self.assertRaises(ValueError):
            warnings(rows, p, ids, x[:-1])


if __name__ == "__main__":
    unittest.main()
