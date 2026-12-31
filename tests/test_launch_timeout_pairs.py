"""Frozen purchases, distinct exits and cash that depends on the exit clock."""

from __future__ import annotations

import unittest

import numpy as np

from research_launch_timeout_pairs import compare, details, paired
from research_launch_universe_cash import profile


def event(kind="immediate"):
    return {
        "tick": 100,
        "symbol": "AAA-USDT",
        "kind": kind,
        "reference": 100.0,
        "hour": 100000.0,
        "origin": 100,
        "rank": 1,
    }


def prices():
    x = np.full((84, 6), 100.0)
    x[:, 5] = 10000.0
    return x


def update(x, i, px):
    x[i, :4] = px
    x[i, 5] = x[i, 4] * px


class Pair(unittest.TestCase):
    def test_stopped_then_recovered_and_opposite(self):
        x = prices()
        update(x, 2, 96)
        update(x, 4, 95)
        update(x, 73, 120)
        a, b = paired(event(), x)
        self.assertEqual(a["trigger"], 103)
        self.assertEqual(
            (a["reason"], a["steps"], a["left"], a["time_left"]),
            ("stop", 99800000, 0, 0),
        )
        self.assertAlmostEqual(a["proceeds"], 0.998 * 95 * 0.9985 * 0.998)
        self.assertAlmostEqual(a["time_proceeds"], 0.998 * 120 * 0.9985 * 0.998)
        self.assertEqual((a["arm"], b["arm"]), ("protect", "immediate"))
        self.assertEqual(a["spent"], b["spent"])
        update(x, 73, 80)
        z = paired(event(), x)
        self.assertLess(z[0]["time_proceeds"], z[0]["proceeds"])
        q = compare([a, b, *z])["protect"]
        self.assertEqual((q["better"], q["worse"], q["bought"]), (1, 1, 2))
        self.assertAlmostEqual(
            q["without_best"], z[0]["time_proceeds"] - z[0]["proceeds"]
        )
        self.assertAlmostEqual(q["time_profit"] - q["profit"], q["change"])

    def test_guard_narrower_and_no_purchase(self):
        x = prices()
        update(x, 0, 101)
        a, b = paired(event(), x)
        self.assertEqual((a["status"], b["status"]), ("bought", "guard"))
        r = paired(event("reclaim"), x)
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["arm"], "reclaim")
        self.assertTrue(
            all(d["status"] == "reserve" for d in paired({**event(), "hour": 999}, x))
        )
        self.assertEqual(details([b])["same"], 0)
        self.assertEqual(a["time_proceeds"], a["proceeds"])
        self.assertRaises(ValueError, paired, event(), x[:-1])
        self.assertRaises(ValueError, paired, event("wrong"), x)

    def test_exact_boundaries_and_slow_exits(self):
        x = prices()
        update(x, 2, 120)
        update(x, 3, 114)
        x[5:, 4:] = 0
        x[5, 4:] = [25, 2500]
        a = paired(event(), x)[0]
        self.assertEqual((a["reason"], a["trigger"]), ("trail", 104))
        self.assertEqual((a["left"], a["time_left"]), (74800000, 99800000))
        self.assertEqual(details([a])["unsold"], 1)
        q = paired(event(), None)
        self.assertEqual(q[0]["status"], "censored")
        self.assertIsNone(q[0]["spent"])
        self.assertEqual(compare(q)["immediate"]["known"], 0)

    def test_terms_change_only_exit(self):
        from dataclasses import replace

        for a, b in (
            ("protect", "time"),
            ("immediate", "immediate_time"),
            ("reclaim", "reclaim_time"),
        ):
            self.assertEqual(
                replace(profile("timeout", a), impulse=False), profile("timeout", b)
            )
        self.assertEqual(profile("timeout", "protect").guard, 0.02)
        self.assertEqual(profile("timeout", "immediate").guard, 0.005)


if __name__ == "__main__":
    unittest.main()
