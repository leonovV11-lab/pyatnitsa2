"""Independent account reconciliation on generated weekly panels only."""

import unittest
import weakref

import numpy as np

from research_launch_book import Account
from research_launch_check_book import audit

WEEK = 2016


def week(w, events=(), lag=1, ids=range(20)):
    """Each event is (decision, asset, exit offset or -1, sale price)."""
    tick, asset, offset, sale = np.array(events, float).reshape(-1, 4).T
    prefix = "stress_" if lag == 3 else ""
    rows = {
        "tick": tick.astype(int),
        "asset": asset.astype(int),
        "names": np.array([f"S{i}" for i in range(20)]),
        "reference": np.full(len(tick), 100.0),
        "turnover": np.full(len(tick), 400_000.0),
        prefix + "entry": np.where(offset < 0, -1, lag),
        prefix + "exit": offset.astype(int),
        prefix + "in_price": np.where(offset < 0, 0.0, 100.0),
        prefix + "out_price": sale,
        prefix + "why": np.select(
            [offset < 0, sale == 0, sale < 98], [0, 6, 2], default=4
        ),
    }
    prices = {"ids": np.array(ids), "marks": np.full((WEEK, len(ids)), 100.0)}
    schedule = {}
    for i, t in enumerate(tick):
        schedule.setdefault(int(t), []).append(i)
    return w, rows, prices, schedule


class ReconciliationTest(unittest.TestCase):
    def compare(self, panels, name="full"):
        first = panels[0][0]
        stop = first + len(panels)
        actual = Account(name, first, stop)
        for panel in panels:
            actual.advance(*panel)
        totals = actual.totals()
        result = audit(iter(panels), first, stop, name)
        np.testing.assert_allclose(result["curve"], actual.curve, rtol=1e-12, atol=1e-9)
        for key in (
            "trades",
            "signals",
            "peak_slots",
            "stale_marks",
            "skips",
            "target_weeks",
            "fixed_target_weeks",
        ):
            self.assertEqual(result[key], totals[key], key)
        self.assertEqual(result["wins"], totals["winning_trades"])
        for key in ("gross", "fees", "impact", "mean_exposure", "min_cash"):
            self.assertAlmostEqual(result[key], totals[key], places=8, msg=key)
        self.assertAlmostEqual(result["costs"], totals["fees"] + totals["impact"])
        for expected, checked in zip(actual.weeks, result["weekly"], strict=True):
            for key in (
                "positions",
                "peak",
                "signals",
                "purchases",
                "closed",
                "reached",
                "fixed_reached",
            ):
                self.assertEqual(checked[key], expected[key], key)
            for key in (
                "begin",
                "end",
                "cash",
                "realized",
                "return",
                "drawdown",
                "fixed_return",
                "mark_change",
                "marked",
            ):
                self.assertAlmostEqual(checked[key], expected[key], places=8, msg=key)
        return result

    def test_missed_attempts_cooldown_and_end_cutoff(self):
        cases = [
            (0, 0, -1, 0),
            (0, 1, 7, 94),
            (0, 2, 5, 1000),  # No substitute for a failed first order.
            (48, 1, 5, 125),
            (48, 0, 6, 99),  # No cooldown on a missed order.
            (288, 1, 8, 101),
            (WEEK - 288, 3, 20, 200),
        ]
        result = self.compare([week(3, cases)])
        self.assertEqual(
            (result["signals"], result["trades"], result["wins"]), (4, 3, 1)
        )
        self.assertEqual(result["curve"].shape, (WEEK + 1,))

    def test_previous_close_sizes_reservation_before_simultaneous_sale(self):
        a = week(7, [(1968, 1, 48, 160), (1968, 2, 59, 89)])
        a[2]["marks"][-1, 1:3] = [130, 85]
        b = week(8, [(0, 1, 9, 110), (0, 3, 10, 120)], ids=range(3, 4))
        result = self.compare([a, b, week(9)])
        self.assertEqual(result["stale_marks"], 11)
        self.assertEqual(result["weekly"][0]["positions"], 2)
        self.assertEqual(result["weekly"][1]["purchases"], 1)
        self.assertEqual(result["weekly"][2]["return"], 0)
        self.assertGreater(result["curve"][WEEK + 1], result["curve"][WEEK])

    def test_weekly_goal_uses_both_starting_bases_and_counts_empty_week(self):
        result = self.compare(
            [
                week(0, [(0, 0, 60, 200)]),
                week(1, [(0, 0, 60, 149)]),
                week(2),
            ]
        )
        self.assertEqual(result["target_weeks"], 1)
        self.assertEqual(result["fixed_target_weeks"], 2)
        self.assertEqual(result["weekly"][2]["return"], 0.0)

    def test_stress_delay_gap_and_writeoff(self):
        p = week(52, [(0, 0, 10, 89), (0, 1, 15, 0)], lag=3)
        p[1]["stress_why"][0] = 5
        p[2]["marks"][3:10, 0] = np.nan
        p[2]["marks"][7:15, 1] = 0
        result = self.compare([p], "stress")
        self.assertEqual(result["stale_marks"], 15)
        np.testing.assert_array_equal(result["curve"][:4], 1000)
        self.assertLess(result["curve"][-1], 900)
        self.assertEqual(result["wins"], 0)

    def test_turnover_minimum_after_rounding_and_reservation_limit(self):
        offers = [(i * 48, 2 * i + j, 290, 101) for i in range(8) for j in range(2)]
        panel = week(0, offers)
        panel[1]["turnover"][:4] = [9999.0, 10020.0, 20123.0, 22000.0]
        result = self.compare([panel], "lottery")
        self.assertGreater(result["signals"], result["trades"])
        self.assertGreater(result["min_cash"], 95)
        self.assertGreater(result["skips"]["small"], 1)

    def test_randomized_multiweek_prices_and_dense_schedules(self):
        rng = np.random.default_rng(61129)
        for name, lag in (("full", 1), ("stress", 3)):
            panels = []
            for w in range(3, 6):
                events = [
                    (t, k, rng.choice([-1, 16, 48, 149, 294]), rng.uniform(75, 128))
                    for t in range(0, WEEK, 48)
                    for k in rng.permutation(20)[:6]
                ]
                panel = week(w, events, lag)
                panel[1]["turnover"][:] = rng.uniform(8000, 200000, len(events))
                marks = panel[2]["marks"]
                marks[:] = rng.uniform(80, 115, marks.shape)
                marks[rng.random(marks.shape) < 0.04] = np.nan
                panels.append(panel)
            self.compare(panels, name)

    def test_single_pass_stream_and_invalid_history(self):
        def stream():
            block = week(0, [(1968, 0, 62, 108)])
            prior = weakref.ref(block[2]["marks"])
            yield block
            del block
            self.assertIsNone(prior())
            yield week(1)

        self.assertEqual(audit(stream(), 0, 2, "base")["wins"], 1)
        for panels in ([], [week(1)], [week(0), week(1)]):
            with self.assertRaises(ValueError):
                audit(iter(panels), 0, 1, "full")
        for start, stop, name in ((0, 0, "full"), (0, 1, "unknown")):
            with self.assertRaises(ValueError):
                audit([], start, stop, name)
        with self.assertRaises(ValueError):
            audit([week(0, [(0, 1, 2016, 10)])], 0, 1, "full")
