"""Portfolio continuity, censoring and a counterfactual look-ahead test."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_launch_adaptive_label import G

from research_launch_adaptive_data import WARM_COUNT
from research_launch_adaptive_features import LIFE, STEP
from research_launch_day_source import DAY
from research_launch_flow_history import Panel
from research_launch_flow_study import export, run
from research_launch_flow_tape import Tape
from research_launch_okx_source import START


def sample(split=False, changed=False):
    n = WARM_COUNT + 2 * DAY
    t = np.arange(n)
    x = np.tile([1.0, 1.0, 1.0, 1.0, 30000.0, 30000.0, 1.0], (n, 2, 1))
    p = np.exp(np.sin(t / 30) * 0.005 + np.arange(2)[:, None] * t * 0.0001).T
    x[:, :, :4] = p[:, :, None]
    x[:, :, 5] = x[:, :, 4] * p
    rows = np.empty((n, 2, 10), float)
    rows[:, :, :6] = x[:, :, :6]
    rows[:, :, 6] = x[:, :, 5] * (0.5 + 0.25 * np.sin(t[:, None] / 30.0))
    rows[:, :, 7] = x[:, :, 5] - rows[:, :, 6]
    rows[:, :, 8:] = [10.0, 5.0]
    if changed:
        x[WARM_COUNT + DAY :, :, :4] *= 0.6
        x[WARM_COUNT + DAY :, :, 5] *= 0.6
        rows[WARM_COUNT + DAY - 1 :] = np.nan
    tape = Tape(START - WARM_COUNT, rows, "test")

    def block(a, b):
        return Panel(
            START + a, START + b, ("BTC", "ETH"), (G, G), x[a : b + WARM_COUNT], {}
        )

    chunks = [block(0, DAY), block(DAY, 2 * DAY)] if split else [block(0, 2 * DAY)]
    return chunks, tape


def exercise(split=False, changed=False):
    p, f = sample(split, changed)
    return run(START, START + 2 * DAY, p, f)


class Continuous(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = exercise(True)

    def test_artificial_boundary_never_closes_accounts_or_censors_old_forecasts(self):
        s = self.base
        o = exercise()
        self.assertEqual(set(s.books), {"flow", "rank", "plain", "stress"})
        for k, b in s.books.items():
            self.assertEqual(b.summary(), o.books[k].summary())
            self.assertEqual(b.orders, o.books[k].orders)
            np.testing.assert_equal(b.curve, o.books[k].curve)
        self.assertGreater(s.books["rank"].bought, 0)
        for k, z in s.scores.items():
            np.testing.assert_equal(z, o.scores[k])
        self.assertEqual(len(s.scores["tick"]), 2 * DAY // STEP * 2)
        edge = s.scores["tick"] + LIFE > s.stop
        self.assertEqual(edge.sum(), (LIFE // STEP - 1) * 2)
        np.testing.assert_equal(edge, np.isnan(s.scores["net"]))

    def test_changes_in_future_prices_and_flow_never_change_prior_selection(self):
        other = exercise(True, True)
        for key in (
            "rank",
            "p_fill",
            "p_win",
            "plain_expected",
            "score",
            "up",
            "median",
            "flow",
            "all_rank",
        ):
            y = self.base.scores
            cut = y["tick"] <= START + DAY
            np.testing.assert_equal(y[key][cut], other.scores[key][cut])
        for k, b in self.base.books.items():
            np.testing.assert_equal(b.curve[: DAY + 1], other.books[k].curve[: DAY + 1])
        self.assertTrue((other.scores["rank"][~cut] == 0).all())
        self.assertTrue(np.isfinite(other.scores["plain_expected"][~cut]).all())

    def test_export_pins_each_array_and_preserves_both_arms(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "audit"
            doc = export(dest, self.base, "sample")
            self.assertEqual(doc, json.loads((dest / "summary.json").read_bytes()))
            self.assertEqual(
                doc["quality"]["flow"]["all"]["edge"], 2 * (LIFE // STEP - 1)
            )
            self.assertEqual(
                doc["quality"]["plain"]["all"]["edge"], 2 * (LIFE // STEP - 1)
            )
            self.assertEqual(len(doc["sha256"]), 12)
            self.assertRaises(ValueError, export, dest, self.base, "sample")

    def test_time_shift_is_fatal(self):
        p, f = sample()
        self.assertRaises(ValueError, run, START + DAY, START + 2 * DAY, p, f)
