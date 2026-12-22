"""Confirm held-out selection, rolling continuity and rejection of altered data."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_research_options_data import market

from research_experts_data import DAY
from research_relay_study import digest, write
from research_vote_grid import ballots
from research_vote_study import combine, evaluate, read_extra, same_prefix, winner


class Study(unittest.TestCase):
    def test_validation_gate_precedes_frequency_and_ties_are_stable(self):
        def case(hits, active=36, draw=0.25, adjusted=0.01, lost=0):
            return {
                "summary": {
                    "hits": hits,
                    "active": active,
                    "draw": draw,
                    "adjusted": adjusted,
                    "lost": lost,
                }
            }

        def pair(a, b=None):
            return {"base": a, "stress": a if b is None else b}

        pool = [
            pair(case(34, lost=1)),
            pair(case(24, draw=0.4)),
            pair(case(32), case(10)),
            pair(case(25, active=25)),
            pair(case(10), case(9)),
            pair(case(15), case(15, adjusted=0)),
            pair(case(22), case(12)),
            pair(case(27), case(12)),
            pair(case(22), case(11)),
            pair(case(18, draw=0.5)),
        ]
        choice = winner(pool)
        self.assertEqual(choice["index"], 6)
        self.assertEqual(choice["passed"], 5)
        self.assertEqual(winner([pool[0]] * 10)["passed"], 0)
        with self.assertRaises(ValueError):
            winner(pool[:9])

    def test_matching_history_required_between_periods(self):
        p = market(n=12, weeks=5)
        a = replace(p, x=p.x[:-14])
        b = replace(p, x=p.x[21:], first=p.first + 21 * DAY)
        z = combine(a, b)
        np.testing.assert_array_equal(z.x, p.x)
        with self.assertRaises(ValueError):
            combine(a, replace(b, first=b.first + 7 * DAY))
        x = b.x.copy()
        x[0, 0, 6] *= 1.1
        with self.assertRaises(ValueError):
            combine(a, replace(b, x=x))

    def test_new_week_does_not_change_any_previous_trade_or_nav(self):
        p = market(n=12, weeks=7)
        g = ballots()[[17, 8031, 440000]]
        old = evaluate(replace(p, x=p.x[:-7]), g, [2, 0, 1], 9)
        new = evaluate(p, g, [2, 0, 1], 9)
        same_prefix(old, new)
        self.assertEqual(len(new["rows"]), 7)
        self.assertEqual(len(new["ledgers"]["base"]["weeks"]), 7)
        self.assertEqual(len(new["secondary"]), 8)
        new["ledgers"]["base"]["weeks"][0]["net"] += 0.01
        with self.assertRaises(ValueError):
            same_prefix(old, new)
        with self.assertRaises(ValueError):
            evaluate(p, g, [2, 0, 1], -1)

    def test_incomplete_weeks_are_also_cash_for_all_comparison_books(self):
        p = market(n=7, weeks=4)
        g = ballots()[[17, 8031, 440000]]
        row = evaluate(p, g, [2, 0, 1], 9)
        for t in (row["ledgers"], row["secondary"]):
            self.assertTrue(all(b["summary"]["idle"] == 4 for b in t.values()))

    def test_wrong_extra_hash_is_rejected(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            p = market(n=12, weeks=7)
            f = root / "extra.npz"
            np.savez_compressed(f, names=p.names, first=p.first, x=p.x)
            write(f.with_suffix(".json"), {"sha": digest(f)})
            with f.open("ab") as h:
                h.write(b"a")
            with self.assertRaises(ValueError):
                read_extra(root, p)
