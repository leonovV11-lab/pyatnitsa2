"""The chosen exposures have to be simulated again on one finite account."""

import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_research_options_data import market

import research_joint_study as study
from research_experts_book import replay
from research_experts_data import previous
from research_joint_policy import ACTIONS, Performance


class JointBook(unittest.TestCase):
    def setUp(self):
        self.p = market(weeks=4)
        self.t = np.zeros((28, len(self.p.names)))
        self.t[::7, :4] = 0.25
        self.t[7, 0] = 0.125
        self.t[14] = 0

    def test_nonstandard_budget_is_replayed_not_multiplied(self):
        marks = previous(self.p)
        normal = replay(self.p, self.t, "base", "mondays", marks)
        z = study.sensitivity(self.p, self.t, "base", marks, Decimal(1000))
        for k in ("weeks", "trades", "daily"):
            self.assertEqual(normal[k], z[k])
        a = study.sensitivity(self.p, self.t, "base", marks, Decimal(50))
        self.assertEqual(a["weeks"][0]["start_nav"], 50)
        self.assertFalse(
            any(
                0 < o["qty"] * o["price"] < 10 - 1e-8
                for r in a["trades"]
                for o in r["buys"]
            )
        )
        b = study.sensitivity(self.p, self.t, "base", marks, Decimal(30))
        self.assertFalse(b["trades"])
        self.assertEqual(b["weeks"][-1]["end_nav"], 30)
        with self.assertRaises(ValueError):
            study.sensitivity(self.p, self.t, "base", marks, Decimal(-1))
        with self.assertRaises(ValueError):
            study.sensitivity(self.p, 2 * self.t, "stress", marks, Decimal(1000))

    def test_delayed_exit_when_capped_and_partial_sales_do_not_release_cash_twice(self):
        from dataclasses import replace

        from research_experts_data import WARM, Q

        x = self.p.x.copy()
        x[WARM + 6, 0, Q] = 1000
        x[WARM + 7, 0, Q] = 50000
        p = replace(self.p, x=x)
        t = np.zeros_like(self.t)
        t[0, 0] = 0.5
        a = study.sensitivity(p, t, "base", previous(p), Decimal(1000), limited=True)
        tx = a["trades"][0]
        self.assertEqual(len(tx["fills"]), 2)
        self.assertEqual(tx["fills"][0]["signal"], p.first + 8 * 86400)
        self.assertLessEqual(tx["fills"][0]["credit"], 50)
        self.assertEqual(tx["fills"][1]["signal"], p.first + 9 * 86400)
        self.assertAlmostEqual(
            a["summary"]["net"], sum(x["credit"] for x in tx["fills"]) - tx["debit"]
        )
        self.assertFalse(a["summary"]["lost"])
        self.assertEqual(a["summary"]["capped"], 2)

    def test_final_sale_cannot_exceed_turnover_to_avoid_a_write_off(self):
        from dataclasses import replace

        from research_experts_data import WARM, Q

        x = self.p.x.copy()
        x[WARM + 26, 0, Q] = 20000
        p = replace(self.p, x=x)
        t = np.zeros_like(self.t)
        t[21, 0] = 0.5
        a = study.sensitivity(p, t, "stress", previous(p), Decimal(1000), limited=True)
        tx = a["trades"][0]
        self.assertEqual(len(tx["fills"]), 2)
        self.assertTrue(tx["lost"])
        self.assertLessEqual(tx["credit"], 20.0)
        self.assertEqual(a["summary"]["lost"], 1)
        self.assertFalse(a["weeks"][-1]["hit"])

    def test_last_two_are_a_slice_not_a_new_account(self):
        x = replay(self.p, self.t, "base", "mondays")
        d = study.windows(x)
        self.assertEqual(d["earlier"]["n"], 2)
        self.assertEqual(d["extra"]["n"], 2)
        self.assertEqual(d["earlier"]["end"], d["extra"]["begin"])
        self.assertAlmostEqual(
            (1 + d["earlier"]["total"]) * (1 + d["extra"]["total"]),
            1 + x["summary"]["total"],
        )
        self.assertEqual(d["extra"]["hits"], sum(w["hit"] for w in x["weeks"][-2:]))

    def test_all_modes_use_one_book_and_dates(self):
        p = market(n=6, weeks=108, first=study.EARLY)
        a = np.full((108, len(ACTIONS)), 0.03)
        a[:, 0] = 0
        scores = Performance(
            a, a >= 0.05, np.ones_like(a, bool), np.zeros_like(a, bool)
        )
        with (
            patch.object(study, "BURN", 104),
            patch.object(study, "test_window", return_value=market(n=6, weeks=4)),
            patch.object(study, "assess", return_value=scores),
        ):
            out = study.evaluate(p)
        self.assertEqual(len(out["ledgers"]["base"]["weeks"]), 4)
        self.assertEqual(len(out["secondary"]), 12)
        self.assertEqual(set(out["limited_budgets"]), {"50", "250", "10000"})
        self.assertEqual(set(out["budgets"]), {"50", "250", "10000"})
        self.assertEqual(len(out["history"]["result"][0]), 45)
        for table in out["choices"].values():
            self.assertEqual(len(table), 4)
            self.assertTrue(all(sum(q["desired"].values()) <= 1.0 for q in table))
            self.assertTrue(all(len(q["desired"]) <= 8 for q in table))

    def test_lock_must_cover_all_three_inputs(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(study, "verified", return_value="v"),
        ):
            root = Path(d)
            study.register(root, root)
            cfg = json.loads((root / "protocol.json").read_bytes())
            self.assertEqual(len(cfg["data"]), 3)
            with self.assertRaises(FileExistsError):
                study.register(root, root)
            with (
                patch.object(study, "verified", return_value="changed"),
                self.assertRaises(ValueError),
            ):
                study.final_test(root, root)
            (root / "lock.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                study.final_test(root, root)
