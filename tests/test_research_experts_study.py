import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_research_experts_data import history
from test_research_experts_votes import rising

from research_experts_data import DAY, MARK, PERIODS, WARM, save
from research_experts_study import evaluate, netting, register, run
from research_experts_votes import NAMES


class LockedPortfolio(unittest.TestCase):
    def test_equal_and_opposite_exposures_are_counted_once(self):
        views = {k: np.zeros((2, 3)) for k in NAMES}
        views["core"][0, 0] = 1
        views["wide"][1, 0] = 1
        q = np.full((2, 8), 0.125)
        m = netting(views, q)
        self.assertEqual(m["absolute"], 0.375)
        self.assertEqual(m["netted"], 0.125)
        self.assertEqual(m["opposing"], 0.125)

    def test_perturbing_all_future_prices_cannot_move_prior_portfolio_targets(self):
        p = rising(history(7))
        x = p.x.copy()
        x[WARM + 29 :, :, :6] = 60.0
        x[WARM + 29 :, :, MARK] = 60.0
        a = evaluate(p)
        b = evaluate(replace(p, x=x))
        for case in ("base", "stress"):
            self.assertEqual(a["targets"][case][:30], b["targets"][case][:30])
            self.assertEqual(
                a["ledgers"][case]["daily"][:29], b["ledgers"][case]["daily"][:29]
            )
            self.assertEqual(a["ledgers"][case]["summary"]["n"], 7)
            self.assertEqual(len(a["targets"][case]), 49)
            self.assertGreaterEqual(a["netting"][case]["opposing"], 0)
            self.assertEqual(
                a["secondary"]["settled" + ("_stress" if case == "stress" else "")][
                    "weeks"
                ][-1]["open_end"],
                0,
            )

    def test_identity_checks_do_not_use_mirror_data_at_registration(self):
        p = rising(history(6))
        fake = {"test": (p.venue, p.first, p.first + DAY * p.days, len(p.names))}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(PERIODS, fake):
            root = Path(tmp)
            out = root / "run"
            save(root, "test", p, {})
            register(root, out)
            with self.assertRaises(FileExistsError):
                register(root, out)
            f = out / "protocol.json"
            content = f.read_bytes()
            f.write_bytes(content + b" ")
            with self.assertRaises(ValueError):
                run(root, out, "test")
            f.write_bytes(content)
            run(root, out, "test")
            ans = json.loads((out / "test.json").read_bytes())
            self.assertEqual(ans["primary"], "adaptive")
            self.assertEqual(len(ans["secondary"]), 24)
            with self.assertRaises(FileExistsError):
                run(root, out, "test")
