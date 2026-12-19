"""One funded wallet with account-specific decisions. Controls and tests cannot change the primary."""

import json
import unittest
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from test_research_flows_policy import series

import research_flows_study as study
from research_experts_data import previous
from research_joint_study import sensitivity


class Wallet(unittest.TestCase):
    def test_both_wallets_use_identical_posted_flows_and_own_balances(self):
        p, v = series(13, 17)
        out = study.evaluate(p, v)
        self.assertEqual(len(out["secondary"]), 16)
        self.assertEqual(len(out["decisions"]), 18)
        for k in ("base", "stress"):
            b = out["ledgers"][k]
            q = out["decisions"][k]
            self.assertEqual(len(q), 17)
            t = np.zeros((p.days, len(p.names)))
            for i, row in enumerate(q):
                self.assertEqual(row["stamp"], b["weeks"][i]["start"])
                self.assertEqual(row["equity"], b["weeks"][i]["start_nav"])
                self.assertTrue(
                    all(d <= row["stamp"] - 4 * 86400 for d in row["known"])
                )
                for s, weight in row["desired"].items():
                    t[7 * i, p.names.index(s)] = weight
            self.assertEqual(
                sensitivity(p, t, k, previous(p), Decimal(1000), limited=True), b
            )
            self.assertEqual(set(out["gaps"][k]), {"4", "13"})
            self.assertEqual(out["gaps"][k]["4"]["hit"], out["gaps"][k]["13"]["hit"])

    def test_paired_blocks_are_joint_and_include_idle_weeks(self):
        b = {
            "weeks": [
                {"start": t * 604800, "ratio": 0.1 * (t % 3 == 0), "hit": t % 3 == 0}
                for t in range(18)
            ]
        }
        idle = {
            "weeks": [
                {"start": t * 604800, "ratio": 0.0, "hit": False} for t in range(18)
            ]
        }
        a = study.gap(b, b, 4)
        self.assertEqual(a["geo"], 0.0)
        self.assertEqual(a["geo_interval"], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(study.gap(b, idle, 13)["hit"], 1 / 3)
        with self.assertRaises(ValueError):
            study.gap(b, idle, 3)
        idle["weeks"][0]["start"] = 1
        with self.assertRaises(ValueError):
            study.gap(b, idle, 4)

    def test_secondary_panels_must_be_locked_before_run(self):
        with (
            TemporaryDirectory() as d,
            patch.object(study, "verified", return_value="test"),
        ):
            root = Path(d)
            study.register(root, root)
            with self.assertRaises(ValueError):
                study.freeze(root, root)
            (root / "bitstamp.json").write_bytes(b"{}")
            study.freeze(root, root)
            with self.assertRaises(FileExistsError):
                study.freeze(root, root)
            with (
                patch.object(
                    study,
                    "verified",
                    side_effect=lambda f: "bad" if f.name == "wide.npz" else "test",
                ),
                self.assertRaises(ValueError),
            ):
                study.run(root, root, "mirror")
            (root / "bitstamp.json").write_bytes(b'{"changed":true}')
            with self.assertRaises(ValueError):
                study.run(root, root, "wide")

    def test_immutable_registration(self):
        with (
            TemporaryDirectory() as d,
            patch.object(study, "verified", return_value="test"),
        ):
            root = Path(d)
            study.register(root, root)
            cfg = json.loads((root / "protocol.json").read_bytes())
            self.assertEqual(cfg["primary"], "primary")
            self.assertEqual(set(cfg["data"]), {"funds.npz", "bitstamp.npz"})
            with self.assertRaises(FileExistsError):
                study.register(root, root)
            with self.assertRaises(ValueError):
                study.run(root, root, "custom")
            with (
                patch.object(study, "verified", return_value="other"),
                self.assertRaises(ValueError),
            ):
                study.run(root, root, "bitstamp")
