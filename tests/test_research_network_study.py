"""Lock rules before importing an independent venue and an earlier demand history."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_research_network_data import fixture, spec

from research_network_data import DATA, WARM, save
from research_network_study import development, final_test, frozen_choice, validate


def sample(root, key):
    venue, a, b = DATA[key]
    p = fixture((b - a) // 604800, venue)
    x = p.hourly.copy()
    x[:, :, :, :2] = np.arange(100, 100 + len(x))[:, None, None, None]
    save(root, key, replace(p, first=a, hourly=x), {"source": "f" * 64})


class NetworkTest(unittest.TestCase):
    def test_locked_stages_and_early_data(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            run = root / "run"
            sample(root, "development")
            with patch("research_network_study.grid", return_value=[spec()]):
                development(root, run)
                self.assertFalse((root / "validation.npz").exists())
                with self.assertRaises(FileExistsError):
                    development(root, run)
                sample(root, "validation")
                validate(root, run)
                self.assertEqual(frozen_choice(root, run), spec())
                self.assertFalse((root / "test.npz").exists())
                for file in ("train-results.json", "choice.json", "protocol.json", "validation.json"):
                    f = run / file
                    old = f.read_bytes()
                    f.write_text("{}", "utf8")
                    with self.assertRaises((ValueError, KeyError)):
                        frozen_choice(root, run)
                    f.write_bytes(old)
                for k in ("test", "replication", "earlier"):
                    sample(root, k)
                final_test(root, run)
                out = json.loads((run / "final.json").read_bytes())
                self.assertEqual(out["ledgers"]["base"]["summary"]["n"], 154)
                self.assertEqual(out["secondary"]["replication"]["summary"]["n"], 154)
                self.assertEqual(out["earlier"]["fee"]["summary"]["n"], 260)
                self.assertNotIn("full", out["earlier"])
                self.assertEqual(out["secondary"]["late"]["summary"]["n"], 154)
                self.assertEqual(out["ledgers"]["base"]["trades"][0]["entry"], DATA["test"][1] + 9 * 3600)
                self.assertTrue(out["secondary"]["price"]["summary"]["net"] > 0)
                self.assertEqual(out["oracle"]["test"]["complete"], 154)

    def test_future_network_data_cannot_influence_current_trade(self):
        from research_network_book import replay
        from research_network_data import features

        p = fixture()
        x = p.hourly.copy()
        x[:, :, :, :2] = np.arange(100, 100 + len(x))[:, None, None, None]
        p = replace(p, hourly=x)
        ext = p.external.copy()
        ext[WARM + 7 - 4 :] = 1.0
        q = replace(p, external=ext)
        ledgers = [replay(item, spec(), features(item, 4), "full", "base") for item in (p, q)]
        self.assertEqual(ledgers[0]["weeks"][0], ledgers[1]["weeks"][0])
        self.assertEqual(ledgers[0]["daily"][:7], ledgers[1]["daily"][:7])
        self.assertNotEqual(ledgers[0]["weeks"][-1], ledgers[1]["weeks"][-1])
