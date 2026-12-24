import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_research_forecast_model import NAMES, make_panel

from research_forecast_data import FIRST, VENUES
from research_forecast_study import (
    publish_predictions,
    read,
    reproducibility,
    score_run,
    verify,
)
from research_relay_study import digest


class EndToEnd(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.base = Path(d.name)
        self.out = self.base / "calc"
        panels = {}
        for v in VENUES:
            p = make_panel(weeks=313, venue=v)
            if v != "binance":
                p = p.section(FIRST, 102)
            f = self.base / (v + ".npz")
            np.savez_compressed(f, names=p.names, first=p.first, x=p.x)
            panels[v] = {"sha": digest(f)}
        self.man = self.base / "manifest.json"
        self.man.write_text(
            json.dumps({"panels": panels, "version": 1}), encoding="utf-8"
        )

    def test_offline_run_and_frozen_outputs(self):
        publish_predictions(self.base, self.out, 1)
        self.assertFalse((self.out / "result.json").exists())
        with gzip.open(self.out / "predictions.jsonl.gz", "rt", encoding="utf-8") as g:
            calls = [json.loads(line) for line in g]
        self.assertEqual(len(calls), 102 * len(NAMES) * 4 + len(NAMES))
        self.assertTrue(all("actual" not in r for r in calls))
        score_run(self.base, self.out)
        summary = read(self.out / "result.json")
        self.assertEqual(summary["primary"]["base"]["initial"], 1000.0)
        self.assertEqual(summary["primary"]["base"]["n"], 102)
        self.assertEqual(summary["quality"]["primary"]["rows"], 102 * len(NAMES) * 4)
        self.assertEqual(summary["single"]["base"]["n"], 103)
        self.assertEqual(verify(self.base, self.out)["predictions"], len(calls))
        self.assertEqual(reproducibility(self.base, self.out, 1)["matched"], len(calls))
        with self.assertRaises(FileExistsError):
            publish_predictions(self.base, self.out, 1)
        with self.assertRaises(FileExistsError):
            score_run(self.base, self.out)
        f = self.out / "outcomes.csv.gz"
        with f.open("ab") as h:
            h.write(b"x")
        with self.assertRaises(ValueError):
            verify(self.base, self.out)

    def test_modified_forecasts_and_data_rejected(self):
        publish_predictions(self.base, self.out, 1)
        f = self.out / "predictions.jsonl.gz"
        raw = f.read_bytes()
        f.write_bytes(raw[:-1])
        with self.assertRaises(ValueError):
            score_run(self.base, self.out)
        f.write_bytes(raw)
        self.man.write_text(self.man.read_text("utf-8") + " ", encoding="utf-8")
        with self.assertRaises(ValueError):
            score_run(self.base, self.out)
