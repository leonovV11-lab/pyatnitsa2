import csv
import gzip
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import research_launch_learn as learn
import research_launch_world as pw
from research_launch_model import identity, inputs, training
from research_launch_panel import (
    LENGTH,
    WEEK,
    build_week,
    safe_npz,
    save_week,
    weekfile,
)


def scenario(root, outlier=False):
    panel = root / "spot"
    ctx = root / "ctx"
    fit = root / "fit"
    ctx.mkdir()
    (ctx / "manifest.json").write_text('{"week_sha256":{}}', encoding="utf-8")
    digest = learn.context_hash(ctx)[0]
    x = np.empty((LENGTH, 6, 9))
    x[:] = [100, 100.2, 99.5, 100, 100, 10000, 100, 50, 5000]
    ids = np.arange(6)
    before = build_week(x, ids, len(ids))
    before["net"][:] = 0.02
    x[WEEK + 20 : WEEK + 30, 0, :4] = 105.0
    current = build_week(x, ids, len(ids))
    if outlier:
        current["net"][:] = -0.499
        current["early"][:] = False
    for w in (-5, -4, -3, -2, 0):
        rows = before if w < 0 else current
        save_week(panel, w, [f"T{i}USDT" for i in ids], ids, x, rows)
        obs = inputs(rows)
        data = {}
        for arm in learn.MODELS:
            data["market_" + arm] = np.tile([0.25, 0.4, 0.01], (42, 1))
            if arm == "no_news":
                data["market_" + arm][:, 2] = -0.01
            data["coin_" + "_".join(learn.asset_columns(arm))] = np.tile(
                [0.2, 0.5, 0.0], (len(obs["tick"]), 1)
            )
        safe_npz(
            fit / weekfile(w),
            week=w,
            keys=identity(obs),
            train=list(training(w)),
            protocol=learn.VERSION,
            context=digest,
            **data,
        )
    return panel, ctx, fit


class ContextReplay(unittest.TestCase):
    def test_all_controls_one_book_each_with_audited_wealth_and_masked_ends(self):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            panel, ctx, fit = scenario(p)
            out = p / "result"
            d = pw.study(panel, ctx, fit, out, 0, 1)
            self.assertEqual(set(d["accounts"]), {*learn.MODELS, "stress"})
            self.assertEqual(d["accounts"]["no_news"]["signals"], 0)
            self.assertEqual(d["accounts"]["no_news"]["final"], 1000)
            self.assertGreater(d["accounts"]["all"]["trades"], 0)
            self.assertGreater(
                d["accounts"]["all"]["final"], d["accounts"]["stress"]["final"]
            )
            self.assertEqual(d["checks"]["all"]["marks"], 2017)
            with gzip.open(out / "forecasts.csv.gz", "rt", encoding="utf8") as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), d["coverage"]["scored"])
            self.assertTrue(
                all(row["net"] == "" for row in rows if row["scored"] == "0")
            )
            self.assertEqual(
                sum(int(r["signal"]) for r in rows), d["accounts"]["all"]["signals"]
            )
            self.assertAlmostEqual(float(rows[0]["market"]), 0.01)
            self.assertAlmostEqual(float(rows[0]["relative"]), 0.0)
            self.assertIn("all_minus_tape", d["paired"])
            self.assertEqual(
                json.loads((out / "summary.json").read_bytes())["accounts"],
                d["accounts"],
            )

    def test_current_outcome_never_enters_forecast(self):
        with TemporaryDirectory() as d:
            paths = []
            for j in (0, 1):
                root = Path(d) / str(j)
                root.mkdir()
                panel, ctx, fit = scenario(root, bool(j))
                obs, pred = pw.predictions(
                    panel, fit, learn.context_hash(ctx)[0], 0, {}
                )
                self.assertNotIn("net", obs)
                paths.append(pred)
            for a in learn.MODELS:
                for k in paths[0][a]:
                    np.testing.assert_equal(paths[0][a][k], paths[1][a][k])

    def test_rejects_changed_context_or_training_schedule(self):
        with TemporaryDirectory() as d:
            panel, ctx, fit = scenario(Path(d))
            self.assertRaises(ValueError, pw.predictions, panel, fit, "other", 0, {})
            digest = learn.context_hash(ctx)[0]
            npz = fit / weekfile(0)
            with np.load(npz) as file:
                values = dict(file)
            values["train"] = [-1]
            safe_npz(npz, **values)
            self.assertRaises(ValueError, pw.predictions, panel, fit, digest, 0, {})
