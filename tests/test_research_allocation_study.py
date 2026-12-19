import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_allocation_data import BLOCK, DATA, WARM, WEEK, Panel, Rule, grid, save
from research_allocation_study import (
    development,
    final_test,
    short_list,
    signature,
    validate,
)


def mock_panel(venue, first, steps):
    m = 2 if first == DATA["earlier"][1] else 3
    x = np.full((steps + WARM, m, 10), 100.0)
    x[:, :, 9] = 0
    x[:, :, 8] = 5.0e5
    x[WARM - 1 : WARM + 8, :, :8] = 110
    x[WARM + 8 : WARM + 12, :, :8] = 125
    x[WARM + 12 : WARM + 16, :, :8] = 90
    f = np.full((len(x) // 4, 2), 0.0001)
    f[:, 1] = 1.0e7
    return Panel(venue, first, x, f)


class Workflow(unittest.TestCase):
    def test_hash_distinguishes_partial_sales(self):
        def fixture(n):
            return {
                k: {
                    "trades": [
                        {
                            "symbol": "BTC",
                            "entry": 1,
                            "fills": [
                                {"time": 2, "qty": n, "price": 89, "reason": "trim"}
                            ],
                        }
                    ]
                }
                for k in ("base", "stress")
            }

        self.assertNotEqual(signature(fixture(1)), signature(fixture(2)))
        self.assertEqual(signature(fixture(1)), signature(fixture(1)))
        with self.assertRaises(ValueError):
            short_list([])

    def test_full_path_on_artificial_history_and_fail_closed_edits(self):
        tiny = {k: (v[0], v[1], v[1] + WEEK * BLOCK * 3) for k, v in DATA.items()}
        rules = [
            Rule(50, "trend", "none", 3, v) for v in ("trim", "close", "share", "hold")
        ]
        rules.append(next(grid()))
        rules[-1] = Rule(100, "dip", "none", 3, "hold")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(DATA, tiny),
            patch("research_allocation_study.grid", side_effect=lambda: iter(rules)),
        ):
            base = Path(tmp)
            out = base / "official"
            for key, (market, t0, t1) in tiny.items():
                save(base, key, mock_panel(market, t0, (t1 - t0) // BLOCK), {})
            development(base, out)
            with self.assertRaises(FileExistsError):
                development(base, out)
            f = out / "train-results.json"
            raw = f.read_bytes()
            f.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                validate(base, out)
            f.write_bytes(raw)
            validate(base, out)
            g = out / "choice.json"
            original = g.read_bytes()
            altered = json.loads(original)
            altered["index"] = 999
            g.write_text(json.dumps(altered), "utf8")
            with self.assertRaises(ValueError):
                final_test(base, out)
            g.write_bytes(original)
            final_test(base, out)
            answer = json.loads((out / "final.json").read_bytes())
            self.assertEqual(answer["bundle"], json.loads(original)["bundle"])
            self.assertEqual(answer["ledgers"]["base"]["summary"]["n"], 3)
            self.assertEqual(set(answer["oracle"]), {"test", "replication", "earlier"})
            self.assertIn("weekly_stress", answer["secondary"])
