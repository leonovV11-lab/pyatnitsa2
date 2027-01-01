"""End-to-end V35 ledger, no network, with an artificial alert."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research_launch_day_source import origin
from research_launch_day_study import file_hash
from research_launch_lag_study import LAG, outcomes, simulate

START = origin("2024-09-10")
NAMES = ("AA-USDT", "BTC-USDT")


def synthetic(start, x, engine):
    for j in range(288):
        tick = start + j
        n = int(j == 0)
        rows = (
            [
                {
                    "tick": tick,
                    "kind": "lag",
                    "rank": 1,
                    "symbol": "AA-USDT",
                    "reference": 1.0,
                    "hour": 1_200_000.0,
                    "quartile": 12_000.0,
                    "beta": 1.0,
                    "btc": 0.02,
                    "move": 0.005,
                    "fast": 0.001,
                    "noise": 0.001,
                    "gap": 0.015,
                    "score": 0.008,
                }
            ]
            if n
            else []
        )
        yield (
            {
                "tick": tick,
                "liquid": 1,
                "btc_ok": 1,
                "wide": 1,
                "lag": n,
                "leader": 0,
                "simple": 0,
                "universe": "01",
            },
            rows,
        )


def bars():
    x = np.ones((864, 2, 6))
    x[:, :, 4:] = 100_000.0
    x[299:310, 0, :4] = 1.01
    x[299:310, 0, 5] = 101000.0
    return x


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TestAccounts(unittest.TestCase):
    def test_terms(self):
        c = LAG["lag"]
        self.assertEqual(
            (c.fee, c.impact, c.cap, c.guard), (0.002, 0.0015, 0.01, 0.005)
        )
        self.assertEqual(
            (c.lag, c.lifetime, c.impulse, c.slots, c.weight), (1, 12, False, 4, 0.25)
        )
        self.assertEqual(LAG["rolling"], c)
        self.assertEqual(LAG["zero"].fee + LAG["zero"].impact, 0)
        self.assertEqual(LAG["late"].lag, 2)
        self.assertEqual((LAG["stress"].fee, LAG["stress"].impact), (0.003, 0.003))

    def test_label_due_or_missing(self):
        x = bars()
        _, r = next(synthetic(START, x, None))

        def get():
            return outcomes(r, START, x[:576], {"AA-USDT": 0})[0]

        self.assertAlmostEqual(get()["change"], 0.01)
        self.assertEqual(get()["due"], START + 12)
        x[300, 0, :4] = 44
        self.assertEqual(get()["close"], 1.01)
        x[299, 0, 4:] = 0
        self.assertIsNone(get()["close"])
        self.assertIsNone(get()["change"])

    @patch("research_launch_lag_study.scan", synthetic)
    def test_cash_and_event_clock(self):
        x = bars()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "one"
            s = simulate(
                out,
                "earlier",
                NAMES,
                START,
                START + 576,
                [(START, x[:576]), (START + 288, x[288:])],
                {"extra": "b" * 64},
            )
            self.assertEqual(
                s["quality"]["decisions"], {"lag": 2, "simple": 0, "leader": 0}
            )
            self.assertEqual(len(read(out / "cuts.csv")), 576)
            self.assertEqual(len(read(out / "outcomes.csv")), 2)
            accounts = s["accounts"]
            self.assertEqual(accounts["leader"]["flat"], 2)
            self.assertEqual(accounts["lag"]["bought"], 2)
            self.assertLess(accounts["stress"]["net"], accounts["lag"]["net"])
            self.assertLess(accounts["lag"]["net"], accounts["zero"]["net"])
            self.assertEqual(accounts["lag"]["hit"], 0)
            a = next(r for r in read(out / "orders.csv") if r["policy"] == "lag")
            self.assertEqual(float(a["reserve"]), 120)
            deal = next(r for r in read(out / "deals.csv") if r["policy"] == "lag")
            self.assertEqual(
                [int(deal[k]) - START for k in ("entry", "trigger", "end")], [2, 12, 14]
            )
            with np.load(out / "equity.npz", allow_pickle=False) as g:
                self.assertEqual(g["lag"].shape, (2, 289))
                self.assertEqual(g["lag"][1, 0], 1000.0)
                self.assertGreater(g["rolling"][1, 0], 1000.0)
                self.assertEqual(g["rolling"][0, 288], g["rolling"][1, 0])
            self.assertEqual(s["sha256"]["days.csv"], file_hash(out / "days.csv"))
            with self.assertRaises(ValueError):
                simulate(out, "earlier", NAMES, START, START + 288, [], {})

    def test_full_no_data_and_holes(self):
        x = np.full((576, 2, 6), np.nan)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            s = simulate(
                out / "empty", "earlier", NAMES, START, START + 288, [(START, x)], {}
            )
            self.assertEqual(s["accounts"]["lag"]["failed"], 1)
            self.assertEqual(read(out / "empty" / "decisions.csv"), [])
            for bad in ([], [(START + 288, x)], [(START, x[1:])]):
                with self.subTest(items=len(bad)), self.assertRaises(ValueError):
                    simulate(
                        out / str(len(list(out.iterdir()))),
                        "earlier",
                        NAMES,
                        START,
                        START + 288,
                        bad,
                        {},
                    )

    def test_overlap_verified(self):
        x = bars()
        y = x[288:].copy()
        y[0, 0, 3] = 2.0
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            simulate(
                Path(folder) / "bad",
                "earlier",
                NAMES,
                START,
                START + 576,
                [(START, x[:576]), (START + 288, y)],
                {},
            )
