import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from pressure_policy import DAY, MSK, WEEK
from research_pressure_book import Mode, replay
from research_pressure_data import DATA_START, Market
from research_pressure_study import store_book
from research_pressure_verify import verify_clock

T = DATA_START + DAY - MSK
E = T + WEEK


class LedgerChecks(unittest.TestCase):
    def test_recompute_equity_from_immutable_fills_and_reject_tampering(self):
        frame = pd.DataFrame(
            [
                {
                    "stamp": T,
                    "asset": "BTC",
                    "pressure": 1.0,
                    "distance": 0.02,
                    "reference": 100.0,
                    "turnover": 1e6,
                    "group": 0,
                    "eligible": True,
                    "admitted": True,
                    "event_risk": False,
                    "adjusted": 0.01,
                }
            ]
        )
        a = np.repeat(
            [[100.0, 100.0, 100.0, 100.0, 1e6, 1e8]], (E - DATA_START) // 60, axis=0
        )
        a[(T - DATA_START) // 60 + 2, 1] = 103.5
        markets = {"BTC": Market(a, np.empty(0), np.empty(0))}
        book = replay(frame, markets, Mode("primary"), start=T, end=E)
        with TemporaryDirectory() as root:
            p = Path(root)
            store_book(p, book)
            checks = verify_clock(p, markets, book.mode.costs, T, E)
            self.assertLess(checks["max_nav_error"], 1e-9)
            self.assertEqual(checks["fills"], 3)
            f = pd.read_csv(p / "fills.csv")
            f.loc[0, "quantity"] *= 10
            f.to_csv(p / "fills.csv", index=False)
            self.assertRaises(
                ValueError, verify_clock, p, markets, book.mode.costs, T, E
            )
