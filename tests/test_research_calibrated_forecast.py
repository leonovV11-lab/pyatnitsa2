import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from research_calibrated_forecast import STUDIES, calibrate, decide, learn, setup, tag
from research_calibrated_model import Datum, History, profile
from research_forecast_data import FIRST, WARM, WEEK, Panel
from research_forecast_parallel import select


def opportunity(v, s, rank, edge=True, group="original") -> dict:
    return {
        "stamp": FIRST,
        "asof": FIRST - 1,
        "venue": v,
        "symbol": s,
        "rank": rank,
        "eligible": True,
        "group": group,
        "v2": {
            "eligible": edge,
            "rank": rank,
            "reason": "candidate" if edge else "edge",
        },
    }


class SelectionTest(unittest.TestCase):
    def test_old_book_identical_unique_symbols_and_capacity(self):
        cfg = STUDIES["original"]
        rows: list[dict] = [
            opportunity(v, s, j)
            for v in cfg.venues
            for j, s in enumerate("ABCDEFGHIJKLM")
        ]
        picks = decide(rows, cfg, "v1")
        self.assertEqual(picks, select(rows, cfg.venues, 2))
        self.assertEqual(len(picks), 8)
        self.assertEqual(len({s for v, s in picks}), 8)
        self.assertEqual(picks, decide(rows[::-1], cfg, "v1"))
        tag(rows)
        self.assertEqual(sum(r["legacy_top"] for r in rows), 8)
        with self.assertRaises(ValueError):
            decide(rows + rows[:1], cfg, "v2")

    def test_global_cap_and_unpriced_edge_control(self):
        c = STUDIES["all"]
        rows: list[dict] = [
            opportunity(v, v + str(k), 1.0 if k == 1 else -1.0, k == 1)
            for v in c.venues
            for k in (1, 2)
        ]
        self.assertEqual(len(decide(rows, c, "v2")), 5)
        self.assertEqual(len(decide(rows, c, "ungated")), 8)
        self.assertFalse(decide(rows, STUDIES["transfer"], "v1"))
        rows[2]["group"] = "transfer"
        self.assertEqual(len(decide(rows, STUDIES["fresh"], "v2")), 1)
        with self.assertRaises(ValueError):
            decide(rows, c, "unknown")

    def test_embargo_and_held_out_coins_enforced_at_label_read(self):
        names = ("ABC", "BTC", "ETH", "NEW")
        x = np.full((WARM + 21, len(names), 9), np.nan)
        x[WARM, :, 1] = 100
        x[WARM + 6, :, 0] = 104
        p = Panel("binance", FIRST, names, x)
        rows: list[dict] = [
            dict(
                opportunity("binance", s, 1),
                volume28=4e6,
                volume=1e6,
                p_net=0.4,
                p_up=0.49,
                volatility=0.1,
                momentum7=-0.1,
                turnover_change=0.2,
                btc28_factor=0.3,
                breadth=0.4,
            )
            for s in names
        ]
        h = History()
        with self.assertRaises(ValueError):
            learn(h, p, rows, FIRST + WEEK, {"NEW"})
        learn(h, p, rows, FIRST + 2 * WEEK, {"NEW"})
        self.assertEqual([r.name for r in h.weeks[0][1]], ["ABC", "BTC", "ETH"])
        with self.assertRaises(ValueError):
            learn(History(), p, rows[1:], FIRST + 2 * WEEK, {"NEW"})

    def test_parallel_recalibration_and_input_order_are_invariant(self):
        rows: list[dict] = [
            dict(
                opportunity("binance", s, 1),
                volume28=4e6,
                volume=1e6,
                p_net=0.4,
                p_up=0.49,
                volatility=0.1,
                momentum7=-0.1,
                turnover_change=0.2,
                btc28_factor=0.3,
                breadth=0.4,
            )
            for s in ("A", "B", "C")
        ]
        h = History()
        for i in range(53, 1, -1):
            t = FIRST - i * WEEK
            h.add(
                t,
                [
                    Datum(
                        t,
                        profile(row),
                        row["symbol"],
                        0.02 * j - 0.01,
                        0.02 * j - 0.017,
                    )
                    for j, row in enumerate(rows)
                ],
            )
        first = calibrate(h, FIRST, rows, None)
        with ThreadPoolExecutor(max_workers=3) as ex:
            second = calibrate(h, FIRST, rows[::-1], ex)
        self.assertEqual(first, second[::-1])
        self.assertLess(first[0]["p_net"], first[2]["p_net"])

    def test_dated_model_has_no_post_cutoff_access(self):
        from research_forecast_data import training_bounds

        t = training_bounds(FIRST)[0]
        shape = (WARM + 210 * 7, 2, 9)
        x = np.full(shape, np.nan)
        x[:, :, :8] = [10.0, 10.0, 10.0, 11.0, 9.0, 10.0, 1e7, 10.0]
        p = Panel("binance", t, ("BTC", "ETH"), x)
        ref = setup(p, FIRST)
        future = np.full((7, 2, 9), np.nan)
        future[:, :, :8] = [200.0, 200.0, 200.0, 201.0, 190.0, 200.0, 1e7, 200.0]
        q = Panel("binance", t, p.names, np.concatenate((x, future)))
        self.assertEqual(ref.digest(), setup(q, FIRST).digest())
