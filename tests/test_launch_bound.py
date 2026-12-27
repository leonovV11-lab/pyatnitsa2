import csv
import gzip
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import research_launch_bound as b
from research_launch_panel import WEEK, monday, stamp


class ReportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.dest = self.root / "admission_bound.csv"
        self.data = {
            "names": np.array(["AAAUSDT", "BBBUSDT"]),
            "tick": np.array([0, 0, WEEK - 48]),
            "asset": np.array([0, 1, 0]),
            "eligible": np.ones(3, bool),
            "entry": np.array([1, -1, 1]),
            "exit": np.array([5, -1, 48]),
            "in_price": np.array([100.0, 0.0, 100.0]),
            "out_price": np.array([101.0, 0.0, 110.0]),
        }
        self.marks = {"ids": np.arange(2), "marks": np.full((WEEK, 2), 100.0)}
        self.enterContext(patch.object(b, "load_week", return_value=self.data))
        self.enterContext(patch.object(b, "mark_data", return_value=self.marks))

    def example(self, case):
        weeks = [
            {"policy": case, "week": monday(w), "begin": 1000, "end": 1000, "return": 0}
            for w in range(2)
        ]
        summary = {
            "first": 0,
            "stop": 2,
            "accounts": {case: {"weeks": 2}},
            "coverage": {"approved": 5, "forecasts": 6, "scored": 5},
            "warnings": {"leader": {"candidates": 3}},
        }
        decisions = []
        for w in range(2):
            for i in range(3):
                t, asset = int(self.data["tick"][i]), int(self.data["asset"][i])
                label, symbol = stamp(w, t), str(self.data["names"][asset])
                path = {
                    k: self.data[k][i]
                    for k in ("entry", "exit", "in_price", "out_price")
                }
                if case == "leader":
                    if (w, i) in ((0, 0), (0, 2), (1, 1)):
                        decisions.append(
                            dict(
                                policy=case,
                                time=label,
                                symbol=symbol,
                                tick=t,
                                asset=asset,
                                **path,
                            )
                        )
                else:
                    scored = int((w, i) != (1, 2))
                    decisions.append(
                        dict(
                            time_msk=label,
                            asset=symbol,
                            approved=1,
                            scored=scored,
                            **(path if scored else {k: "" for k in path}),
                        )
                    )
        return summary, weeks, decisions

    def invoke(self, case, summary, weeks, decisions):
        (self.root / "summary.json").write_text(json.dumps(summary), encoding="utf8")
        b.table(self.root / "weeks.csv", weeks)
        if case == "leader":
            b.table(self.root / "decisions.csv", decisions)
        else:
            with gzip.open(
                self.root / "forecasts.csv.gz", "wt", encoding="utf8", newline=""
            ) as f:
                writer = csv.DictWriter(f, fieldnames=list(decisions[0]))
                writer.writeheader()
                writer.writerows(decisions)
        return b.run(self.root, self.root, case)

    def reject(self, case, *data):
        before = self.dest.read_bytes() if self.dest.exists() else None
        with self.assertRaises(ValueError):
            self.invoke(case, *data)
        self.assertEqual(self.dest.read_bytes() if self.dest.exists() else None, before)

    def test_integral_report_and_sale_on_week_boundary(self):
        for case in ("leader", "all", "full"):
            result = self.invoke(case, *self.example(case))
            self.assertEqual(result["weeks"], 2)
            with self.dest.open(encoding="utf8") as f:
                first, second = csv.DictReader(f)
            self.assertEqual(first["admitted"], "2" if case == "leader" else "3")
            self.assertEqual(first["fillable"], "2")
            self.assertEqual(second["carry_options"], "1")
            self.assertEqual(second["admitted"], "1" if case == "leader" else "2")
            self.assertGreaterEqual(float(second["upper"]), 0.099999)

    def test_weeks_must_exactly_partition_the_report_interval(self):
        summary, weeks, decisions = self.example("full")
        for bad in (
            weeks[::-1],
            weeks[:1] * 2,
            [weeks[0], weeks[1] | {"week": monday(2)}],
            [weeks[0] | {"week": monday(-1)}, weeks[1]],
            [weeks[0], weeks[1] | {"return": "nan"}],
            [weeks[0], weeks[1] | {"begin": 980, "end": 980}],
            [weeks[0], weeks[1] | {"end": 900}],
        ):
            with self.subTest(bad=bad):
                self.reject("full", summary, bad, decisions)
        for change in (
            {"first": False},
            {"first": -1},
            {"stop": 3},
            {"stop": 2.0},
            {"first": 2},
            {"from_msk": monday(1)},
            {"until_msk": monday(1)},
        ):
            with self.subTest(change=change):
                self.reject("full", summary | change, weeks, decisions)

    def test_leader_counts_identity_calendar_and_single_choice(self):
        summary, weeks, ds = self.example("leader")
        for bad in (
            ds[:-1],
            [ds[0], ds[0], ds[2]],
            ds[::-1],
            [ds[0], ds[2] | {"time": ds[0]["time"]}, ds[2]],
            [ds[0] | {"time": stamp(-1, 0)}, *ds[1:]],
            [*ds[:2], ds[2] | {"time": stamp(2, 0)}],
            [*ds[:2], ds[1] | {"time": stamp(1, WEEK - 48)}],
            [ds[0] | {"symbol": "XXXUSDT"}, *ds[1:]],
            [ds[0] | {"asset": 1}, *ds[1:]],
            [ds[0] | {"tick": 48}, *ds[1:]],
        ):
            with self.subTest(bad=bad):
                self.reject("leader", summary, weeks, bad)
        summary["warnings"]["leader"]["candidates"] = 4
        self.reject("leader", summary, weeks, ds)
        del summary["warnings"]["leader"]
        self.reject("leader", summary, weeks, ds)

    def test_forecast_stream_must_cover_panel_once_and_in_order(self):
        summary, weeks, ds = self.example("all")
        for bad in (ds[:-1], [ds[1], ds[0], *ds[2:]], [ds[0], ds[0], *ds[2:]]):
            self.reject("all", summary, weeks, bad)
        for position, change in (
            (0, {"time_msk": stamp(-1, 0)}),
            (0, {"time_msk": stamp(0, 1)}),
            (0, {"time_msk": stamp(2, 0)}),
            (0, {"asset": "XXXUSDT"}),
            (0, {"entry": 0}),
            (0, {"exit": 3}),
            (0, {"out_price": 102.0}),
            (0, {"in_price": 12.0}),
            (1, {"entry": -2}),
            (1, {"exit": 5}),
            (-1, {"scored": 2}),
            (-1, {"approved": 7}),
            (-1, {"entry": 1}),
        ):
            bad = deepcopy(ds)
            bad[position].update(change)
            with self.subTest(change=change):
                self.reject("all", summary, weeks, bad)
        for field in ("forecasts", "scored", "approved"):
            bad_summary = deepcopy(summary)
            bad_summary["coverage"][field] += 1
            self.reject("all", bad_summary, weeks, ds)

    def test_unfillable_or_out_of_range_tries_do_not_disappear_silently(self):
        summary, weeks, ds = self.example("leader")
        for change in (
            {"entry": 0},
            {"entry": 2},
            {"exit": 2 * WEEK},
            {"exit": 1},
            {"exit": 873},
            {"exit": 872},
            {"exit": 8, "out_price": 0},
            {"in_price": 0},
            {"out_price": "nan"},
        ):
            with self.subTest(change=change):
                self.reject("leader", summary, weeks, [ds[0] | change, *ds[1:]])

    def test_liquidation_limits_and_six_failed_openings(self):
        summary, weeks, ds = self.example("leader")
        for exit_at, price in ((3, 101), (871, 101), (9, 0), (872, 0)):
            first = ds[0] | {"exit": exit_at, "out_price": price}
            self.invoke("leader", summary, weeks, [first, *ds[1:]])

    def test_duplicate_mark_identifier_or_nonfinite_bound(self):
        args = self.example("full")
        with patch.dict(self.marks, ids=np.array([0, 0])):
            self.reject("full", *args)
        with patch.object(b, "caps", return_value=np.array([np.inf])):
            self.reject("full", *args)


class OptimisticTest(unittest.TestCase):
    def test_no_signal_or_all_losses(self):
        np.testing.assert_equal(b.caps(3, []), np.ones(3))
        np.testing.assert_equal(b.caps(3, [(0, np.array([1.0, 0.9, 0.6]))]), np.ones(3))

    def test_limit_two_at_one_instant_and_reinvestment(self):
        start = [(0, np.array([1.0, 1 + r, 1 + r])) for r in (0.10, 0.02, 0.05, 0.03)]
        start.extend([(1, np.array([1.0, 1.0, 1.10]))])
        np.testing.assert_allclose(b.caps(3, start), [1.0, 1.015, 1.02515])

    def test_carry_is_counted_only_relative_to_week_start(self):
        moves = [(-1, np.array([1.2, 1.26, 1.26])), (-1, np.array([1.4, 0.8, 0.7]))]
        np.testing.assert_allclose(b.caps(3, moves), [1.0, 1.05, 1.05])
        with self.assertRaises(ValueError):
            b.caps(3, [(-1, np.array([0.0, 0.1, 0.2]))])

    def test_exit_is_available_only_after_decision_at_same_open(self):
        qty = b.Trade("BTCUSDT", 0, 1, 4, 100.0, 120.0)

        def price(asset, k):
            return {1: 102.0, 2: 110.0, 3: np.nan}[k]

        ratio = b.multiples(qty, np.arange(6), price)
        conversion = ((1 - 0.002) * (1 - 0.0015)) / ((1 + 0.002) * (1 + 0.0015))
        np.testing.assert_allclose(
            ratio,
            [
                1,
                1,
                1.02 * conversion,
                1.10 * conversion,
                1.10 * conversion,
                1.20 * conversion,
            ],
        )
        np.testing.assert_allclose(
            b.multiples(qty, np.arange(6), lambda s, t: np.nan),
            [1, 1, conversion, conversion, conversion, 1.2 * conversion],
        )

    def test_bruteforce_all_feasible_subsets_below_relaxed_upper_bound(self):
        from itertools import combinations, product

        rng = np.random.default_rng(227)
        trades = []
        for j in range(4):
            for _ in range(3):
                profile = np.r_[np.ones(j + 1), rng.uniform(0.5, 1.4, 4 - j)]
                trades.append((j, profile))
        caps = b.caps(5, trades)
        choices = [(), (0,), (1,), (2,), *combinations(range(3), 2)]
        for sequence in product(choices, repeat=4):
            values = np.ones(5)
            for k, chosen in enumerate(sequence):
                for n in chosen:
                    values += 0.1 * values[k] * (trades[3 * k + n][1] - 1)
            self.assertTrue(np.all(values <= caps + 1e-12))
