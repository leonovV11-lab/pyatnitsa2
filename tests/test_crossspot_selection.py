import csv
import gzip
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import research_crossspot_selection as sel

START = 1727643600
BUY = 1 / (1.0015 * 1.002)
OUT = 0.9985 * 0.998
MODES = ("primary", "ungated")


def stamp(i):
    return START + i * 60


def table(path, fields, rows):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fields.split())
        writer.writeheader()
        writer.writerows(rows)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.multiple(sel, START=START, END=stamp(120), DAY=3600))
        self.forecasts = []
        self.outcomes = []
        self.trades = {m: [] for m in MODES}
        self.marks = {m: {} for m in MODES}

    def idea(
        self,
        asset,
        at=0,
        *,
        qty: float | None = None,
        end=4,
        score=0.01,
        taker=0.7,
        turnover: float = 250000,
        state: str | tuple[str, str] = "bought",
        status="time",
        sale=1.0,
        marks=None,
        count=50,
        days=25,
    ):
        accepted = count >= 30 and days >= 20 and score > 0
        key = {"asset": asset, "stamp": stamp(at)}
        self.forecasts.append(
            dict(
                **key,
                adjusted=score,
                taker=taker,
                turnover=turnover,
                count=count,
                days=days,
                accepted=accepted,
                reference=BUY,
            )
        )
        states = dict(zip(MODES, state if isinstance(state, tuple) else (state, state)))
        out: dict = dict(**key, status=status, **states)
        if status not in ("outside", "inactive", "boundary"):
            out.update(
                entry_at=stamp(at + 1),
                exit_at=stamp(end),
                raw_buy=BUY,
                raw_sell=sale / OUT,
            )
        self.outcomes.append(out)
        for mode in MODES:
            if states[mode] != "bought":
                continue
            assert qty is not None
            self.trades[mode].append(
                dict(
                    **key,
                    entry_at=stamp(at + 1),
                    exit_at=stamp(end),
                    exit=status,
                    quantity=qty,
                    buy_mid=BUY,
                    sell_mid=sale / OUT,
                    cost=qty,
                    pnl=qty * (sale - 1),
                )
            )
            self.marks[mode][stamp(at), asset] = np.array(
                marks if marks is not None else [1.0] * (end - at - 1)
            )

    def save(self):
        table(
            self.root / "forecasts.csv.gz",
            "asset stamp adjusted taker turnover count days accepted reference",
            self.forecasts,
        )
        table(
            self.root / "outcomes.csv.gz",
            "asset stamp status entry_at exit_at raw_buy raw_sell primary ungated",
            self.outcomes,
        )
        for name, trades in self.trades.items():
            d = self.root / name
            d.mkdir(exist_ok=True)
            table(
                d / "trades.csv",
                "asset stamp entry_at exit_at exit quantity buy_mid sell_mid cost pnl",
                trades,
            )
            cash = np.full(121, 1000.0)
            value = np.zeros_like(cash)
            active = np.zeros(121, dtype=np.int16)
            for trade in trades:
                i, j = [(trade[k] - START) // 60 for k in ("entry_at", "exit_at")]
                cash[i + 1 :] -= trade["cost"]
                cash[j + 1 :] += trade["cost"] + trade["pnl"]
                active[i + 1 : j + 1] += 1
                value[i + 1 : j + 1] += (
                    trade["quantity"] * self.marks[name][trade["stamp"], trade["asset"]]
                )
            nav = cash + value
            np.savez(d / "clock.npz", cash=cash, nav=nav, active=active)
            days = []
            for a in (0, 60):
                values = nav[a : a + 61]
                change = values[-1] - values[0]
                days.append(
                    {
                        "stamp": stamp(a),
                        "start_nav": values[0],
                        "end_nav": values[-1],
                        "pnl": change,
                        "return_pct": 100 * change / values[0],
                        "entries": sum(
                            stamp(a) <= tr["entry_at"] < stamp(a + 60) for tr in trades
                        ),
                        "open": active[a + 60],
                        "drawdown_pct": 100
                        * (values / np.maximum.accumulate(values) - 1).min(),
                        "hit": bool(values[-1] >= 1.05 * values[0]),
                    }
                )
            table(
                d / "days.csv",
                "stamp start_nav end_nav pnl return_pct entries open drawdown_pct hit",
                days,
            )

    def check(self):
        self.save()
        return sel.verify_selection(self.root, marks=self.marks)

    def test_priority_budget_and_gate(self):
        self.idea("A", score=0.01, state="budget")
        self.idea("B", score=0.02, taker=0.7, qty=100)
        self.idea("C", score=0.02, taker=0.8, qty=200)
        self.idea("C", at=1, state="held")
        self.idea(
            "D",
            at=5,
            end=9,
            score=-0.1,
            qty=20,
            turnover=20000,
            state=("no_edge", "bought"),
        )
        self.idea(
            "E", at=9, end=13, count=29, qty=200, state=("insufficient", "bought")
        )
        self.idea("F", at=14, status="outside", state="outside")
        self.idea("G", at=15, status="inactive", state="inactive")
        result = self.check()
        self.assertEqual(result["modes"]["primary"]["purchases"], 2)
        self.assertEqual(result["modes"]["ungated"]["purchases"], 4)
        self.assertEqual(result["modes"]["primary"]["reasons"]["held"], 1)
        self.assertEqual(result["modes"]["ungated"]["bounded_size_checks"], 0)

    def test_tie_must_use_name_not_favorable_outcome(self):
        self.idea("A", qty=100, sale=0.95)
        self.idea("B", qty=200)
        with self.assertRaises(ValueError):
            self.check()

    def test_sale_consumes_loss_budget_before_buys_and_day_resets(self):
        self.idea("A", qty=200, sale=0.95, end=3)
        self.idea("B", at=2, qty=100, end=5)
        self.idea("C", at=3, state="budget", end=6)
        self.idea("D", at=59, qty=198, end=65)
        self.assertEqual(self.check()["modes"]["primary"]["days"], 2)

    def test_marked_exposure_disambiguates_stress_cap(self):
        self.idea("A", qty=100, turnover=100000, marks=[1.1, 1, 1])
        self.idea("B", qty=100, turnover=100000, marks=[0.9, 1, 1])
        self.idea("C", at=1, qty=90, end=5)
        self.assertEqual(self.check()["modes"]["primary"]["bounded_size_checks"], 0)
        loose = sel.verify_selection(self.root)
        self.assertGreater(loose["modes"]["primary"]["bounded_size_checks"], 0)
        for m in MODES:
            self.marks[m][stamp(0), "A"][0] = 1
            self.marks[m][stamp(0), "B"][0] = 1
        with self.assertRaises(ValueError):
            sel.verify_selection(self.root, marks=self.marks)

    def test_legacy_and_strict_cutoff_apply_to_entry_time(self):
        self.idea("A", at=88, end=119, qty=200)
        self.save()
        with self.assertRaises(ValueError):
            sel.verify_selection(self.root)
        with redirect_stdout(StringIO()) as stream:
            self.assertEqual(sel.main([str(self.root), "--legacy-cutoff"]), 0)
        self.assertFalse(json.loads(stream.getvalue())["strict_boundary"])
        self.assertNotIn(str(self.root), stream.getvalue())

    def test_strict_boundary_precedes_rejection(self):
        self.idea("A", at=87, end=118, qty=200)
        self.idea("B", at=88, score=-1, state="boundary", status="boundary")
        self.assertEqual(self.check()["modes"]["primary"]["reasons"]["boundary"], 1)

    def test_liquidity_rounding(self):
        self.idea("A", qty=20, turnover=20000.000009)
        self.check()
        for m in MODES:
            self.trades[m][0].update(quantity=20.000000005, cost=20.000000005)
        with self.assertRaises(ValueError):
            self.check()

    def test_rejects_silent_budget_omission(self):
        self.idea("A", state="budget")
        with self.assertRaises(ValueError):
            self.check()

    def test_rejects_wrong_approval_and_trade_size(self):
        self.idea("A", qty=190)
        with self.assertRaises(ValueError):
            self.check()
        self.forecasts[0]["accepted"] = False
        with self.assertRaises(ValueError):
            self.check()

    def test_cash_nav_slots_and_days_checked_independently(self):
        self.idea("A", qty=200)
        self.save()
        d = self.root / "primary"
        for field in ("cash", "nav", "active"):
            with self.subTest(field=field), np.load(d / "clock.npz") as z:
                arrays = {k: z[k].copy() for k in z.files}
            arrays[field][2] += 1
            np.savez(d / "clock.npz", **arrays)
            with self.assertRaises(ValueError):
                sel.verify_selection(self.root, marks=self.marks)
            self.save()
        daily = (d / "days.csv").read_text(encoding="utf8")
        (d / "days.csv").write_text(
            daily.replace("1000.0", "1001.0", 1), encoding="utf8"
        )
        with self.assertRaises(ValueError):
            sel.verify_selection(self.root, marks=self.marks)

    def test_rejects_missing_marks_and_unpaired_outcomes(self):
        self.idea("A", qty=200)
        self.save()
        marks = {**self.marks, "primary": {}}
        with self.assertRaises(ValueError):
            sel.verify_selection(self.root, marks=marks)
        self.outcomes.clear()
        with self.assertRaises(ValueError):
            self.check()

    def test_partial_sale_and_final_writeoff(self):
        self.idea("A", qty=100, turnover=100000, end=2, sale=0.98, marks=[0.99])
        self.idea("B", qty=100, turnover=100000, end=4, marks=[1.1, 1, 1])
        # 13 USDT risk remaining, less 5% of the 110 USDT retained mark.
        self.idea("C", at=1, qty=150, end=5)
        self.idea(
            "D",
            at=61,
            end=120,
            qty=199.6,
            status="writeoff",
            sale=0,
            marks=[1.0] * 57 + [0.0],
        )
        report = self.check()["modes"]["primary"]
        self.assertAlmostEqual(report["ending_nav"], 798.4)
        self.assertLess(report["max_nav_error"], 1e-8)
        self.assertGreater(
            sel.verify_selection(self.root)["modes"]["primary"]["bounded_size_checks"],
            0,
        )

    def test_same_opening_price_is_used_for_new_position(self):
        self.idea("A", qty=25, turnover=25000)
        # The first entry has an immediate net liquidation value below its cost.
        self.idea("B", qty=199.96512217)
        self.check()
        for name in MODES:
            self.trades[name][1].update(quantity=200, cost=200)
        with self.assertRaisesRegex(ValueError, "outside caps"):
            self.check()

    def test_quote_minimum_before_fee(self):
        self.idea("A", qty=200)
        self.idea("B", qty=90, turnover=90000)
        self.idea("C", state="budget")
        self.assertEqual(self.check()["modes"]["primary"]["reasons"]["budget"], 1)

    def test_position_limit_at_high_equity(self):
        self.idea("A", qty=200, sale=2.5, end=2)
        for i in range(17):
            self.idea(
                f"B{i:02d}",
                at=59,
                end=65,
                turnover=20000,
                qty=20,
                state="budget" if i == 16 else "bought",
            )
        result = self.check()["modes"]["primary"]
        self.assertEqual(result["peak_positions"], 16)
        self.assertEqual(result["reasons"]["budget"], 1)

    def test_forecast_stream_and_trade_identity(self):
        self.idea("A", qty=200)
        self.save()
        journal = self.root / "primary" / "trades.csv"
        content = journal.read_text(encoding="utf8")
        journal.write_text(
            content.replace(str(START), str(START + 60)), encoding="utf8"
        )
        with self.assertRaisesRegex(ValueError, "timestamp"):
            sel.verify_selection(self.root, marks=self.marks)
        self.forecasts[0]["adjusted"] = ""
        with self.assertRaisesRegex(ValueError, "forecast inputs"):
            self.check()
        self.forecasts[0]["adjusted"] = 0.01
        self.idea("A", state="held")
        with self.assertRaisesRegex(ValueError, "unordered"):
            self.check()

    def test_empty_panel_has_valid_idle_days(self):
        result = self.check()
        self.assertEqual(result["ideas"], 0)
        self.assertEqual(result["modes"]["ungated"]["ending_nav"], 1000)

    def test_midnight_sale_uses_prior_close_for_new_day_allowance(self):
        self.idea("A", at=57, qty=200, end=60, sale=0.95, marks=[1.0, 0.95])
        # The opening NAV is 990. A loss of 10 on the opening sale leaves
        # (990 * 0.015 - 10) / 0.05 = 97 available to the next purchase.
        self.idea("B", at=59, qty=97, end=63)
        result = self.check()["modes"]["primary"]
        self.assertEqual(result["purchases"], 2)
        self.assertAlmostEqual(result["ending_nav"], 990)

    def test_cheap_token_uses_dollars_for_rounding_tolerance(self):
        self.idea("A", qty=20, turnover=20000)
        self.forecasts[0]["reference"] = BUY * 1e-8
        self.outcomes[0].update(raw_buy=BUY * 1e-8, raw_sell=1e-8 / OUT)
        for name in MODES:
            self.trades[name][0].update(
                quantity=2e9, buy_mid=BUY * 1e-8, sell_mid=1e-8 / OUT
            )
            self.marks[name][START, "A"] *= 1e-8
        self.assertEqual(self.check()["modes"]["ungated"]["exact_size_checks"], 1)
