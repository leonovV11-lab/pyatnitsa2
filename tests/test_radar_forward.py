import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from research_crossspot_data import _name
from research_crossspot_signals import DAY, END, START, WEEK, Forecast
from research_radar_book import simulate
from research_radar_data import BINANCE_END, WARMUP
from research_radar_events import SELL, Observation, Outcome, execution, screen, train
from research_radar_study import paired, study


def bars(n=65):
    return np.tile([100.0, 100.0, 100.0, 100.0, 50.0, 5000.0], (n, 1))


def observation(symbol, t=START, move=0.01, sell=103.0):
    trade = Outcome("sold", t + 60, t + 360, 100.0, sell, (100 * SELL,) * 5)
    f = Forecast(100, 25, 0.6, 0.6, 0.01, 0.001, 0.009, -0.01, 0.01, 0.02)
    return Observation(
        symbol,
        t,
        100.0,
        150000.0,
        move,
        True,
        False,
        True,
        trade,
        trade,
        trade,
        0,
        0.4,
        f,
    )


class ToyPanel:
    start = START
    end = START + WEEK
    venue = "local"

    def __init__(self):
        self.names: tuple[str, ...] = ("BUSDT", "AUSDT", "XUSDT")
        self.evidence = {}

    def load(self, s):
        n = (WARMUP + WEEK) // 60
        x = bars(n)
        if s != "XUSDT":
            for k in range(60, n - 20, 1440):
                x[k : k + 7, :4] = 101.0
                # Executable opening spike, not a second close-to-close crossing.
                x[k + 7, :4] = (103.0, 103.0, 101.0, 101.0)
        return x


class RadarForwardTests(TestCase):
    def test_frozen_boundaries_and_new_month(self):
        self.assertEqual(BINANCE_END, END + 5 * WEEK)
        self.assertEqual(
            _name("BTCUSDT", "2024-12", december=True), "BTCUSDT-1m-2024-12.zip"
        )
        for month, extra in (("2024-12", False), ("2024-11", True), ("2025-01", True)):
            with self.assertRaises(ValueError):
                _name("BTCUSDT", month, december=extra)
        with self.assertRaises(ValueError):
            _name("../BTCUSDT", "2024-12", december=True)

    def test_crossing_uses_only_closed_bars(self):
        x = bars()
        x[16:, :4] = 101.0
        x[18:, :4] = 98.0
        c, rows = screen("BTCUSDT", x, START)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].stamp, START + 17 * 60)
        self.assertEqual(rows[0].actual.state, "outside")
        self.assertEqual(rows[0].prompt.state, "sold")
        y = x.copy()
        y[18:, :4] = 101.0
        _, after = screen("BTCUSDT", y, START)
        self.assertEqual(rows[0].move, after[0].move)
        self.assertEqual(rows[0].turnover, 75000.0)
        self.assertEqual(after[0].actual.exit, START + 23 * 60)
        self.assertEqual(c[1][16], True)

    def test_no_late_baseline_and_no_carried_gaps(self):
        x = bars()
        x[16:, :4] = 100.7
        self.assertEqual(screen("Y", x, START)[1], [])
        x[16, :4] = 102.0
        x[13, 5] = 0
        self.assertFalse(screen("Y", x, START)[0][1][16])
        x[10] = np.nan
        x[16, 5] = 1e9
        self.assertFalse(screen("Y", x, START)[0][1][16])

    def test_recrossing_cooldown_and_exact_expiry(self):
        x = bars()
        x[[16, 19, 22], :4] = 102.0
        _, rows = screen("X", x, START)
        self.assertEqual([v.stamp for v in rows], [START + 17 * 60, START + 23 * 60])

    def test_price_gaps_delays_and_no_fictitious_exit(self):
        x = bars()
        x[22, 4:] = 0
        self.assertEqual(execution(x, 15, 1, START).exit, START + 23 * 60)
        x[20] = np.nan
        self.assertEqual(execution(x, 15, 1, START).net, -1.0)
        self.assertEqual(execution(x, 54, 1, START).state, "boundary")
        self.assertEqual(execution(x, 53, 1, START).state, "sold")
        x[17, 4] = 0
        self.assertEqual(execution(x, 15, 1, START).state, "inactive")

    def test_paired_subset_has_identical_members_and_separate_frictions(self):
        a = observation("A", sell=100.5)
        b = replace(observation("B"), slow=Outcome("outside"))
        stats = paired([a, b])
        self.assertEqual(stats["common"], 1)
        self.assertEqual(stats["all_base_costs"]["base"]["n"], 2)
        self.assertEqual(stats["costs"]["base"]["positive"], 0)
        self.assertEqual(stats["costs"]["no_cost"]["positive"], 1)
        self.assertEqual(stats["delays"]["actual"], stats["costs"]["base"])
        self.assertIsNone(paired([])["net"])

    def test_maturity_across_midnight(self):
        before = observation("A", START - 360)
        known = observation("B", START - 480)
        obs = [before, known, observation("X"), observation("Y", START + DAY)]
        rows, _ = train(obs, START, START + WEEK)
        self.assertEqual([r.forecast.count for r in rows], [1, 3])
        self.assertFalse(rows[0].forecast.accepted)
        self.assertEqual(rows[0].forecast.p_win, 1.0)

    def test_frozen_order_no_reuse_after_failed_entry(self):
        rows = [observation(c) for c in "ABCDEFGHI"]
        rows[0] = replace(rows[0], actual=Outcome("outside"))
        result = simulate(rows, START, START + WEEK, gate=True)
        self.assertEqual(result.states, ["outside"] + ["bought"] * 4 + ["budget"] * 4)
        self.assertAlmostEqual(
            result.summary["peak_common_shock_at_entry_pct"], 1.2, places=6
        )
        self.assertEqual(len(result.trades), 4)
        self.assertGreaterEqual(result.cash.min(), 0.0)

    def test_position_not_reused_in_exit_minute(self):
        rows = [
            observation("A"),
            observation("A", START + 300),
            observation("A", START + 360),
        ]
        result = simulate(rows, START, START + WEEK, gate=True)
        self.assertEqual(result.states, ["bought", "held", "bought"])
        self.assertAlmostEqual(
            result.nav[-1] - 1000, sum(t["pnl"] for t in result.trades)
        )

    def test_cash_if_insufficient_and_invalid_clock(self):
        a = replace(observation("A"), forecast=Forecast(5, 3))
        book = simulate([a], START, START + WEEK, gate=True)
        self.assertEqual(book.summary["end"], 1000)
        self.assertEqual(book.summary["target_weeks"], 0)
        self.assertEqual(book.summary["weeks_without_entries"], 1)
        with self.assertRaises(ValueError):
            simulate([a, a], START, START + WEEK, gate=False)
        with self.assertRaises(ValueError):
            simulate([a], START, START + DAY, gate=False)

    def test_complete_path_permutation_and_recorded_coverage(self):
        with TemporaryDirectory() as temp:
            panel = ToyPanel()
            root = Path(temp)
            evidence = study(panel, root / "a")
            self.assertEqual(evidence["panel"]["multi"], 7)
            self.assertEqual(evidence["panel"]["observations"], 14)
            self.assertEqual(evidence["accounts"]["primary"]["entries"], 14)
            self.assertGreater(evidence["accounts"]["primary"]["net_pct"], 0)
            panel.names = tuple(reversed(panel.names))
            study(panel, root / "b")
            self.assertEqual(
                (root / "a/hashes.json").read_bytes(),
                (root / "b/hashes.json").read_bytes(),
            )
            self.assertEqual(
                len(json.loads((root / "a/hashes.json").read_text("utf8"))), 14
            )
            with self.assertRaises(FileExistsError):
                study(panel, root / "b")
