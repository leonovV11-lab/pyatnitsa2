"""A future score or a tape omission must never create a historical entry."""

import unittest
from decimal import Decimal as D
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_adaptive_data import WARM_COUNT
from research_launch_day_source import DAY, origin
from research_launch_flow_history import Panel
from research_launch_okx_fills import Grid
from research_launch_okx_source import TICK_MS
from research_launch_resilience_book import replay as baseline
from research_launch_resting_study import evaluate, load_plan
from research_launch_resting_tape import Trade


def sample():
    t = origin("2026-10-20")
    names = ("A", "B", "BTC")
    g = Grid(D(".00001"), D(".00001"), 2)
    a = np.tile(
        [100.0, 100.0, 99.0, 99.0, 2000.0, 199000.0, 1.0], (WARM_COUNT + DAY, 3, 1)
    )
    a[:, :, [1, 2, 3]] = 100
    a[:, :, 5] = 200000
    a[WARM_COUNT + 1, 0] = [100, 100, 99, 99, 2000, 199000, 1]
    p = Panel(t, t + DAY, names, (g,) * 3, a, {})
    z = {
        "tick": np.full(3, t),
        "asset": np.arange(3),
        "price": np.full(3, 100.0),
        "hour": np.full(3, 500000.0),
        "limit": np.full(3, 200.0),
        "trail": np.full(3, 0.02),
        "beta": np.ones(3),
        "x": np.ones((3, 13)),
        "refit": np.full(3, t),
        "regime": np.ones(3, int),
        "allowed": np.zeros(3, int),
        "local_rank": np.array([2, 0, 1]),
        "raw_rank": np.array([2, 0, 1]),
        "rank": np.zeros(3, int),
        "expected": np.full(3, -0.01),
        "p_hit": np.full(3, 0.23),
        "p_win": np.full(3, 0.29),
        "p_fill": np.full(3, 0.6),
    }
    ms = (t + 1) * TICK_MS
    events = [
        (
            t,
            0,
            2,
            "ok",
            [
                Trade(20, ms, "sell", D(100), D(1000), "0"),
                Trade(21, ms + 5, "sell", D(99), D(1000), "0"),
            ],
        ),
        (t, 2, 1, "missing", []),
    ]
    return p, z, events


class PairedAudit(unittest.TestCase):
    def test_every_window_and_market_matches_frozen_baseline(self):
        p, z, events = sample()
        old = baseline(p.start, p.stop, [p], z, p.names)["raw"]
        z.update(net=np.full(3, 999.0), change=np.full(3, 500.0))
        books, tape, diagnostics = evaluate(
            p.start, p.stop, [p], z, p.names, iter(events)
        )
        self.assertEqual(books["market"].curve, old.curve)
        self.assertEqual(books["market"].summary(), old.summary())
        self.assertEqual([b["covered"] for b in tape], [1, 0])
        self.assertEqual([b["raw_rank"] for b in tape], [2, 1])
        self.assertEqual([x["group"] for x in diagnostics], ["both", "unknown"])
        self.assertEqual(books["strict"].bought, 1)
        self.assertEqual(books["covered"].bought, 1)
        self.assertEqual(books["market"].bought, 2)
        self.assertAlmostEqual(diagnostics[0]["market_price"], 100.15)
        self.assertAlmostEqual(diagnostics[0]["strict_price"], 99.85)
        self.assertEqual(diagnostics[0]["close"], 99.0)
        self.assertAlmostEqual(diagnostics[0]["after_1h"], 100 / 99 - 1)
        self.assertAlmostEqual(diagnostics[0]["after_6h"], 100 / 99 - 1)
        self.assertEqual(books["strict"].orders[0]["status"], "uncovered")
        self.assertEqual(books["strict"].orders[1]["reserve"], 100.0)

    def test_alignment_and_completeness_are_enforced(self):
        p, z, events = sample()
        for e in (events[::-1], events[:-1], events + events, []):
            self.assertRaises(
                ValueError, evaluate, p.start, p.stop, [p], z, p.names, iter(e)
            )
        self.assertRaises(
            ValueError, evaluate, p.start, p.stop + DAY, [p], z, p.names, iter(events)
        )
        with TemporaryDirectory() as tmp:
            q = Path(tmp)
            (q / "summary.json").write_bytes(b"{}")
            self.assertRaises(ValueError, load_plan, q, "D", "0" * 64)

    def test_late_candidate_not_funded_and_missing_endpoint_never_filled(self):
        p, z, events = sample()
        z["tick"][:] = p.stop - 12
        b, w, m = evaluate(p.start, p.stop, [p], z, p.names, iter([]))
        self.assertEqual((b["strict"].bought, w, m), (0, [], []))
        p, z, events = sample()
        p.raw[WARM_COUNT + 13, 0, 3] = np.nan
        _, _, m = evaluate(p.start, p.stop, [p], z, p.names, iter(events))
        self.assertIsNone(m[0]["after_1h"])
        self.assertIsNotNone(m[0]["after_6h"])

    def test_endpoint_in_next_segment_or_after_clock(self):
        p, z, events = sample()
        t = p.stop - 18
        z["tick"][:] = t
        e = [(t, a, r, "missing", []) for _, a, r, _, _ in events]
        _, _, m = evaluate(p.start, p.stop, [p], z, p.names, iter(e))
        self.assertIsNone(m[0]["after_6h"])
        new = p.raw.copy()
        new[WARM_COUNT + 55, 0, 3] = 101.0
        nxt = Panel(p.stop, p.stop + DAY, p.names, p.grids, new, {})
        _, _, m = evaluate(p.start, nxt.stop, [p, nxt], z, p.names, iter(e))
        self.assertAlmostEqual(m[0]["after_6h"], 0.01)
        self.assertEqual(m[0]["after_1h"], 0.0)
