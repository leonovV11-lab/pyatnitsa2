import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_adaptive_trades import check_rows, restore, symbols
from research_launch_okx_source import sha


class Supplemental(unittest.TestCase):
    def test_add_existing_instrument_at_this_date(self):
        self.assertEqual(
            set(symbols("Q12")).difference(symbols("Q9")),
            {"AR", "BICO", "CVX", "ENS", "IMX", "NFT", "PEOPLE", "RAY", "WIN", "WOO"},
        )
        self.assertEqual(
            [len(symbols(k)) for k in ("Q9", "Q10", "Q11", "Q12", "U")],
            [94, 94, 99, 104, 286],
        )
        self.assertIn("RVN", symbols("Q9"))
        self.assertNotIn("RVN", symbols("U"))
        self.assertRaises(ValueError, symbols, "unknown")

    def test_no_invented_candles_or_shifted_index(self):
        tick = np.arange(5, dtype=np.int64)
        x = np.tile([1.0, 1.1, 0.8, 1.0, 20.0, 20.0, 1.0], (5, 1))
        x[1] = np.nan
        self.assertEqual(check_rows(tick, x, 0, 5), 4)
        self.assertRaises(ValueError, check_rows, tick + 1, x, 0, 5)
        for j, v in [(2, 1.01), (6, 0.0), (0, np.nan), (4, -1.0), (5, 23.0)]:
            other = x.copy()
            other[0, j] = v
            self.assertRaises(ValueError, check_rows, tick, other, 0, 5)

    def test_pinned_npz_and_full_clock_before_slicing(self):
        with TemporaryDirectory() as td:
            p = Path(td) / "test.npz"
            tick = np.arange(12, dtype=np.int64)
            rows = np.tile([1.0, 1.1, 0.8, 1.0, 20.0, 20.0, 1.0], (12, 1))
            rows[3] = np.nan
            stream = io.BytesIO()
            np.savez(stream, tick=tick, rows=rows)
            p.write_bytes(stream.getvalue())
            pin = sha(p.read_bytes())
            tape = restore(p, pin, 0, 12)
            np.testing.assert_array_equal(tape, rows)
            self.assertRaises(ValueError, restore, p, pin, 1, 13)
            p.write_bytes(p.read_bytes() + b"0")
            self.assertRaises(ValueError, restore, p, pin, 0, 12)
