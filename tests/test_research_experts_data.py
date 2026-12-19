import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from research_experts_data import (
    CLOSE,
    DAY,
    HIGH,
    LOW,
    MARK,
    PERIODS,
    WARM,
    Market,
    Q,
    fold,
    load,
    previous,
    save,
)


def history(weeks=4, names=("ADA", "BTC", "ETH", "LTC")):
    x = np.full((WARM + weeks * 7, len(names), 9), 100.0)
    x[:, :, 8] = np.nan
    x[:, :, Q] = 1.0e7
    return Market("kucoin", PERIODS["test"][1], names, x)


class MarketInputs(unittest.TestCase):
    def test_holes_in_one_block_do_not_erase_early_fills_or_other_closes(self):
        blocks = np.full((8, 2, 10), 110.0)
        blocks[:, :, 0] = 101.0
        blocks[:, :, 2] = 102.0
        blocks[:, :, 4] = 103.0
        blocks[:, :, 6] = 98.0
        blocks[:, :, 8] = 200000.0
        blocks[1, 0, :] = np.nan
        blocks[7, 1, :] = np.nan
        daily = fold(blocks)
        np.testing.assert_equal(
            daily[0, 0], [101, 102, 103, np.nan, np.nan, np.nan, np.nan, 110, np.nan]
        )
        np.testing.assert_equal(
            daily[0, 1], [101, 102, 103, 110, 98, 110, 800000, 110, np.nan]
        )
        self.assertTrue(np.isnan(daily[1, 1, MARK]))
        self.assertEqual(daily[1, 1, 8], 110)
        self.assertAlmostEqual(daily[1, 0, CLOSE], 110)
        with self.assertRaises(ValueError):
            fold(blocks[:-1])

    def test_observation_age_is_not_reset_by_a_future_price(self):
        m = history()
        x = m.x.copy()
        x[WARM : WARM + 7, 0, :] = np.nan
        x[WARM + 7, 0, [HIGH, CLOSE, MARK]] = 180
        p, age = previous(replace(m, x=x))
        self.assertEqual(p[6, 0], 100)
        self.assertEqual(age[6, 0], 7)
        self.assertEqual(age[7, 0], 0)
        self.assertEqual(p[7, 0], 180)

    def test_immutable_symbols_stamp_and_close(self):
        m = history()
        for changes in (
            {"names": ("BTC", "ETH", "ETH", "LTC")},
            {"names": ("../", "BTC", "ETH", "LTC")},
            {"first": m.first + DAY},
            {"x": m.x[1:]},
        ):
            with self.assertRaises(ValueError):
                replace(m, **changes)
        for pos, val in (
            (CLOSE, 0),
            (LOW, 102),
            (HIGH, 95),
            (CLOSE, 99),
            (Q, None),
            (MARK, None),
            (0, -1),
            (2, 101),
        ):
            x = m.x.copy()
            x[-1, 0, pos] = val
            with self.assertRaises(ValueError):
                replace(m, x=x)
        with self.assertRaises(ValueError):
            m.x[WARM, 0, MARK] = 12

    def test_snapshot_validates_period_calendar_and_contents(self):
        names = tuple(sorted(["BTC", "ETH", "LTC"] + [f"X{i}" for i in range(35)]))
        m = history(154, names)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            with self.assertRaises(ValueError):
                save(path, "test", history(154), {})
            save(path, "test", m, {"ref": "unit"})
            with self.assertRaises(FileExistsError):
                save(path, "test", m, {})
            np.testing.assert_array_equal(load(path, "test").x, m.x)
            f = path / "test.npz"
            f.write_bytes(f.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                load(path, "test")
