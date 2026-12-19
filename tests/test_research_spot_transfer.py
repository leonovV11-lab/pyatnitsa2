import hashlib
import tempfile
import unittest
from decimal import Decimal as D
from pathlib import Path

import numpy as np

from research_spot_portfolio import (
    BUY_QUOTE,
    CLOSE,
    DAY,
    HIGH,
    LOW,
    MORNING,
    QUOTE,
    Tape,
    Terms,
    midnight,
)
from research_spot_transfer import (
    checked_archive,
    cross_signals,
    other_quotes,
    rolling_signals,
    train_example,
)


def market(n=336):
    start = midnight("2020-01-06")
    names = ("BTCUSDT", "ETHUSDT", "BNBUSDT") + tuple(f"A{i}USDT" for i in range(12))
    term = Terms(*map(D, (".01", ".001", ".001", "1000", "5")))
    fields = np.ones((8, n, len(names)))
    px = 100+np.arange(n)[:, None]*(.1+.05*np.arange(len(names)))
    fields[CLOSE] = fields[MORNING] = fields[0] = px
    fields[HIGH], fields[LOW] = px+1, px-1
    fields[QUOTE] = 4e6
    fields[BUY_QUOTE] = fields[QUOTE]*.56
    return Tape(start, names, (term,)*len(names), fields)


def volume(tape, symbol="A0ETH", n=31):
    t = tape.start + np.arange(100-n, 100)*DAY
    return {symbol: np.column_stack((t, np.full(n, 2000.), np.r_[np.full(n-3, 900.), [1200.]*3]))}


class TransferTests(unittest.TestCase):
    def test_pinned_input_precedes_parsing_and_names_are_limited(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"other-books.npz"
            np.savez(path, A0ETH=volume(market())["A0ETH"], allow_pickle=False)
            hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
            self.assertIn("A0ETH", checked_archive(path.parent, path.name, hashes))
            path.write_bytes(b"not a zip")
            for name in (path.name, "../other-books.npz"):
                with self.assertRaises(ValueError):
                    checked_archive(path.parent, name, hashes)

    def test_no_matching_quote_no_entry_no_imputed_buys(self):
        tape = market()
        def first(rows):
            signals, _ = cross_signals(tape, rows, 100, 102)
            return signals["ETH_shift"][100].buy
        good = volume(tape)
        self.assertEqual(first(good), (3,))
        self.assertEqual(first(volume(tape, n=30)), ())
        self.assertEqual(first(volume(tape, "A0BNB")), ())
        tape.bars[CLOSE, 100:] = 0.1
        self.assertEqual(first(good), (3,))
        tape.bars[CLOSE, 99, 1] = .01
        self.assertEqual(first(good), ())

    def test_reject_unaligned_invalid_or_duplicate_observations(self):
        tape = market()
        for col, value in [(0, 0), (1, 0), (2, np.inf), (2, 2001), (2, -1)]:
            data = volume(tape)
            data["A0ETH"][4, col] = value
            with self.assertRaises(ValueError):
                other_quotes(tape, data, "ETH")
        with self.assertRaises(ValueError):
            other_quotes(tape, {}, "USDT")

    def test_timing_and_scale_of_training_targets(self):
        tape = market()
        ids = np.array([3, 4, 5])
        x = np.eye(3)
        example = train_example(tape, ids, x, 98, 105)
        self.assertIsNotNone(example)
        assert example is not None
        self.assertAlmostEqual(float(np.sum(example[1])), 0)
        tape.bars[MORNING, 103, 3] = np.nan
        loss = train_example(tape, ids, x, 98, 105)
        assert loss is not None
        self.assertLess(loss[1][0], 0)
        tape.bars[MORNING, 103, 3] = 900
        tape.bars[CLOSE, 100, 3] = np.nan
        disrupted = train_example(tape, ids, x, 98, 105)
        assert disrupted is not None
        np.testing.assert_array_equal(disrupted[1], loss[1])
        with self.assertRaises(ValueError):
            train_example(tape, ids, x, 98, 103)

    def test_current_and_later_outcomes_cannot_change_buy_or_training(self):
        tape = market()
        first, stop = 315, 329
        before, stats = rolling_signals(tape, first, stop)
        self.assertGreaterEqual(stats[0]["training_weeks"], 26)
        self.assertTrue(before["price_week"][first].buy)
        tape.bars[:, first:] *= .05
        after, revised = rolling_signals(tape, first, stop)
        self.assertEqual(stats[0], revised[0])
        for k, sequence in before.items():
            self.assertEqual(sequence[first], after[k][first])
        with self.assertRaises(ValueError):
            rolling_signals(tape, first+1, stop+1)
