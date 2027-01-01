"""Invariants for the OKX cash-settlement bound. No market access."""

import unittest
from decimal import Decimal
from pathlib import Path

import research_launch_okx_certificate as proof


def row(t, value, pair="A-USDT", status="1"):
    return f"{pair},1,1,1,1,1,{value},{value},{t},{status}\r\n".encode()


class TestCashBound(unittest.TestCase):
    def test_calendar(self):
        self.assertEqual(proof.START, 1782766800000)
        self.assertEqual(proof.END, 1782853200000)
        self.assertEqual(proof.N_DAYS, 365)

    def test_whole_spot_sample_not_strategy_universe(self):
        a, b = proof.START, proof.END
        result = proof.Counts()
        for data in (
            row(a - 60000, 20),
            row(a, "0.00000003"),
            row(a, "2.888888888", "USDC-USDT"),
            row(a, "900", "USDT-EUR"),
            row(a, "75", "ETH-USD"),
            row(a + 60000, "0", "USDC-USDT"),
            row(b - 60000, "0.1"),
            row(b, 200),
        ):
            result.add(data)
        self.assertEqual(result.amount, Decimal("2.988888918"))
        self.assertEqual(result.rows, 4)
        self.assertEqual(result.positive, 3)
        self.assertEqual(len(result.assets), 2)
        with self.assertRaisesRegex(ValueError, "coverage"):
            result.finish()

    def test_discloses_missing_minutes_and_zero_volume_pairs(self):
        x = proof.Counts()
        for t in range(proof.START, proof.END, 60000):
            x.add(row(t, "0"))
        x.add(row(proof.START, "3", "B-USDT"))
        result = x.finish()
        self.assertEqual(result["assets"], 2)
        self.assertEqual(result["active_assets"], 1)
        self.assertEqual(result["partial_assets_minutes"], {"B-USDT": 1})
        self.assertEqual(result["symbol_minutes"], 1441)

    def test_duplicate_or_bad_row(self):
        a = proof.START
        for raw in [
            row(a, "NaN"),
            row(a, "Infinity"),
            row(a, "-1"),
            row(a + 1, 12),
            row(a, "7", status="0"),
            b"short\n",
        ]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                proof.Counts().add(raw)
        x = proof.Counts()
        x.add(row(a, 1))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            x.add(row(a, 1))

    def test_no_inferred_profit_at_equality(self):
        self.assertFalse(proof.bound(Decimal(50), 1)["compounded_excluded"])
        self.assertFalse(proof.bound(Decimal("52.50"), 2)["compounded_excluded"])
        m = proof.bound(Decimal("52.49"), 2)
        self.assertTrue(m["compounded_excluded"])
        self.assertFalse(m["fixed_excluded"])
        self.assertEqual(m["minimum_last_gain"], "52.50")
        self.assertEqual(m["minimum_terminal"], "1102.50")
        self.assertTrue(proof.bound(Decimal(49), 2)["fixed_excluded"])

    def test_invalid_inputs(self):
        for amount, n in [("-1", 1), ("NaN", 2), ("Infinity", 3), ("0", 0), ("1", 366)]:
            with self.subTest(amount=amount, n=n), self.assertRaises(ValueError):
                proof.bound(Decimal(amount), n)

    def test_precision_not_display_rounding(self):
        below = proof.bound(Decimal("2581516265.6114"), 365)
        self.assertTrue(below["compounded_excluded"])
        self.assertFalse(
            proof.bound(Decimal("2581516265.6115"), 365)["compounded_excluded"]
        )
        self.assertEqual(below["minimum_terminal"], "54211841577.84")

    def test_any_initial_funds_for_the_frozen_cash_terms(self):
        from research_launch_universe_cash import MINIMUM, SHARE

        self.assertEqual(proof.MODEL_MIN, Decimal(str(MINIMUM)))
        self.assertEqual(proof.MODEL_SHARE, SHARE)
        result = proof.model_bound(Decimal("1988705525.2886518271741"))
        self.assertEqual(result["sales_upper_with_cushion"], "19887065.46")
        self.assertEqual(result["required_at_minimum"], "25815162.66")
        self.assertEqual(result["largest_possible_start_upper"], "7.703638")
        self.assertTrue(result["all_positive_starts_excluded"])

    def test_loose_condition_may_be_inconclusive(self):
        m = proof.model_bound(Decimal(3000000000))
        self.assertFalse(m["all_positive_starts_excluded"])
        self.assertGreater(Decimal(m["largest_possible_start_upper"]), proof.MODEL_MIN)
        with self.assertRaises(ValueError):
            proof.model_bound(Decimal("NaN"))
        with self.assertRaises(ValueError):
            proof.model_bound(Decimal(-1))

    def test_bad_archive_manifest(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "manifest.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                proof.certificate(p)


if __name__ == "__main__":
    unittest.main()
