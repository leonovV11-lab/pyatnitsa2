"""Small, synthetic panels. There are no future candles in the feature API."""

import unittest

import numpy as np

from research_launch_check_features import reference
from research_launch_features import BASE, FLOW, PHASE, snapshot


def panel(n=4):
    return np.tile(
        np.array((100, 102, 95, 100, 100, 10_000, 30, 50, 5_000), dtype=np.float64),
        (2016, n, 1),
    )


def flow(x, share):
    x[..., 7] = x[..., 4] * share
    x[..., 8] = x[..., 5] * share


def phases():
    bars = panel()
    price = 100.0
    for i in range(16):
        block = bars[1968 + i * 3 : 1971 + i * 3, 0]
        price *= 1 - 0.0003 if i < 6 else 1 - 0.00005 if i < 12 else 1 + 0.00015
        block[:, 3] = price
        flow(block, 0.4 if i < 12 else 0.6)
    return bars


class LaunchFeaturesTests(unittest.TestCase):
    def test_exact_input_contract_finite_output_and_no_mutation(self):
        for bad in (
            panel()[:-1],
            panel()[:, :, :8],
            panel().astype("f4"),
            panel()[:, 0, :],
        ):
            with self.assertRaises(ValueError):
                snapshot(bad)
        bars = panel()
        bars[:, 1] = np.nan
        bars[0, 2, 1] = np.inf
        bars[-1, 3, 7] = np.inf
        before = bars.copy()
        bars.flags.writeable = False
        with np.errstate(all="raise"):
            view = snapshot(bars)
        self.assertEqual(len(BASE + FLOW + PHASE), 35)
        self.assertEqual(tuple(view), BASE + FLOW + PHASE + ("market", "eligible"))
        for name, data in view.items():
            self.assertEqual(data.shape, (4,))
            self.assertEqual(
                data.dtype, np.bool_ if name in ("market", "eligible") else np.float64
            )
            self.assertTrue(np.isfinite(data).all(), name)
        np.testing.assert_array_equal(view["market"], [True, False, False, True])
        np.testing.assert_array_equal(bars, before)

    def test_price_filters_are_inclusive_and_prior_high_excludes_entire_final_four_hours(
        self,
    ):
        bars = panel(9)
        bars[-1, :, 3] = [
            97,
            96.999,
            100.75,
            100.751,
            100.5,
            100.501,
            100.6,
            100.6,
            100.6,
        ]
        bars[-13, :, 3] = [97, 97, 100.5, 100.5, 100, 100, 100.5, 100.5, 100.5]
        bars[-336:-48, 6:, 1] = 100.5
        bars[-337, 6, 1] = 103  # too old
        bars[-48, 6, 1] = 103  # too recent
        bars[-336, 7, 1] = bars[-49, 8, 1] = 100.6
        result = snapshot(bars)
        self.assertTrue(result["market"].all())
        np.testing.assert_array_equal(
            result["eligible"],
            [True, False, True, False, True, False, False, True, True],
        )

    def test_exact_turnover_trade_count_and_complete_history(self):
        bars = panel(9)
        bars[-288:, :, 4:] = 0
        for t, amount, count in ((-288, 980_000, 500), (-1, 20_000, 50)):
            bars[t, :, 4:7] = amount / 100, amount, count
            flow(bars[t], 0.5)
        bars[-288, 1, 5] -= 1
        bars[-1, 2, 5] -= 1
        bars[-288, 2, 5] += 1
        bars[-1, 3, 6] = 49
        bars[-2, 4] = bars[-1, 4]
        bars[-1, 4, 4:] = 0
        bars[0, 5] = np.nan
        bars[1, 6, 2] = 101
        bars[2, 7, 0] = 103
        bars[3, 8, 3] = 0
        result = snapshot(bars)
        np.testing.assert_array_equal(result["market"], [True] + [False] * 8)
        self.assertTrue(result["eligible"][0])
        self.assertEqual(result["vwap_coverage"][0], 0)

    def test_market_excludes_self_and_inactive_pairs_but_keeps_prior_winners(self):
        bars = panel()
        bars[-1, :, 3] = [100, 102, 99, 100]
        bars[-1, 3, 4:] = 0
        flow(bars[-12:, 0], 0.9)
        flow(bars[-12:, 1], 0.7)
        flow(bars[-12:, 2], 0.5)
        a = snapshot(bars)
        self.assertFalse(a["eligible"][1])
        self.assertAlmostEqual(a["market_1h"][0], 0.005)
        self.assertAlmostEqual(a["market_4h"][0], 0.005)
        self.assertAlmostEqual(a["breadth_4h"][0], 0)
        self.assertAlmostEqual(a["relative_flow"][0], 0.6)
        bars[-1, 0, 3] = 98
        b = snapshot(bars)
        self.assertAlmostEqual(a["market_4h"][0], b["market_4h"][0])
        self.assertEqual(snapshot(panel(1))["market_4h"][0], 0)

    def test_beta_uses_only_earlier_hours_and_their_own_market_membership(self):
        bars = panel(4)
        changes = np.tile([0.001, -0.001], 84)
        for i, multiple in enumerate((2, 1, 1, -3)):
            bars[11::12, i, 3] = 100 * np.cumprod(1 + multiple * changes)
        bars[:, 3, 4:] = 0
        a = snapshot(bars)
        self.assertAlmostEqual(a["beta"][0], 2, places=9)
        bars[-48:, 0, 3] = 99.0
        bars[-48:, 1:, 4:] = 0
        b = snapshot(bars)
        self.assertAlmostEqual(b["beta"][0], 2, places=9)
        self.assertAlmostEqual(b["market_4h"][0], 0)
        bars[:-48, 1:, 4:] = 0
        self.assertEqual(snapshot(bars)["beta"][0], 0)

    def test_signed_flow_is_weighted_by_turnover_not_candle_count(self):
        bars = panel()
        bars[-3:, 0, 4:6] *= np.array((1, 2, 7))[:, None]
        flow(bars[-3:, 0], np.array((0.1, 0.2, 0.8)))
        a = snapshot(bars)
        self.assertAlmostEqual(a["flow_15m"][0], 2 * (0.1 + 2 * 0.2 + 7 * 0.8) / 10 - 1)
        self.assertAlmostEqual(a["flow_1h"][0], a["base_flow_1h"][0])
        self.assertAlmostEqual(a["flow_change"][0], a["flow_1h"][0])
        self.assertGreater(a["flow_1h"][0], a["flow_4h"][0])

    def test_selling_must_weaken_before_buying_not_just_have_a_high_total(self):
        bars = phases()
        out = snapshot(bars)
        for key, expected in (
            ("phase_coverage", 1),
            ("early_sell", 3),
            ("late_sell", 0.5),
            ("sell_fade", 2.5),
            ("buy_response", 1.5),
            ("sequence", 3.75),
        ):
            self.assertAlmostEqual(out[key][0], expected, places=8, msg=key)
        # Same total turnover, taker volumes and final price. Sales now accelerate.
        price = 100.0
        for i in range(12):
            price *= 1 - (0.00005 if i < 6 else 0.0003)
            bars[1968 + 3 * i : 1971 + 3 * i, 0, 3] = price
        swapped = snapshot(bars)
        self.assertAlmostEqual(out["flow_4h"][0], swapped["flow_4h"][0])
        self.assertAlmostEqual(swapped["sell_fade"][0], -2.5)
        self.assertEqual(swapped["sequence"][0], 0)
        bars[-12:, 0, 6] = 1
        bars[-1, 0, 6] = 42
        flow(bars[-3:, 0], 0.5)
        sparse = snapshot(bars)
        self.assertTrue(sparse["market"][0])
        self.assertEqual(sparse["phase_coverage"][0], 0)
        self.assertEqual(sparse["sequence"][0], 0)

    def test_exact_vwap_decomposition_and_invalid_or_one_sided_prints(self):
        bars = panel()
        pb = np.array([100.02, 100.06, 100.10])
        ps = pb - 0.02
        vb = np.array([40, 50, 60])
        vs = 100 - vb
        for j in range(4):
            block = bars[2004 + 3 * j : 2007 + 3 * j, 0]
            block[:, 5] = pb * vb + ps * vs
            block[:, 7] = vb
            block[:, 8] = pb * vb
        a = snapshot(bars)
        scale = (pb @ vb + ps @ vs) / 300 * 0.0005
        gap = pb @ vb / vb.sum() - ps @ vs / vs.sum()
        self.assertAlmostEqual(a["vwap_coverage"][0], 1)
        self.assertAlmostEqual(a["vwap_inside"][0], 0.02 / scale / 4)
        self.assertAlmostEqual(a["vwap_across"][0], (gap - 0.02) / scale / 4)
        self.assertAlmostEqual(a["vwap_shift"][0], (gap - 0.02) / scale)
        flow(bars[-48:, 0], 1.0)
        bars[-48:, 1, 8] = 8_000  # implied buy VWAP exceeds the high
        flow(bars[-48:, 2], 0.01)
        b = snapshot(bars)
        for key in ("vwap_coverage", "vwap_inside", "vwap_across", "vwap_shift"):
            np.testing.assert_array_equal(b[key][:3], np.zeros(3))
        self.assertAlmostEqual(b["flow_4h"][0], 1)

    def test_instrument_axis_permutation_is_equivariant(self):
        bars = phases()
        bars[-13, 3, 3] = 101
        bars[:, 2] = np.nan
        order = [2, 3, 0, 1]
        original, permuted = snapshot(bars), snapshot(bars[:, order])
        for name in original:
            np.testing.assert_allclose(
                original[name][order], permuted[name], atol=1e-11, err_msg=name
            )


class ReferenceTests(unittest.TestCase):
    def check_all(self, bars):
        before = bars.copy()
        fast = snapshot(bars)
        for idx in range(bars.shape[1]):
            values = reference(bars, idx)
            self.assertEqual(set(values), set(fast))
            for name in ("market", "eligible"):
                self.assertIs(values[name], bool(fast[name][idx]))
            for name in BASE + FLOW + PHASE:
                self.assertIs(type(values[name]), float)
                self.assertAlmostEqual(
                    values[name], fast[name][idx], delta=1e-9, msg=(idx, name)
                )
        np.testing.assert_array_equal(bars, before)

    def test_reference_covers_every_feature_with_missing_and_sparse_markets(self):
        rng = np.random.default_rng(921)
        bars = panel(12)
        size = bars.shape[:2]
        common = rng.normal(0, 0.0004, (2016, 1))
        prices = 100 * np.cumprod(1 + common + rng.normal(0, 0.0003, size), axis=0)
        prices[-13, 2] *= 0.98  # liquid but already rising too quickly
        bars[..., 0] = bars[..., 3] = prices
        bars[..., 1] = prices * 1.002
        bars[..., 2] = prices * 0.998
        qty = bars[..., 4] = rng.uniform(35, 160, size)
        vb = bars[..., 7] = qty * rng.uniform(0.1, 0.9, size)
        pb = prices * rng.uniform(0.9995, 1.0005, size)
        ps = prices * rng.uniform(0.9995, 1.0005, size)
        bars[..., 8] = vb * pb
        bars[..., 5] = vb * pb + (qty - vb) * ps
        bars[..., 6] = rng.integers(3, 40, size)
        bars[:, 5] = np.nan
        bars[17, 6] = np.nan
        bars[-1, 7, 4:] = 0
        bars[:, 8, 4:] = 0
        bars[-48:-1:3, 9, 6] = 1
        bars[-47:-12, 10, 7:] = 0
        bars[1:500, 11, 4:] = 0
        bars.flags.writeable = False
        self.assertTrue(reference(bars, 2)["market"])
        self.assertFalse(reference(bars, 2)["eligible"])
        self.check_all(bars)

    def test_reference_handles_short_peer_lists_empty_sides_and_known_phases(self):
        bars = phases()
        self.check_all(bars)
        self.check_all(bars[:, :1])
        self.check_all(bars[:, :2])
        flow(bars[-12:, 1], 1.0)
        bars[-48:, 2, 8] = 8_000
        bars[-1, 3, 6] = 4.5
        self.check_all(bars)
        for idx in (-1, 4, True):
            with self.assertRaises(ValueError):
                reference(bars, idx)
        with self.assertRaises(ValueError):
            reference(bars[:-1], 0)
