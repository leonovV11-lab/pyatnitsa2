import hashlib
import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

import research_launch_macro as macro


def seconds(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp())


DAY = 86400
SERIES = (
    "NASDAQCOM",
    "VIXCLS",
    "VXNCLS",
    "GVZCLS",
    "OVXCLS",
    "DCOILWTICO",
    "DTWEXBGS",
    "DGS2",
    "DGS10",
    "BAMLH0A0HYM2",
)


class MacroTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.world = self.root / "world"
        self.world.mkdir()
        self.manifest = {}
        self.ofr = self.root / "macro_explore" / "ofr_lag_scenarios.csv"
        self.ofr.parent.mkdir()
        for code in SERIES:
            self.series(code, [100, 110, 120, 130, 140, 150])

    def series(self, code, values, days=None):
        days = days if days is not None else range(1, len(values) + 1)
        csv = f"observation_date,{code}\n" + "".join(
            f"2025-01-{d:02},{v}\n" for d, v in zip(days, values, strict=True)
        )
        raw = csv.encode()
        (self.world / f"{code}.csv").write_bytes(raw)
        self.manifest[code] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "observations": len(values),
        }
        (self.world / "charts.json").write_text(json.dumps(self.manifest))

    def stress(self, rows):
        self.ofr.write_text(
            "observation_date,scenario_t5_ms,ofr_fsi,change_5_observations\n"
            + "".join(
                f"2025-01-{day:02},{ms},{level},{change}\n"
                for day, ms, level, change in rows
            )
        )

    def build(self, *times):
        return macro.build(self.root, np.array(times, dtype=np.int64))

    def test_calendar_days_inclusive_cutoff_units_and_stable_order(self):
        self.series("DGS2", [-0.25, 0, 1, 1.25, 1.5, 1.75])
        self.series("DGS10", [2, 2, 2, 2, 2, 2])
        t = seconds("2025-01-09")
        result = self.build(t - 1, t, t + 4 * DAY - 1, t + 4 * DAY, t + 7 * DAY)
        names = [
            f"{s}_return_{n}"
            for s in ("nasdaq", "vix", "vxn", "gvz", "ovx", "wti", "dollar")
            for n in (1, 5)
        ] + [f"{s}_change_{n}" for s in ("dgs2", "dgs10", "hy_spread") for n in (1, 5)]
        self.assertEqual(
            list(result), [*names, "curve_10y_2y", "ofr_level", "ofr_change_5"]
        )
        for values in result.values():
            self.assertEqual(values.dtype, np.float64)
            self.assertEqual(values.shape, (5,))
        self.assertAlmostEqual(result["nasdaq_return_1"][1], 150 / 140 - 1)
        np.testing.assert_allclose(result["vix_return_5"][:2], [np.nan, 0.5])
        np.testing.assert_allclose(result["wti_return_5"][2:4], [np.nan, 0.5])
        np.testing.assert_allclose(result["dollar_return_5"][3:], [np.nan, 0.5])
        self.assertEqual(result["dgs2_change_5"][1], 2)
        self.assertEqual(result["dgs10_change_5"][1], 0)
        self.assertEqual(result["curve_10y_2y"][1], 0.25)
        self.assertEqual(result["hy_spread_change_5"][1], 50)
        self.assertTrue(np.isnan(result["ofr_level"]).all())

    def test_ofr_uses_explicit_ms_availability_and_provided_history(self):
        t = seconds("2025-01-08T05:00:00")
        self.stress([(1, t * 1000, -1.5, 0), (2, (t + DAY) * 1000 + 1, 2.25, -1)])
        result = self.build(t - 1, t, t + DAY, t + DAY + 1, t + 8 * DAY + 1)
        np.testing.assert_equal(result["ofr_level"], [np.nan, -1.5, -1.5, 2.25, np.nan])
        np.testing.assert_equal(result["ofr_change_5"], [np.nan, 0, 0, -1, np.nan])

    def test_missing_values_count_observations_and_do_not_mix_curve_dates(self):
        self.series("DGS2", [1.5, "", 1.8])
        self.series("DGS10", [3, 4, "."])
        self.series("VIXCLS", ["", 0, -1, "inf", "NaN", 10, "", 12, 14, 16, 18, 20])
        result = self.build(
            seconds("2025-01-06"), seconds("2025-01-11"), seconds("2025-01-15")
        )
        self.assertAlmostEqual(result["dgs2_change_1"][0], 0.3)
        self.assertEqual(result["curve_10y_2y"][0], 1.5)
        self.assertTrue(np.isnan(result["curve_10y_2y"][1]))
        np.testing.assert_allclose(result["vix_return_1"][:2], [np.nan, 0.2])
        self.assertEqual(result["vix_return_5"][-1], 1)

    def test_stale_input_and_long_gap_are_not_bridged(self):
        self.series(
            "NASDAQCOM", [10, 11, 12, 13, 14, 15, 16, 17], [1, 2, 3, 4, 5, 6, 13, 14]
        )
        t = seconds("2025-01-16")
        result = self.build(seconds("2025-01-03"), t - 1, t, t + DAY, t + 8 * DAY)
        np.testing.assert_allclose(
            result["nasdaq_return_1"],
            [np.nan, 15 / 14 - 1, np.nan, 17 / 16 - 1, np.nan],
        )
        np.testing.assert_allclose(
            result["nasdaq_return_5"], [np.nan, 0.5, np.nan, np.nan, np.nan]
        )

    def test_future_rows_do_not_change_any_prior_output(self):
        t = seconds("2025-01-08T05:00:00")
        self.stress([(1, t * 1000, 1, -1), (2, (t + DAY) * 1000, 2, 1)])
        times = np.arange(t - 3 * DAY, t + 10 * DAY, 3600, dtype=np.int64)
        before = macro.build(self.root, times)
        for code in SERIES:
            self.series(code, [100, 110, 120, 130, 140, 999])
        self.stress([(1, t * 1000, 1, -1), (2, (t + DAY) * 1000, 50, 55)])
        after = macro.build(self.root, times)
        cutoff = seconds("2025-01-09")
        for key in before:
            np.testing.assert_equal(
                before[key][times < cutoff], after[key][times < cutoff]
            )
        self.assertNotEqual(
            before["vix_return_1"][-1 - 5 * 24], after["vix_return_1"][-1 - 5 * 24]
        )
        self.assertNotEqual(before["ofr_level"][110], after["ofr_level"][110])

    def test_bad_inputs_reject_inconsistent_evidence_and_time_axes(self):
        t = seconds("2025-01-20")
        for times in (
            np.array([t, t - 1]),
            np.array([t, t]),
            np.array([[t]]),
            np.array([np.nan]),
            np.array([t * 1000]),
        ):
            with self.subTest(times=times), self.assertRaises(ValueError):
                macro.build(self.root, times)
        data = self.world / "DGS2.csv"
        data.write_bytes(data.read_bytes() + b"\n")
        with self.assertRaises(ValueError):
            self.build(t)
        self.series("DGS2", [1, 2], [1, 1])
        with self.assertRaises(ValueError):
            self.build(t)
        self.series("DGS2", [1, 2])
        self.stress([(1, t * 1000, 1, 1), (2, t * 1000, 2, 2)])
        with self.assertRaises(ValueError):
            self.build(t)

    def test_missing_history_is_nan_not_zero(self):
        self.series("OVXCLS", ["", "."])
        result = self.build(seconds("2025-01-01"), seconds("2025-01-05"))
        self.assertTrue(np.isnan(result["ovx_return_1"]).all())
        self.assertTrue(all(np.isnan(x[0]) for x in result.values()))
        self.assertEqual(self.build()["nasdaq_return_1"].shape, (0,))

    def test_overflow_never_yields_infinite_features(self):
        self.series("DGS2", [1.0, -1e308])
        self.series("DGS10", [1.0, 1e308])
        self.series("NASDAQCOM", [1e-308, 1e308])
        with np.errstate(all="raise"):
            result = self.build(seconds("2025-01-05"))
        self.assertTrue(np.isnan(result["curve_10y_2y"][0]))
        self.assertTrue(np.isnan(result["nasdaq_return_1"][0]))

    def test_ofr_level_can_resume_before_its_change_after_an_outage(self):
        t = seconds("2025-01-08T05:00:00")
        self.stress(
            [(1, t * 1000, 0.5, 0.1)]
            + [(d, (t + (d - 1) * DAY) * 1000, 1.0, 0.2) for d in range(8, 14)]
        )
        result = self.build(t + 7 * DAY, t + 11 * DAY, t + 12 * DAY)
        np.testing.assert_equal(result["ofr_level"], [1, 1, 1])
        np.testing.assert_equal(result["ofr_change_5"], [np.nan, np.nan, 0.2])

    def test_unlisted_source_or_missing_column_cannot_silently_enter(self):
        t = seconds("2025-01-17")
        self.ofr.write_text("observation_date,scenario_t5_ms,ofr_fsi\n")
        with self.assertRaises(ValueError):
            self.build(t)
        self.stress([])
        self.manifest["DGS2"]["observations"] += 1
        (self.world / "charts.json").write_text(json.dumps(self.manifest))
        with self.assertRaises(ValueError):
            self.build(t)
        del self.manifest["DGS2"]
        (self.world / "charts.json").write_text(json.dumps(self.manifest))
        with self.assertRaises(ValueError):
            self.build(t)
