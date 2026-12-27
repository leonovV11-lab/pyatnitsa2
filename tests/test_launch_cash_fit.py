import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_cash_fit import location, predictions, save, transforms
from research_launch_cash_model import ARMS, LABELS


class Storage(unittest.TestCase):
    def test_state_changes_and_limits(self):
        p = Path("root")
        self.assertEqual(location(p, 47), p / "study")
        self.assertEqual(location(p, 100), p / "extra8" / "study")
        self.assertEqual(location(p, 103), p / "stub10" / "study")
        with self.assertRaises(ValueError):
            location(p, 104)
        self.assertEqual(transforms(103), ("portable", "spot"))
        self.assertEqual(transforms(102), ARMS)

    def test_identity_and_probability_enforced(self):
        obs = {
            "tick": np.array([0, 0]),
            "asset": np.array([1, 3]),
            "features": np.ones((2, 4)),
            "turnover": np.ones(2),
        }
        case = {
            k: np.full(2, 0.4) for k in LABELS + ("market_net", "positive_if_filled")
        }
        case["positive_if_filled"] = np.ones(2)
        with TemporaryDirectory() as folder:
            p = Path(folder)
            save(p, 103, obs, {a: case for a in transforms(103)})
            ans = predictions(p, 103, obs)
            np.testing.assert_array_equal(ans["portable"]["net"], case["net"])
            with self.assertRaises(ValueError):
                predictions(p, 103, {**obs, "asset": obs["asset"][::-1]})
            with self.assertRaises(ValueError):
                save(p, 103, obs, {"spot": case})
            bad = {**case, "positive": np.ones(2)}
            with self.assertRaises(ValueError):
                save(p, 103, obs, {"spot": bad, "portable": case})
