import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research_launch_capacity_fit import join, read_prediction, view_key
from research_launch_horizon_model import digest
from research_launch_model import identity
from research_launch_panel import safe_npz, weekfile


class MissingLiquidity(unittest.TestCase):
    def setUp(self):
        self.x = {
            "tick": np.array([0, 0]),
            "asset": np.arange(2),
            "features": np.ones((2, 3)),
            "turnover": np.full(2, 60000.0),
            "momentum": np.zeros((2, 5)),
            "background": np.ones((2, 2)),
            "week": np.array(0),
            "early": np.array([0, 1]),
            "reference": np.ones(2),
            "net": np.zeros(2),
            "select": np.ones(2, bool),
            "names": np.array(["A", "B"]),
            "parent": np.array("hash"),
        }
        self.d = {
            "keys": np.array(identity(self.x)),
            "week": np.array(0),
            "flow": np.zeros((2, 4)),
            "net": np.array([0.0, -0.8]),
            "budget": np.full(2, 60.0),
        }

    def test_current_net_does_not_change_observations(self):
        a = join(self.x, self.d)
        self.assertEqual(a["features"].shape, (2, 7))
        np.testing.assert_array_equal(a["net"], [0.0, -0.8])
        self.d["net"][:] = 1.0
        b = join(self.x, self.d)
        self.assertEqual(view_key(a), view_key(b))
        b["momentum"][0, 0] = 1.0
        self.assertNotEqual(view_key(a), view_key(b))

    def test_wrong_training_sample_or_nonfinite_scores_rejected(self):
        x = join(self.x, self.d)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / weekfile(0)
            for span, p in [(list(range(-16, 0)), 0.1), (list(range(-16, -1)), np.nan)]:
                safe_npz(
                    path, spot=np.full((2, 4), p), keys=view_key(x), train=span, week=0
                )
                with self.assertRaises(ValueError):
                    read_prediction(path, x, {path.name: digest(path)})

    def test_substitution_fails(self):
        self.d["keys"] = np.array("mismatch")
        with self.assertRaises(ValueError):
            join(self.x, self.d)
