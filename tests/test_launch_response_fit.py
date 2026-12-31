"""The future period must not select models, tuning parameters or gate rules."""

import unittest
from unittest.mock import Mock, patch

import numpy as np

from research_launch_response_fit import (
    SELECTIONS,
    SETTINGS,
    build,
    choose,
    score,
    training,
)
from research_launch_response_panel import FEATURES, TRAIN
from research_launch_response_target import HORIZON


def rows():
    t = np.array([TRAIN[0], TRAIN[0] + 12, TRAIN[1] - HORIZON, TRAIN[1] - 12, TRAIN[1]])
    return {
        "tick": t,
        "net": np.array([0.45, -1.0, 0.0, np.nan, 0.1]),
        "fill": np.array([1, 1, 0, -1, 1]),
        "X": np.full((5, len(FEATURES)), 1.0, dtype=np.float32),
    }


class Models(unittest.TestCase):
    def test_fit_boundary_is_on_labels_and_clamp_does_not_change_audit(self):
        z = rows()
        x, y = training(z, TRAIN[0], TRAIN[1])
        self.assertEqual(x.shape, (3, len(FEATURES)))
        np.testing.assert_allclose(y, [0.1, -0.1, 0.0])
        self.assertEqual(z["net"][0], 0.45)
        z["net"][3] = 0.07
        z["fill"][3] = 1
        self.assertRaises(ValueError, training, z, TRAIN[0], TRAIN[1])
        self.assertRaises(ValueError, training, z, TRAIN[0], TRAIN[-1])

    def test_exact_fit_contract(self):
        x, y = training(rows(), TRAIN[0], TRAIN[1])
        gb = Mock()
        gb.__version__ = "4.6.0"
        with patch(
            "research_launch_response_fit.importlib.import_module", return_value=gb
        ):
            build(x, y)
            self.assertEqual(gb.train.call_args.kwargs["num_boost_round"], 64)
            self.assertEqual(
                (SETTINGS["min_data_in_leaf"], SETTINGS["num_leaves"]), (512, 15)
            )
            self.assertEqual(SETTINGS["objective"], "regression")
            gb.__version__ = "0"
            self.assertRaises(RuntimeError, build, x, y)
        self.assertRaises(ValueError, build, x, y[:-1])

    def test_predictions_see_features_only(self):
        x = rows()["X"]
        trio = []
        for val in (0, 1, 2):
            m = Mock()
            m.predict.return_value = np.full(len(x), val, dtype=float)
            trio.append(m)
        pred = score(trio, x)
        self.assertEqual(pred.shape, (5, 3))
        self.assertEqual(pred[1].tolist(), [0.0, 1.0, 2.0])
        self.assertRaises(ValueError, score, trio[:-1], x)
        trio[1].predict.return_value = np.full(5, np.nan)
        self.assertRaises(ValueError, score, trio, x)

    def test_different_selection_controls_share_no_cooldowns(self):
        names = ("A", "B", "C", "D", "E")
        ids = np.arange(5)
        p = np.array(
            [
                [2.0, 2.0, -1.0],
                [0.2, 0.4, 0.3],
                [0.3, 0.3, 0.3],
                [-0.2, 0.5, -0.1],
                [0.0, 1.0, 2.0],
            ]
        )
        state = {k: {} for k in SELECTIONS}
        q = choose(600, names, ids, p, state)
        self.assertEqual(q["agreement"], [1, 2])
        self.assertEqual(q["median"], [0, 4])
        self.assertEqual(q["rank"], [0, 4])
        self.assertEqual(len(set(q["placebo"])), 2)
        q = choose(671, names, ids, p, state)
        self.assertEqual(q["agreement"], [])
        self.assertEqual(q["rank"], [1, 2])
        self.assertEqual(q["placebo"], [])
        q = choose(672, names, ids, p, state)
        self.assertEqual(q["agreement"], [1, 2])

    def test_non_contiguous_ids_return_rows_not_asset_numbers(self):
        names = tuple("ABCDE")
        state = {k: {} for k in SELECTIONS}
        q = choose(300, names, np.array([2, 4]), np.ones((2, 3)), state)
        self.assertEqual(q["agreement"], [0, 1])
        self.assertEqual(state["agreement"], {2: 300, 4: 300})
        q = choose(312, names, np.array([], dtype=int), np.empty((0, 3)), state)
        self.assertTrue(all(not r for r in q.values()))
