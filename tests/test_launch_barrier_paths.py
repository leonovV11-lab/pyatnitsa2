"""Recompute historical outcomes across panel boundaries and the right edge."""

import unittest

import numpy as np
from test_launch_flow_study import sample

from research_launch_adaptive_features import LIFE, STEP
from research_launch_adaptive_fit import TRAIN
from research_launch_barrier_paths import measure
from research_launch_day_source import DAY
from research_launch_okx_source import START


def examples():
    t = np.arange(START - TRAIN, START + DAY * 2, STEP)
    return {
        "tick": t,
        "asset": np.zeros(len(t), np.int16),
        "price": np.ones(len(t)),
        "limit": np.full(len(t), 100.0),
    }


class Paths(unittest.TestCase):
    def test_full_horizon_including_internal_join(self):
        z = examples()
        s = measure(START, START + 2 * DAY, sample(True)[0], z)
        t = measure(START, START + 2 * DAY, sample(False)[0], z)
        for key in s:
            np.testing.assert_equal(s[key], t[key])
        late = z["tick"] + LIFE > START + 2 * DAY
        self.assertEqual(late.sum(), 23)
        np.testing.assert_equal(late, np.isnan(s["net"]))
        self.assertGreater(s["fill"][~late].sum(), 0.0)
        self.assertTrue(np.isnan(s["event"][s["fill"] == 0]).all())

    def test_repeated_row_future_tick_or_incorrect_clock_fails(self):
        for k, n in [
            ("tick", START - TRAIN),
            ("asset", -1),
            ("asset", 2),
            ("tick", START - TRAIN + 2),
        ]:
            z = examples()
            z[k][1] = n
            self.assertRaises(
                ValueError, measure, START, START + DAY * 2, sample()[0], z
            )
        self.assertRaises(
            ValueError, measure, START, START + DAY * 2, sample(True)[0][:1], examples()
        )
