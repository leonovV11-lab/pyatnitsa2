import unittest

import numpy as np

from research_relay_limit import check_state, envelope, uniform_bounds


class BoundsTest(unittest.TestCase):
    def test_equal_average_ceiling_for_static_mix(self):
        matrix = np.array([[0.4, -0.36], [0.14, -0.10], [-0.2, 0.27]])
        answer = uniform_bounds(matrix)
        self.assertAlmostEqual(answer, 0.035)
        for w in np.linspace(0, 1, 39):
            mixture = w * matrix[0] + (1 - w) * matrix[2]
            self.assertLessEqual(mixture.min(), answer + 1e-14)
        self.assertEqual(uniform_bounds(np.array([[-0.05, -0.3]])), 0.0)
        with self.assertRaises(ValueError):
            uniform_bounds(np.array([[np.inf, 0.0]]))

    def test_no_switching_on_subset(self):
        gates = np.zeros((10, 20, 28), bool)
        gates[1, :, 0] = True
        check_state(gates, np.array([2, 4, 7]))
        gates[3, 4, 0] = True
        with self.assertRaises(ValueError):
            check_state(gates, np.array([2, 4, 7]))
        for weeks in (np.array([2, 2]), np.array([1, 50]), np.array([-2, 3])):
            with self.assertRaises(ValueError):
                check_state(gates, weeks)

    def test_specific_trades_and_perfect_hindsight(self):
        proposals = np.array([[[1, 2], [2, 1]], [[2, 2], [1, 1]]], np.uint8)
        gates = np.ones((1, 2, 2), bool)
        gates[0, 0, 1] = False
        factors = np.array([[[1.0, 1.4, 1.3], [1.0, 0.8, 0.85]], [[1.0, 0.91, 0.95], [1.0, 1.1, 1.3]]])
        a = envelope(factors, proposals, gates)
        np.testing.assert_allclose(a, [[0.4, 0.95 * 1.1 - 1], [0.3, 0.91 * 1.1 - 1]])
