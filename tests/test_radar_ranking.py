import unittest

from research_radar_ranking import Probability, paired


class RankingTests(unittest.TestCase):
    def test_ties_count_half(self):
        p = Probability()
        for guess, win in ((0.3, False), (0.6, False), (0.6, True), (0.7, True)):
            p.add(guess, win)
        r = p.result()
        self.assertAlmostEqual(r["roc_auc"], 0.875)
        self.assertAlmostEqual(r["constant_ex_post"], 0.25)
        self.assertAlmostEqual(r["brier"], (0.09 + 0.36 + 0.16 + 0.09) / 4)

    def test_missing_winner_is_never_replaced(self):
        x = paired(
            [
                [(0.0, 0.0, "A", None), (1.0, 0.0, "B", 0.99), (2.0, 0.0, "C", 0.0)],
                [(1.0, 0.0, "B", 0.02), (0.0, 0.0, "A", -0.01)],
                [(0.0, 0.0, "A", 0.09), (1.0, 0.0, "B", None)],
            ]
        )
        self.assertEqual(x["multi"], 3)
        self.assertEqual(x["missed_leader"], 1)
        self.assertEqual(x["paired"], 1)
        self.assertAlmostEqual(x["difference_pp"], -3.0)

    def test_empty_and_reversed(self):
        p = Probability()
        self.assertEqual(p.result(), {"n": 0})
        p.add(0.1, True)
        self.assertIsNone(p.result()["roc_auc"])
        p.add(0.8, False)
        self.assertEqual(p.result()["roc_auc"], 0.0)
