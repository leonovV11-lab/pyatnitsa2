import unittest
from dataclasses import replace

from test_research_allocation_book import change, run
from test_research_allocation_data import sample

from research_allocation_bound import ceiling, verify
from research_allocation_data import WARM, WEEK


class PlanningBound(unittest.TestCase):
    def test_exact_five_percent_not_lost_to_division_rounding(self):
        p = sample(1)
        x = p.bars.copy()
        x[:, 0, :8] = 1003
        x[:, 1, :8] = 6000
        x[WARM + 1 :, 0, :8] = 1020
        x[WARM + 3 :, 1, :8] = 6195
        b = ceiling(replace(p, bars=x), "raw")
        self.assertEqual((b["hits"], b["flat_hits"]), (1, 1))
        x = p.bars.copy()
        x[:, 0, :8] = 1003
        x[:, 1, :8] = 6000
        x[WARM + 1 :, 0, :8] = 1020
        x[WARM + 3 :, 1, :8] = 6194
        b = ceiling(replace(p, bars=x), "raw")
        self.assertEqual((b["hits"], b["flat_hits"]), (0, 0))

    def test_stale_price_excludes_marked_reference(self):
        p = sample(1)
        x = p.bars.copy()
        x[-1, 0, :8] = 110
        x[-1, 0, 4] = float("nan")
        x[-1, 0, 9] = 1
        b = ceiling(replace(p, bars=x), "raw")
        self.assertEqual(b["complete"], 0)
        self.assertEqual(b["factors"], [None])

    def test_constant_tape_can_never_create_growth(self):
        for case in ("base", "stress", "raw"):
            b = ceiling(sample(), case)
            self.assertEqual(b["hits"], 0)
            self.assertEqual(b["flat_hits"], 0)
            self.assertEqual(b["factors"], [1.0, 1.0])

    def test_sale_and_buy_cannot_spend_the_same_money(self):
        p = change(change(sample(1), 1, 200), 2, 200, 1)
        b = ceiling(p, "raw")
        self.assertEqual(b["flat_factors"], [2.0])
        self.assertEqual(b["factors"], [2.0])
        p = change(change(sample(1), 1, 200), 3, 200, 1)
        b = ceiling(p, "raw")
        self.assertEqual(b["flat_factors"], [4.0])

    def test_marks_and_cash_disagree_before_first_fill(self):
        p = change(sample(1), 0, 106)
        b = ceiling(p, "raw")
        self.assertEqual(b["hits"], 1)
        self.assertEqual(b["flat_hits"], 0)
        x = p.bars.copy()
        x[WARM - 1, 0, :] = float("nan")
        b = ceiling(replace(p, bars=x), "raw")
        self.assertEqual(b["factors"], [None])
        self.assertEqual(b["flat_factors"], [1.0])

    def test_even_perfect_choice_cannot_spend_future_sale_proceeds(self):
        p = change(change(sample(), 2, 120), WEEK + 1, 95)
        for k in ("base", "stress", "raw"):
            upper = ceiling(p, k)
            for policy in ("trim", "hold", "share", "close"):
                b = run(p, policy, case=k)
                verify(b, upper)
                b["weeks"][0]["ratio"] = 0.9
                with self.assertRaises(ValueError):
                    verify(b, upper)
