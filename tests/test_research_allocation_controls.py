import unittest

from research_allocation_controls import variants
from research_allocation_data import Rule


class Variations(unittest.TestCase):
    def test_control_only_never_replaces_primary(self):
        r = Rule(50, "high", "none", 1, "hold")
        model = variants(r)
        self.assertEqual(len(model), 9)
        self.assertEqual(len(set(model.values())), 9)
        self.assertNotIn(r, model.values())
        self.assertEqual(model["full_mix"], Rule(50, "all", "none", 3, "share"))
        self.assertEqual(model["half_portfolio"], Rule(50, "high", "none", 1, "share"))
        self.assertEqual(model["all_votes"], Rule(50, "all", "none", 1, "hold"))
        self.assertEqual(
            len(variants(model["full_mix"])),
            len(set(variants(model["full_mix"]).values())),
        )
        self.assertNotIn(model["full_mix"], variants(model["full_mix"]).values())
