import unittest

from research_review_value import compare_methods


def trial(**kwargs):
    return {
        "method": "technical",
        "event_id": "release",
        "venue": "okx",
        "symbol": "BTC/USDT",
        "family": "inflation",
        "revision": "1",
        "observed_at": 120.0,
        "decision_at": 123.0,
        "expires_at": 180.0,
        "available_at": 500.0,
        "marked_net_usdt": 1.0,
        "review_cost_usdt": 0.0,
        "intent": "take",
        "executed_at": 130.0,
        "provenance": "paper_replay",
        **kwargs,
    }


def compare(rows):
    return compare_methods(rows, frozen_at=90, start=100, end=600, as_of=700)


class ReviewTest(unittest.TestCase):
    def test_both_sides_costed_and_clocked_for_same_event(self):
        team = trial(
            method="team",
            decision_at=135,
            executed_at=148,
            marked_net_usdt=1.2,
            review_cost_usdt=0.3,
            roles=50,
        )
        result = compare([trial(), team])
        self.assertEqual(result["team"]["status"], "complete")
        self.assertEqual(result["arena"]["status"], "incomplete_coverage")
        self.assertAlmostEqual(result["team"]["net_delta_usdt"], -0.1)
        self.assertEqual(result["team"]["extra_latency_s"], 12.0)

    def test_cost_even_when_no_entry_and_reject_missing_roles(self):
        slow = trial(
            method="team",
            decision_at=189,
            intent="skip",
            marked_net_usdt=0.0,
            review_cost_usdt=0.3,
            roles=50,
            executed_at=None,
        )
        result = compare([trial(), slow])
        self.assertAlmostEqual(result["team"]["net_delta_usdt"], -1.3)
        self.assertEqual(result["team"]["expired"], 1)
        self.assertRaises(ValueError, compare, [trial(), {**slow, "roles": 49}])

    def test_missing_coverage_and_duplicate_or_future_rows_never_certify(self):
        self.assertEqual(
            compare([trial(), trial(method="arena", symbol="ETH/USDT")])["arena"][
                "status"
            ],
            "incomplete_coverage",
        )
        self.assertEqual(
            compare([trial(), trial(method="arena", available_at=701)])["arena"][
                "status"
            ],
            "incomplete_coverage",
        )
        for changes in (
            {"decision_at": 100},
            {"executed_at": 181},
            {"review_cost_usdt": -1},
            {"provenance": "live"},
            {"decision_at": 160},
            {"intent": "skip"},
        ):
            self.assertRaises(
                ValueError, compare, [trial(), trial(method="early", **changes)]
            )
        self.assertRaises(ValueError, compare, [trial(), trial()])
