"""Cross-study arithmetic, optimistic limits and phase separation on fully synthetic books."""

import itertools
import math
import unittest
from typing import cast

import numpy as np

from research_blend_grid import (
    GOAL,
    UNIT,
    Panel,
    allocations,
    combine,
    evaluate,
    hindsight,
    quantize,
    scores,
    search,
)


def toy(n=6):
    a = np.array(
        [
            [0.10, 0.10, -0.01, -0.05, 0.05, -0.005],
            [0.02, -0.01, 0.03, 0.09, 0.04, -0.005],
            [0.0] * 6,
        ]
    )
    units = np.rint(np.stack([a, a * 0.9]) * UNIT).astype(np.int64)
    units[1, 2] = 0
    return Panel(units[:, :, :n], np.zeros((2, 3, n), bool))


class GridChecks(unittest.TestCase):
    def test_exact_cardinality_including_cash(self):
        for size in (1, 3, 200):
            result = np.vstack(list(allocations(4, 5, size)))
            expected = [w for w in itertools.product(range(6), repeat=4) if sum(w) == 5]
            self.assertEqual(result.tolist(), [list(w) for w in expected])
        self.assertEqual(math.comb(20 + 11 - 1, 11 - 1), 30_045_015)
        for args in [(1, 5, 1), (3, 0, 1), (3, 5, 0)]:
            with self.assertRaises(ValueError):
                list(allocations(*args))

    def test_rounded_down_on_both_sides_of_zero(self):
        self.assertEqual(quantize(0.05), GOAL)
        self.assertEqual(quantize(0.05 - 1e-14), GOAL - 1)
        self.assertEqual(quantize(-1e-14), -1)
        self.assertEqual(quantize(-1), -UNIT)
        for x in (-1.01, math.nan, math.inf):
            with self.assertRaises(ValueError):
                quantize(x)
        p = toy()
        self.assertFalse(p.bad.flags.writeable)
        missing = p.returns.copy()
        missing[0, -1] = 10
        with self.assertRaises(ValueError):
            Panel(missing, p.bad)
        with self.assertRaises(ValueError):
            Panel(p.returns, p.bad.astype("i8"))

    def test_reconciled_two_instruments_and_cash(self):
        p = toy()
        a = evaluate(p, [2, 1, 1])["base"]
        want = [0.055, 0.0475, 0.0025, -0.0025, 0.035, -0.00375]
        np.testing.assert_allclose(a["returns"], want, atol=1.0e-12, rtol=0)
        self.assertEqual(a["hits"], 1)
        self.assertAlmostEqual(a["total"], math.prod(1 + x for x in want) - 1)
        self.assertAlmostEqual(
            a["adjusted"], math.prod(1 + x for x in sorted(want)[:-2]) - 1
        )
        self.assertEqual(a["negative"], 2)
        self.assertAlmostEqual(a["draw"], 0.00375)
        for w in ([1, -1, 1], [0, 0, 0], [1, 1], [0.3, 0.4, 0.3]):
            with self.assertRaises(ValueError):
                evaluate(p, cast(list[int], w))

    def test_unreliable_positive_returns_are_not_goal_hits(self):
        p = toy()
        bad = p.bad.copy()
        bad[0, 0, 0] = True
        a = Panel(p.returns, bad)
        self.assertEqual(evaluate(a, [1, 0, 0])["base"]["hits"], 2)
        self.assertEqual(
            evaluate(a, [1, 0, 0])["base"]["total"],
            evaluate(p, [1, 0, 0])["base"]["total"],
        )
        self.assertEqual(evaluate(a, [0, 1, 0])["base"]["unsafe"], 0)
        z = hindsight(a)["base"]
        self.assertEqual(z["possible"], 4)
        self.assertEqual(z["settled"], 3)
        self.assertEqual(z["shortfall"], [2, 5])
        self.assertEqual(z["best"][-1], 0)

    def test_vector_ranking_agrees_with_scalar_definitions(self):
        p = toy()
        weights = np.vstack(list(allocations(3, 5, 4)))
        table = scores(p, weights)
        for w, rank in zip(weights, table.tolist(), strict=True):
            pair = evaluate(p, w.tolist())
            series = [pair[k] for k in ("base", "stress")]
            dd = max(b["draw"] for b in series)
            low = min(b["total"] for b in series)
            adjusted = min(b["adjusted"] for b in series)
            tier = 1 + int(low > 0) + int(adjusted > 0) if dd < 0.35 and low >= 0 else 0
            expected = [tier, min(b["hits"] for b in series), adjusted, -dd, low]
            np.testing.assert_allclose(rank, expected, rtol=0, atol=1e-9)
        for n in (1, 3, 7, 21):
            solution = search(p, 5, n)
            self.assertEqual(solution["tested"], 21)
            self.assertEqual(
                solution["weights"],
                weights[max(range(len(table)), key=lambda i: tuple(table[i]))].tolist(),
            )

    def test_only_cash_can_guarantee_flat_when_all_legs_lose(self):
        p = toy()
        a = Panel(-np.abs(p.returns), p.bad)
        self.assertEqual(search(a, 20, 7)["weights"], [0, 0, 20])
        for batch in (2, 11):
            self.assertEqual(
                search(Panel(p.returns * 0, p.bad), 5, batch)["weights"], [0, 0, 5]
            )
        b = Panel(p.returns.copy() * 0, p.bad)
        self.assertEqual(evaluate(b, [0, 0, 1])["base"]["hits"], 0)
        with self.assertRaises(ValueError):
            combine(p, np.array([[0, 0, 1], [0, 1, 1]]))

    def test_total_loss_has_full_drawdown_and_finite_score(self):
        p = toy()
        arr = p.returns.copy()
        arr[0, 0, :] = -UNIT
        z = Panel(arr, p.bad)
        b = evaluate(z, [1, 0, 0])["base"]
        self.assertEqual(b["draw"], 1)
        self.assertEqual(b["adjusted"], -1)
        self.assertTrue(np.isfinite(scores(z, np.array([[1, 0, 0]]))).all())
