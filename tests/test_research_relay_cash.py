"""Dollar accounting, adverse fills and portfolio comparisons."""

import unittest
from dataclasses import replace
from decimal import Decimal as D

import numpy as np
from test_research_relay_data import fixture

from research_relay_cash import Assumption, Cases, replay, select
from research_relay_data import HISTORY, WEEK
from research_relay_grid import STRIDE, Choices, Rule
from research_relay_mix import Bundle


def flat(weeks=4):
    p = fixture(weeks)
    x = p.x.copy()
    x[:, :, :7] = [100, 100, 100, 100, 50000, 5000000, 2500000]
    return replace(p, x=x)


def controlled(weeks=4, ticker=1):
    return Choices(
        np.full((2, weeks, STRIDE), ticker, np.uint8), np.ones((10, weeks, STRIDE), bool), np.arange(2)
    )


def solo():
    return Bundle("single", (Rule(30, 0, 0).code,))


def pair():
    return Bundle("equal", (Rule(30, 0, 0).code, Rule(30, 0, 1).code))


class CashTest(unittest.TestCase):
    def test_idle_without_orders(self):
        z = replay([flat()], controlled(ticker=0), solo(), Cases["base"])
        self.assertEqual(z["summary"]["idle"], 4)
        self.assertEqual(z["summary"]["trades"], 0)
        self.assertEqual(z["summary"]["total"], 0)

    def test_reinvestment_and_total_budget(self):
        p = flat()
        x = p.x.copy()
        x[HISTORY + 97, 0, :7] = [105, 105, 105, 105, 50000, 5250000, 2625000]
        x[HISTORY + WEEK + 97, 0, :7] = [105, 105, 105, 105, 50000, 5250000, 2625000]
        z = replay([replace(p, x=x)], controlled(), pair(), Cases["raw"])
        self.assertEqual(z["summary"]["hits"], 2)
        self.assertEqual(z["weeks"][0]["net"], 50.0)
        self.assertEqual(z["weeks"][1]["start_nav"], 1050.0)
        self.assertEqual(z["weeks"][2]["start_nav"], 1102.5)
        self.assertEqual(z["summary"]["trades"], 8)
        self.assertEqual(len(z["daily"]), 28)
        self.assertAlmostEqual(z["summary"]["total"], 0.1025)
        self.assertAlmostEqual(z["summary"]["adjusted"], 0.0)
        self.assertEqual(z["summary"]["streak"], 2)
        self.assertEqual(z["summary"]["gap"], 2)
        self.assertTrue(all(w["entries"] == 2 for w in z["weeks"]))

    def test_known_costs(self):
        z = replay([flat()], controlled(), solo(), Cases["base"])
        t = z["trades"][0]
        self.assertEqual(t["entry"] - t["signal"], 3600)
        self.assertEqual(t["exit"] - t["entry"], 96 * 3600)
        self.assertEqual(t["buy"], 100.15)
        self.assertEqual(t["sell"], 99.85)
        self.assertAlmostEqual(t["net"], t["units"] * (99.85 * 0.998 - 100.15 * 1.002))
        self.assertAlmostEqual(t["cost"], -t["net"])
        self.assertGreater(z["summary"]["draw"], 0.0)
        self.assertTrue(all(t["exit"] < z["weeks"][i]["start"] + 604800 for i, t in enumerate(z["trades"])))

    def test_missing_prices_and_zero_nav(self):
        p = flat()
        x = p.x.copy()
        x[HISTORY + 1, 0, :] = np.nan
        x[HISTORY + WEEK + 97, 0, :] = np.nan
        z = replay([replace(p, x=x)], controlled(), solo(), Cases["raw"])
        self.assertEqual(z["summary"]["missed"], 1)
        self.assertEqual(z["summary"]["lost"], 1)
        self.assertEqual(z["summary"]["trades"], 1)
        self.assertEqual(z["summary"]["total"], -1.0)
        self.assertEqual(z["summary"]["hits"], 0)
        self.assertEqual(z["summary"]["draw"], 1.0)
        self.assertEqual(z["weeks"][-1]["start_nav"], 0.0)

    def test_shared_turnover_cap(self):
        z = replay([flat()], controlled(), pair(), Cases["raw"], initial=D(20000))
        self.assertEqual(sum(r["debit"] for r in z["trades"][:2]), 5000.0)
        self.assertEqual(z["summary"]["total"], 0.0)
        tiny = replay([flat()], controlled(), pair(), Cases["base"], initial=D(4))
        self.assertEqual(tiny["summary"]["trades"], 0)
        self.assertGreater(tiny["summary"]["skipped"], 0)

    def test_transfer_is_never_an_extra_trade(self):
        p = flat()
        z = controlled()
        z.picks[0] = 0
        z.gates[1, ::2, 0] = False
        b = Bundle("btc", pair().members)
        out = replay([p], z, b, Cases["base"])
        self.assertEqual(out["summary"]["trades"], 2)
        self.assertEqual(out["summary"]["idle"], 2)
        self.assertTrue(all(t["code"] == b.members[1] for t in out["trades"]))

    def test_no_ranking_on_final_period(self):
        with self.assertRaises(ValueError):
            select("test", [])
        for parameters in [(D(-1), D(0), 1), (D(".2"), D(0), 6), (D(0), D(2), 1)]:
            with self.assertRaises(ValueError):
                Assumption(*parameters)
