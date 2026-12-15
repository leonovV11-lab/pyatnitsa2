import math
import unittest
from dataclasses import replace
from paper_arena100 import AGENTS, Snapshot, debate, predict, run_arena
from paper_evidence_review import Evidence

NOW = 10_000

def data():
    return tuple(100+i*.013+2*math.sin(i/9)+.4*math.cos(i/17) for i in range(600))

def sample(agent, *, median=1.0, family="trend", score=.2, base=.5, trials=20):
    return {"agent":agent,"family":family,"forecast":(-1.,median,2.0),
            "trials":trials,"loss":score,"baseline_loss":base,"coverage":.8}

class ArenaTests(unittest.TestCase):
    def test_one_hundred_distinct_forecasters(self):
        self.assertEqual(len(AGENTS),100)
        self.assertEqual(len(set(AGENTS)),100)

    def test_future_tail_cannot_change_forecast_at_a_cut(self):
        prices=data()
        for method,_ in AGENTS[::20]:
            cut=400
            self.assertEqual(predict(prices,method,24,8,cut),
                             predict(prices[:cut+1]+(1000,)*199,method,24,8,cut))

    def test_bad_score_and_insufficient_history_are_dropped(self):
        final,objections=debate([sample("bad",score=.5),sample("short",trials=11)],.35)
        self.assertFalse(final)
        self.assertEqual(len(objections),2)

    def test_family_cap_and_opposing_forecast_retained(self):
        reports=[sample(f"trend{i}") for i in range(10)]
        reports.append(sample("reversion",family="reversion",median=-.7))
        final,objections=debate(reports,.35)
        self.assertEqual(len(final),3)
        self.assertIn("reversion",[r["agent"] for r in final])
        self.assertTrue(any("opposite_median" in x["objections"] for x in objections))

    def test_does_not_inflate_small_move_after_cost(self):
        final,objections=debate([sample("small",median=.2)],.35)
        self.assertEqual(len(final),1)
        self.assertTrue(any("median_move_does_not_cover_round_trip" in x["objections"] for x in objections))

    def test_two_assets_both_run_full_cast_and_risky_news_forces_watch(self):
        news=Evidence("news","block","issuer:test",NOW,NOW,True)
        a=Snapshot("DEMO-A",data(),NOW,(news,),.35)
        b=replace(a,asset="DEMO-B",evidence=())
        results=run_arena([a,b],max_workers=2)
        for asset,r in results.items():
            self.assertEqual(r["cast"],100)
            self.assertEqual(r["finished_forecasts"],100)
            self.assertLessEqual(len(r["finalists"]),10)
            self.assertEqual(len(r["checks"]["checks"]),20)
            self.assertEqual(r["status"],"watch_only")
            if r["descriptive_scenarios_gross_pct"]:
                self.assertAlmostEqual(r["descriptive_scenarios_gross_pct"][1]-.35,
                                       r["descriptive_scenarios_net_long_pct"][1])
        self.assertEqual(results["DEMO-A"]["checks"]["vetoes"],["news"])
        self.assertTrue(results["DEMO-B"]["checks"]["missing_required"])

    def test_duplicate_asset_rejected(self):
        a=Snapshot("DUP",(100.,),NOW,(),.35)
        with self.assertRaises(ValueError):
            run_arena([a,a])
