import unittest
from dataclasses import replace

import numpy as np

from pressure_policy import HORIZON, Entry
from research_pressure_execution import Costs, trace

CLEAN = Costs(0.0, 0.0, 1)
PLAN = Entry(100.0, 98.0, 103.0, 106.0, 100000.0)
N = HORIZON // 60


def bars():
    return np.array([[100.0, 100.0, 100.0, 100.0, 20.0, 2000.0]] * (N + 12))


class ExecutionTests(unittest.TestCase):
    def verify_net(self, path, fee: float) -> float:
        v = path.net(fee)
        assert v is not None
        return v

    def test_no_instant_exit_and_gap_at_stop(self):
        frame = bars()
        frame[1, 1:3] = [107, 97]
        frame[3, 0] = 92
        result = trace(frame, PLAN, CLEAN)
        self.assertEqual(result.reason, "filled")
        self.assertEqual(
            [(x.minute, x.kind, x.price) for x in result.sales], [(3, "stop", 92.0)]
        )
        self.assertAlmostEqual(self.verify_net(result, CLEAN.fee), -0.08)

    def test_partial_execution_and_fifo_with_impact_and_delay(self):
        frame = bars()
        frame[5, 1] = 104.0
        frame[6, 2] = 97.0
        frame[7, 0] = 101.0
        frame[8, 0] = 97.0
        result = trace(frame, PLAN, CLEAN)
        self.assertEqual([x.kind for x in result.sales], ["tp1", "stop"])
        self.assertAlmostEqual(self.verify_net(result, 0), -0.01)
        self.assertEqual(result.sales[0].part, 0.5)
        self.assertEqual(result.sales[1].part, 0.5)
        frame[5, 1] = 107
        frame[7, 0] = 107.0
        result = trace(frame, PLAN, CLEAN)
        self.assertEqual([x.price for x in result.sales], [103, 106])
        self.assertAlmostEqual(self.verify_net(result, 0), 0.045)

    def test_no_trading_minute_delays_exit_or_prevents_purchase(self):
        frame = bars()
        frame[2:, 4:] = 0
        result = trace(frame, PLAN, CLEAN)
        self.assertEqual(result.reason, "open")
        self.assertIsNone(result.net(0))
        frame[1, 4:] = 0
        self.assertEqual(trace(frame, PLAN, CLEAN).reason, "inactive")
        frame[1, 4:] = [1, 100]
        frame[N + 4, 4:] = [1, 100]
        self.assertEqual(trace(frame, PLAN, CLEAN).sales[-1].minute, N + 4)

    def test_both_legs_costs_and_maturity_after_end_of_last_minute(self):
        fees = Costs()
        path = trace(bars(), PLAN, fees)
        self.assertAlmostEqual(
            self.verify_net(path, fees.fee), (0.9985 * 0.998) / (1.0015 * 1.002) - 1
        )
        self.assertEqual(path.mature, N + 2)
        self.assertEqual(path.sales[0].minute, N + 1)
        self.assertEqual(path.sales[0].kind, "time")
        self.assertEqual(
            trace(bars(), PLAN, replace(fees, delay=3)).sales[0].minute, N + 3
        )
        self.assertRaises(ValueError, Costs, 0.0, 0.0, 0)

    def test_pre_entry_cancellation_and_cost_ceiling(self):
        frame = bars()
        frame[0, 2] = 98
        self.assertEqual(trace(frame, PLAN, CLEAN).reason, "cancelled")
        frame[0, 2] = 100
        frame[1, 0] = 102
        self.assertEqual(trace(frame, PLAN, CLEAN).reason, "outside")
        self.assertEqual(
            trace(bars(), PLAN, Costs(0.02, 0.001, 1)).reason, "empty_range"
        )
