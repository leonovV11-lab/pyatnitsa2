"""V18 cash flows are deterministic at the first available delayed bars."""

import unittest

import numpy as np

from research_launch_day_trade import BASE, HEAVY, execution, marks, optimistic, settle


def bars(n=1):
    a = np.ones((36, n, 9))
    a[:, :, 4:6] = 20000
    a[:, :, 6] = 80
    a[:, :, 7:] = 10000
    return a


def level(a, i, p, j=0):
    a[i, j, :4] = p
    a[i, j, 5] = p * a[i, j, 4]


def trade(a, size=100, mode=BASE):
    t = execution(a, np.ones(a.shape[1]), mode)
    return t, settle(t, np.full(a.shape[1], size, dtype=float))


class Settlement(unittest.TestCase):
    def test_price_and_lot_equality(self):
        from research_launch_day_trade import lots

        sizes = np.array([0.29, np.nextafter(0.29, 0), 0.4, np.nextafter(0.4, 0)])
        np.testing.assert_array_equal(
            lots(sizes), [29000000, 28999999, 40000000, 39999999]
        )
        a = bars()
        level(a, 0, 20.03)
        level(a, 1, 20.10)
        z = execution(a, np.array([20.03]), BASE)
        self.assertEqual(z.status[0], "ready")
        level(a, 1, 20.100001)
        self.assertEqual(execution(a, np.array([20.03]), BASE).status[0], "limit")
        b = bars(2)
        for i in range(3):
            level(b, i, 0.004)
            level(b, i, 0.006, 1)
        level(b, 2, 0.00390585)
        level(b, 2, 0.00618927, 1)
        level(b, 3, 0.0061, 1)
        r = execution(b, np.array([0.004, 0.006]), BASE)
        self.assertEqual(list(r.trigger), [2, 3])
        self.assertEqual(list(r.reason), ["stop", "trail"])

    def test_flat_and_time_exit(self):
        a = bars()
        p, r = trade(a)
        self.assertTrue(r.filled[0])
        self.assertEqual(p.due[0], 30)
        self.assertEqual(p.reason[0], "time")
        self.assertEqual(p.trigger[0], 28)
        self.assertAlmostEqual(
            r.pnl[0] / r.cost[0], 0.998 * 0.9985 / (1.002 * 1.0015) - 1
        )
        self.assertAlmostEqual(r.pnl[0], r.gross[0] - r.fee[0] - r.drag[0])
        nav = marks(p, r, a)
        self.assertEqual(nav.shape, (36, 1))
        self.assertTrue((nav[:1] == 0).all())
        self.assertTrue((np.abs(nav[30:, 0] - r.pnl[0]) < 1e-10).all())
        self.assertAlmostEqual(optimistic(p)[0], 0)
        st, u = trade(a, mode=HEAVY)
        self.assertEqual(st.trigger[0], 26)
        self.assertLess(u.pnl[0], r.pnl[0])

    def test_price_cap_applies_to_open_and_vwap(self):
        a = bars(5)
        a[0, 0, 3] = 1.006
        a[1, 1, 0] = 1.004
        a[1, 2, 5] = 20080
        a[1, 3, 5] = 0
        a[1, 3, 4] = 0
        p, r = trade(a)
        self.assertEqual(
            list(r.status), ["guard", "limit", "limit", "absent", "bought"]
        )
        self.assertTrue((r.pnl[:4] == 0).all())
        self.assertLessEqual(p.buy[-1], 1.005)
        self.assertEqual(r.units[0], 0)

    def test_minimum_after_volume_cap_and_after_sale_remainder(self):
        a = bars(2)
        a[1, 0, 4:6] = 900
        a[1, 1, 4:6] = 2000
        a[30:, 1, 4:6] = 100
        p, r = trade(a)
        self.assertEqual(list(r.status), ["small", "bought"])
        self.assertEqual(r.units[1], 20)
        self.assertEqual(r.sold[1].sum(), 6)
        self.assertEqual(r.left[1], 14)
        self.assertAlmostEqual(r.pnl[1], 6 * BASE.sell - 20 * BASE.buy)
        self.assertAlmostEqual(marks(p, r, a)[-1, 1], r.pnl[1])
        self.assertTrue((r.sold <= p.volume + 1e-10).all())

    def test_lag_after_stop_trail_gap(self):
        a = bars(3)
        level(a, 2, 0.960)
        level(a, 3, 1.2)
        level(a, 4, 0.94)
        level(a, 2, 1.06, 1)
        level(a, 3, 1.04, 1)
        level(a, 5, 1.07, 1)
        a[2, 2, :] = np.nan
        p, r = trade(a)
        self.assertEqual(list(p.trigger), [2, 3, 2])
        self.assertEqual(list(p.due), [4, 5, 4])
        self.assertEqual(list(p.reason), ["stop", "trail", "gap"])
        self.assertAlmostEqual(r.income[0], r.units[0] * 0.94 * BASE.sell)
        self.assertAlmostEqual(r.income[1], r.units[1] * 1.07 * BASE.sell)
        self.assertTrue(np.isfinite(marks(p, r, a)).all())
        self.assertGreaterEqual(optimistic(p)[1], optimistic(p)[0])
        self.assertRaises(ValueError, settle, p, np.array([1.0, 2.0]))

    def test_hindsight_does_not_reuse_capital(self):
        a = bars(21)
        a[30:, :, :4] = 1.1
        a[30:, :, 5] *= 1.1
        p, r = trade(a)
        bound, wide = optimistic(p)
        self.assertAlmostEqual(bound, 0.9 * (1.1 * BASE.sell / BASE.buy - 1))
        self.assertAlmostEqual(wide, bound)
        self.assertLessEqual(r.pnl[:9].sum() / 1000, bound + 1e-12)
        x = execution(bars()[:, :0], np.array([]), BASE)
        self.assertEqual(optimistic(x), (0, 0))
        self.assertRaises(ValueError, execution, a, np.ones(3), BASE)
        self.assertRaises(ValueError, execution, a[:5], np.ones(21), BASE)
        self.assertRaises(ValueError, settle, p, np.full(21, -1.0))
