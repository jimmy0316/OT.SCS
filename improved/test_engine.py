import unittest
from types import SimpleNamespace
import numpy as np
import pandas as pd
from engine import replay, outcome, COSTS, CAPITAL
from diagnostics import holm
from experiment import split, select


def bar(i, o=100, h=101, l=99, c=100, ok=True, sell=False):
    return SimpleNamespace(
        date=i,
        open=o,
        high=h,
        low=l,
        close=c,
        tradable=ok,
        sell=sell,
        bb_sell=sell,
        cross=False,
        zero=False,
        weak=False,
    )


def one(bars, shoulder=False):
    return replay(
        {b.date: {"a": b} for b in bars},
        {0: ["a"]},
        [b.date for b in bars],
        audit=True,
        shoulder=shoulder,
    )


class Engine(unittest.TestCase):
    def test_gap(self):
        d, t, *_ = one([bar(0), bar(1), bar(2, 90, 92, 89, 91)])
        self.assertEqual(t.price.tolist(), [100, 90])
        self.assertLess(d.dd.min(), 0)

    def test_priority(self):
        for mode in (True, False):
            d, t, *_ = one([bar(0), bar(1, 100, 106, 95, 102, sell=True)], mode)
            self.assertEqual(t.price.iloc[-1], 96.5)
            self.assertLess(d.dd.iloc[-1], 0)

    def test_gap_up(self):
        self.assertEqual(
            one([bar(0), bar(1), bar(2, 110, 112, 109, 111)])[1].price.iloc[-1], 110
        )

    def test_close_signal_and_halt(self):
        bars = [bar(0), bar(1, sell=True), bar(2, ok=False), bar(3, 102, 103, 99)]
        for mode in (True, False):
            t = one(bars, mode)[1]
            self.assertEqual(t.date.tolist(), [1, 3])
            self.assertEqual(t.price.tolist(), [100, 102])

    def test_unfinished(self):
        self.assertTrue(np.isnan(outcome([bar(0), bar(1)], 0, 0.002)[1]))
        self.assertTrue(one([bar(0), bar(1, ok=False)])[1].empty)

    def test_limit(self):
        bars = [bar(i) for i in range(35)]
        self.assertEqual(one(bars)[1].date.iloc[-1], 30)

    def test_future(self):
        bars = [bar(i) for i in range(4)]
        base = one(bars)[0]
        bars[-1] = bar(3, 89, 90, 88, 89)
        pd.testing.assert_frame_equal(base.iloc[:-1], one(bars)[0].iloc[:-1])

    def test_conservation(self):
        names = list("abcdefgh")
        panel = {i: {s: bar(i, c=100 + i, h=103) for s in names} for i in range(3)}
        d, t = replay(panel, {0: names}, range(3))
        self.assertEqual(len(t), 6)
        self.assertGreaterEqual(d.cash.min(), 0)
        self.assertAlmostEqual(
            d.nav.iloc[-1], CAPITAL + sum(t.qty * 2 - t.fee - t.slip)
        )

    def test_labels(self):
        for mode in (True, False):
            bars = [bar(0), bar(1, 106, 107, 101, 102)]
            end, r = outcome(bars, 0, sum(COSTS["base"]), mode)
            daily, t, *_ = one(bars, mode)
            self.assertEqual(end, t.date.iloc[-1])
            self.assertAlmostEqual(
                (daily.nav.iloc[-1] - CAPITAL) / (t.qty.iloc[0] * 106 * 1.002), r
            )

    def test_shoulder(self):
        b = bar(2, 102, 104, 101, 103)
        b.cross = True
        self.assertEqual(
            one([bar(0), bar(1), b, bar(3)], True)[1].reason.iloc[-1], "shoulder"
        )

    def test_purge(self):
        f = pd.DataFrame(
            {
                "date": [20180101, 20181231, 20190103, 20191231],
                "end": [20180110, 20190102, 20190107, 20200102],
            }
        )
        a, b = split(f, 2019, 20200101)
        self.assertEqual((list(a.index), list(b.index)), ([0], [2]))

    def test_daily_rank(self):
        f = pd.DataFrame({"date": [1, 1, 2, 2]})
        self.assertEqual(
            select(f, pd.Series([0.1, 0.2, 0.7, 0.5])).tolist(),
            [False, True, True, False],
        )

    def test_holm(self):
        np.testing.assert_allclose(holm([0.03, 0.001, 0.04]), [0.06, 0.003, 0.06])


if __name__ == "__main__":
    unittest.main()
