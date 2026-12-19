import unittest
import pandas as pd
import numpy as np
from phase4_data import flows, events, vintage
from phase4 import walk
from features import TECH


class Phase4(unittest.TestCase):
    def test_vintage(self):
        days = pd.Index([20200131, 20200203, 20200204])
        rows = pd.DataFrame(
            [
                ["2019-12-01", "2020-01-10", "2020-02-02", 1],
                ["2019-12-01", "2020-02-03", "2020-02-15", 2],
            ],
            columns="date realtime_start realtime_end value".split(),
        )
        self.assertEqual(vintage(rows, days).tolist(), [1, 1, 2])

    def test_disclosure(self):
        days = pd.Index([20200131, 20200203, 20200204])
        rows = pd.DataFrame(
            {
                "date": [20200131, 20200201, 20200203],
                "name": ["공급계약", "유상증자", "정정"],
            }
        )
        z = events(rows, days)
        self.assertEqual(z.notices.tolist(), [0, 2, 3])
        self.assertEqual(z.correction.tolist(), [0, 0, 1])

    def test_flow(self):
        days = pd.Index(range(1, 25))
        z = pd.DataFrame(
            dict(date=days, foreign=1, institution=-1, shares=10, amount=1000)
        )
        z.loc[20, "foreign"] = 8
        x = flows(z, days)
        self.assertEqual(x.foreign20.loc[21], 0.1)
        self.assertEqual(x.foreign1.loc[22], 0.8)
        with self.assertRaises(ValueError):
            flows(pd.concat([z, z]), days)

    def test_all_arms(self):
        rng = np.random.default_rng(42)
        dates = [
            year * 10000 + 101 + i
            for year in range(2016, 2021)
            for i in range(20)
            for j in range(3)
        ]
        f = pd.DataFrame(rng.normal(size=(len(dates), len(TECH))), columns=TECH)
        f["date"] = dates
        f["end"] = f.date + 1
        f["profit"] = rng.normal(size=len(f))
        blocks = {"M0": []}
        for i in range(1, 9):
            f[str(i)] = rng.normal(size=len(f))
            blocks["M" + str(i)] = [str(i)]
        x, h = walk(f, blocks, [2020])
        self.assertEqual(len(h), 20)
        self.assertTrue((h.train_end < 20200101).all())
        for name in ["XGB", "Logit"]:
            best = h[(h.model == name) & (h.arm == "M9")].choice.iloc[0]
            np.testing.assert_array_equal(x[name + "M9"], x[name + best])
