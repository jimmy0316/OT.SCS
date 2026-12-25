import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pandas as pd
import windows_collect as w
from test_windows import sample
from test_engine import bar, one
from engine import outcome
import numpy as np


class Inactive(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(w, "CACHE", self.root))

    def test_different_inactive_rows(self):
        v, a, q = sample()
        frames = [v.iloc[:1], a.iloc[:1], q.copy()]
        q = frames[2]
        q.iloc[1] = 0
        z = w.normalize(frames, "20200101", "20201231", [20200102], [20200103])
        self.assertEqual(z.date.tolist(), [20200102])
        self.assertEqual(len(q), 2)

    def test_missing_active_row(self):
        v, a, q = sample()
        with self.assertRaises(ValueError):
            w.normalize(
                [v.iloc[:1], a, q], "20200101", "20201231", [20200102, 20200103], []
            )
        with self.assertRaises(ValueError):
            w.normalize(
                [f.iloc[:1] for f in sample()],
                "20200101",
                "20201231",
                [20200102, 20200103],
                [],
            )

    def test_conflict(self):
        with self.assertRaisesRegex(ValueError, "activity on inactive"):
            w.normalize(sample(), "20200101", "20201231", [20200102], [20200103])

    def test_no_trade_resume_and_repair(self):
        jobs = list(
            w.schedule("950160", "20170101", ["20200102", "20210104"], [], "20211231")
        )
        worker = Mock(side_effect=AssertionError)
        w.run(jobs, worker)
        self.assertTrue(pd.read_csv(self.root / "windows_failures.csv").empty)
        self.assertEqual(len(pd.read_csv(self.root / "inactive_sessions.csv")), 2)
        j = jobs[0]
        self.assertEqual(w.job(*j[:5], worker, j[5]), "cached-no-trades")
        root, out, key, files = w.checkpoint(*j)
        self.assertTrue(w.intact(root / "complete", key, files))
        self.assertTrue(pd.read_csv(files[0]).empty)
        files[1].write_bytes(b"bad")
        self.assertEqual(w.job(*j[:5], worker, j[5]), "no-trades")
        self.assertTrue(w.intact(root / "complete", key, files))
        worker.assert_not_called()

    def test_unknown_calendar_still_fetches(self):
        with self.assertRaisesRegex(ValueError, "empty KRX"):
            w.job(
                "005380",
                2020,
                "20200101",
                "20201231",
                [],
                Mock(side_effect=ValueError("empty KRX response")),
            )

    def test_official(self):
        self.assertTrue(w.zero_trade(dict(ACC_TRDVOL="0", ACC_TRDVAL="0")))
        self.assertFalse(w.zero_trade(dict(ACC_TRDVOL="1,000", ACC_TRDVAL="50000")))
        for vol in ("-", None, ""):
            with self.assertRaises(ValueError):
                w.zero_trade(dict(ACC_TRDVOL=vol, ACC_TRDVAL="0"))

    def test_long_halt(self):
        for mode in (True, False):
            halted = [bar(i, o=0, h=0, l=0, ok=False) for i in range(2, 843)]
            bars = [bar(0), bar(1, sell=True)] + halted + [bar(843, 102, 103, 99)]
            self.assertEqual(one(bars, mode)[1].date.tolist(), [1, 843])
            self.assertTrue(one([bar(0)] + halted, mode)[1].empty)
            self.assertTrue(np.isnan(outcome([bar(0)] + halted, 0, 0.002, mode)[1]))

    def test_header_only_year_in_features(self):
        import phase4_data as p

        active = [20200102, 20200103]
        w.job(
            "005380", 2020, "20200101", "20201231", active, Mock(return_value=sample())
        )
        w.job("005380", 2021, "20210101", "20211231", [], None, [20210104])
        calendar = pd.Index(active + [20210104])
        bars = pd.DataFrame({"volume": [10, 20, 0]}, index=calendar)
        with patch.object(p, "CODES", ["005380"]), patch.object(
            p, "CACHE", self.root
        ), patch.object(p, "read", return_value=bars):
            f, blocks = p.enrich(
                pd.DataFrame({"code": ["005380"], "date": [20200103]}), calendar
            )
        self.assertIn("M3", blocks)
        self.assertAlmostEqual(f.foreign1.iloc[0], 0.1)
