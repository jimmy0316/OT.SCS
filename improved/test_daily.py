"""Offline recovery cases for the Windows Daily failure of 2026-12-26."""

import datetime as dt
import io
import json
import os
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

import pandas as pd
import requests
import collect
import daily_runner as runner
import finish_phase4 as finish
import market_sources as market
import phase4_data
import windows_collect as w
from test_windows import sample


class Daily(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(w, "CACHE", self.root))
        self.enterContext(patch.object(market, "CACHE", self.root))
        self.enterContext(patch.object(finish, "LOG", self.root / "finish.log"))
        self.enterContext(patch.object(finish, "STATUS", self.root / "status.txt"))
        self.enterContext(
            patch.dict(
                os.environ,
                LOCALAPPDATA=str(self.root),
                KIS_APP_SECRET="secret-Test-key",
            )
        )
        self.sleep = self.enterContext(patch("windows_collect.time.sleep"))

    def test_chart_spaces_and_empty_result(self):
        with patch("requests.get") as http:
            http.return_value.content = (
                b"""<item data="20261223|1"/><item  data = '20261224|2'/>"""
            )
            self.assertEqual(collect.latest_day(), "20261224")
            http.return_value.content = b"<html>unavailable</html>"
            with self.assertRaisesRegex(ValueError, "No KOSPI"):
                collect.latest_day()

    @patch("collect.latest_day")
    def test_holiday_calendar_fallback_and_stale_rejection(self, chart):
        clock = Mock()
        clock.now.return_value = dt.datetime(2026, 12, 26, 3, 42, tzinfo=finish.KST)
        clock.strptime = dt.datetime.strptime
        reader = Mock()
        reader.daily.return_value = pd.DataFrame({"date": [20261223, 20261224]})
        with patch("windows_collect.dt.datetime", clock):
            chart.side_effect = [
                requests.Timeout(),
                ValueError(),
                "20261227",
                "20261226",
            ]
            self.assertEqual(w.daily_day(reader), "20261224")
            reader.daily.assert_called_once_with("005380", "20261226")
            reader.daily.return_value = pd.DataFrame({"date": [20261201]})
            with self.assertRaisesRegex(ValueError, "stale"):
                w.daily_day(reader)

    def test_worker_restarts_and_validation_stays_strict(self):
        frames = [x.tail(1).copy() for x in sample()]
        worker = Mock(
            side_effect=[TimeoutError(), ValueError("empty KRX response"), frames]
        )
        result = w.daily_flow(worker, "005380", "20200103")
        self.assertEqual(result.date.tolist(), [20200103])
        self.assertEqual(worker.close.call_count, 2)
        frames[0].iloc[0, 0] = 200
        worker = Mock(return_value=frames)
        with self.assertRaisesRegex(ValueError, "imbalance"):
            w.daily_flow(worker, "005380", "20200103")
        self.assertEqual(worker.call_count, 1)

    @patch("windows_collect.daily_day", return_value="20200103")
    @patch("windows_collect.Worker")
    @patch("windows_collect.KisReader")
    @patch("windows_collect.official")
    def test_all_38_partial_failure_then_resume(self, official, kis, worker, calendar):
        codes = w.CODES

        def service(name, day):
            if name not in ("stk_bydd_trd", "ksq_bydd_trd"):
                return pd.DataFrame()
            group = codes[:19] if name.startswith("stk") else codes[19:]
            return pd.DataFrame(
                [
                    dict(
                        ISU_CD=c,
                        ACC_TRDVOL=0 if c == codes[0] else 20,
                        ACC_TRDVAL=0 if c == codes[0] else 2000,
                    )
                    for c in group
                ]
            )

        official.side_effect = service
        worker.return_value.return_value = [x.tail(1) for x in sample()]
        ok = pd.DataFrame({"date": [20200103], "foreign": [-1], "institution": [2]})
        stale = ok.assign(date=20200102)
        kis.return_value.daily.side_effect = [ok, stale]
        with self.assertRaisesRegex(ValueError, "KIS day unavailable"):
            w.daily()
        folder = self.root / "daily" / "20200103"
        self.assertEqual(len(list(folder.glob("*.json"))), 2)
        self.assertFalse((folder / (codes[2] + ".json")).exists())
        kis.return_value.daily.side_effect = None
        kis.return_value.daily.return_value = ok
        kis.return_value.daily.reset_mock()
        w.daily()
        self.assertEqual(kis.return_value.daily.call_count, 36)
        self.assertEqual(len(list(folder.glob("*.json"))), 38)
        self.assertEqual(len(list(folder.glob("*.csv"))), 38)
        self.assertEqual(len(list(folder.glob("*.parquet"))), 38)
        self.assertEqual(
            pd.read_csv(folder / (codes[0] + ".csv")).status[0], "zero_volume"
        )
        self.assertEqual(
            pd.read_parquet(folder / (codes[-1] + ".parquet")).foreign_delta[0], 0
        )
        worker.return_value.reset_mock()
        kis.return_value.daily.reset_mock()
        w.daily()
        worker.return_value.assert_not_called()
        kis.return_value.daily.assert_not_called()
        self.assertIn("Daily completed 20200103: 38/38", self.output.getvalue())

    def test_real_child_exit_traceback_and_previous_log(self):
        # No PowerShell or real API. Feed a real child process both streams.
        fake = self.root / "windows_collect.py"
        fake.write_text(
            'print("Daily 한국어 005380")\n'
            'print("secret-Test-key")\n'
            'print("authorization: Bearer abcxyz")\n'
            'raise RuntimeError("connection failed")\n',
            encoding="utf8",
        )
        with patch.object(runner, "ROOT", self.root):
            self.assertEqual(runner.run(), 1)
            log = self.root / "OT.SCS" / "daily.log"
            failed = log.read_text(encoding="utf-8-sig")
            self.assertEqual(self.output.getvalue(), failed)
            self.assertIn("한국어", failed)
            self.assertIn("Traceback", failed)
            self.assertIn("RuntimeError: connection failed", failed)
            self.assertNotIn("secret-Test-key", failed)
            self.assertNotIn("abcxyz", failed)
            fake.write_text('print("Daily completed")\n', encoding="utf8")
            self.assertEqual(runner.run(), 0)
            self.assertEqual(
                log.with_name("daily.previous.log").read_text(encoding="utf-8-sig"),
                failed,
            )
            self.assertIn("Daily exit 0", log.read_text(encoding="utf-8-sig"))

    @patch("finish_phase4.subprocess.Popen")
    def test_daily_limit_is_seen_by_parent(self, popen):
        proc = popen.return_value.__enter__.return_value
        proc.wait.return_value = 1
        proc.stdout = [
            "Daily started\n",
            f"RuntimeError: {finish.LIMIT}\n",
            "Daily exit 1\n",
        ]
        until = finish.run_mode("Daily")
        self.assertEqual((until.hour, until.minute, until.tzinfo), (0, 5, finish.KST))
        proc.stdout = [
            "Daily 005380 KIS\n",
            "ValueError: KIS day unavailable\n",
            "Daily exit 1\n",
        ]
        with self.assertRaisesRegex(RuntimeError, "Daily exit 1"):
            finish.run_mode("Daily")
        self.assertIn(
            "Daily failed: ValueError: KIS day unavailable",
            finish.LOG.read_text(encoding="utf8"),
        )

    def test_resume_checks_analysis_inputs(self):
        report = self.root / "phase4_runs" / "full" / "REPORT.md"
        report.parent.mkdir(parents=True)
        report.write_text("full", encoding="utf8")
        for mode in ("fixed", "shoulder"):
            folder = report.parent / mode
            folder.mkdir()
            (folder / "blocks.json").write_text('{"M8":["foreign1"]}')
            (folder / "summary.csv").write_text("cost,arm")
        data = self.root / "data"
        cache = data / "phase4"
        names = [
            "phase4.py",
            "phase4_data.py",
            "experiment.py",
            "features.py",
            "engine.py",
            "diagnostics.py",
        ]
        csv = [
            "KOSPI.csv",
            "KOSDAQ.csv",
            "005380.csv",
            "phase4/dart/005380.csv",
            "phase4/macro/CPI.csv",
            "phase4/krx/005380_2020.csv",
        ]
        for f in [self.root / n for n in names] + [data / n for n in csv]:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("sample")
        manifest = {name: market.digest(self.root / name) for name in names}
        manifest.update({str(f): market.digest(f) for f in data.rglob("*.csv")})
        (report.parent / "manifest.json").write_text(json.dumps(manifest))
        with patch.object(finish, "REPORT", report), patch.object(
            finish, "ROOT", self.root
        ), patch.object(finish, "CACHE", cache), patch.object(
            phase4_data, "CODES", ["005380"]
        ), patch.object(
            phase4_data, "SERIES", ["CPI"]
        ):
            finish.verify_analysis()
            (data / "005380.csv").write_text("changed")
            with self.assertRaisesRegex(ValueError, "input changed"):
                finish.verify_analysis()
            (folder / "blocks.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                finish.verify_analysis()

    @patch("finish_phase4.wait_history")
    @patch("finish_phase4.execute")
    @patch("finish_phase4.audit", return_value=3)
    @patch("finish_phase4.verify_analysis")
    @patch("finish_phase4.REPORT")
    @patch("finish_phase4.register")
    def test_resume_only_registers_after_success(
        self, register, report, verify, audit, execute, wait
    ):
        self.assertEqual(finish.pipeline(resume_daily=True), 3)
        self.assertEqual(execute.call_args_list, [call("Test"), call("Daily")])
        verify.assert_called_once_with()
        audit.assert_called_once_with(True)
        register.assert_called_once()
        register.reset_mock()
        execute.side_effect = [None, RuntimeError("Daily exit 1")]
        with self.assertRaisesRegex(RuntimeError, "Daily exit 1"):
            finish.pipeline(resume_daily=True)
        register.assert_not_called()
        execute.reset_mock(side_effect=True)
        verify.side_effect = ValueError("invalid")
        with self.assertRaises(ValueError):
            finish.pipeline(resume_daily=True)
        execute.assert_called_once_with("Test")
        register.assert_not_called()
