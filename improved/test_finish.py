import datetime as dt
import unittest
from unittest.mock import patch, call
import finish_phase4 as f


class Finish(unittest.TestCase):
    def test_reset_kst(self):
        now = dt.datetime(2026, 12, 19, 15, 1, tzinfo=dt.timezone.utc)
        self.assertEqual(f.next_window(now).isoformat(), "2026-12-21T00:05:00+09:00")

    @patch("finish_phase4.status")
    @patch("finish_phase4.run_mode")
    def test_limit_retry(self, run, status):
        run.side_effect = [dt.datetime(2020, 1, 1, tzinfo=f.KST), None]
        f.execute("OfficialHistory")
        self.assertEqual(run.call_args_list, [call("OfficialHistory")] * 2)

    @patch("finish_phase4.wait_history")
    @patch("finish_phase4.history_present", return_value=True)
    @patch("finish_phase4.execute")
    @patch("finish_phase4.audit", return_value=2)
    @patch("finish_phase4.REPORT")
    @patch("finish_phase4.register")
    def test_order(self, register, report, audit, execute, present, wait):
        self.assertEqual(f.pipeline(), 2)
        self.assertEqual(
            execute.call_args_list,
            [call(x) for x in ("Test", "OfficialHistory", "Analysis", "Daily")],
        )
        self.assertEqual(audit.call_args_list, [call(False), call(True)])
        register.assert_called_once()
        wait.assert_called_once()

    @patch("finish_phase4.wait_history")
    @patch("finish_phase4.history_present", return_value=False)
    @patch("finish_phase4.execute")
    @patch("finish_phase4.audit", side_effect=ValueError)
    @patch("finish_phase4.register")
    def test_invalid(self, register, audit, execute, present, wait):
        with self.assertRaises(ValueError):
            f.pipeline()
        self.assertEqual(execute.call_args_list, [call("Test"), call("History")])
        register.assert_not_called()

    @patch("finish_phase4.wait_history")
    @patch("finish_phase4.history_present", return_value=True)
    @patch("finish_phase4.execute", side_effect=[None, None, None, RuntimeError()])
    @patch("finish_phase4.audit")
    @patch("finish_phase4.REPORT")
    @patch("finish_phase4.register")
    def test_daily_failure(self, register, report, audit, execute, present, wait):
        with self.assertRaises(RuntimeError):
            f.pipeline()
        register.assert_not_called()
