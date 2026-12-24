"""Offline regressions for the OfficialHistory interruption on 20180208."""

import datetime as dt
from contextlib import redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import market_sources as m
import finish_phase4 as finish

DAY = "20180208"
NAME = "ksq_isu_base_info"
URL = m.KRX_BASE + "sto/" + NAME


def redirect(location="https://unrelated.invalid/?secret=bad", retry=""):
    return Mock(status_code=307, headers={"Location": location, "Retry-After": retry})


def success():
    r = Mock(status_code=200)
    r.json.return_value = {
        "OutBlock_1": [{"ISU_SRT_CD": "005380", "LIST_DD": "19740628", "BAS_DD": DAY}]
    }
    return r


class Redirect(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(m, "CACHE", root))
        self.enterContext(patch.dict(os.environ, KRX_API_KEY="dummy-secret"))
        self.sleep = self.enterContext(patch("market_sources.time.sleep"))
        self.http = self.enterContext(patch("market_sources.requests.request"))
        self.log = self.enterContext(redirect_stdout(StringIO()))

    def test_resume_only_missing_endpoint(self):
        self.http.side_effect = [success(), redirect(), success()]
        m.official("stk_isu_base_info", DAY)
        m.official("stk_isu_base_info", DAY)
        m.official(NAME, DAY)
        m.official(NAME, DAY)
        self.assertEqual(
            [c.args[1] for c in self.http.call_args_list],
            [m.KRX_BASE + "sto/stk_isu_base_info", URL, URL],
        )
        for c in self.http.call_args_list:
            self.assertFalse(c.kwargs["allow_redirects"])
            self.assertEqual(c.kwargs["params"], {"basDd": DAY})
        self.assertIn("KRX resumed", self.log.getvalue())
        self.assertIn("different-origin", self.log.getvalue())
        self.assertNotIn("dummy-secret", self.log.getvalue())
        self.assertNotIn("unrelated.invalid", self.log.getvalue())
        self.assertNotIn("secret=bad", self.log.getvalue())
        self.sleep.assert_any_call(60)
        self.assertEqual(
            sum(int(p.read_text()) for p in (m.CACHE / "quota").glob("*.txt")), 3
        )

    def test_persistent_redirect_does_not_mark_complete(self):
        self.http.return_value = redirect("/maintenance")
        with self.assertRaisesRegex(
            RuntimeError,
            "307 ksq_isu_base_info 20180208 target=same-origin retries exhausted",
        ):
            m.official(NAME, DAY)
        self.assertEqual(self.http.call_count, 5)
        self.assertEqual(
            [c.args[0] for c in self.sleep.call_args_list if c.args[0] > 1],
            [60, 300, 900, 3600],
        )
        self.assertFalse((m.CACHE / "official" / DAY / (NAME + ".json")).exists())

    def test_budget_stops_retries(self):
        self.http.return_value = redirect()
        with patch.object(
            m, "account_call", side_effect=[None, RuntimeError(finish.LIMIT)]
        ):
            with self.assertRaisesRegex(RuntimeError, "Local KRX daily budget"):
                m.official(NAME, DAY)
        self.assertEqual(self.http.call_count, 1)

    def test_explicit_delay_and_insecure_target(self):
        self.http.side_effect = [
            redirect("http://data-dbg.krx.co.kr/", "120"),
            success(),
        ]
        m.official(NAME, DAY)
        self.assertIn("non-https", self.log.getvalue())
        self.sleep.assert_any_call(120)
        self.assertEqual(self.http.call_args.args[1], URL)
        now = dt.datetime(2026, 12, 24, 20, 0, tzinfo=finish.KST)
        self.assertEqual(m.retry_after("Thu, 24 Dec 2026 11:04:00 GMT", now), 240)
        self.assertEqual(m.retry_after("invalid", now), 0)

    def test_no_kis_token_replay(self):
        self.http.return_value = redirect()
        with self.assertRaisesRegex(RuntimeError, "HTTP 307"):
            m.request(m.KIS + "/oauth2/tokenP", json={"appkey": "fake"})
        self.assertEqual(self.http.call_count, 1)

    def test_unauthorized_stops_immediately(self):
        self.http.return_value = Mock(status_code=401)
        with self.assertRaisesRegex(RuntimeError, "401"):
            m.official(NAME, DAY)
        self.assertEqual(self.http.call_count, 1)

    def test_progress_in_status_and_log(self):
        lines = [
            "KRX HTTP 307 retry 1/4",
            "KRX resumed " + NAME,
            "OfficialHistory progress 770/2937",
        ]
        with patch.object(finish, "LOG", m.CACHE / "test.log"), patch.object(
            finish, "STATUS", m.CACHE / "status.txt"
        ), patch("finish_phase4.subprocess.Popen") as popen:
            proc = popen.return_value.__enter__.return_value
            proc.stdout = [line + "\n" for line in lines]
            proc.wait.return_value = 0
            finish.run_mode("OfficialHistory")
            output = finish.LOG.read_text(encoding="utf8")
            for line in lines:
                self.assertEqual(output.count(line), 1)
            self.assertIn(
                "Passed OfficialHistory", finish.STATUS.read_text(encoding="utf-8-sig")
            )
