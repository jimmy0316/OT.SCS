import os
import unittest
from pathlib import Path
from unittest.mock import patch, Mock
from tempfile import TemporaryDirectory
import pandas as pd
import windows_collect as w
import market_sources as m
import phase4_data as p


def sample():
    idx = pd.to_datetime(["20200102", "20200103"])
    v = pd.DataFrame(
        {
            "기관합계": [-2, 2],
            "기타법인": [0, 0],
            "개인": [1, -1],
            "외국인합계": [1, -1],
            "전체": [0, 0],
        },
        index=idx,
    )
    return [
        v,
        v * 100,
        pd.DataFrame({"거래량": [10, 20], "거래대금": [1000, 2000]}, index=idx),
    ]


class Collection(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for mod in (m, w, p):
            self.enterContext(patch.object(mod, "CACHE", self.root))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    k: "dummy"
                    for k in [
                        "KRX_API_KEY",
                        "FRED_API_KEY",
                        "DART_API_KEY",
                        "KIS_APP_KEY",
                        "KIS_APP_SECRET",
                    ]
                },
            )
        )
        self.args = ("005380", 2020, "20200101", "20201231", [20200102, 20200103])

    def test_universe(self):
        self.assertEqual(len(set(w.CODES)), 38)

    def test_skip_before_ipo(self):
        jobs = list(
            w.schedule("373220", "20220127", ["20200102", "20220127"], [], "20221231")
        )
        self.assertEqual([j[2] for j in jobs], ["20220127"])

    def test_missing(self):
        with self.assertRaises(ValueError):
            w.normalize(sample(), "20200101", "20201231", [20200106])

    def test_balance(self):
        f = sample()[0]
        f.iloc[0, 1] = 3
        with self.assertRaises(ValueError):
            w.validate(f)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            w.validate(pd.concat([sample()[0]] * 2))

    def test_resume_repair(self):
        fetch = Mock(return_value=sample())
        self.assertEqual(w.job(*self.args, fetch), "saved")
        self.assertEqual(w.job(*self.args, fetch), "cached")
        (self.root / "krx/005380_2020.csv").write_bytes(b"damage")
        self.assertEqual(w.job(*self.args, fetch), "saved")
        self.assertEqual(fetch.call_count, 2)

    def test_legacy(self):
        w.job(*self.args, Mock(return_value=sample()))
        (self.root / "windows_raw/005380_2020/complete").write_text("20201231")
        self.assertEqual(w.job(*self.args, None), "upgraded")

    @patch("windows_collect.time.sleep")
    def test_retry(self, sleep):
        worker = Mock(side_effect=[ValueError(), sample()])
        w.run([self.args], worker)
        self.assertEqual(worker.call_count, 2)

    @patch("market_sources.time.sleep")
    @patch("market_sources.requests.request")
    def test_limit(self, http, sleep):
        http.side_effect = [
            Mock(status_code=429, headers={"Retry-After": "5"}),
            Mock(status_code=200),
        ]
        m.request("https://example.org")
        sleep.assert_any_call(5)
        self.assertEqual(http.call_count, 2)

    @patch("market_sources.request")
    def test_seven(self, http):
        http.return_value = {
            "OutBlock_1": [
                dict(
                    ISU_SRT_CD="005380",
                    ISU_CD="005380",
                    LIST_DD="1974/06/28",
                    ACC_TRDVOL="50",
                    ACC_TRDVAL="100",
                    IDX_NM="TEST",
                    CLSPRC_IDX="100",
                    BAS_DD="20201230",
                )
            ]
        }
        for name in m.SERVICES:
            m.official(name, "20201230")
        self.assertEqual(m.listings(["20201230"])["005380"], "19740628")
        self.assertEqual(http.call_count, 7)

    @patch("market_sources.request")
    def test_kis(self, http):
        http.side_effect = [
            dict(access_token="mock", expires_in=86400),
            dict(
                rt_cd="0",
                output2=[
                    dict(
                        stck_bsop_date="20200103", frgn_ntby_qty="-1", orgn_ntby_qty="2"
                    )
                ],
            ),
        ]
        w.job(*self.args, Mock(return_value=sample()))
        m.compare(m.KisReader(), "005380", "20200103")
        result = pd.read_csv(self.root / "kis/20200103/005380_comparison.csv")
        self.assertEqual(result.foreign_delta.tolist(), [0])
        self.assertEqual(http.call_args.kwargs["params"]["FID_COND_MRKT_DIV_CODE"], "J")
        self.assertIn("quotations", http.call_args.args[0])

    @patch("phase4_data.request")
    def test_alfred(self, http):
        http.return_value = b'{"count":1,"observations":[{"date":"2014-01-01","value":"1","realtime_start":"2014-02-01","realtime_end":"2025-12-31"}]}'
        p.alfred()
        p.alfred()
        self.assertEqual(http.call_count, 3)

    @patch("phase4_data.request")
    def test_dart(self, http):
        b = p.io.BytesIO()
        with p.zipfile.ZipFile(b, "w") as archive:
            archive.writestr(
                "CORPCODE.xml",
                "<result><list><stock_code>005380</stock_code><corp_code>00000001</corp_code></list></result>",
            )
        http.side_effect = [
            b.getvalue(),
            b'{"status":"000","list":[{"rcept_dt":"20200102","rcept_no":"1","report_nm":"sample"}],"total_page":1,"total_count":1}',
        ]
        with patch.object(p, "CODES", ["005380"]):
            p.dart()
        self.assertTrue(p.valid_pair(self.root / "dart/005380.csv"))

    def test_budget(self):
        m.account_call()
        path = next((self.root / "quota").glob("*.txt"))
        path.write_text("9000")
        with self.assertRaises(RuntimeError):
            m.account_call()

    def test_pool_reuse_and_reset(self):
        with patch("windows_collect.mp.get_context") as context:
            pool = context.return_value.Pool.return_value
            pool.apply_async.return_value.get.side_effect = [1, 2, TimeoutError()]
            worker = w.Worker(3)
            self.assertEqual(worker("x"), 1)
            self.assertEqual(worker("x"), 2)
            with self.assertRaises(TimeoutError):
                worker("x")
            context.return_value.Pool.assert_called_once_with(1)
            pool.terminate.assert_called_once()
            self.assertIsNone(worker.pool)
