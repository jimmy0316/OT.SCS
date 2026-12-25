"""Allowlisted HTTPS market data calls. Never print responses or request URLs."""

import os
from email.utils import parsedate_to_datetime
from math import ceil
from urllib.parse import urljoin, urlsplit
import time
from datetime import timezone, timedelta
import hashlib
import json
import datetime as dt
import requests
import pandas as pd
from phase4_data import CACHE, CODES

SERVICES = {
    **dict.fromkeys(
        ("stk_isu_base_info", "ksq_isu_base_info", "stk_bydd_trd", "ksq_bydd_trd"),
        "sto",
    ),
    **dict.fromkeys(("kospi_dd_trd", "kosdaq_dd_trd", "krx_dd_trd"), "idx"),
}
KIS = "https://openapi.koreainvestment.com:9443"
OPTIONAL_PROVIDERS = {"LS": None}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    write(tmp)
    tmp.replace(path)


def pair(path, f, index=False):
    csv = path.with_suffix(".csv")
    pq = path.with_suffix(".parquet")
    atomic(pq, lambda p: f.to_parquet(p, index=index))
    atomic(csv, lambda p: f.to_csv(p, index=index, encoding="utf-8-sig"))
    return [csv, pq]


def seal(marker, key, files):
    data = json.dumps([key, [digest(p) for p in files]])
    atomic(marker, lambda p: p.write_text(data, encoding="utf-8"))


def intact(marker, key, files):
    try:
        return json.loads(marker.read_text(encoding="utf-8")) == [
            key,
            [digest(p) for p in files],
        ]
    except (OSError, ValueError):
        return False


def account_call():
    day = dt.datetime.now(timezone(timedelta(hours=9))).strftime("%Y%m%d")
    count = CACHE / "quota" / (day + ".txt")
    used = int(count.read_text(encoding="utf8")) if count.exists() else 0
    if used >= 9000:
        raise RuntimeError("Local KRX daily budget reached. Resume tomorrow.")
    atomic(count, lambda path: path.write_text(str(used + 1), encoding="utf8"))


KRX_BASE = "https://data-dbg.krx.co.kr/svc/apis/"
KRX_ENDPOINTS = {
    KRX_BASE + group + "/" + name: name for name, group in SERVICES.items()
}
REDIRECT_DELAYS = (60, 300, 900, 3600)


def redirect_kind(url, location):
    """Classify only. Never log or send credentials to a Location URI."""
    if not location:
        return "missing"
    try:
        target = urlsplit(urljoin(url, location))
        if target.scheme != "https":
            return "non-https"
        if target.netloc.lower() != urlsplit(url).netloc.lower():
            return "different-origin"
        return "same-origin"
    except ValueError:
        return "invalid"


def retry_after(value, now):
    value = (value or "").strip()
    if value.isascii() and value.isdigit():
        return int(value) if len(value) <= 8 else 86401
    if value:
        try:
            when = parsedate_to_datetime(value)
            return max(0, ceil((when - now).total_seconds()))
        except (TypeError, ValueError, OverflowError):
            pass
    return 0


def request(url, **kwargs):
    method = "POST" if "json" in kwargs else "GET"
    service = KRX_ENDPOINTS.get(url) if method == "GET" else None
    redirects = failures = 0
    day = kwargs.get("params", {}).get("basDd", "")
    label = f"{service} {day}" if service else "API"
    while True:
        time.sleep(1 + failures * 4)
        if service:
            account_call()
        try:
            r = requests.request(
                method, url, timeout=(10, 45), allow_redirects=False, **kwargs
            )
            if r.status_code == 200:
                data = r.json()
                if redirects:
                    print(f"KRX resumed {label}", flush=True)
                return data
        except requests.RequestException:
            failures += 1
            if failures >= 3:
                raise RuntimeError(f"{label} unavailable after retries") from None
            continue

        if r.status_code == 307 and service:
            kind = redirect_kind(url, r.headers.get("Location"))
            if redirects == len(REDIRECT_DELAYS):
                raise RuntimeError(
                    f"KRX HTTP 307 {label} target={kind} retries exhausted"
                )
            now = dt.datetime.now(timezone(timedelta(hours=9)))
            delay = max(
                REDIRECT_DELAYS[redirects],
                retry_after(r.headers.get("Retry-After"), now),
            )
            if delay > 86400:
                raise RuntimeError(f"KRX HTTP 307 {label} Retry-After exceeds one day")
            redirects += 1
            resume = now + timedelta(seconds=delay)
            print(
                f"KRX HTTP 307 {label} target={kind} retry {redirects}/{len(REDIRECT_DELAYS)} at {resume:%Y-%m-%d %H:%M:%S} KST",
                flush=True,
            )
            time.sleep(delay)
            # Reissue the original GET. No redirect target or response data is trusted.
            continue
        if r.status_code not in (429, 500, 502, 503, 504):
            raise RuntimeError(f"{label} HTTP {r.status_code}")
        failures += 1
        if failures >= 3:
            raise RuntimeError(f"{label} HTTP {r.status_code} after retries")
        delay = retry_after(r.headers.get("Retry-After"), dt.datetime.now(timezone.utc))
        if delay > 86400:
            raise RuntimeError(
                f"{label} HTTP {r.status_code} Retry-After exceeds one day"
            )
        if delay:
            time.sleep(delay)


def official(service, day):
    group = SERVICES[service]
    dt.datetime.strptime(day, "%Y%m%d")
    path = CACHE / "official" / day / service
    files = [path.with_suffix(e) for e in (".csv", ".parquet")]
    marker = path.with_suffix(".json")
    if intact(marker, day, files):
        return pd.read_parquet(files[1])
    data = request(
        f"{KRX_BASE}{group}/{service}",
        params={"basDd": day},
        headers={"AUTH_KEY": os.environ["KRX_API_KEY"]},
    )
    f = pd.DataFrame(data.get("OutBlock_1", []))
    check(not f.empty, service + " empty " + day)
    if group == "idx":
        keys = ["IDX_NM", "CLSPRC_IDX"]
    elif service.endswith("info"):
        keys = ["ISU_SRT_CD", "LIST_DD"]
    else:
        keys = ["ISU_CD", "ACC_TRDVOL", "ACC_TRDVAL"]
    check(
        not f[keys].isna().any().any() and not f[keys[0]].duplicated().any(),
        service + " schema",
    )
    if "BAS_DD" in f:
        check(f.BAS_DD.astype(str).str.replace("/", "").eq(day).all(), "wrong base day")
    if group == "sto":
        f = f[f[keys[0]].isin(CODES)].copy()
        check(not f.empty, "universe missing " + service)
    seal(marker, day, pair(path, f))
    return f


def listings(days):
    result = {}
    for day in days:
        for name in list(SERVICES)[:2]:
            for row in official(name, day).itertuples():
                code = row.ISU_SRT_CD
                date = pd.Timestamp(row.LIST_DD).strftime("%Y%m%d")
                check(date <= day, "invalid listing")
                result[code] = min(date, result.get(code, date))
    return result


class KisReader:
    """Production KRX data only. One historical window per query."""

    def __init__(self):
        self.key = os.environ["KIS_APP_KEY"]
        self.secret = os.environ["KIS_APP_SECRET"]
        self.token = None
        self.until = 0

    def daily(self, code, day):
        if time.monotonic() >= self.until:
            auth = request(
                KIS + "/oauth2/tokenP",
                json=dict(
                    grant_type="client_credentials",
                    appkey=self.key,
                    appsecret=self.secret,
                ),
            )
            self.token = auth["access_token"]
            self.until = time.monotonic() + int(auth["expires_in"]) - 90
        data = request(
            KIS + "/uapi/domestic-stock/v1/quotations/investor-trade-by-stock-daily",
            headers=dict(
                appkey=self.key,
                appsecret=self.secret,
                authorization="Bearer " + self.token,
                tr_id="FHPTJ04160001",
                custtype="P",
            ),
            params=dict(
                FID_COND_MRKT_DIV_CODE="J",
                FID_INPUT_ISCD=code,
                FID_INPUT_DATE_1=day,
                FID_ORG_ADJ_PRC="",
                FID_ETC_CLS_CODE="",
            ),
        )
        check(data.get("rt_cd") == "0", "KIS response rejected")
        for name in ("output2", "output1"):
            rows = data.get(name, [])
            f = pd.DataFrame(rows if isinstance(rows, list) else [rows])
            if {"stck_bsop_date", "frgn_ntby_qty", "orgn_ntby_qty"} <= set(f):
                f = f.rename(
                    columns={
                        "stck_bsop_date": "date",
                        "frgn_ntby_qty": "foreign",
                        "orgn_ntby_qty": "institution",
                    }
                )
                for k in ["date", "foreign", "institution"]:
                    f[k] = pd.to_numeric(f[k], errors="raise")
                check(
                    not f.date.duplicated().any()
                    and f.date.max() <= int(day)
                    and not f[["date", "foreign", "institution"]].isna().any().any(),
                    "invalid KIS dates or values",
                )
                return f
        raise ValueError("KIS daily rows missing")


def compare(reader, code, day):
    f = reader.daily(code, day)
    root = CACHE / "kis" / day / code
    pair(root, f)
    path = CACHE / "krx" / f"{code}_{day[:4]}.csv"
    both = pd.read_csv(path).merge(
        f, on="date", suffixes=("_krx", "_kis"), validate="1:1"
    )
    check(not both.empty, "no common trading day")
    for k in ("foreign", "institution"):
        both[k + "_delta"] = both[k + "_kis"] - both[k + "_krx"]
    pair(root.with_name(code + "_comparison"), both)
    print(
        code,
        "KIS common",
        len(both),
        "differences",
        both.filter(regex="_delta$").ne(0).any(axis=1).sum(),
    )
