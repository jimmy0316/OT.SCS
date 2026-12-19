"""Optional source adapters. Only normalized data are cached."""

import io
import json
import os
import time
import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
import pandas as pd
import numpy as np
from collect import DATA, symbols
from features import read

CACHE = DATA / "phase4"
END = 20251231
CODES = symbols[:-2]
SERIES = ["CPIAUCSL", "UNRATE", "FEDFUNDS"]


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def request(url, params):
    for delay in (1, 3, 6):
        try:
            with urllib.request.urlopen(
                url + "?" + urllib.parse.urlencode(params), timeout=50
            ) as r:
                return r.read()
        except OSError:
            time.sleep(delay)
    raise RuntimeError(
        "Request failed at " + url + " (check access and quota)"
    ) from None


def valid_pair(path):
    from market_sources import intact

    return intact(path.with_suffix(".json"), END, [path, path.with_suffix(".parquet")])


def publish(df, path):
    from market_sources import pair, seal

    seal(path.with_suffix(".json"), END, pair(path, df))


def dart():
    key = os.environ["DART_API_KEY"]
    raw = request("https://opendart.fss.or.kr/api/corpCode.xml", dict(crtfc_key=key))
    if not zipfile.is_zipfile(io.BytesIO(raw)):
        raise ValueError("OpenDART corpCode lookup failed")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        root = ET.fromstring(z.read("CORPCODE.xml"))
    ids = {
        n.findtext("stock_code", "").strip(): n.findtext("corp_code")
        for n in root.findall("list")
    }
    for s in CODES:
        path = CACHE / "dart" / f"{s}.csv"
        if valid_pair(path):
            continue
        rows = []
        page = 1
        while True:
            time.sleep(0.25)
            response = json.loads(
                request(
                    "https://opendart.fss.or.kr/api/list.json",
                    dict(
                        crtfc_key=key,
                        corp_code=ids[s],
                        bgn_de="20150101",
                        end_de=END,
                        last_reprt_at="N",
                        page_count=100,
                        page_no=page,
                    ),
                )
            )
            if response.get("status") != "000":
                raise ValueError(f"OpenDART {s} status {response.get('status')}")
            rows.extend(
                (int(r["rcept_dt"]), r["rcept_no"], r["report_nm"])
                for r in response["list"]
            )
            if page >= int(response["total_page"]):
                break
            page += 1
        if len(rows) != int(response["total_count"]):
            raise ValueError("Incomplete DART pagination")
        df = pd.DataFrame(rows, columns=["date", "id", "name"])
        if df.id.duplicated().any():
            raise ValueError("Duplicate filing")
        if not df.date.between(20150101, END).all() or df.isna().any().any():
            raise ValueError("DART invalid records")
        publish(df, path)


def alfred():
    for name in SERIES:
        path = CACHE / "macro" / f"{name}.csv"
        if valid_pair(path):
            continue
        params = dict(
            series_id=name,
            api_key=os.environ["FRED_API_KEY"],
            file_type="json",
            observation_start="2013-01-01",
            observation_end="2025-12-31",
            realtime_start="2014-01-01",
            realtime_end="2025-12-31",
            output_type=1,
            limit=100000,
        )
        response = json.loads(
            request("https://api.stlouisfed.org/fred/series/observations", params)
        )
        rows = response["observations"]
        if len(rows) != int(response["count"]) or not rows:
            raise ValueError("Incomplete ALFRED history")
        df = pd.DataFrame(rows)
        if (
            df.duplicated(["date", "realtime_start"]).any()
            or (df.realtime_start > df.realtime_end).any()
        ):
            raise ValueError("Invalid ALFRED intervals")
        publish(df, path)


def krx():
    from pykrx import stock

    for s in CODES:
        bars = read(s)
        for y in range(int(bars.index.min()) // 10000, 2026):
            path = CACHE / "krx" / f"{s}_{y}.csv"
            if path.exists():
                continue
            start, end = f"{y}0101", f"{y}1231"
            time.sleep(1)
            flow = stock.get_market_trading_volume_by_date(start, end, s, on="순매수")
            time.sleep(1)
            quote = stock.get_market_ohlcv_by_date(start, end, s, adjusted=False)
            if flow.empty or quote.empty:
                if not (bars.loc[int(start) : int(end), "volume"] > 0).any():
                    continue
                raise ValueError(f"Empty KRX response {s} {y}")
            frame = flow[["외국인합계", "기관합계"]].join(
                quote[["거래량", "거래대금"]], how="inner"
            )
            frame.columns = ["foreign", "institution", "shares", "amount"]
            frame["date"] = pd.to_datetime(frame.index).strftime("%Y%m%d").astype(int)
            if (
                frame.empty
                or frame.date.duplicated().any()
                or not frame.date.between(int(start), int(end)).all()
            ):
                raise ValueError(f"Invalid KRX history {s} {y}")
            save(frame, path)


def vintage(rows, days):
    # Last observation actually known strictly before the signal date.
    rows = rows.copy()
    for col in ["date", "realtime_start", "realtime_end"]:
        rows[col] = rows[col].astype(str).str.replace("-", "").astype(int)
    rows["value"] = pd.to_numeric(rows.value, errors="coerce")
    rows = rows.dropna(subset=["value"]).sort_values(["date", "realtime_start"])
    vals = []
    obs = rows.date.to_numpy()
    start = rows.realtime_start.to_numpy()
    end = rows.realtime_end.to_numpy()
    values = rows.value.to_numpy()
    for day, previous in zip(
        days,
        (pd.to_datetime(days.astype(str)) - pd.Timedelta(days=1))
        .strftime("%Y%m%d")
        .astype(int),
    ):
        hits = np.flatnonzero((start < day) & (end >= previous) & (obs < day))
        vals.append(values[hits[-1]] if len(hits) else np.nan)
    return pd.Series(vals, index=days)


def events(rows, days):
    # Weekend and after-close notices first enter the next trading session.
    pos = np.searchsorted(days, rows.date.to_numpy(), side="right")
    names = rows.name.astype(str)
    df = pd.DataFrame(index=days)
    for key, rule in {
        "notices": "",
        "contract": "공급계약|판매계약",
        "capital": "유상증자|전환사채",
        "correction": "정정",
        "earnings": "영업실적|잠정실적",
    }.items():
        df[key] = (
            pd.Series(
                np.bincount(pos[names.str.contains(rule)], minlength=len(days) + 1)[
                    : len(days)
                ],
                index=days,
            )
            .rolling(20, min_periods=1)
            .sum()
        )
    return df


def flows(rows, days):
    z = rows.set_index("date", verify_integrity=True).reindex(days)
    z = z[z.shares > 0]
    vol = z.shares
    result = pd.DataFrame(index=days)
    for key in ["foreign", "institution"]:
        for window in (1, 5, 20):
            result[key + str(window)] = (
                z[key].rolling(window).sum() / vol.rolling(window).sum()
            )
    result["amount"] = np.log1p(z.amount.where(z.amount > 0))
    return result.ffill().shift(1)


def enrich(f, days):
    days = days[days <= END]
    blocks = {"M0": [], "M4": ["relative", "index60", "amount_proxy"]}
    panel = []
    flow_ready = all(any((CACHE / "krx").glob(s + "_*.csv")) for s in CODES)
    dart_ready = all((CACHE / "dart" / f"{s}.csv").exists() for s in CODES)
    for s in CODES:
        x = pd.DataFrame(index=days)
        if flow_ready:
            # Header-only years describe zero trades, not zero investor flows.
            parts = [pd.read_csv(p) for p in sorted((CACHE / "krx").glob(s + "_*.csv"))]
            nonempty = [part for part in parts if not part.empty]
            if not nonempty:
                raise ValueError(f"{s}: no active KRX history")
            z = pd.concat(nonempty, ignore_index=True)
            active = read(s).volume.reindex(days).fillna(0) > 0
            valid = z.dropna(subset=["foreign", "institution", "shares", "amount"])
            missing = active & ~days.isin(valid.loc[valid.shares > 0, "date"])
            if missing.any():
                raise ValueError(
                    f"{s}: KRX history missing {missing.sum()} active sessions"
                )
            x = x.join(flows(z, days))
            blocks["M1"] = ["foreign1", "foreign5", "foreign20"]
            blocks["M2"] = ["institution1", "institution5", "institution20"]
            blocks["M3"] = blocks["M1"] + blocks["M2"]
            blocks["M4"] = ["relative", "index60", "amount"]
        if dart_ready:
            e = events(pd.read_csv(CACHE / "dart" / f"{s}.csv"), days)
            blocks["M5"] = list(e)
            x = x.join(e)
        x["code"] = s
        panel.append(x.rename_axis("date").reset_index())
    f = f.merge(pd.concat(panel), on=["code", "date"], validate="many_to_one")
    if all((CACHE / "macro" / f"{k}.csv").exists() for k in SERIES):
        for k in SERIES:
            m = vintage(pd.read_csv(CACHE / "macro" / f"{k}.csv"), days)
            if m.isna().any():
                raise ValueError("ALFRED coverage gap " + k)
            f[k] = f.date.map(m)
        blocks["M6"] = SERIES
    sector = CACHE / "sector.csv"
    if sector.exists():
        index = pd.read_csv(sector, dtype={"code": str})
        f = f.merge(
            index[["date", "code", "sector_return20"]],
            on=["date", "code"],
            how="left",
            validate="many_to_one",
        )
        f["sector_relative"] = f.mom - f.sector_return20
        blocks["M4"].append("sector_relative")
    if "M3" in blocks:
        blocks["M7"] = blocks["M3"] + blocks["M4"]
    if all(k in blocks for k in ["M7", "M5", "M6"]):
        blocks["M8"] = blocks["M7"] + blocks["M5"] + blocks["M6"]
    return f, blocks
