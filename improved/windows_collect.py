"""Windows Phase 4 collector. All provider data stay under ignored data/."""

import argparse
import contextlib
import datetime as dt
import multiprocessing as mp
import os
import time
import pandas as pd
import numpy as np
import phase4_data as p4
from collect import DATA, get
from phase4_data import CODES, CACHE, save
from market_sources import (
    SERVICES,
    official,
    listings,
    KisReader,
    compare,
    check,
    pair,
    intact,
    seal,
)

NAMES = ("volume", "value", "quote")


def validate(f):
    cols = ["기관합계", "외국인합계", "기타법인", "개인", "전체"]
    check(set(f) == set(cols) and not f.empty, "investor schema")
    check(not f.index.has_duplicates and not f.isna().any().any(), "duplicate or null")
    check(
        np.isfinite(f.to_numpy()).all() and (f % 1 == 0).all().all(),
        "non-integral values",
    )
    check(f["전체"].eq(0).all() and f.sum(axis=1).eq(0).all(), "investor imbalance")


def normalize(frames, start, end, expected):
    v, a, q = frames
    validate(v)
    validate(a)
    check(v.index.equals(a.index) and v.index.equals(q.index), "dates differ")
    check(
        isinstance(v.index, pd.DatetimeIndex) and v.index.is_monotonic_increasing,
        "unordered",
    )
    dates = v.index.strftime("%Y%m%d")
    check(dates.min() >= start and dates.max() <= end, "outside request")
    z = pd.DataFrame(
        dict(
            foreign=v["외국인합계"],
            institution=v["기관합계"],
            shares=q["거래량"],
            amount=q["거래대금"],
            foreign_value=a["외국인합계"],
            institution_value=a["기관합계"],
            date=dates.astype(int),
        )
    )
    check(
        np.isfinite(z.to_numpy()).all() and z[["shares", "amount"]].ge(0).all().all(),
        "invalid quotes",
    )
    check(
        (z.foreign.abs() <= z.shares).all() and (z.institution.abs() <= z.shares).all(),
        "flow exceeds volume",
    )
    check(
        not set(expected).difference(z.loc[z.shares > 0, "date"]),
        "missing active dates",
    )
    return z.reset_index(drop=True)


def job(code, year, start, end, expected, fetch):
    root = CACHE / "windows_raw" / f"{code}_{year}"
    out = CACHE / "krx" / f"{code}_{year}"
    files = [
        base.with_suffix(ext)
        for base in [*(root / n for n in NAMES), out]
        for ext in (".csv", ".parquet")
    ]
    marker = root / "complete"
    key = [2, code, start, end]
    if intact(marker, key, files):
        cached = pd.read_parquet(files[-1])
        if set(expected) <= set(cached.loc[cached.shares > 0, "date"]):
            return "cached"
    # Upgrade pilot data only after verifying all representations.
    legacy = False
    if marker.exists() and marker.stat().st_size == 8:
        try:
            check(marker.read_bytes() == end.encode(), "old range")
            frames = [pd.read_parquet(p) for p in files[1:6:2]]
            z = normalize(frames, start, end, expected)
            for f, path in zip(frames, files[:6:2]):
                pd.testing.assert_frame_equal(
                    f,
                    pd.read_csv(path, index_col=0, parse_dates=True),
                    check_freq=False,
                    check_dtype=False,
                    check_exact=True,
                )
            pd.testing.assert_frame_equal(
                z, pd.read_csv(files[6]), check_dtype=False, check_exact=True
            )
            legacy = True
        except Exception:
            pass
    if not legacy:
        frames = fetch(code, start, end)
        z = normalize(frames, start, end, expected)
    marker.unlink(missing_ok=True)
    for name, f in zip(NAMES, frames):
        pair(root / name, f, index=True)
    pair(out, z)
    seal(marker, key, files)
    return "upgraded" if legacy else "saved"


def download(code, start, end, delay):
    # PyKRX 1.2.10 prints login identifiers on import. Keep them out of logs.
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(
        sink
    ), contextlib.redirect_stderr(sink):
        from pykrx import stock
        from pykrx.website.comm.auth import get_auth_session

        result = []
        for fn in (
            stock.get_market_trading_volume_by_date,
            stock.get_market_trading_value_by_date,
            stock.get_market_ohlcv_by_date,
        ):
            time.sleep(delay)
            if not get_auth_session():
                raise PermissionError("KRX login")
            frame = fn(
                start,
                end,
                code,
                **({"on": "순매수"} if len(result) < 2 else {"adjusted": False}),
            )
            check(not frame.empty, "empty KRX response")
            result.append(frame)
        return result


class Worker:
    pool = None

    def __init__(self, delay):
        self.delay = delay

    def close(self):
        if self.pool:
            self.pool.terminate()
            self.pool.join()
            self.pool = None

    def __call__(self, *args):
        if not self.pool:
            self.pool = mp.get_context("spawn").Pool(1)
        try:
            return self.pool.apply_async(download, (*args, self.delay)).get(300)
        except Exception:
            self.close()
            raise


def schedule(code, listing, days, active, end):
    for year in range(2015, int(end[:4]) + 1):
        stop = min(end, f"{year}1231")
        start = max(listing, f"{year}0101")
        if start <= stop and any(start <= d <= stop for d in days):
            yield code, year, start, stop, [
                int(d) for d in active if start <= d <= stop
            ]


def bars(code, end):
    get(code)
    f = (
        pd.read_csv(DATA / f"{code}.csv", dtype={"date": str})
        .set_index("date", verify_integrity=True)
        .sort_index()
    )
    return f.loc["20150101":end]


def history(end):
    market = bars("KOSPI", end)
    days = list(market.index)
    check(
        days
        and days[0] == "20150102"
        and (pd.Timestamp(end) - pd.Timestamp(days[-1])).days < 8,
        "check KOSPI coverage",
    )
    check(bars("KOSDAQ", end).index.equals(market.index), "KOSDAQ calendar gap")
    year_ends = list({d[:4]: d for d in days}.values())
    listed = listings(year_ends)
    jobs = []
    for code in CODES:
        f = bars(code, end)
        active = list(f.index[f.volume > 0])
        check(code in listed or active, "no listing evidence " + code)
        # Market transfers can reset LIST_DD. Earlier actual trades take precedence.
        first = min([listed.get(code, "99991231")] + active[:1])
        check(
            first > days[-1]
            or (
                not f.empty
                and f.index.max() == days[-1]
                and f.index.min() <= max(days[0], first)
            ),
            "check base bars " + code,
        )
        check(
            f.index.equals(market.index[market.index >= f.index.min()]),
            "base calendar gap " + code,
        )
        jobs.extend(schedule(code, first, days, active, end))
    return jobs, days


def run(jobs, worker):
    failures = []
    path = CACHE / "windows_failures.csv"
    consecutive = 0
    for i, args in enumerate(jobs, 1):
        for attempt in range(3):
            try:
                status = job(*args, worker)
                print(i, len(jobs), *args[:2], status, flush=True)
                consecutive = 0
                break
            except Exception as e:
                cause = (
                    str(e)
                    if type(e) == ValueError
                    and str(e)
                    in (
                        "missing active dates",
                        "investor imbalance",
                        "dates differ",
                        "empty KRX response",
                        "flow exceeds volume",
                        "outside request",
                    )
                    else type(e).__name__
                )
                print(*args[:2], cause, flush=True)
                if isinstance(e, (PermissionError, OSError)) and not isinstance(
                    e, TimeoutError
                ):
                    raise
                if attempt < 2:
                    time.sleep(10 * 2**attempt)
        else:
            consecutive += 1
            failures.append((*args[:2], cause))
            save(pd.DataFrame(failures, columns=["code", "year", "reason"]), path)
            if consecutive >= 3:
                raise RuntimeError("three consecutive failures")
    save(pd.DataFrame(failures, columns=["code", "year", "reason"]), path)
    check(not failures, "see windows_failures.csv")


def daily():
    # Keep daily snapshots apart from frozen research data.
    from collect import latest_day

    day = latest_day()
    for name in SERVICES:
        official(name, day)
    reader = KisReader()
    with contextlib.closing(Worker(3)) as worker:
        for code in CODES:
            root = CACHE / "daily" / day / code
            marker = root.with_suffix(".json")
            files = [root.with_suffix(e) for e in (".csv", ".parquet")]
            if intact(marker, day, files):
                continue
            z = normalize(worker(code, day, day), day, day, [])
            other = reader.daily(code, day)
            both = z.merge(other, on="date", suffixes=("_krx", "_kis"), validate="1:1")
            check(len(both) == 1, "KIS day unavailable")
            for k in ("foreign", "institution"):
                both[k + "_delta"] = both[k + "_kis"] - both[k + "_krx"]
            seal(marker, day, pair(root, both))
            print(day, code, "saved", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--delay", type=int, choices=range(3, 31), default=3)
    parser.add_argument("--end", default="20261218")
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=["flow", "official", "dart", "alfred", "kis"],
        default=["flow"],
    )
    parser.add_argument(
        "--from-day", help="Collect all seven services on each market day from YYYYMMDD"
    )
    parser.add_argument("--daily", action="store_true")
    a = parser.parse_args()
    if a.daily:
        return daily()
    end = a.end
    dt.datetime.strptime(end, "%Y%m%d")
    check(
        len(end) == 8 and "20150102" <= end <= dt.date.today().strftime("%Y%m%d"),
        "invalid end",
    )
    check(len(set(CODES)) == len(CODES) == 38, "unexpected universe")
    DATA.mkdir(exist_ok=True)
    if a.pilot:
        jobs = [
            ("005380", 2020, "20200101", "20201231", []),
            ("000660", 2021, "20210101", "20211231", []),
        ]
        days = ["20201230"]
    elif "flow" in a.sources:
        jobs, days = history(end)
    elif a.from_day:
        days = list(bars("KOSPI", end).index)
    else:
        days = [end]
    if "flow" in a.sources:
        check(
            os.getenv("KRX_ID") and os.getenv("KRX_PW"), "KRX login settings required"
        )
        with contextlib.closing(Worker(a.delay)) as worker:
            run(jobs, worker)
    if "official" in a.sources:
        selected = [d for d in days if d >= a.from_day] if a.from_day else days[-1:]
        check(selected, "no dates selected")
        for day in selected:
            for service in SERVICES:
                print(day, service, len(official(service, day)), flush=True)
    if "dart" in a.sources:
        p4.dart()
    if "alfred" in a.sources:
        p4.alfred()
    if "kis" in a.sources:
        reader = KisReader()
        for code in (["005380"] if a.pilot else CODES):
            compare(reader, code, days[-1])
    print("Completed", *a.sources)


if __name__ == "__main__":
    main()
