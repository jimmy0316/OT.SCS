"""Local collection; do not publish raw licensed data."""
import argparse
import os
import time
import subprocess
import sys
import hashlib
import json
from pathlib import Path
import pandas as pd
from phase4_data import CODES, CACHE, save

def validate(frame):
    if frame.empty or frame.index.has_duplicates or frame.isna().any().any():
        raise ValueError("Empty, duplicate or missing data")
    if not (frame["전체"] == 0).all():
        raise ValueError("Net total is not zero")
    if not (frame.drop(columns="전체").sum(axis=1) == 0).all():
        raise ValueError("Investor totals do not balance")

def collect(code, year, end):
    from pykrx import stock
    start = f"{year}0101"
    root = CACHE / "windows_raw" / f"{code}_{year}"
    marker = root / "complete"
    paths = [root / (k + ext) for k in ("volume","value","quote") for ext in (".csv",".parquet")]
    normalized = CACHE / "krx" / f"{code}_{year}.csv"
    if marker.exists() and marker.read_text(encoding='utf-8') == end and all(p.exists() for p in paths) and normalized.exists():
        for k in ("volume","value"):
            validate(pd.read_parquet(root / (k + ".parquet")))
        q = pd.read_parquet(root / "quote.parquet")
        z = pd.read_csv(normalized)
        v = pd.read_parquet(root / "volume.parquet")
        a = pd.read_parquet(root / "value.parquet")
        if v.index.equals(a.index) and v.index.equals(q.index) and len(z)==len(v) and not z.isna().any().any():
            return
    marker.unlink(missing_ok=True)
    frames = {}
    for name, fn in (("volume", stock.get_market_trading_volume_by_date),
                     ("value", stock.get_market_trading_value_by_date),
                     ("quote", stock.get_market_ohlcv_by_date)):
        time.sleep(2)
        frames[name] = fn(start,end,code,**({"adjusted":False} if name=="quote" else {"on":"순매수"}))
    v, a, q = (frames[k] for k in ("volume","value","quote"))
    validate(v)
    validate(a)
    if not v.index.equals(a.index) or q.index.has_duplicates:
        raise ValueError("Date mismatch")
    if not v.index.equals(q.index):
        raise ValueError("Quote date mismatch")
    z = pd.DataFrame({"foreign":v["외국인합계"],"institution":v["기관합계"],
                      "shares":q["거래량"],"amount":q["거래대금"],
                      "foreign_value":a["외국인합계"],"institution_value":a["기관합계"]})
    if z.isna().any().any() or (z[["shares","amount"]]<0).any().any():
        raise ValueError("Invalid quote")
    root.mkdir(parents=True,exist_ok=True)
    for k, f in frames.items():
        f.to_csv(root / (k+".csv"),encoding="utf-8-sig")
        f.to_parquet(root / (k+".parquet"))
    z["date"] = pd.to_datetime(z.index).strftime("%Y%m%d").astype(int)
    save(z, normalized)
    marker.write_text(end, encoding='utf-8')

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot",action="store_true")
    p.add_argument("--job", nargs=2, metavar=("CODE","YEAR"))
    p.add_argument("--delay", type=float, default=3)
    p.add_argument("--end",default="20261218")
    args = p.parse_args()
    if not all(os.environ.get(k) for k in ("KRX_ID","KRX_PW")):
        raise SystemExit("Set KRX_ID and KRX_PW in this session")
    if args.job:
        collect(args.job[0], int(args.job[1]), min(args.job[1]+"1231",args.end))
        return
    jobs = [("005380",2020),("000660",2021)] if args.pilot else [(s,y) for s in CODES for y in range(2015,int(args.end[:4])+1)]
    failures = []
    for s,y in jobs:
        end = min(f"{y}1231",args.end)
        for attempt in range(3):
            try:
                # Fresh interpreter obtains a fresh login for each job.
                subprocess.run([sys.executable,"-X","utf8",__file__,"--job",s,str(y),"--end",end],check=True,timeout=300)
                time.sleep(max(3,args.delay))
                print(s,y,"OK",flush=True)
                break
            except Exception as e:
                print(s,y,type(e).__name__,flush=True)
                time.sleep(5*(attempt+1))
        else:
            failures.append((s,y))
    save(pd.DataFrame(failures,columns=["code","year"]),CACHE/"windows_failures.csv")
    if failures:
        raise SystemExit("Some jobs failed; see windows_failures.csv")

if __name__ == "__main__":
    main()
