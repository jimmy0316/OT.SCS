"""Optional recent flow snapshot. Do not backfill missing history."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from collect import DATA, symbols


def fetch(s):
    path = DATA / f"flow_{s}.csv"
    if path.exists():
        return
    url = f"https://m.stock.naver.com/api/stock/{s}/trend?pageSize=60&page=1"
    raw = subprocess.check_output(
        ["curl", "-fsSL", "--max-time", "30", "--retry", "1", url]
    )
    f = pd.DataFrame(json.loads(raw))[
        [
            "bizdate",
            "foreignerPureBuyQuant",
            "organPureBuyQuant",
            "accumulatedTradingVolume",
            "closePrice",
        ]
    ]
    f.columns = ["date", "foreign", "institution", "shares", "price"]
    for k in f.columns[1:]:
        f[k] = pd.to_numeric(f[k].str.replace(",", ""), errors="coerce")
    f.sort_values("date").to_csv(path, index=False)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, symbols[:-2]))
