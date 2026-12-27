"""Download daily bars without importing the legacy engine."""

import ast
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
source = ast.parse((ROOT.parent / "src/fuant_v8_fixed.py").read_text(encoding="utf-8"))
universe = next(
    ast.literal_eval(n.value)
    for n in source.body
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "ticker_map"
)
symbols = [s.split(".")[0] for s in universe.values()] + ["KOSPI", "KOSDAQ"]


def latest_day():
    import requests

    r = requests.get(
        "https://fchart.stock.naver.com/sise.nhn",
        params=dict(symbol="KOSPI", timeframe="day", count=10, requestType=0),
        timeout=20,
    )
    r.raise_for_status()
    # The date and separator are ASCII even on an EUC-KR response.
    days = re.findall(
        rb"""<item\b[^>]*\bdata\s*=\s*["']([0-9]{8})\|""", r.content, re.I
    )
    if not days:
        raise ValueError("No KOSPI dates in chart response")
    return max(days).decode("ascii")


def get(code):
    path = DATA / f"{code}.csv"
    if path.exists():
        return
    for count in [5000, 4000, 3000, 2500, 2000]:
        url = f"https://fchart.stock.naver.com/sise.nhn?symbol={code}&timeframe=day&count={count}&requestType=0"
        result = subprocess.run(
            ["curl", "-fsSL", "--max-time", "18", url], check=False, capture_output=True
        )
        rows = re.findall(
            r'<item data="([^"]+)"', result.stdout.decode("euc-kr", "ignore")
        )
        if len(rows) > 250 and result.returncode == 0:
            df = pd.DataFrame(
                [x.split("|") for x in rows],
                columns=["date", "open", "high", "low", "close", "volume"],
            )
            print(code, len(df), df.date.min(), df.date.max(), flush=True)
            df.to_csv(path, index=False)
            return
    raise ValueError(code)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(get, symbols))
