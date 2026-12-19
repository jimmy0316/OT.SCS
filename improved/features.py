import numpy as np
import pandas as pd

from collect import DATA, universe
from engine import COSTS, outcome

TECH = ["macd", "hist", "rsi", "vol", "mom", "trend", "turnover", "range20"]
KR = TECH + ["relative", "index60", "amount_proxy"]


def read(code):
    f = (
        pd.read_csv(DATA / f"{code}.csv")
        .set_index("date", verify_integrity=True)
        .sort_index()
    )
    assert (f.close > 0).all() and f.notna().all().all()
    return f.loc[20150101:20261218]


def build(out, shoulder=False):
    markets = {k: read(v).close for k, v in [("KS", "KOSPI"), ("KQ", "KOSDAQ")]}
    calendar = markets["KS"].index
    assert calendar.equals(markets["KQ"].index)
    panel = {d: {} for d in calendar}
    frames = []
    quality = []
    for name, ticker in universe.items():
        code, market = ticker.split(".")
        f = read(code)
        assert f.index.equals(calendar[calendar >= f.index.min()])
        c = f.close
        hi = f[["open", "close", "high"]].max(axis=1)
        lo = f[["open", "close", "low"]].min(axis=1)
        bad = (hi != f.high) | (lo != f.low)
        # Zero volume represents no print. Never use the intraday range to rank or block orders.
        f["tradable"] = (
            (f.volume > 0)
            & (f.open > 0)
            & ((f.open / c.shift() - 1).abs().fillna(0) < 0.295)
        )
        quality.append(
            [
                code,
                name,
                f.index.min(),
                f.index.max(),
                len(f),
                sum(bad & f.tradable),
                sum(~f.tradable),
            ]
        )
        f["high"], f["low"] = hi, lo
        m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
        h = m - m.ewm(span=9, adjust=False).mean()
        f["macd"] = m / c
        f["hist"] = h / c
        f["rsi"] = (
            c.diff().clip(lower=0).rolling(14).sum() / c.diff().abs().rolling(14).sum()
        )
        f["vol"] = c.pct_change().rolling(20).std()
        f["mom"] = c.pct_change(20)
        f["trend"] = c / c.rolling(200).mean() - 1
        f["turnover"] = f.volume / f.volume.rolling(20).mean()
        f["range20"] = hi.rolling(20).max() / lo.rolling(20).min() - 1
        index = markets[market]
        f["relative"] = f.mom - index.pct_change(20)
        f["index60"] = index.pct_change(60)
        f["amount_proxy"] = np.log1p(c * f.volume)
        mid = c.rolling(20).mean()
        width = 2 * c.rolling(20).std(ddof=0)
        f["bb"] = (
            (c < mid - width).shift(1, fill_value=False)
            & (c >= mid - width)
            & (f.trend > 0)
        )
        f["candidate"] = (
            ((h > 0) & (h.shift() <= 0))
            | ((h > 0) & (h.diff() > 0))
            | ((m > 0) & (m.shift() <= 0))
        )
        f["cross"] = (h < 0) & (h.shift() >= 0)
        f["zero"] = (m < 0) & (m.shift() >= 0)
        f["weak"] = (h.diff() < 0) & (h.diff().shift() < 0)
        f["bb_sell"] = (c > mid + width) & (c.shift() <= (mid + width).shift())
        f["sell"] = f.cross | f.bb_sell
        f["code"] = code
        f["market"] = market
        f = f.reset_index()
        bars = list(f.itertuples(index=False))
        for b in bars:
            panel[b.date][code] = b
        ok = np.isfinite(f[KR]).all(axis=1) & f.tradable & (f.candidate | f.bb)
        g = f[ok].copy()
        g[["end", "profit"]] = [
            outcome(bars, i, sum(COSTS["base"]), shoulder) for i in g.index
        ]
        frames.append(g)
    pd.DataFrame(
        quality,
        columns=["code", "name", "start", "end", "rows", "adjusted_bounds", "blocked"],
    ).to_csv(out / "coverage.csv", index=False)
    return (
        panel,
        pd.concat(frames).sort_values(["date", "code"]).reset_index(drop=True),
        calendar,
    )
