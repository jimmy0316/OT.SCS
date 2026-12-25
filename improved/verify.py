"""Independent accounting checks over all exported ledgers, including random controls."""

from pathlib import Path
import pandas as pd
import numpy as np
from features import read
from engine import CAPITAL, COSTS


def verify(root):
    summary = pd.read_csv(root / "summary.csv")
    assert len(summary) == 117
    folds = pd.read_csv(root / "folds.csv")
    assert (folds.train_end < folds.inner_year * 10000 + 101).all()
    assert (folds.valid_end < folds.year * 10000 + 101).all()
    coverage = pd.read_csv(root / "coverage.csv", dtype={"code": str})
    prices = pd.concat(
        {code: read(code) for code in coverage.code}, names=["code", "date"]
    )
    for r in summary.itertuples():
        path = root / r.cost / r.arm
        t = pd.read_csv(path / "fills.csv", dtype={"code": str})
        p = pd.read_csv(path / "positions.csv", dtype={"code": str})
        d = pd.read_csv(path / "daily.csv", index_col=0)
        assert (t.signal < t.date).all() and (t.qty > 0).all()
        bars = prices.reindex(
            pd.MultiIndex.from_frame(t[["code", "date"]])
        ).reset_index()
        assert (bars.volume > 0).all()
        assert (t.price >= bars[["low", "open", "close"]].min(axis=1) - 1e-8).all()
        assert (t.price <= bars[["high", "open", "close"]].max(axis=1) + 1e-8).all()
        value = t.qty * t.price
        np.testing.assert_allclose(t.fee + t.slip, value * sum(COSTS[r.cost]))
        delta = -value * t.side - t.fee - t.slip
        np.testing.assert_allclose(CAPITAL + delta.cumsum(), t.cash, atol=0.001)
        cash = (
            CAPITAL
            + delta.groupby(t.date).sum().reindex(d.index, fill_value=0).cumsum()
        )
        quantity = (
            (t.side * t.qty)
            .groupby([t.date, t.code])
            .sum()
            .unstack(fill_value=0)
            .reindex(d.index, fill_value=0)
            .cumsum()
        )
        assert (quantity >= 0).all().all() and (cash >= -0.001).all()
        close = prices.close.unstack("code").reindex_like(quantity)
        assert not ((quantity > 0) & close.isna()).any().any()
        np.testing.assert_allclose(
            (quantity * close).sum(axis=1) + cash, d.nav, atol=0.001
        )
        np.testing.assert_array_equal(
            quantity,
            p.pivot(index="date", columns="code", values="qty")
            .reindex_like(quantity)
            .fillna(0),
        )
        np.testing.assert_allclose(d.nav.iloc[-1] / CAPITAL - 1, r.total, atol=1e-9)
    print(root, "verified", len(summary), "accounts", len(d), "days")


if __name__ == "__main__":
    for root in [Path("out"), Path("shoulder")]:
        verify(root)
