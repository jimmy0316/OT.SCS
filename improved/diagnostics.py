"""Paired calendar sampling, strategy selection diagnostics and attribution."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

from features import read

OUT = Path("out")
ARMS = [
    "MACD",
    "Logit",
    "RF",
    "XGB",
    "LGBM",
    "XGB_KR",
    "MACD_BB",
    "XGB_BB",
    "XGB_KR_BB",
]


def holm(p):
    order = np.argsort(p)
    adj = np.empty_like(p, dtype=float)
    adj[order] = np.minimum(
        1, np.maximum.accumulate(np.array(p)[order] * np.arange(len(p), 0, -1))
    )
    return adj


def paired(d, block):
    # Circular moving blocks shared by all accounts, retaining same-day dependence.
    n = len(d)
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(50):
        starts = rng.integers(0, n, (100, (n + block - 1) // block))
        ids = ((starts[:, :, None] + np.arange(block)) % n).reshape(100, -1)[:, :n]
        draws.append(d.to_numpy()[ids].mean(axis=1))
    boot = np.vstack(draws)
    mean = d.mean()
    lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
    p = (1 + (np.abs(boot - mean.values) >= np.abs(mean.values)).sum(axis=0)) / (
        len(boot) + 1
    )
    return pd.DataFrame(
        dict(
            mean_bp=mean * 1e4,
            lo_bp=lo * 1e4,
            hi_bp=hi * 1e4,
            p=p,
            holm=holm(p),
            block=block,
        )
    )


def selection(r):
    # Approximate DSR, daily Sharpe, zero cash rate and sample cross-trial dispersion.
    sr = r.mean() / r.std()
    n = len(sr)
    gamma = np.euler_gamma
    bench = sr.std() * (
        (1 - gamma) * norm.ppf(1 - 1 / n) + gamma * norm.ppf(1 - 1 / (n * np.e))
    )
    denom = np.sqrt(
        1
        - skew(r, axis=0, bias=False) * sr
        + (kurtosis(r, axis=0, fisher=False, bias=False) - 1) * sr**2 / 4
    )
    dsr = norm.cdf((sr - bench) * np.sqrt(len(r) - 1) / denom)
    parts = np.array_split(np.arange(len(r)), 8)
    ranks = []
    for group in combinations(range(8), 4):
        mask = np.zeros(len(r), dtype=bool)
        mask[np.concatenate([parts[i] for i in group])] = True
        a, b = r[mask], r[~mask]
        best = (a.mean() / a.std()).idxmax()
        ranks.append((b.mean() / b.std()).rank()[best] / (n + 1))
    return pd.DataFrame(
        dict(
            daily_sr=sr,
            benchmark=bench,
            dsr=dsr,
            pbo_family=np.mean(np.array(ranks) <= 0.5),
        )
    )


def attribution(arm, idx):
    directory = OUT / "base" / arm
    fills = pd.read_csv(directory / "fills.csv", dtype={"code": str})
    positions = pd.read_csv(directory / "positions.csv", dtype={"code": str})
    cash = (
        (-fills.side * fills.qty * fills.price - fills.fee - fills.slip)
        .groupby(fills.code)
        .sum()
    )
    last = positions[positions.date == idx[-1]]
    return (
        cash.add((last.qty * last.close).groupby(last.code).sum(), fill_value=0) / 1e8
    )


def main():
    global OUT
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--shoulder", action="store_true")
    if parser.parse_args().shoulder:
        OUT = Path("shoulder")
    tables = []
    risk = []
    for scenario in ["base", "low", "high"]:
        r = pd.read_csv(OUT / (scenario + ".csv"), index_col=0)
        r["Random"] = r.filter(regex="^Random").mean(axis=1)
        d = pd.DataFrame(
            {
                a + "-" + b: r[a] - r[b]
                for a, b in [
                    ("Logit", "Random"),
                    ("RF", "Random"),
                    ("XGB", "Random"),
                    ("LGBM", "Random"),
                    ("XGB_KR", "Random"),
                    ("XGB", "MACD"),
                    ("XGB_BB", "MACD_BB"),
                    ("XGB_KR", "XGB"),
                    ("XGB_KR_BB", "XGB_BB"),
                ]
            }
        )
        for block in [10, 20, 60]:
            tables.append(paired(d, block).assign(cost=scenario))
        risk.append(selection(r[ARMS]).assign(cost=scenario))
        if scenario != "base":
            continue
        stock = pd.DataFrame({a: attribution(a, r.index) for a in ARMS}).fillna(0)
        np.testing.assert_allclose(stock.sum(), (1 + r[ARMS]).prod() - 1, atol=1e-9)
        stock.to_csv(OUT / "attribution.csv")
        market = read("KOSPI")
        reg = (
            market.close.shift(1) > market.close.rolling(200).mean().shift(1)
        ).reindex(r.index)
        r["KOSPI"] = market.close.pct_change().reindex(r.index)
        keep = ARMS + ["Random", "KOSPI"]
        (r[keep].groupby(reg).mean() * 1e4).to_csv(OUT / "regime_bp.csv")
        ((1 + r[keep]).groupby(r.index // 10000).prod() - 1).to_csv(OUT / "years.csv")
    pd.concat(tables).to_csv(OUT / "contrasts.csv")
    pd.concat(risk).to_csv(OUT / "selection.csv")
    m = pd.read_csv(OUT / "matched.csv", index_col=0)
    paired(
        m[["Logit", "RF", "XGB", "LGBM", "XGB_KR"]].sub(m.random_mean, axis=0), 20
    ).to_csv(OUT / "matched_test.csv")


if __name__ == "__main__":
    main()
