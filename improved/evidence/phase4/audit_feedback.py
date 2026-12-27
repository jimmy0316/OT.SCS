"""Recheck the review on archived prices only. No API calls or live orders."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from replay_baselines import IMPROVED, engine, features, phase4, pd, np, diagnostics
from sklearn.metrics import roc_auc_score
import collect

FIRST, LAST = 20191230, 20251230
YEARS = range(2020, 2026)


def prices(code):
    return features.read(code).loc[:LAST]


def benchmark():
    quotes = {s: prices(s).loc[FIRST:] for s in collect.symbols[:-2]}
    close = pd.concat({k: v.close for k, v in quotes.items()}, axis=1).sort_index()
    index = prices("KOSPI").close.loc[FIRST:]
    if not index.index.equals(close.index):
        raise ValueError("Unaligned index")
    close = close.loc[:, close.iloc[0].notna()]
    active = [
        s
        for s in close
        if quotes[s].loc[FIRST, "volume"] > 0 and quotes[s].loc[FIRST, "open"] > 0
    ]
    if close.isna().any().any() or len(close.columns) != 32 or len(active) != 30:
        raise ValueError("Unexpected benchmark coverage")
    rel = close / close.iloc[0]
    rows = []
    for name, nav in [
        ("KOSPI", index / index.iloc[0]),
        ("retrospective_32", rel.mean(axis=1)),
        ("positive_volume_30", rel[active].mean(axis=1)),
    ]:
        rows.append(
            dict(
                benchmark=name,
                cumulative_pct=100 * (nav.iloc[-1] - 1),
                mdd_pct=100 * (nav / nav.cummax() - 1).min(),
                from_2021_pct=100 * (nav.iloc[-1] / nav.loc[20201230] - 1),
            )
        )
    return pd.DataFrame(rows)


def no_cap_open(p, b):
    if b.tradable:
        if b.open <= p.entry * 0.965:
            return b.open, "gap"
        if p.pending:
            return b.open, p.pending


def no_cap_day(p, b):
    if b.tradable:
        p.age += 1
        if b.low <= p.entry * 0.965:
            return p.entry * 0.965, "stop"
        if b.sell:
            p.pending = "close_signal"
        if p.age >= 29:
            p.pending = "limit"


def compare(panel, x, days):
    orders = {"MACD": x.groupby("date").code.agg(list).to_dict()}
    stats, accounts, daily = [], [], {}
    for name, score in [
        ("MACD", None),
        ("low_vol20", -x.vol),
        ("LogitM0", x.LogitM0),
        ("XGBM0", x.XGBM0),
    ]:
        ok = x.profit.notna() & (x.end <= LAST)
        chosen = ok if score is None else ok & phase4.select(x, score)
        pnl = x.loc[chosen, "profit"]
        stats.append(
            dict(
                rule=name,
                selected_completed=len(pnl),
                win_pct=100 * (pnl > 0).mean(),
                mean_net_bp=pnl.mean() * 10000,
                mean_win_pct=100 * pnl[pnl > 0].mean(),
                mean_loss_pct=100 * pnl[pnl < 0].mean(),
                auc_all_completed=(
                    roc_auc_score(x.loc[ok, "profit"] > 0, score[ok])
                    if score is not None
                    else None
                ),
            )
        )
        if score is not None:
            orders[name] = phase4.orders_for(x, score)
    for name, order in orders.items():
        for rule in ["fixed", "fixed_no_cap", "shoulder"]:
            if rule == "fixed_no_cap":
                with patch.object(engine, "opening", no_cap_open), patch.object(
                    engine, "intraday", no_cap_day
                ):
                    nav, t = engine.replay(panel, order, days, "base", shoulder=False)
            else:
                nav, t = engine.replay(
                    panel, order, days, "base", shoulder=rule == "shoulder"
                )
            if rule == "shoulder":
                daily[name] = nav.ret
            accounts.append(
                dict(
                    ranking=name,
                    exit_rule=rule,
                    cumulative_pct=(nav.nav.iloc[-1] / engine.CAPITAL - 1) * 100,
                    mdd_pct=nav.dd.min() * 100,
                    buys=int((t.side == 1).sum()),
                    from_2021_pct=100 * (nav.nav.iloc[-1] / nav.nav.loc[20201230] - 1),
                )
            )
    diff = pd.DataFrame(
        {
            k + "_vs_low_vol20": daily[k] - daily["low_vol20"]
            for k in ("LogitM0", "XGBM0")
        }
    )
    tests = (
        pd.concat([diagnostics.paired(diff, b) for b in (10, 20, 60)])
        .rename_axis("contrast")
        .reset_index()
    )
    return {
        "signals": pd.DataFrame(stats),
        "exits": pd.DataFrame(accounts),
        "paired": tests,
    }


def sample(data):
    features.DATA = data
    original = features.read
    with TemporaryDirectory() as tmp, patch.object(
        features, "read", lambda code: original(code).loc[:LAST]
    ):
        panel, frame, days = features.build(Path(tmp), shoulder=True)
    return panel, frame[frame.candidate], days[days > FIRST]


def seed_batch(args):
    data, seeds = args
    panel, frame, days = sample(data)
    rows = []
    original_model = phase4.model
    for seed in seeds:

        def seeded(name, k):
            model = original_model(name, k)
            return model.set_params(random_state=seed) if name == "XGB" else model

        with patch.object(phase4, "model", seeded), redirect_stdout(io.StringIO()):
            x, _ = phase4.walk(frame, {"M0": []}, YEARS)
        nav, _ = engine.replay(
            panel, phase4.orders_for(x, x.XGBM0), days, "base", shoulder=True
        )
        rows.append(
            dict(
                seed=seed,
                cumulative_pct=100 * (nav.nav.iloc[-1] / engine.CAPITAL - 1),
                mdd_pct=100 * nav.dd.min(),
            )
        )
        print("M0 seed", seed, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=IMPROVED / "data")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument(
        "--seeds",
        action="store_true",
        help="Also re-select and replay XGBM0 for seeds 0..59",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    panel, frame, days = sample(args.data)
    x, _ = phase4.walk(frame, {"M0": []}, YEARS)
    if len(x) != 13403 or len(days) != 1473:
        raise ValueError("Unexpected sample")
    results = compare(panel, x, days)
    results["benchmarks"] = benchmark()
    for name, table in results.items():
        print(table.to_string(index=False), flush=True)
        table.to_csv(args.out / (name + ".csv"), index=False, float_format="%.6f")
    if args.seeds:
        batches = [(args.data, range(i, 60, args.workers)) for i in range(args.workers)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            runs = pd.DataFrame(
                [r for batch in pool.map(seed_batch, batches) for r in batch]
            ).sort_values("seed")
        runs.to_csv(args.out / "seeds_m0.csv", index=False, float_format="%.6f")
        print(runs.cumulative_pct.describe(percentiles=[0.05, 0.95]))


if __name__ == "__main__":
    main()
