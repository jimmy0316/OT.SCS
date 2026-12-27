"""Offline replay of the daily-bar baselines, separate from the Windows full run."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
IMPROVED = HERE.parents[1]
sys.path.insert(0, str(IMPROVED))

import phase4
import diagnostics
import engine
import features
import numpy as np
import pandas as pd


def with_windows_depth(frame, x, folds):
    """Counterfactual only: use Windows' M0 depth on each Linux training sample."""
    scores = x.XGBM0.copy()
    for year, (train_n, test_n, choice, train_end, _) in folds.items():
        train = frame[frame.end < int(year) * 10000 + 101]
        test = x[x.date // 10000 == int(year)]
        if (len(train), len(test), train.end.max()) != (train_n, test_n, train_end):
            raise ValueError(f"Different samples in {year}, cannot isolate depth")
        scores.loc[test.index] = phase4.score("XGB", choice, phase4.TECH, train, test)
    return phase4.orders_for(x, scores)


def run(data_dir, output):
    windows = json.loads(
        (HERE / "windows/OT_SCS_Phase4_Check.json").read_text(encoding="utf8")
    )["results"]
    features.DATA = data_dir
    engine.COSTS["none"] = (0.0, 0.0)
    costs, folds, years, returns, candidates = [], [], [], {}, {}
    for mode in ("fixed", "shoulder"):
        shoulder = mode == "shoulder"
        with TemporaryDirectory() as tmp:
            panel, frame, calendar = features.build(Path(tmp), shoulder)
        days = calendar[(calendar >= 20200101) & (calendar <= 20251231)]
        span = (
            pd.Timestamp(str(days[-1])) - pd.Timestamp(str(days[0]))
        ).days / 365.2425
        frame = frame[frame.candidate & (frame.date <= 20251231)]
        x, history = phase4.walk(frame, {"M0": []}, range(2020, 2026))
        # M9 in this restricted run would always select M0, so do not publish it.
        folds.append(history[history.arm == "M0"].assign(mode=mode))
        candidates[mode] = x.groupby("date").code.agg(list).to_dict()
        orders = {"MACD": candidates[mode]}
        for arm in ("LogitM0", "XGBM0"):
            orders[arm] = phase4.orders_for(x, x[arm])
        orders["XGBM0_win_depth"] = with_windows_depth(frame, x, windows[mode]["folds"])
        print(mode, len(x), "candidates,", len(days), "sessions", flush=True)
        daily = {}
        for cost in ("none", "low", "base", "high"):
            for arm, order in orders.items():
                nav, trades = engine.replay(panel, order, days, cost, shoulder=shoulder)
                if cost == "base":
                    daily[arm] = nav.ret
                growth = nav.nav.iloc[-1] / engine.CAPITAL
                costs.append(
                    dict(
                        mode=mode,
                        arm=arm,
                        cost=cost,
                        one_way_bp=round(sum(engine.COSTS[cost]) * 10000, 2),
                        cumulative_pct=round(float(growth - 1) * 100, 2),
                        cagr_pct=round(float(growth ** (1 / span) - 1) * 100, 2),
                        mdd_pct=round(float(nav.dd.min()) * 100, 2),
                        buys=int((trades.side == 1).sum()),
                    )
                )
        # Use the daily mean of 30 random accounts, as in phase4.run.
        draws = []
        for seed in range(30):
            scores = pd.Series(
                np.random.default_rng(seed).random(len(x)), index=x.index
            )
            order = phase4.orders_for(x, scores)
            nav, _ = engine.replay(panel, order, days, "base", shoulder=shoulder)
            draws.append(nav.ret)
        daily["random"] = pd.concat(draws, axis=1).mean(axis=1)
        r = returns[mode] = pd.DataFrame(daily)
        by_year = (1 + r[["LogitM0", "MACD"]]).groupby(r.index // 10000).prod() - 1
        years.append(
            (by_year * 100).round(2).rename_axis("year").reset_index().assign(mode=mode)
        )
    if candidates["fixed"] != candidates["shoulder"]:
        raise ValueError("MACD candidate order differs across exit rules")
    s, f = returns["shoulder"], returns["fixed"]
    differences = pd.DataFrame(
        {
            "LogitM0_shoulder_vs_MACD_shoulder": s.LogitM0 - s.MACD,
            "LogitM0_shoulder_vs_random_shoulder": s.LogitM0 - s.random,
            "MACD_shoulder_vs_fixed": s.MACD - f.MACD,
            "LogitM0_shoulder_vs_fixed": s.LogitM0 - f.LogitM0,
        }
    )
    tests = pd.concat([diagnostics.paired(differences, b) for b in (10, 20, 60)])
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(costs).to_csv(output / "costs.csv", index=False, float_format="%.2f")
    pd.concat(folds).to_csv(output / "folds.csv", index=False, float_format="%.10f")
    pd.concat(years).to_csv(output / "years.csv", index=False, float_format="%.2f")
    tests.to_csv(output / "contrasts.csv", index_label="contrast", float_format="%.6f")
    for path in sorted(output.glob("*.csv")):
        published = HERE / "baseline" / path.name
        same = published.exists() and published.read_text(
            encoding="utf8"
        ) == path.read_text(encoding="utf8")
        print(path.name, "matches" if same else "differs from published results")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=IMPROVED / "data")
    parser.add_argument(
        "--out", type=Path, required=True, help="A new output directory"
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory to preserve existing results")
    run(args.data.resolve(), args.out.resolve())
