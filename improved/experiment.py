"""Run from improved/. Fixed windows and seeds, no network activity."""

import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from engine import CAPITAL, COSTS, replay
from features import DATA, KR, TECH, build, np, pd, read

OUT = Path("out")
MODELS = ["Logit", "RF", "XGB", "LGBM", "XGB_KR"]


def model(name, k):
    opts = dict(n_estimators=80, max_depth=2 + k, random_state=42, n_jobs=1)
    if name == "Logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=[0.01, 1][k]))
    if name == "RF":
        return RandomForestClassifier(**opts, min_samples_leaf=20)
    if name == "LGBM":
        return lgb.LGBMClassifier(
            **opts, learning_rate=0.035, num_leaves=2 ** (2 + k), verbosity=-1
        )
    return XGBClassifier(
        **opts,
        learning_rate=0.035,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=2,
        reg_alpha=0.1,
    )


def predict(name, k, train, test):
    cols = KR if name == "XGB_KR" else TECH
    assert train.end.max() < test.date.min()
    clf = model(name, k).fit(train[cols], train.profit > 0)
    return pd.Series(clf.predict_proba(test[cols])[:, 1], index=test.index)


def select(df, score):
    ranks = score.groupby(df.date).rank(method="first", ascending=False)
    return ranks <= np.ceil(df.groupby("date").date.transform("size") * 0.35)


def split(df, year, cut):
    start = year * 10000 + 101
    return df[df.end < start], df[
        (df.date >= start) & (df.date < start + 10000) & (df.end < cut)
    ]


def walk(f):
    f = f[f.candidate]
    folds = []
    records = []
    for year in range(2020, 2026):
        start = year * 10000 + 101
        tr = f[f.end < start]
        test = f[(f.date >= start) & (f.date < start + 10000)].copy()
        for name in MODELS:
            scores = []
            for k in range(2):
                values = []
                for valid in [year - 2, year - 1]:
                    a, b = split(f, valid, start)
                    score = predict(name, k, a, b)
                    values.append(b.loc[select(b, score), "profit"].mean())
                    records.append(
                        [
                            year,
                            name,
                            k,
                            valid,
                            len(a),
                            a.end.max(),
                            len(b),
                            b.end.max(),
                            values[-1],
                        ]
                    )
                scores.append(np.mean(values))
            best = int(np.argmax(scores))
            test[name] = predict(name, best, tr, test)
            test[name + "_k"] = best
        folds.append(test)
        print(year, len(tr), len(test), flush=True)
    pd.DataFrame(
        records,
        columns=[
            "year",
            "model",
            "config",
            "inner_year",
            "train_n",
            "train_end",
            "valid_n",
            "valid_end",
            "mean_net",
        ],
    ).to_csv(OUT / "folds.csv", index=False)
    return pd.concat(folds)


def orders_for(x, score):
    chosen = x.loc[select(x, score)].assign(score=score)
    return (
        chosen.sort_values(["date", "score", "code"], ascending=[True, False, True])
        .groupby("date")
        .code.agg(list)
        .to_dict()
    )


def matched(panel, x, days):
    # One session, equal notional per name, common executable set. Diagnostic only.
    after = dict(zip(days[:-1], days[1:]))
    rows = []
    cost = sum(COSTS["base"])
    for i, r in x.iterrows():
        if r.date not in after:
            continue
        b = panel[after[r.date]][r.code]
        if b.tradable:
            rows.append((i, b.close / b.open * (1 - cost) / (1 + cost) - 1))
    y = x.loc[[i for i, _ in rows]].copy()
    y["oc"] = [v for _, v in rows]
    results = {}
    for n in MODELS + [f"random{i}" for i in range(100)]:
        score = (
            y[n]
            if n in MODELS
            else pd.Series(
                np.random.default_rng(int(n[6:])).random(len(y)), index=y.index
            )
        )
        group = y[select(y, score)]
        results[n] = group.groupby("date").oc.mean()
    m = pd.DataFrame(results)
    m["random_mean"] = m.filter(regex="^random").mean(axis=1)
    m["all"] = y.groupby("date").oc.mean()
    m["n"] = group.groupby("date").size()
    m.to_csv(OUT / "matched.csv")


def recent(panel, f, days):
    flows = []
    for code in sorted(f.code.unique()):
        file = DATA / f"flow_{code}.csv"
        if not file.exists():
            continue
        z = pd.read_csv(file).set_index("date", verify_integrity=True).sort_index()
        z = z.reindex(days)
        valid = (z.price == read(code).close.reindex(days)) & (z.shares > 0)
        for k in ["foreign", "institution"]:
            z[k] = (z[k] / z.shares).where(valid).shift()
        z["code"] = code
        flows.append(z[["code", "foreign", "institution"]].reset_index())
    if not flows:
        (OUT / "flows.csv").unlink(missing_ok=True)
        return
    y = (
        f[f.candidate & (f.date >= 20260101) & (f.end <= 20261218)]
        .merge(pd.concat(flows), on=["code", "date"])
        .dropna(subset=["foreign", "institution"])
    )
    y["positive"] = (y.foreign + y.institution) > 0
    y.groupby("positive").agg(
        start=("date", "min"),
        last=("date", "max"),
        stocks=("code", "nunique"),
        signals=("date", "size"),
        avg=("profit", "mean"),
    ).to_csv(OUT / "flows.csv")


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--shoulder", action="store_true")
    shoulder = parser.parse_args().shoulder
    if shoulder:
        OUT = Path("shoulder")
    OUT.mkdir(exist_ok=True)
    panel, f, calendar = build(OUT, shoulder)
    days = calendar[(calendar >= 20200101) & (calendar < 20260101)]
    recent(panel, f, calendar)
    x = walk(f)
    x[["date", "code", "end", "profit"] + MODELS + [n + "_k" for n in MODELS]].to_csv(
        OUT / "predictions.csv", index=False
    )
    matched(panel, x, days)
    orders = {"MACD": x.groupby("date").code.agg(list).to_dict()}
    for n in MODELS:
        orders[n] = orders_for(x, x[n])
    for i in range(30):
        orders["Random" + str(i)] = orders_for(
            x, pd.Series(np.random.default_rng(i).random(len(x)), index=x.index)
        )
    bb = f[f.bb].groupby("date").code.agg(list).to_dict()
    for n in ["MACD", "XGB", "XGB_KR"]:
        orders[n + "_BB"] = {
            d: list(dict.fromkeys(orders[n].get(d, []) + bb.get(d, []))) for d in days
        }
    summary = []
    for scenario in COSTS:
        returns = {}
        for n, order in orders.items():
            directory = OUT / scenario / n
            directory.mkdir(exist_ok=True, parents=True)
            daily, trades, positions, requests = replay(
                panel, order, days, scenario, True, shoulder
            )
            for file, data in zip(
                ["daily", "fills", "positions", "orders"],
                [daily.reset_index(), trades, positions, requests],
            ):
                data.to_csv(directory / (file + ".csv"), index=False)
            returns[n] = daily.ret
            growth = daily.nav.iloc[-1] / CAPITAL
            years = (
                pd.Timestamp(str(days[-1])) - pd.Timestamp(str(days[0]))
            ).days / 365.2425
            summary.append(
                [
                    scenario,
                    n,
                    growth - 1,
                    growth ** (1 / years) - 1,
                    daily.dd.min(),
                    daily.ret.mean() / daily.ret.std() * np.sqrt(252),
                    (daily.stocks / daily.nav).mean(),
                    sum(trades.side == 1),
                    daily.held.iloc[-1],
                ]
            )
        pd.DataFrame(returns).to_csv(OUT / (scenario + ".csv"))
    pd.DataFrame(
        summary,
        columns=[
            "cost",
            "arm",
            "total",
            "CAGR",
            "MDD",
            "Sharpe",
            "exposure",
            "buys",
            "open_positions",
        ],
    ).to_csv(OUT / "summary.csv", index=False)
    files = sorted(DATA.glob("*.csv")) + sorted(Path(".").glob("*.py"))
    (OUT / "manifest.json").write_text(
        json.dumps(
            {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
