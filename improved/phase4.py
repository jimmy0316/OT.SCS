"""One-command Phase 4 runner, with explicit partial/full distinction."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from experiment import (
    model,
    split,
    select,
    orders_for,
    TECH,
    build,
    CAPITAL,
    COSTS,
    replay,
    np,
    pd,
)
from diagnostics import paired, selection
from phase4_data import krx, dart, alfred, enrich
from collect import DATA, get, symbols


def score(name, k, cols, a, b):
    if a.empty or b.empty or a.end.max() >= b.date.min():
        raise ValueError("Fold boundary violation")
    estimator = model(name, k).fit(a[cols], a.profit > 0)
    return pd.Series(estimator.predict_proba(b[cols])[:, 1], index=b.index)


def walk(f, blocks, years):
    predictions = []
    history = []
    for year in years:
        cut = year * 10000 + 101
        train = f[f.end < cut]
        test = f[f.date.between(cut, cut + 9999)].copy()
        for name in ["Logit", "XGB"]:
            configs = {}
            for label, extra in sorted(blocks.items()):
                cols = TECH + extra
                options = []
                for k in [0, 1]:
                    values = []
                    for inner in [year - 2, year - 1]:
                        a, b = split(f, inner, cut)
                        values.append(
                            b.loc[
                                select(b, score(name, k, cols, a, b)), "profit"
                            ].mean()
                        )
                    options.append(np.mean(values))
                best = int(np.argmax(options))
                configs[label] = options[best]
                test[name + label] = score(name, best, cols, train, test)
                history.append(
                    [
                        year,
                        name,
                        label,
                        best,
                        options[best],
                        len(train),
                        int(train.end.max()),
                        len(test),
                    ]
                )
            choice = max(configs, key=configs.get)
            test[name + "M9"] = test[name + choice]
            history.append(
                [
                    year,
                    name,
                    "M9",
                    choice,
                    configs[choice],
                    len(train),
                    int(train.end.max()),
                    len(test),
                ]
            )
        predictions.append(test)
        print(year, len(test), flush=True)
    return pd.concat(predictions), pd.DataFrame(
        history,
        columns="year model arm choice inner_profit train_n train_end test_n".split(),
    )


def run(folder, shoulder, years, full):
    folder.mkdir(parents=True, exist_ok=True)
    panel, f, calendar = build(folder, shoulder)
    f, blocks = enrich(f[f.candidate], calendar)
    if full and "M8" not in blocks:
        raise RuntimeError("Missing sources. Check data/phase4.")
    cols = list(dict.fromkeys(TECH + sum(blocks.values(), [])))
    clean = f.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
    coverage = pd.DataFrame(
        {
            "all": f.groupby(["code", f.date // 10000]).size(),
            "common": clean.groupby(["code", clean.date // 10000]).size(),
        }
    ).fillna(0)
    coverage.to_csv(folder / "common.csv")
    if (coverage.common < 0.90 * coverage["all"]).any():
        raise ValueError("Under 90% retained in a stock-year. See common.csv.")
    x, history = walk(clean, blocks, years)
    history.to_csv(folder / "folds.csv", index=False)
    days = calendar[calendar // 10000 >= years[0]]
    days = days[days // 10000 <= years[-1]]
    labels = [n + k for n in ["Logit", "XGB"] for k in sorted(blocks) + ["M9"]]
    x[["date", "code"] + labels].to_csv(folder / "predictions.csv", index=False)
    orders = {n: orders_for(x, x[n]) for n in labels}
    orders["MACD"] = x.groupby("date").code.agg(list).to_dict()
    for i in range(30):
        orders["R" + str(i)] = orders_for(
            x, pd.Series(np.random.default_rng(i).random(len(x)), index=x.index)
        )
    summary = []
    tests = []
    risks = []
    for cost in COSTS:
        returns = {}
        for arm, order in orders.items():
            daily, t = replay(panel, order, days, cost, shoulder=shoulder)
            np.testing.assert_allclose(
                CAPITAL + (-t.qty * t.price * t.side - t.fee - t.slip).cumsum(),
                t.cash,
                atol=0.001,
            )
            returns[arm] = daily.ret
            growth = daily.nav.iloc[-1] / CAPITAL
            span = (
                pd.Timestamp(str(days[-1])) - pd.Timestamp(str(days[0]))
            ).days / 365.2425
            summary.append(
                [
                    cost,
                    arm,
                    growth - 1,
                    growth ** (1 / span) - 1,
                    daily.dd.min(),
                    daily.ret.mean() / daily.ret.std() * np.sqrt(252),
                    sum(t.side == 1),
                    (daily.stocks / daily.nav).mean(),
                ]
            )
        r = pd.DataFrame(returns)
        r["random"] = r.filter(regex="^R[0-9]+$").mean(axis=1)
        r.to_csv(folder / (cost + ".csv"))
        risks.append(selection(r[labels + ["MACD"]]).assign(cost=cost))
        diff = {
            n + "-M0": r[n] - r[n[:-2] + "M0"] for n in labels if not n.endswith("M0")
        }
        for n in ["LogitM9", "XGBM9"]:
            for b in ["random", "MACD"]:
                diff[n + "-" + b] = r[n] - r[b]
        for length in [10, 20, 60]:
            tests.append(paired(pd.DataFrame(diff), length).assign(cost=cost))
    stats = pd.DataFrame(
        summary, columns="cost arm cumulative CAGR MDD Sharpe buys exposure".split()
    )
    stats.to_csv(folder / "summary.csv", index=False)
    pd.concat(tests).to_csv(folder / "contrasts.csv")
    pd.concat(risks).to_csv(folder / "selection.csv")
    (folder / "blocks.json").write_text(json.dumps(blocks, indent=2))
    return stats, blocks, len(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", nargs="+", choices=["krx", "dart", "alfred"])
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.full and args.smoke:
        parser.error("Choose either --full or --smoke")
    required = {
        "krx": ["KRX_ID", "KRX_PW"],
        "dart": ["DART_API_KEY"],
        "alfred": ["FRED_API_KEY"],
    }
    sources = args.collect or []
    missing = [k for s in sources for k in required[s] if not os.getenv(k)]
    if missing:
        parser.error("Missing settings: " + ", ".join(missing))
    DATA.mkdir(exist_ok=True)
    for code in symbols:
        get(code)
    for source in sources:
        {"krx": krx, "dart": dart, "alfred": alfred}[source]()
    root = Path("phase4_runs") / (
        "smoke" if args.smoke else "full" if args.full else "available"
    )
    root.mkdir(exist_ok=True, parents=True)
    report = root / "REPORT.md"
    report.unlink(missing_ok=True)
    years = [2020] if args.smoke else list(range(2020, 2026))
    text = [
        "# OT.SCS Phase 4",
        f"검증 연도 {years[0]}–{years[-1]} · 원본 38종목 · 편도 기준 비용 0.20%",
        "",
    ]
    for mode in ["fixed", "shoulder"]:
        result, blocks, n = run(root / mode, mode == "shoulder", years, args.full)
        text.extend(
            [
                f"## {mode} · 후보 {n:,}건",
                "",
                "사용한 피처 조합 " + ", ".join(sorted(blocks)) + " 및 내부 선택 M9",
                "",
                "|조건|누적|연복리|최대 낙폭|매수 횟수|",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for row in result[result.cost == "base"].itertuples():
            if not row.arm.startswith("R"):
                text.append(
                    f"|{row.arm}|{row.cumulative:.2%}|{row.CAGR:.2%}|{row.MDD:.2%}|{row.buys}|"
                )
        text.extend(
            [
                "",
                "기준 비용에서 M9와 동일 모델 M0의 일평균 차이 및 20일 블록 검정 결과",
                "",
            ]
        )
        tests = pd.read_csv(root / mode / "contrasts.csv", index_col=0)
        for arm in ["LogitM9-M0", "XGBM9-M0"]:
            row = tests[(tests.cost == "base") & (tests.block == 20)].loc[arm]
            text.append(
                f"- {arm} {row.mean_bp:.2f}bp (95% 구간 {row.lo_bp:.2f}~{row.hi_bp:.2f}bp, Holm p={row.holm:.3f})"
            )
        text.append("")
    text.insert(
        2,
        "단일 연도 시험 실행"
        if args.smoke
        else "세 자료원 결합 실행"
        if "M8" in blocks
        else "일부 자료만 사용한 예비 실행",
    )
    text.append(
        "이미 탐색한 기간의 재분석이다. M9는 내부 검증에서 선택한 조합이며 미래 성과를 보장하지 않는다. 각 폴더의 selection.csv와 contrasts.csv에서 비용별 위험과 검정 결과를 확인할 수 있다."
    )
    files = sorted(Path(".").glob("*.py")) + sorted(DATA.rglob("*.csv"))
    (root / "manifest.json").write_text(
        json.dumps(
            {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
            indent=2,
        )
    )
    report.write_text("\n".join(text) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
