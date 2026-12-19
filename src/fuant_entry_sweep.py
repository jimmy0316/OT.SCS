# =====================================================================
# FUANT — 진입 게이트 스윕 (거래 빈도 진단 + 완화 영향)
# =====================================================================
"""
목적
  walk-forward CV를 '진입 게이트 강도'를 바꿔가며 여러 번 돌려, 폴드당 거래 수를
  ~10건 이상으로 늘렸을 때 작은 +엣지(OOS)가 살아남는지 / 분산이 줄어드는지 봅니다.

조절하는 노브 (느슨해질수록 거래↑)
  - prob_cutoff_quantile : 신호 컷오프 분위수 (0.90=상위10%만 → 낮출수록 진입↑)
  - base_prob_cutoff     : 표본 부족 시 기본 컷오프
  - chart_floor          : 채널 하단 근접 필터(Score_Chart 하한)
  - rsi (lo, hi)         : RSI 진입 허용 밴드 (넓힐수록 진입↑)
  (MACD 회복 조건은 전략의 본질이라 건드리지 않습니다.)

읽는 법
  - 거래 중앙값이 ~10에 닿으면서 OOS 평균/중앙값이 +로 유지되면 → 그 설정이 좋은 출발점.
  - 거래를 늘렸더니 OOS가 0/음수로 무너지면 → 엣지가 '드문 좋은 신호'에만 있었다는 뜻(주의).
  - IS-OOS 격차가 함께 줄면 → 표본이 늘어 추정이 안정화된 것.

실행 (Colab, yfinance 네트워크 필요)
  python fuant_entry_sweep.py --period 1일
  python fuant_entry_sweep.py --period 1일 --stocks 셀트리온 현대차 기아 KB금융 신한지주 삼성전기 SK 삼성물산 현대모비스 삼성생명
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf


# 진입 강도 프리셋 (위에서 아래로 점점 느슨)
PRESETS = [
    {"name": "baseline", "quantile": 0.90, "base": 0.60, "chart": 0.15, "rsi": (25, 78)},
    {"name": "loose-1", "quantile": 0.75, "base": 0.55, "chart": 0.10, "rsi": (20, 82)},
    {"name": "loose-2", "quantile": 0.65, "base": 0.50, "chart": 0.05, "rsi": (15, 85)},
    {"name": "loose-3", "quantile": 0.55, "base": 0.50, "chart": 0.00, "rsi": (10, 90)},
]


def _pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"


def _apply_preset(p: dict):
    f.prob_cutoff_quantile = float(p["quantile"])
    f.base_prob_cutoff = float(p["base"])
    wf.ENTRY_CHART_FLOOR = float(p["chart"])
    wf.ENTRY_RSI_LOW, wf.ENTRY_RSI_HIGH = float(p["rsi"][0]), float(p["rsi"][1])
    f.ENABLE_BOLLINGER_BUY = False


def _summary_for(df: pd.DataFrame, name: str) -> dict:
    if df.empty:
        return {"preset": name, "folds": 0}
    traded = df[df["oos_trades"] > 0]
    gap = traded.dropna(subset=["is_minus_oos"])
    return {
        "preset": name,
        "folds": len(df),
        "trades_med": float(df["oos_trades"].median()),
        "trades_mean": float(df["oos_trades"].mean()),
        "pct_ge10": float((df["oos_trades"] >= 10).mean()),
        "traded": len(traded),
        "oos_mean": float(traded["oos_cum_return"].mean()) if len(traded) else np.nan,
        "oos_median": float(traded["oos_cum_return"].median()) if len(traded) else np.nan,
        "oos_std": float(traded["oos_cum_return"].std()) if len(traded) else np.nan,
        "profit_ratio": float((traded["oos_cum_return"] > 0).mean()) if len(traded) else np.nan,
        "gap_mean": float(gap["is_minus_oos"].mean()) if len(gap) else np.nan,
    }


def run_sweep(period, stocks, val_years, min_train_years, step_years, presets, out_prefix, plot=True):
    print(f"[설정] period={period} 고정MACD={wf.FIXED_MACD} 검증={val_years}년 최소학습={min_train_years}년 "
          f"종목 {len(stocks)}개 · 프리셋 {len(presets)}개\n")

    summaries, all_folds = [], []
    for p in presets:
        _apply_preset(p)
        print(f"[프리셋 {p['name']}] quantile={p['quantile']} base={p['base']} chart={p['chart']} rsi={p['rsi']} → CV 실행...", flush=True)
        fold_rows = []
        for stock in stocks:
            fold_rows.extend(wf.run_stock_cv(stock, period, val_years, min_train_years, step_years))
        for r in fold_rows:
            r["preset"] = p["name"]
        all_folds.extend(fold_rows)
        s = _summary_for(pd.DataFrame(fold_rows), p["name"])
        summaries.append(s)
        if s.get("folds"):
            print(f"   → 거래중앙값 {s['trades_med']:.1f} · ≥10건 {_pct(s['pct_ge10'])} · "
                  f"OOS평균 {_pct(s['oos_mean'])} · 중앙값 {_pct(s['oos_median'])} · 분산 {_pct(s['oos_std'])} · 격차 {_pct(s['gap_mean'])}\n")

    sdf = pd.DataFrame(summaries)
    pd.DataFrame(all_folds).to_csv(f"{out_prefix}_folds.csv", index=False, encoding="utf-8-sig")
    sdf.to_csv(f"{out_prefix}_summary.csv", index=False, encoding="utf-8-sig")

    # 비교표
    print("=" * 96)
    print("진입 게이트 스윕 결과  (거래를 늘렸을 때 OOS 엣지가 유지되는가?)")
    print("=" * 96)
    print(f"{'프리셋':<10}{'거래중앙':>9}{'≥10비율':>9}{'OOS평균':>9}{'OOS중앙':>9}{'분산':>9}{'수익폴드':>9}{'IS-OOS격차':>11}")
    for s in summaries:
        if not s.get("folds"):
            print(f"{s['preset']:<10}  (폴드 없음)"); continue
        print(f"{s['preset']:<10}{s['trades_med']:>9.1f}{_pct(s['pct_ge10']):>9}{_pct(s['oos_mean']):>9}"
              f"{_pct(s['oos_median']):>9}{_pct(s['oos_std']):>9}{_pct(s['profit_ratio']):>9}{_pct(s['gap_mean']):>11}")
    print("=" * 96)

    # 추천: 거래중앙값이 ~10에 근접하면서 OOS평균이 +인 가장 느슨한 프리셋
    valid = [s for s in summaries if s.get("folds") and not np.isnan(s["oos_mean"])]
    near10 = [s for s in valid if s["trades_med"] >= 8 and s["oos_mean"] > 0]
    if near10:
        best = max(near10, key=lambda s: s["trades_med"])
        print(f"[추천] '{best['preset']}' — 거래중앙값 {best['trades_med']:.1f}로 충분하면서 OOS평균 {_pct(best['oos_mean'])}(+) 유지.")
    else:
        pos = [s for s in valid if s["oos_mean"] > 0]
        if pos:
            best = max(pos, key=lambda s: s["trades_med"])
            print(f"[주의] 거래중앙값 ~10에 닿으면서 +를 유지하는 설정이 없습니다. +가 유지되는 가장 느슨한 건 "
                  f"'{best['preset']}'(거래 {best['trades_med']:.1f}, OOS {_pct(best['oos_mean'])}). "
                  f"거래를 더 늘리면 엣지가 약해지는 패턴 → 엣지가 드문 신호에 의존.")
        else:
            print("[경고] 어떤 설정에서도 OOS평균이 +가 아닙니다 → 진입 빈도 문제가 아니라 더 근본(라벨/비용/피처)을 봐야 함.")
    print("=" * 96)

    if plot:
        _plot_sweep(summaries, f"{out_prefix}.png")
    return sdf, pd.DataFrame(all_folds)


def _plot_sweep(summaries, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    rows = [s for s in summaries if s.get("folds")]
    if not rows:
        print("[시각화 생략] 결과 없음"); return None
    names = [s["preset"] for s in rows]
    x = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("FUANT 진입 게이트 스윕 — 거래 빈도 vs OOS 엣지", fontsize=14, fontweight="bold")

    # 좌: 폴드당 거래 중앙값 (10 기준선)
    ax1.bar(x, [s["trades_med"] for s in rows], color="#1565c0", alpha=0.8)
    ax1.axhline(10, color="red", ls="--", lw=1.2, label="목표 ~10건")
    ax1.set_xticks(x); ax1.set_xticklabels(names)
    ax1.set_ylabel("폴드당 거래 중앙값"); ax1.set_title("① 거래 빈도"); ax1.legend(fontsize=9); ax1.grid(axis="y", alpha=0.3)

    # 우: OOS 평균/중앙값 + IS-OOS 격차
    ax2.plot(x, [s["oos_mean"] * 100 for s in rows], "o-", color="#2e7d32", label="OOS 평균")
    ax2.plot(x, [s["oos_median"] * 100 for s in rows], "s--", color="#66bb6a", label="OOS 중앙값")
    ax2.plot(x, [(s["gap_mean"] * 100 if not np.isnan(s["gap_mean"]) else np.nan) for s in rows],
             "^:", color="#c62828", label="IS-OOS 격차")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(names)
    ax2.set_ylabel("%"); ax2.set_title("② OOS 엣지 / 과적합 격차"); ax2.legend(fontsize=9); ax2.grid(alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)
    return out_png


def parse_args():
    p = argparse.ArgumentParser(description="FUANT 진입 게이트 스윕")
    p.add_argument("--period", type=str, default="1일")
    p.add_argument("--stocks", nargs="*", default=None)
    p.add_argument("--val_years", type=int, default=wf.DEFAULT_VAL_YEARS)
    p.add_argument("--min_train_years", type=int, default=5)
    p.add_argument("--step_years", type=int, default=wf.DEFAULT_STEP_YEARS)
    p.add_argument("--out_prefix", type=str, default="fuant_entry_sweep")
    p.add_argument("--no_plot", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.period not in f.config or f.config[args.period]["interval"] not in wf.LONG_INTERVALS:
        raise ValueError(f"period는 일·주봉(1d/1wk)이어야 합니다. 가능: "
                         f"{[k for k in f.config if f.config[k]['interval'] in wf.LONG_INTERVALS]}")
    stocks = args.stocks if args.stocks else list(f.ticker_map.keys())
    bad = [s for s in stocks if s not in f.ticker_map]
    if bad:
        raise ValueError(f"알 수 없는 종목: {bad}")
    run_sweep(args.period, stocks, args.val_years, args.min_train_years, args.step_years,
              PRESETS, args.out_prefix, plot=not args.no_plot)


if __name__ == "__main__":
    main()
