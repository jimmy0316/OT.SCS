# =====================================================================
# FUANT — 의사결정 실행기: (1) walk-forward CV → (2) 풀링 vs 종목별 비교
# =====================================================================
"""
같은 종목·주기에서 두 검증을 순서대로 돌리고, 사용자의 결정 규칙을 그대로 적용해
종합 판정을 출력합니다.

  (1) walk-forward CV (종목별, expanding): 종목별 OOS 평균/중앙값 + 폴드 분산 + IS-OOS 격차
  (2) 풀링 vs 종목별 (Phase 2): 동일 윈도우에서 perstock vs pooled_sector 집계 OOS

결정 규칙(요청 그대로, 임계값은 휴리스틱이라 조절 가능)
  - CV에서 OOS가 안정적 +(중앙값>0, 수익폴드≥50%, IS-OOS 격차 작음) → 종목별이 살아있음
  - IS≫OOS·분산 큼 → 종목별 XGBoost 과적합
  - (2)에서 pooled ≥ perstock → 풀링(+종목별 임계값), perstock 확실히 우세 → 특화에 진짜 신호
  - 둘 다 약하면(OOS ~0/음수) → 피처가 아니라 라벨/비용/진입 등 근본을 봐야 함

실행 (Colab, yfinance 네트워크 필요)
  python fuant_decision_run.py --period 1일
  python fuant_decision_run.py --period 1일 --min_train_years 5 --windows 5 --min_pool 10
  python fuant_decision_run.py --period 1일 --stocks 셀트리온 현대차 삼성전기 KB금융 신한지주 SK
"""

import argparse

import numpy as np
import pandas as pd

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf
import fuant_pooled_sector as ps


# 결정 규칙 임계값 (휴리스틱 — 결과 보고 조절하세요)
GAP_OVERFIT = 0.08          # 평균 IS-OOS 격차가 이보다 크면 과적합 플래그 (8%p)
STD_UNSTABLE = 0.10         # OOS 표준편차가 이보다 크면 불안정 플래그 (10%p)
TOL = 0.005                 # pooled vs perstock 동률 허용폭

# 진입 게이트 프리셋 (entry-sweep과 동일). --entry 로 선택.
ENTRY_PRESETS = {
    "baseline": {"quantile": 0.90, "base": 0.60, "chart": 0.15, "rsi": (25, 78)},
    "loose-1": {"quantile": 0.75, "base": 0.55, "chart": 0.10, "rsi": (20, 82)},
    "loose-2": {"quantile": 0.65, "base": 0.50, "chart": 0.05, "rsi": (15, 85)},
    "loose-3": {"quantile": 0.55, "base": 0.50, "chart": 0.00, "rsi": (10, 90)},
}


def _pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"


def _cv_stats(cv_df: pd.DataFrame) -> dict:
    if cv_df is None or cv_df.empty:
        return {}
    traded = cv_df[cv_df["oos_trades"] > 0]
    if traded.empty:
        return {"folds": len(cv_df), "traded": 0}
    gap = traded.dropna(subset=["is_minus_oos"])
    return {
        "folds": len(cv_df), "traded": len(traded),
        "oos_mean": float(traded["oos_cum_return"].mean()),
        "oos_median": float(traded["oos_cum_return"].median()),
        "oos_std": float(traded["oos_cum_return"].std()),
        "profit_ratio": float((traded["oos_cum_return"] > 0).mean()),
        "is_mean": float(gap["is_cum_return"].mean()) if not gap.empty else np.nan,
        "gap_mean": float(gap["is_minus_oos"].mean()) if not gap.empty else np.nan,
    }


def _pooled_stats(p_df: pd.DataFrame) -> dict:
    if p_df is None or p_df.empty:
        return {}
    out = {}
    for model in ["perstock", "pooled_sector"]:
        sub = p_df[(p_df["model"] == model) & (p_df["oos_trades"] > 0)]
        out[model] = {
            "n": int((p_df["model"] == model).sum()), "traded": len(sub),
            "oos_median": float(sub["oos_cum_return"].median()) if len(sub) else np.nan,
            "profit_ratio": float((sub["oos_cum_return"] > 0).mean()) if len(sub) else np.nan,
        }
    return out


def _verdict(cv: dict, pl: dict) -> str:
    if not cv or cv.get("traded", 0) == 0:
        return "CV에서 거래가 거의 없음 → 진입 임계값/필터부터 점검 (결론 보류)."
    cv_generalizes = (cv["oos_median"] > 0) and (cv["profit_ratio"] >= 0.5) and \
                     (np.isnan(cv["gap_mean"]) or cv["gap_mean"] < GAP_OVERFIT)
    cv_overfits = (not np.isnan(cv["gap_mean"]) and cv["gap_mean"] >= GAP_OVERFIT) or \
                  (cv["oos_median"] <= 0 and cv["oos_std"] >= STD_UNSTABLE)

    perstock_med = pl.get("perstock", {}).get("oos_median", np.nan) if pl else np.nan
    pooled_med = pl.get("pooled_sector", {}).get("oos_median", np.nan) if pl else np.nan
    pooled_better = (not np.isnan(pooled_med) and not np.isnan(perstock_med) and pooled_med >= perstock_med - TOL)
    perstock_better = (not np.isnan(pooled_med) and not np.isnan(perstock_med) and perstock_med > pooled_med + TOL)

    both_weak = (cv["oos_median"] <= 0) and (np.isnan(pooled_med) or pooled_med <= 0)

    if both_weak:
        return ("둘 다 약함(OOS ~0/음수) → 모델/피처 문제가 아니라 라벨 정의·거래비용·진입 빈도 같은 "
                "근본을 먼저 손봐야 합니다. 복잡도 추가는 보류.")
    if cv_overfits and pooled_better:
        return ("종목별은 과적합 신호 + 풀링이 동급 이상 → 풀링(Phase 2)으로 가고, 종목별 차별화는 "
                "'종목 임계값' 같은 작은 노브로만 부분 적용(partial pooling) 권장.")
    if cv_generalizes and perstock_better:
        return ("종목별 OOS가 안정적 + 풀링보다 우세 → 종목별 특화에 진짜 신호. 규제(앵커링·피처 축소) 유지하며 "
                "종목을 추가해 계속 스트레스 테스트.")
    if cv_generalizes and pooled_better:
        return ("종목별도 일반화되지만 풀링이 동급 이상 → 더 단순·안정한 풀링을 기본으로, 종목별은 보조. "
                "종목 추가로 양쪽 재확인.")
    return ("혼조 신호 → 아래 수치(중앙값/분산/격차)를 직접 보고 판단. 격차·분산이 결정적입니다.")


def _apply_entry(entry: dict | None):
    """진입 게이트 프리셋을 엔진/CV/풀링 모듈에 일괄 적용. None이면 엔진 기본값 유지."""
    if not entry:
        return
    if "quantile" in entry:
        f.prob_cutoff_quantile = float(entry["quantile"])
    if "base" in entry:
        f.base_prob_cutoff = float(entry["base"])
    chart = entry.get("chart")
    rsi = entry.get("rsi")
    for mod in (wf, ps):
        if chart is not None:
            mod.ENTRY_CHART_FLOOR = float(chart)
        if rsi is not None:
            mod.ENTRY_RSI_LOW, mod.ENTRY_RSI_HIGH = float(rsi[0]), float(rsi[1])
    print(f"[진입 프리셋 적용] quantile={getattr(f,'prob_cutoff_quantile',None)} base={getattr(f,'base_prob_cutoff',None)} "
          f"chart={getattr(wf,'ENTRY_CHART_FLOOR',None)} rsi=({getattr(wf,'ENTRY_RSI_LOW',None)},{getattr(wf,'ENTRY_RSI_HIGH',None)})")


def run(period, stocks, val_years, min_train_years, step_years, windows, min_pool, seed, plot, out_prefix, entry=None):
    _apply_entry(entry)
    print("#" * 84)
    print("# (1) walk-forward CV — 종목별 expanding window")
    print("#" * 84)
    cv_df = wf.run(period, stocks, val_years, min_train_years, step_years,
                   out_csv=f"{out_prefix}_cv.csv", plot=plot)

    print("\n" + "#" * 84)
    print("# (2) 풀링 vs 종목별 — Phase 2 (동일 윈도우·고정 MACD)")
    print("#" * 84)
    eff_min_pool = max(2, min(min_pool, len(stocks)))
    pooled_df = ps.run(period, windows, eff_min_pool, seed, stocks,
                       out_csv=f"{out_prefix}_pooled.csv", plot=plot)

    cv = _cv_stats(cv_df)
    pl = _pooled_stats(pooled_df)

    print("\n" + "=" * 84)
    print("종합 판정  (요청한 결정 규칙 적용)")
    print("=" * 84)
    if cv:
        print("[(1) CV 요약]")
        print(f"  폴드 {cv.get('folds',0)}개 (거래발생 {cv.get('traded',0)})")
        if cv.get("traded", 0):
            print(f"  OOS 평균 {_pct(cv['oos_mean'])} · 중앙값 {_pct(cv['oos_median'])} · 표준편차 {_pct(cv['oos_std'])} · 수익폴드 {_pct(cv['profit_ratio'])}")
            print(f"  IS 평균 {_pct(cv['is_mean'])} → 격차(IS-OOS) {_pct(cv['gap_mean'])}  (임계 {_pct(GAP_OVERFIT)})")
    if pl:
        print("\n[(2) 풀링 vs 종목별]")
        for m in ["perstock", "pooled_sector"]:
            d = pl.get(m, {})
            print(f"  {m:<14} OOS 중앙값 {_pct(d.get('oos_median'))} · 수익비율 {_pct(d.get('profit_ratio'))} (거래발생 {d.get('traded',0)}/{d.get('n',0)})")

    print("\n[판정]")
    for line in _split_lines(_verdict(cv, pl)):
        print(f"  {line}")
    print("=" * 84)
    return cv_df, pooled_df


def _split_lines(text, width=76):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines


def parse_args():
    p = argparse.ArgumentParser(description="FUANT (1)→(2) 의사결정 실행기")
    p.add_argument("--period", type=str, default="1일")
    p.add_argument("--stocks", nargs="*", default=None)
    p.add_argument("--val_years", type=int, default=wf.DEFAULT_VAL_YEARS)
    p.add_argument("--min_train_years", type=int, default=wf.DEFAULT_MIN_TRAIN_YEARS)
    p.add_argument("--step_years", type=int, default=wf.DEFAULT_STEP_YEARS)
    p.add_argument("--windows", type=int, default=4, help="(2) 풀링 비교 공통 윈도우 수")
    p.add_argument("--min_pool", type=int, default=8, help="(2) 각 윈도우 최소 풀 종목 수")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out_prefix", type=str, default="fuant_decision")
    p.add_argument("--entry", type=str, default="baseline", choices=list(ENTRY_PRESETS.keys()),
                   help="진입 게이트 프리셋 (기본 baseline). 거래부족이면 loose-2 권장.")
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
    run(args.period, stocks, args.val_years, args.min_train_years, args.step_years,
        args.windows, args.min_pool, args.seed, plot=not args.no_plot, out_prefix=args.out_prefix,
        entry=ENTRY_PRESETS.get(args.entry))


if __name__ == "__main__":
    main()
