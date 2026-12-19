# =====================================================================
# FUANT — 포워드 검증 (A): 유니버스 선택의 선택편향 제거 테스트
# =====================================================================
"""
무엇을 검증하나
  우리는 6종목 유니버스를 'OOS 성과'를 보고 골랐습니다. 그 OOS가 선택에 쓰였으니
  앞으로의 기대치엔 선택편향이 끼어 있습니다. 이걸 정직하게 거르는 nested 테스트:

    1) 선택(과거만): 후보 종목들을 '홀드아웃 이전' 폴드들로만 평가해 견고성 규칙으로 생존자를 고름.
    2) 검정(미사용): 선택에 한 번도 안 쓴 '최근 holdout_years년' 창에서 전략을 돌려 성과 측정.
    3) 비교: 생존자 vs 비생존자의 홀드아웃 성과.
       - 생존자가 비생존자보다 (그리고 0보다) 잘하면 → 선택 규칙이 미래를 예측 = 포워드 유효(과적합 아님).
       - 비슷하거나 못하면 → 선택편향 의심. 기대치를 보수적으로.

전략은 '확정전략(B+레짐)'으로 고정 — 즉 전략을 새로 튜닝하지 않고, '유니버스 선택 규칙'만 검정합니다.

실행 (Colab)
  import fuant_forward_validation as fv
  fv.run_forward()                                  # 기본 후보 16종목, 홀드아웃 2년
  fv.run_forward(candidates=list(fv.f.ticker_map.keys()))   # 전체 38종목(무거움)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf

# 넓은 후보군(우리가 폴드를 본 종목들). 선택이 '고를 거리'가 있어야 테스트가 의미 있음.
CANDIDATES = [
    "현대차", "기아", "SK", "KB금융", "신한지주", "삼성전기", "삼성물산", "현대모비스", "삼성생명", "셀트리온",
    "삼성SDI", "에코프로비엠", "에코프로", "알테오젠", "HLB", "원익IPS",
]
STOP_PCT = 0.035

# 선택 규칙(유니버스 큐레이션과 동일 기준)
MIN_SEL_FOLDS = 3
SEL_MEDIAN_MIN = 0.0
SEL_PROFIT_MIN = 0.55
SEL_GAP_MAX = 0.10


def _apply_locked():
    f.prob_cutoff_quantile = 0.65
    f.base_prob_cutoff = 0.50
    wf.ENTRY_CHART_FLOOR = 0.05
    wf.ENTRY_RSI_LOW, wf.ENTRY_RSI_HIGH = 15, 85
    wf.ENTRY_STOP_LOSS = STOP_PCT
    wf.ENTRY_BB_REGIME = True
    wf.ENTRY_BB_REGIME_MA = 200
    f.ENABLE_BOLLINGER_BUY = True
    f.ENABLE_WMA_FEATURES = False


def _pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"


def _parse_ve(val_window: str) -> pd.Timestamp:
    # "vs~ve-1day" 형식에서 끝 날짜 파싱
    return pd.Timestamp(val_window.split("~")[1])


def _holdout_eval(stock: str, period: str, holdout_start: pd.Timestamp, val_years: int):
    """미사용 홀드아웃 창[holdout_start, 끝]에서 확정전략 단일 백테스트 (CV와 동일 로직)."""
    prep = wf.prep_stock_full(stock, period)
    if prep is None:
        return None
    df, feats = prep
    if df.index.max() < holdout_start + pd.DateOffset(months=6):
        return None  # 홀드아웃 구간이 너무 짧음
    cfg = f.config[period]
    purge = int(cfg["lookforward"])
    sp = wf._strategy_profile(period, stock)
    mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])

    train = df[df.index < holdout_start]
    if purge > 0 and len(train) > purge:
        train = train.iloc[:-purge]
    train = train.dropna(subset=feats + ["Target"])
    if len(train) < wf.MIN_TRAIN_ROWS or train["Target"].nunique() < 2:
        return None

    lead = (holdout_start - pd.DateOffset(years=val_years)).normalize()
    span = df[(df.index >= lead)].copy().dropna(subset=feats)
    if span.empty:
        return None
    model = f.make_xgb_model()
    model.fit(train[feats].values, train["Target"].astype(int).values)
    span["Final_Signal"] = model.predict_proba(span[feats].values)[:, 1]
    span["Line_Cutoff"] = f.build_rolling_cutoff(
        span["Final_Signal"], window=f.prob_cutoff_window,
        quantile=f.prob_cutoff_quantile, default=f.base_prob_cutoff,
    )
    span = f.build_macd_strategy_signals(span, sp)
    oos = span[span.index >= holdout_start].copy()
    if len(oos) < 30:
        return None
    _m, _t, m = f.run_trade_backtest(oos, max_holding_bars=mhb, strategy_profile=sp)
    return {
        "holdout_cum": float(m["cumulative_return"]),
        "holdout_trades": int(m["trade_count"]),
        "holdout_mdd": float(m["max_drawdown"]),
        "holdout_win": float(m["win_rate"]),
    }


def run_forward(candidates=None, period: str = "1일", holdout_years: int = 2,
                val_years: int = 2, min_train_years: int = 5, step_years: int = 2,
                out_prefix: str = "fuant_forward", plot: bool = True):
    candidates = candidates if candidates else CANDIDATES
    bad = [s for s in candidates if s not in f.ticker_map]
    if bad:
        raise ValueError(f"알 수 없는 종목: {bad}")
    _apply_locked()
    holdout_start = (pd.Timestamp.today().normalize() - pd.DateOffset(years=holdout_years)).normalize()
    print(f"[설정] 확정전략 B+레짐 · period={period} · 후보 {len(candidates)}개")
    print(f"       선택구간: ~{holdout_start.date()} 이전 폴드  |  검정구간(미사용): {holdout_start.date()} ~ 현재\n")

    rows = []
    for stock in candidates:
        folds = wf.run_stock_cv(stock, period, val_years, min_train_years, step_years)
        sel = [r for r in folds if _parse_ve(r["val_window"]) <= holdout_start]
        ho = _holdout_eval(stock, period, holdout_start, val_years)
        if not sel or ho is None:
            print(f"[{stock}] 선택폴드 {len(sel)}개 · 홀드아웃 {'없음' if ho is None else 'OK'} → 제외")
            continue
        sdf = pd.DataFrame(sel)
        traded = sdf[sdf["oos_trades"] > 0]
        sel_median = float(traded["oos_cum_return"].median()) if len(traded) else np.nan
        sel_profit = float((traded["oos_cum_return"] > 0).mean()) if len(traded) else np.nan
        gap = traded.dropna(subset=["is_minus_oos"])
        sel_gap = float(gap["is_minus_oos"].mean()) if len(gap) else np.nan
        survive = bool(len(sel) >= MIN_SEL_FOLDS and not np.isnan(sel_median)
                       and sel_median > SEL_MEDIAN_MIN and sel_profit >= SEL_PROFIT_MIN
                       and not np.isnan(sel_gap) and sel_gap < SEL_GAP_MAX)
        rows.append({
            "stock": stock, "sel_folds": len(sel), "sel_median": sel_median,
            "sel_profit": sel_profit, "sel_gap": sel_gap, "survive": survive,
            "holdout_cum": ho["holdout_cum"], "holdout_trades": ho["holdout_trades"],
            "holdout_mdd": ho["holdout_mdd"], "holdout_win": ho["holdout_win"],
        })
        print(f"[{stock}] 선택: 폴드{len(sel)} 중앙 {_pct(sel_median)} 수익폴드 {_pct(sel_profit)} 격차 {_pct(sel_gap)} "
              f"→ {'✅선택' if survive else '✗제외'}  ‖ 홀드아웃 {_pct(ho['holdout_cum'])} (거래 {ho['holdout_trades']})")

    res = pd.DataFrame(rows)
    res.to_csv(f"{out_prefix}_results.csv", index=False, encoding="utf-8-sig")
    if res.empty:
        print("\n[중단] 평가 가능한 종목이 없습니다.")
        return res

    surv = res[res["survive"]]
    nons = res[~res["survive"]]

    def _agg(d):
        if d.empty:
            return dict(n=0, hold_med=np.nan, hold_mean=np.nan, pos=np.nan, mdd=np.nan)
        return dict(n=len(d), hold_med=float(d["holdout_cum"].median()),
                    hold_mean=float(d["holdout_cum"].mean()),
                    pos=float((d["holdout_cum"] > 0).mean()), mdd=float(d["holdout_mdd"].median()))

    sa, na = _agg(surv), _agg(nons)

    print("\n" + "=" * 92)
    print(f"포워드 검증 결과 — 선택(과거)으로 고른 생존자가 미사용 최근 {holdout_years}년에 더 잘하는가?")
    print("=" * 92)
    print(f"  [선택 생존자 {sa['n']}종목]  홀드아웃 중앙 {_pct(sa['hold_med'])} · 평균 {_pct(sa['hold_mean'])} · "
          f"수익종목 {_pct(sa['pos'])} · MDD중앙 {_pct(sa['mdd'])}")
    print(f"  [비생존자 {na['n']}종목]    홀드아웃 중앙 {_pct(na['hold_med'])} · 평균 {_pct(na['hold_mean'])} · "
          f"수익종목 {_pct(na['pos'])} · MDD중앙 {_pct(na['mdd'])}")
    print(f"  생존자 목록: {list(surv['stock'])}")
    print("-" * 92)
    if sa["n"] and na["n"]:
        edge = sa["hold_med"] - na["hold_med"]
        if sa["hold_med"] > 0 and edge > 0.005:
            verdict = (f"✅ 포워드 유효 — 생존자가 미사용 구간에서도 비생존자보다 중앙 {edge*100:+.1f}%p 우위 + 절대수익 +. "
                       "선택 규칙에 실제 예측력이 있습니다(선택편향만은 아님).")
        elif sa["hold_med"] > 0:
            verdict = ("△ 부분 유효 — 생존자 홀드아웃이 +지만 비생존자 대비 우위가 작습니다. "
                       "전략 자체는 미사용 구간에서도 +지만, '선택'의 추가 가치는 제한적 → 기대치 보수적으로.")
        else:
            verdict = ("⚠ 주의 — 생존자조차 미사용 구간에서 +가 아닙니다. 선택편향/레짐 변화 가능 → "
                       "실거래 전 재점검(기간·비용·종목 수) 필요.")
        print(verdict)
    else:
        print("한쪽 그룹이 비어 비교 불가 — 후보군을 넓혀 다시 실행하세요.")
    print("=" * 92)

    # ── 아깝게 탈락(near-miss): 한 기준만, 작은 차이로 미달 → 유니버스 확장 1순위 ──
    nm_rows = []
    for _, r in nons.iterrows():
        reasons = []
        if r["sel_folds"] < MIN_SEL_FOLDS:
            reasons.append(("폴드부족", f"{int(r['sel_folds'])}<{MIN_SEL_FOLDS}", r["sel_folds"] == MIN_SEL_FOLDS - 1))
        if pd.isna(r["sel_median"]) or r["sel_median"] <= SEL_MEDIAN_MIN:
            reasons.append(("중앙≤0", _pct(r["sel_median"]), (not pd.isna(r["sel_median"])) and r["sel_median"] > -0.02))
        if pd.isna(r["sel_profit"]) or r["sel_profit"] < SEL_PROFIT_MIN:
            reasons.append(("수익폴드<55%", _pct(r["sel_profit"]), (not pd.isna(r["sel_profit"])) and r["sel_profit"] >= 0.45))
        if pd.isna(r["sel_gap"]) or r["sel_gap"] >= SEL_GAP_MAX:
            reasons.append(("격차≥10%", _pct(r["sel_gap"]), (not pd.isna(r["sel_gap"])) and r["sel_gap"] < 0.13))
        if len(reasons) == 1 and reasons[0][2]:  # 실패 1개 & 허용 오차 내
            nm_rows.append({"stock": r["stock"], "사유": f"{reasons[0][0]} ({reasons[0][1]})",
                            "holdout": r["holdout_cum"], "folds": int(r["sel_folds"])})
    if nm_rows:
        nm = pd.DataFrame(nm_rows).sort_values("holdout", ascending=False)
        print("\n아깝게 탈락(near-miss) — 한 기준만 근소 미달 → 유니버스 확장 1순위 후보:")
        for _, x in nm.iterrows():
            print(f"   · {x['stock']:7s} {x['사유']:20s} | 홀드아웃 {_pct(x['holdout'])} (폴드 {x['folds']})")
        print("   ※ 홀드아웃이 +로 큰 near-miss는 기준을 살짝 풀면 합리적 편입 가능(단, 포워드 재검증 필수).")
    else:
        print("\n근소 미달(near-miss) 없음 — 탈락 종목들은 기준에서 뚜렷이 벗어남.")

    if plot:
        _plot_forward(res, sa, na, holdout_years, f"{out_prefix}.png")
    return res


def _plot_forward(res, sa, na, holdout_years, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    d = res.sort_values("holdout_cum", ascending=False)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))
    fig.suptitle(f"FUANT 포워드 검증 — 선택(과거) vs 미사용 최근 {holdout_years}년", fontsize=14, fontweight="bold")

    colors = ["#2e7d32" if s else "#bdbdbd" for s in d["survive"]]
    ax1.bar(range(len(d)), d["holdout_cum"] * 100, color=colors)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(range(len(d))); ax1.set_xticklabels(d["stock"], rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("홀드아웃 수익률 %"); ax1.set_title("① 종목별 홀드아웃 (초록=선택 생존자)")
    ax1.grid(axis="y", alpha=0.3)

    labels = ["홀드아웃 중앙 %", "수익종목 비율 %", "홀드아웃 평균 %"]
    surv_vals = [sa["hold_med"] * 100, sa["pos"] * 100, sa["hold_mean"] * 100]
    nons_vals = [na["hold_med"] * 100, na["pos"] * 100, na["hold_mean"] * 100]
    x = np.arange(len(labels))
    ax2.bar(x - 0.2, surv_vals, 0.4, label=f"생존자({sa['n']})", color="#2e7d32")
    ax2.bar(x + 0.2, nons_vals, 0.4, label=f"비생존자({na['n']})", color="#bdbdbd")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(x); ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_title("② 생존자 vs 비생존자 (홀드아웃)"); ax2.legend(fontsize=9); ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)
    return out_png


if __name__ == "__main__":
    run_forward()
