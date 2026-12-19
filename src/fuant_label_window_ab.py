# =====================================================================
# FUANT — 실험 10: 라벨 채점 창 A/B (5일 vs 10일 vs 20일)
# =====================================================================
"""
질문
  "학습 라벨의 채점 창(앞으로 며칠을 보고 익절/손절 도달을 판정하는가)을
   5일에서 10·20일로 늘리면, '더 길게 봐서 수익 나는 신호'를 정답으로 배워
   OOS가 개선되고 격차가 줄어드는가?"

가설 (반증 가능)
  실제 청산은 MACD 숄더(모멘텀 소멸)로 보유 지평이 약 1주 ≈ 5거래일이다.
  따라서 채점 창 5일이 보유 지평과 일치한다. 창을 10·20일로 늘리면 '라벨이 보는 미래'가
  실제 청산보다 길어져 라벨-청산 간극이 생긴다 → 실험 9(ATR 라벨)가 깨진 그 메커니즘.
  예측: 10·20일이 OOS 중앙을 떨어뜨리고 IS-OOS 격차를 키운다.

설계 (누수·공정성 통제 — 실험 9와 동일 골격)
  - 전략/신호/청산/백테스트는 확정전략(loose-2 + BB + 레짐) 그대로.
  - 바뀌는 것은 '학습 라벨의 채점 창(lookforward)' 하나뿐.
  - ★ 채점 창에 맞춰 purge도 함께 늘림: 라벨이 window일 미래를 보면 학습셋 끝 window행을
    제거해야 라벨이 검증구간을 훔쳐보지 않는다(경계 누수 차단).
  - ★ 실제 매매 청산(max_holding_bars)은 확정값 고정 — 모델이 배우는 '정답'만 바뀌고
    체결·평가 로직은 동일. (5일 라벨로 배우든 20일 라벨로 배우든, 거래는 같은 규칙으로)
  - 동일 종목·동일 폴드·동일 워크포워드로 1:1 비교.

판정 (실험 9와 동일 관문)
  - OOS 개선 & 격차 비악화 → 채택 후보(포워드 재검증 전제).
  - 무차이 → 단순한 5일 유지.
  - 격차 악화 → 거절.

실행 (Colab; fuant_v8_fixed, fuant_walkforward_cv 필요)
  import fuant_label_window_ab as lw
  lw.run_window_ab()                                   # 코어 6종목, 창 5/10/20
  lw.run_window_ab(stocks=["현대차","기아"], windows=[5,10,20])
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf

CORE_V2 = ["현대차", "기아", "KB금융", "삼성생명", "현대모비스", "이오테크닉스"]
WINDOWS = [5, 10, 20]
BASELINE = 5


def _apply_locked():
    """확정전략(loose-2 + BB 재진입 + 추세 레짐) 잠금 — six_diagnosis._apply_locked와 동일."""
    f.prob_cutoff_quantile = 0.65
    f.base_prob_cutoff = 0.50
    wf.ENTRY_CHART_FLOOR = 0.05
    wf.ENTRY_RSI_LOW, wf.ENTRY_RSI_HIGH = 15, 85
    wf.ENTRY_STOP_LOSS = 0.035
    wf.ENTRY_BB_REGIME = True
    wf.ENTRY_BB_REGIME_MA = 200
    f.ENABLE_BOLLINGER_BUY = True
    f.ENABLE_WMA_FEATURES = False


def _pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"


# ---------------------------------------------------------------------
# 채점 창=window 로 라벨 생성 (그 외 prep는 확정전략 그대로)
# ---------------------------------------------------------------------
def _prep_with_window(stock, period, window):
    cfg = f.config[period]
    full = wf._load_full_history(f.ticker_map[stock], cfg["interval"])
    if full is None or len(full) < wf.MIN_TRAIN_ROWS:
        return None
    news0 = pd.Series(0.0, index=full.index)
    df = f.build_features(full, cfg["channel_window"], news0)
    # ★ 채점 창만 window로. 익절/손절은 확정 trade_rule 그대로(라벨 폭 동일, 보는 기간만 변주).
    df["Target"] = f.build_target_with_exit_rules(
        df, lookforward=int(window),
        take_profit_pct=f.trade_rule["target_profit_pct"],
        stop_loss_pct=f.trade_rule["stop_loss_pct"])
    df = f.apply_macd_parameters(df, *wf.FIXED_MACD)
    df, feats = f.build_macd_xgb_features(df)
    feats = [c for c in feats if not c.startswith("SEC_")]
    return df, feats


# ---------------------------------------------------------------------
# 채점 창 window 의 워크포워드 CV (purge=window, 체결은 확정값 고정)
# ---------------------------------------------------------------------
def _run_cv_with_window(stock, period, window, val_years=2, min_train_years=5, step_years=2):
    prep = _prep_with_window(stock, period, window)
    if prep is None:
        return []
    df, feats = prep
    folds = wf.make_expanding_folds(df.index, val_years, min_train_years, step_years)
    if not folds:
        return []
    cfg = f.config[period]
    purge = int(window)                                            # 라벨 창에 맞춘 누수 차단
    sp = wf._strategy_profile(period, stock)
    mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])   # 매매 청산은 확정값 고정
    sector = f.get_sector(stock)
    rows = []
    for i, (vs, ve) in enumerate(folds, start=1):
        train = df[df.index < vs]
        if purge > 0 and len(train) > purge:
            train = train.iloc[:-purge]
        train = train.dropna(subset=feats + ["Target"])
        if len(train) < wf.MIN_TRAIN_ROWS or train["Target"].nunique() < 2:
            continue
        model = f.make_xgb_model()
        model.fit(train[feats].values, train["Target"].astype(int).values)
        is_start = (vs - pd.DateOffset(years=val_years)).normalize()
        span = df[(df.index >= is_start) & (df.index < ve)].copy().dropna(subset=feats)
        if span.empty:
            continue
        span["Final_Signal"] = model.predict_proba(span[feats].values)[:, 1]
        span["Line_Cutoff"] = f.build_rolling_cutoff(
            span["Final_Signal"], window=f.prob_cutoff_window,
            quantile=f.prob_cutoff_quantile, default=f.base_prob_cutoff)
        span = f.build_macd_strategy_signals(span, sp)
        is_slice = span[(span.index >= is_start) & (span.index < vs)].copy()
        oos_slice = span[(span.index >= vs) & (span.index < ve)].copy()
        if len(oos_slice) < 30:
            continue
        if len(is_slice) >= 30:
            _, _, is_m = f.run_trade_backtest(is_slice, max_holding_bars=mhb, strategy_profile=sp)
        else:
            is_m = {"cumulative_return": np.nan, "trade_count": 0}
        _, _, oos_m = f.run_trade_backtest(oos_slice, max_holding_bars=mhb, strategy_profile=sp)
        is_cum = float(is_m["cumulative_return"])
        oos_cum = float(oos_m["cumulative_return"])
        rows.append({
            "stock": stock, "sector": sector, "fold": i, "window": int(window),
            "oos_trades": int(oos_m["trade_count"]), "oos_cum_return": oos_cum,
            "oos_win_rate": float(oos_m["win_rate"]),
            "oos_max_drawdown": float(oos_m["max_drawdown"]),
            "is_minus_oos": (is_cum - oos_cum) if not np.isnan(is_cum) else np.nan,
        })
    return rows


def _agg(rows, name):
    d = pd.DataFrame(rows)
    if d.empty:
        return None
    t = d[d["oos_trades"] > 0]
    g = t.dropna(subset=["is_minus_oos"])
    return {
        "채점창": name, "폴드": len(d), "거래폴드": len(t),
        "OOS평균": float(t["oos_cum_return"].mean()) if len(t) else np.nan,
        "OOS중앙": float(t["oos_cum_return"].median()) if len(t) else np.nan,
        "수익폴드": float((t["oos_cum_return"] > 0).mean()) if len(t) else np.nan,
        "MDD중앙": float(t["oos_max_drawdown"].median()) if len(t) else np.nan,
        "격차": float(g["is_minus_oos"].mean()) if len(g) else np.nan,
    }


def run_window_ab(stocks=None, period="1일", windows=WINDOWS, baseline=BASELINE,
                  min_train_years=5, out_prefix="fuant_label_window", plot=True):
    stocks = stocks or CORE_V2
    bad = [s for s in stocks if s not in f.ticker_map]
    if bad:
        raise ValueError(f"알 수 없는 종목: {bad}")
    _apply_locked()
    print(f"[설정] 확정전략(loose-2+BB+레짐) · period={period} · 종목 {len(stocks)}개 · 채점창 {windows}")
    print("       바뀌는 것은 '학습 라벨 채점 창(lookforward)'뿐 — 신호·청산·백테스트 동일\n")

    rows_by_w = {w: [] for w in windows}
    per_stock = []
    for idx, s in enumerate(stocks, 1):
        srow = {"stock": s}
        tmp = {}
        ok = True
        for w in windows:
            r = _run_cv_with_window(s, period, w, 2, min_train_years, 2)
            if not r:
                ok = False
                break
            rows_by_w[w] += r
            tt = pd.DataFrame(r).query("oos_trades>0")
            med = float(tt["oos_cum_return"].median()) if len(tt) else np.nan
            gap = float(pd.DataFrame(r).dropna(subset=["is_minus_oos"])["is_minus_oos"].mean())
            tmp[w] = (med, gap)
        if not ok:
            print(f"[{idx}/{len(stocks)}] {s}: 폴드 부족 → 제외")
            continue
        for w in windows:
            srow[f"med_{w}"] = tmp[w][0]
            srow[f"gap_{w}"] = tmp[w][1]
        per_stock.append(srow)
        msg = " · ".join(f"{w}일 {_pct(tmp[w][0])}" for w in windows)
        print(f"[{idx}/{len(stocks)}] {s}: OOS중앙 {msg}")

    aggs = [a for a in (_agg(rows_by_w[w], f"{w}일") for w in windows) if a is not None]
    if not aggs:
        print("\n[중단] 집계할 결과가 없습니다.")
        return None
    comp = pd.DataFrame(aggs)
    ps = pd.DataFrame(per_stock)

    print("\n" + "=" * 96)
    print("실험 10 — 라벨 채점 창 A/B (확정전략·워크포워드)")
    print("=" * 96)
    show = comp.copy()
    for c in ["OOS평균", "OOS중앙", "수익폴드", "MDD중앙", "격차"]:
        show[c] = show[c].map(_pct)
    print(show.to_string(index=False))
    print("-" * 96)

    base = next((a for a in aggs if a["채점창"] == f"{baseline}일"), aggs[0])
    for a in aggs:
        if a["채점창"] == base["채점창"]:
            continue
        d_med = a["OOS중앙"] - base["OOS중앙"]
        d_gap = a["격차"] - base["격차"]
        print(f"{a['채점창']} vs {base['채점창']}: OOS중앙 {_pct(d_med)}p · 격차 {_pct(d_gap)}p")
    print("-" * 96)

    improved = []
    for a in aggs:
        if a["채점창"] == base["채점창"]:
            continue
        d_med = a["OOS중앙"] - base["OOS중앙"]
        d_gap = a["격차"] - base["격차"]
        if d_med >= 0.005 and d_gap <= 0.01:
            improved.append(a["채점창"])
    if improved:
        verdict = (f"△/✅ {', '.join(improved)}이 5일 대비 OOS 개선 + 격차 비악화 — 채택 후보. "
                   "단 편입 시 포워드 재검증 전제(임계값 규율과 동일).")
    else:
        verdict = ("✗ 5일 유지 — 10·20일 어느 것도 OOS를 못 올리거나 격차를 키움. "
                   "'5일 = 보유 지평'이 데이터로 확인됨(실험 10 거절).")
    print(verdict)
    print("=" * 96)

    for w in windows:
        pd.DataFrame(rows_by_w[w]).to_csv(f"{out_prefix}_{w}d.csv", index=False, encoding="utf-8-sig")
    if plot:
        _plot(comp, ps, windows, base["채점창"], f"{out_prefix}.png")
    return {"compare": comp, "per_stock": ps, "verdict": verdict}


def _plot(comp, ps, windows, base_name, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6))
    fig.suptitle("FUANT 실험 10 — 라벨 채점 창 5/10/20일", fontsize=14, fontweight="bold")
    x = np.arange(len(comp))
    a1.bar(x - 0.27, comp["OOS중앙"] * 100, 0.27, label="OOS 중앙 %", color="#1f8a8c")
    a1.bar(x, comp["수익폴드"] * 100, 0.27, label="수익폴드 %", color="#7fbfc1")
    a1.bar(x + 0.27, comp["격차"] * 100, 0.27, label="격차 %", color="#e0a100")
    a1.axhline(0, color="black", lw=0.8)
    a1.set_xticks(x); a1.set_xticklabels(comp["채점창"]); a1.set_title("① 채점창별 집계")
    a1.legend(fontsize=8); a1.grid(axis="y", alpha=0.3)
    if not ps.empty:
        for w in windows:
            col = f"med_{w}"
            if col in ps:
                a2.plot(range(len(ps)), ps[col] * 100, marker="o", label=f"{w}일")
        a2.axhline(0, color="black", lw=0.8)
        a2.set_xticks(range(len(ps))); a2.set_xticklabels(ps["stock"], rotation=45, ha="right", fontsize=8)
        a2.set_ylabel("OOS 중앙 %"); a2.set_title("② 종목별 창 효과")
        a2.legend(fontsize=8); a2.grid(alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    run_window_ab()
