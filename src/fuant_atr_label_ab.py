# =====================================================================
# FUANT — 실험 9: ATR 적응형 라벨 vs 고정 라벨 A/B
# =====================================================================
"""
질문
  "학습 라벨의 익절/손절을 고정 %(5%/3.5%)가 아니라 종목 변동성에 맞춘
   k×ATR로 주면(2.0×ATR 익절 / 1.0×ATR 손절), 모든 종목이 '같은 변동성 단위'로
   공정하게 라벨링되어 OOS가 개선되고 격차가 줄어드는가?"

왜 중요한가
  ATR%(일변동성)는 종목마다 1.5~4%로 다르다. 저변동주에 5% 익절은 너무 멀어
  도달 전 시간초과되고, 고변동주엔 5%가 하루이틀이면 닿아 노이즈를 수익으로 라벨링한다.
  → 고정 라벨은 종목 성격을 무시. ATR 라벨은 그 편향을 제거하려는 시도.

설계 (누수·공정성 통제)
  - 전략/신호/청산/백테스트는 '확정전략(B+레짐)' 그대로. 바뀌는 건 '학습 라벨' 하나뿐.
  - 즉 XGBoost가 배우는 '정답'만 달라지고, 거래 체결·평가 로직은 동일.
  - 동일 종목·동일 폴드·동일 워크포워드로 고정 라벨 arm과 1:1 비교.
  - ATR 라벨도 경로 의존(먼저 닿는 쪽 우선, 동시 도달 시 손절 우선) — 고정 라벨과 같은 규칙.

판정 (우리 원칙 그대로)
  - OOS 개선 & 격차 비악화 → ATR 라벨 채택 후보 → 옵션 B(전면 재검증)로 확장.
  - 무차이 → 단순한 고정 라벨 유지.
  - 격차 악화 → 거절(실험 9).

실행 (Colab)
  import fuant_atr_label_ab as ab
  ab.run_ab()                                  # 코어 6종목
  ab.run_ab(stocks=["현대차","기아"], k_tp=2.0, k_sl=1.0)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf

CORE_V2 = ["현대차", "기아", "KB금융", "삼성생명", "현대모비스", "이오테크닉스"]
K_TP = 2.0      # 익절 = 진입가 + k_tp × ATR
K_SL = 1.0      # 손절 = 진입가 - k_sl × ATR
FIXED_TP = 0.050
FIXED_SL = 0.035


def _apply_locked():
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
# ATR 적응형 라벨 (고정 라벨과 동일한 경로 의존 규칙, 폭만 ATR 기반)
# ---------------------------------------------------------------------
def build_target_atr(df: pd.DataFrame, lookforward: int, k_tp: float, k_sl: float) -> pd.Series:
    target = np.zeros(len(df), dtype=int)
    close = df["Close"].values
    high = df["High"].values
    low = df["Low"].values
    atr = df["ATR"].values if "ATR" in df else np.full(len(df), np.nan)
    for i in range(len(df) - lookforward):
        a = atr[i]
        if not np.isfinite(a) or a <= 0:
            a = close[i] * 0.02  # ATR 결측 시 2% 폴백
        entry = close[i]
        take_price = entry + k_tp * a
        stop_price = entry - k_sl * a
        for j in range(i + 1, i + lookforward + 1):
            stop_hit = low[j] <= stop_price
            take_hit = high[j] >= take_price
            if stop_hit and take_hit:
                target[i] = 0  # 동시 도달 → 보수적 손절 우선 (고정 라벨과 동일)
                break
            if stop_hit:
                target[i] = 0
                break
            if take_hit:
                target[i] = 1
                break
    return pd.Series(target, index=df.index, name="Target")


def _prep_with_label(stock: str, period: str, label_mode: str, k_tp: float, k_sl: float):
    """prep_stock_full과 동일하되 라벨만 교체. (고정 라벨 경로와 1:1 대조)"""
    cfg = f.config[period]
    full = wf._load_full_history(f.ticker_map[stock], cfg["interval"])
    if full is None or len(full) < wf.MIN_TRAIN_ROWS:
        return None
    news0 = pd.Series(0.0, index=full.index)
    df = f.build_features(full, cfg["channel_window"], news0)  # ATR은 여기서 생성됨
    if label_mode == "fixed":
        df["Target"] = f.build_target_with_exit_rules(
            df, lookforward=cfg["lookforward"], take_profit_pct=FIXED_TP, stop_loss_pct=FIXED_SL)
    else:
        df["Target"] = build_target_atr(df, lookforward=cfg["lookforward"], k_tp=k_tp, k_sl=k_sl)
    df = f.apply_macd_parameters(df, *wf.FIXED_MACD)
    df, feats = f.build_macd_xgb_features(df)
    feats = [c for c in feats if not c.startswith("SEC_")]
    return df, feats


def _run_cv_with_label(stock, period, label_mode, k_tp, k_sl,
                       val_years=2, min_train_years=5, step_years=2):
    """run_stock_cv를 그대로 복제하되 라벨만 주입 (체결·평가 로직 동일)."""
    prep = _prep_with_label(stock, period, label_mode, k_tp, k_sl)
    if prep is None:
        return []
    df, feats = prep
    folds = wf.make_expanding_folds(df.index, val_years, min_train_years, step_years)
    if not folds:
        return []
    cfg = f.config[period]
    purge = int(cfg["lookforward"])
    sp = wf._strategy_profile(period, stock)
    mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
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
            "stock": stock, "sector": sector, "fold": i, "label": label_mode,
            "is_trades": int(is_m["trade_count"]), "is_cum_return": is_cum,
            "oos_trades": int(oos_m["trade_count"]), "oos_cum_return": oos_cum,
            "oos_win_rate": float(oos_m["win_rate"]),
            "oos_max_drawdown": float(oos_m["max_drawdown"]),
            "is_minus_oos": (is_cum - oos_cum) if not np.isnan(is_cum) else np.nan,
        })
    return rows


def _agg(rows, name):
    d = pd.DataFrame(rows)
    if d.empty:
        return None, d
    t = d[d["oos_trades"] > 0]
    g = t.dropna(subset=["is_minus_oos"])
    out = {
        "라벨": name, "폴드": len(d), "거래폴드": len(t),
        "거래중앙": float(t["oos_trades"].median()) if len(t) else np.nan,
        "OOS평균": float(t["oos_cum_return"].mean()) if len(t) else np.nan,
        "OOS중앙": float(t["oos_cum_return"].median()) if len(t) else np.nan,
        "수익폴드": float((t["oos_cum_return"] > 0).mean()) if len(t) else np.nan,
        "MDD중앙": float(t["oos_max_drawdown"].median()) if len(t) else np.nan,
        "격차": float(g["is_minus_oos"].mean()) if len(g) else np.nan,
    }
    return out, d


def run_ab(stocks=None, period="1일", k_tp=K_TP, k_sl=K_SL,
           min_train_years=5, out_prefix="fuant_atr_label", plot=True):
    stocks = stocks or CORE_V2
    bad = [s for s in stocks if s not in f.ticker_map]
    if bad:
        raise ValueError(f"알 수 없는 종목: {bad}")
    _apply_locked()
    print(f"[설정] 확정전략 B+레짐 · period={period} · 종목 {len(stocks)}개")
    print(f"       고정 라벨(익절 {FIXED_TP*100:.1f}% / 손절 {FIXED_SL*100:.1f}%)  vs  "
          f"ATR 라벨(익절 {k_tp:g}×ATR / 손절 {k_sl:g}×ATR)")
    print(f"       바뀌는 것은 '학습 라벨'뿐 — 신호·청산·백테스트 로직은 동일\n")

    fixed_rows, atr_rows, per_stock = [], [], []
    for idx, s in enumerate(stocks, 1):
        fr = _run_cv_with_label(s, period, "fixed", k_tp, k_sl, 2, min_train_years, 2)
        ar = _run_cv_with_label(s, period, "atr", k_tp, k_sl, 2, min_train_years, 2)
        if not fr or not ar:
            print(f"[{idx}/{len(stocks)}] {s}: 폴드 부족 → 제외")
            continue
        fixed_rows += fr
        atr_rows += ar
        ft = pd.DataFrame(fr).query("oos_trades>0")
        at = pd.DataFrame(ar).query("oos_trades>0")
        fx_med = float(ft["oos_cum_return"].median()) if len(ft) else np.nan
        at_med = float(at["oos_cum_return"].median()) if len(at) else np.nan
        fx_gap = float(pd.DataFrame(fr).dropna(subset=["is_minus_oos"])["is_minus_oos"].mean())
        at_gap = float(pd.DataFrame(ar).dropna(subset=["is_minus_oos"])["is_minus_oos"].mean())
        per_stock.append({"stock": s, "fixed_med": fx_med, "atr_med": at_med,
                          "delta_med": at_med - fx_med, "fixed_gap": fx_gap, "atr_gap": at_gap})
        print(f"[{idx}/{len(stocks)}] {s}: OOS중앙 고정 {_pct(fx_med)} vs ATR {_pct(at_med)}"
              f"  | 격차 고정 {_pct(fx_gap)} vs ATR {_pct(at_gap)}")

    fa, fdf = _agg(fixed_rows, f"고정 {FIXED_TP*100:.1f}%/{FIXED_SL*100:.1f}%")
    aa, adf = _agg(atr_rows, f"ATR {k_tp:g}×/{k_sl:g}×")
    if fa is None or aa is None:
        print("\n[중단] 집계할 결과가 없습니다.")
        return None
    ps = pd.DataFrame(per_stock)
    fdf.to_csv(f"{out_prefix}_fixed.csv", index=False, encoding="utf-8-sig")
    adf.to_csv(f"{out_prefix}_atr.csv", index=False, encoding="utf-8-sig")

    comp = pd.DataFrame([fa, aa])
    print("\n" + "=" * 96)
    print("실험 9 — ATR 적응형 라벨 vs 고정 라벨 (확정전략·워크포워드)")
    print("=" * 96)
    show = comp.copy()
    for c in ["OOS평균", "OOS중앙", "수익폴드", "MDD중앙", "격차"]:
        show[c] = show[c].map(_pct)
    print(show.to_string(index=False))
    print("-" * 96)
    d_med = aa["OOS중앙"] - fa["OOS중앙"]
    d_gap = aa["격차"] - fa["격차"]
    print(f"OOS중앙 변화(ATR−고정): {_pct(d_med)}p · 격차 변화: {_pct(d_gap)}p")
    print(f"종목별: 개선 {(ps['delta_med']>0.005).sum()} / 악화 {(ps['delta_med']<-0.005).sum()} / "
          f"무차이 {((ps['delta_med'].abs()<=0.005)).sum()}")
    print("-" * 96)

    oos_up = d_med >= 0.005
    oos_same = abs(d_med) < 0.005
    gap_ok = d_gap <= 0.01
    if oos_up and gap_ok:
        verdict = ("✅ ATR 라벨 우세 — OOS 개선 + 격차 비악화. 채택 후보. "
                   "→ 옵션 B(8개 실험 전면 재검증)로 확장할 가치 있음.")
    elif oos_same and gap_ok:
        verdict = ("△ 무차이 — OOS 이득이 미미. 단순한 고정 라벨 유지. "
                   "(ATR 라벨이 공정성은 좋지만 성과 이득으로 이어지진 않음)")
    else:
        verdict = ("✗ 고정 라벨 유지 — ATR 라벨이 OOS를 못 올리거나 격차를 키움. "
                   "실험 9로 거절 기록. 라벨 변동성 적응의 이득 없음.")
    print(verdict)
    print("=" * 96)

    if plot:
        _plot(comp, ps, k_tp, k_sl, f"{out_prefix}.png")
    return {"compare": comp, "per_stock": ps, "fixed": fdf, "atr": adf, "verdict": verdict}


def _plot(comp, ps, k_tp, k_sl, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6))
    fig.suptitle(f"FUANT 실험 9 — ATR 적응형 라벨({k_tp:g}×/{k_sl:g}×) vs 고정 라벨", fontsize=14, fontweight="bold")
    labels = ["OOS 중앙 %", "수익폴드 %", "격차 %"]
    fx = [comp.iloc[0]["OOS중앙"] * 100, comp.iloc[0]["수익폴드"] * 100, comp.iloc[0]["격차"] * 100]
    at = [comp.iloc[1]["OOS중앙"] * 100, comp.iloc[1]["수익폴드"] * 100, comp.iloc[1]["격차"] * 100]
    x = np.arange(len(labels))
    a1.bar(x - 0.2, fx, 0.4, label="고정 라벨", color="#1f8a8c")
    a1.bar(x + 0.2, at, 0.4, label="ATR 라벨", color="#e0a100")
    a1.axhline(0, color="black", lw=0.8); a1.set_xticks(x); a1.set_xticklabels(labels)
    a1.set_title("① 집계 비교"); a1.legend(); a1.grid(axis="y", alpha=0.3)

    d = ps.sort_values("delta_med")
    colors = ["#2e7d32" if v > 0 else "#c62828" for v in d["delta_med"]]
    a2.barh(range(len(d)), d["delta_med"] * 100, color=colors)
    a2.axvline(0, color="black", lw=0.8); a2.set_yticks(range(len(d)))
    a2.set_yticklabels(d["stock"], fontsize=9)
    a2.set_xlabel("OOS중앙 변화 %p (ATR − 고정)"); a2.set_title("② 종목별 효과"); a2.grid(axis="x", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    run_ab()
