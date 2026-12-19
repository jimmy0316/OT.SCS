# =====================================================================
# FUANT — 목표가 시각화 (확정전략 B+레짐, 1일)
# =====================================================================
"""
무엇을 그리나
  확정전략(loose-2 + BB재진입 + 추세레짐, 손절 -3.5%)으로 종목별 '최근 진입 신호'를
  잡고, 그 자리에 세 가지 가격선을 얹어 한 장으로 보여줍니다.
    - 진입가  : 신호 봉 종가
    - 손절가  : 진입가 × (1 - 3.5%)            [엔진 기계적 손절과 동일]
    - 목표가  : 진입가 + (배수 × ATR)           [메인 = 변동성 기반]
    - R:R     : (목표폭) / (손절폭)  자동 표기
  배경에 볼린저밴드와 회귀채널(추세 경로, 옅은 참고선)을 함께 깔고, 아래에 MACD 패널.

기준 정리
  - 목표가는 ATR 배수가 메인(종목별 변동성 자동 반영, 손절과 같은 리스크 단위라 R:R이 의미).
  - 회귀채널 상단/하단은 '경로 참고선'으로만 표시(채널 폭에 따라 R:R이 들쭉날쭉해 메인엔 부적합).
  - 최근 창에 진입 신호가 없으면 '현재가 기준 가상 목표가'로 표시합니다.

실행 (Colab, yfinance 필요)
  import fuant_target_viz as tv
  tv.run(tv.f.__dict__ and None)               # (예시 아님)
  tv.run(stocks=["현대차","기아","SK","KB금융","셀트리온","삼성생명"], atr_mult=2.0)
  tv.plot_target("현대차", atr_mult=2.0)        # 한 종목만
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mplfinance as mpf

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf

CORE_UNIVERSE = ["현대차", "기아", "SK", "KB금융", "셀트리온", "삼성생명"]
STOP_PCT = 0.035          # 확정 손절폭
DEFAULT_ATR_MULT = 2.0    # 목표 = 진입 + 2×ATR (조절 가능)


def _apply_locked():
    """확정전략(B+레짐) 노브를 엔진/CV에 적용."""
    f.prob_cutoff_quantile = 0.65
    f.base_prob_cutoff = 0.50
    wf.ENTRY_CHART_FLOOR = 0.05
    wf.ENTRY_RSI_LOW, wf.ENTRY_RSI_HIGH = 15, 85
    wf.ENTRY_STOP_LOSS = STOP_PCT
    wf.ENTRY_BB_REGIME = True
    wf.ENTRY_BB_REGIME_MA = 200
    f.ENABLE_BOLLINGER_BUY = True
    f.ENABLE_WMA_FEATURES = False


def prepare(stock: str, period: str = "1일", signal_bars: int = 240):
    """전체 히스토리로 학습 → 최근 구간에 신호 생성(확정 프로파일)."""
    _apply_locked()
    prep = wf.prep_stock_full(stock, period)
    if prep is None:
        return None
    df, feats = prep
    sp = wf._strategy_profile(period, stock)
    cfg = f.config[period]
    purge = int(cfg["lookforward"])

    span = df.tail(signal_bars).copy().dropna(subset=feats)
    if len(span) < 60:
        return None
    train = df[df.index < span.index[0]]
    if purge > 0 and len(train) > purge:
        train = train.iloc[:-purge]
    train = train.dropna(subset=feats + ["Target"])
    if len(train) < wf.MIN_TRAIN_ROWS or train["Target"].nunique() < 2:
        return None

    model = f.make_xgb_model()
    model.fit(train[feats].values, train["Target"].astype(int).values)
    span["Final_Signal"] = model.predict_proba(span[feats].values)[:, 1]
    span["Line_Cutoff"] = f.build_rolling_cutoff(
        span["Final_Signal"], window=f.prob_cutoff_window,
        quantile=f.prob_cutoff_quantile, default=f.base_prob_cutoff,
    )
    span = f.build_macd_strategy_signals(span, sp)
    mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
    return df, span, sp, mhb


def _levels(entry_price: float, atr: float, atr_mult: float):
    stop = entry_price * (1 - STOP_PCT)
    target = entry_price + atr_mult * atr
    risk = entry_price - stop
    rr = (target - entry_price) / risk if risk > 0 else float("nan")
    return stop, target, rr


def plot_target(stock: str, period: str = "1일", atr_mult: float = DEFAULT_ATR_MULT,
                plot_bars: int = 130, out_prefix: str = "fuant_target", plot: bool = True):
    prep = prepare(stock, period)
    if prep is None:
        print(f"[{stock}] 데이터/학습 부족 → 건너뜀")
        return None
    df, span, sp, mhb = prep

    plot_df = span.tail(plot_bars).copy()
    buys = plot_df.index[plot_df["Buy_Signal"].fillna(False)]
    if len(buys) > 0:
        entry_idx = buys[-1]
        hypothetical = False
    else:
        entry_idx = plot_df.index[-1]
        hypothetical = True

    entry_price = float(plot_df["Close"].loc[entry_idx])
    atr = float(plot_df["ATR"].loc[entry_idx]) if pd.notna(plot_df["ATR"].loc[entry_idx]) else entry_price * 0.02
    stop, target, rr = _levels(entry_price, atr, atr_mult)
    to_target = target / entry_price - 1.0

    # ---- mplfinance 구성 ----
    style = mpf.make_mpf_style(base_mpf_style="charles",
                               rc={"font.family": "NanumGothic", "axes.unicode_minus": False})
    apds = []
    for col, color in [("Channel_Upper", "#9e9e9e"), ("Channel_Lower", "#9e9e9e")]:
        if col in plot_df and not plot_df[col].isna().all():
            apds.append(mpf.make_addplot(plot_df[col], color=color, linestyle=":", width=0.9, alpha=0.7, panel=0))
    if "BB_Upper" in plot_df and not plot_df["BB_Upper"].isna().all():
        apds.append(mpf.make_addplot(plot_df["BB_Upper"], color="#ff9800", linestyle="--", width=0.9, panel=0))
    if "BB_Lower" in plot_df and not plot_df["BB_Lower"].isna().all():
        apds.append(mpf.make_addplot(plot_df["BB_Lower"], color="#00bcd4", linestyle="--", width=0.9, panel=0))

    marker = pd.Series(np.nan, index=plot_df.index)
    marker.loc[buys] = plot_df["Low"].loc[buys] * 0.985
    if not marker.isna().all():
        apds.append(mpf.make_addplot(marker, type="scatter", marker="^", markersize=110, color="#2e7d32", panel=0))

    if "MACD" in plot_df:
        apds.append(mpf.make_addplot(plot_df["MACD"], panel=1, color="#1565c0", width=0.9, ylabel="MACD"))
        apds.append(mpf.make_addplot(plot_df["MACD_Signal"], panel=1, color="#ff9800", width=0.9))
        hist_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in plot_df["MACD_Hist"].fillna(0)]
        apds.append(mpf.make_addplot(plot_df["MACD_Hist"], panel=1, type="bar", color=hist_colors, alpha=0.5))

    hlines = dict(hlines=[entry_price, stop, target],
                  colors=["#1565c0", "#c62828", "#2e7d32"],
                  linestyle=["-", "--", "--"], linewidths=[1.1, 1.3, 1.3])

    title = f"\n{stock} · 목표가 시각화 (1일)  —  {'⚠가상(최근 신호 없음)' if hypothetical else '최근 진입 ' + str(entry_idx.date())}"
    out_png = f"{out_prefix}_{stock}.png"
    fig, axes = mpf.plot(
        plot_df[["Open", "High", "Low", "Close", "Volume"]], type="candle", style=style,
        addplot=apds, hlines=hlines, volume=False, returnfig=True,
        figsize=(14, 8), panel_ratios=(3, 1), tight_layout=True,
    )
    ax = axes[0]
    ax.set_title(title.strip(), fontsize=13, fontweight="bold", pad=12)
    _lo = min(float(plot_df["Low"].min()), stop)
    _hi = max(float(plot_df["High"].max()), target)
    _pad = (_hi - _lo) * 0.06
    ax.set_ylim(_lo - _pad, _hi + _pad)
    box = (f"진입 {entry_price:,.0f}\n"
           f"목표 {target:,.0f}  (+{to_target*100:.1f}% = {atr_mult:g}×ATR)\n"
           f"손절 {stop:,.0f}  (-{STOP_PCT*100:.1f}%)\n"
           f"R:R = {rr:.2f}")
    ax.text(0.015, 0.985, box, transform=ax.transAxes, va="top", ha="left", fontsize=11,
            fontweight="bold", bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#1565c0", alpha=0.92))

    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"[{stock}] 진입 {entry_price:,.0f} · 목표 {target:,.0f}(+{to_target*100:.1f}%) · 손절 {stop:,.0f}(-3.5%) · "
          f"R:R {rr:.2f}{'  (가상)' if hypothetical else ''} → {out_png}")
    if plot:
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)
    return {"stock": stock, "entry_date": str(entry_idx.date()), "hypothetical": hypothetical,
            "entry": entry_price, "stop": stop, "target": target, "rr": rr, "png": out_png}


def run(stocks=None, period: str = "1일", atr_mult: float = DEFAULT_ATR_MULT, plot_bars: int = 130,
        out_prefix: str = "fuant_target", plot: bool = True):
    stocks = stocks if stocks else CORE_UNIVERSE
    bad = [s for s in stocks if s not in f.ticker_map]
    if bad:
        raise ValueError(f"알 수 없는 종목: {bad}")
    print(f"[설정] 확정전략 B+레짐 · 목표 = 진입 + {atr_mult:g}×ATR · 손절 -{STOP_PCT*100:.1f}% · 종목 {len(stocks)}개\n")
    rows = []
    for s in stocks:
        r = plot_target(s, period, atr_mult=atr_mult, plot_bars=plot_bars, out_prefix=out_prefix, plot=plot)
        if r:
            rows.append(r)
    if rows:
        summary = pd.DataFrame(rows)[["stock", "entry_date", "entry", "stop", "target", "rr", "hypothetical"]]
        print("\n" + "=" * 70)
        print("목표가 요약")
        print("=" * 70)
        print(summary.to_string(index=False))
    return rows


if __name__ == "__main__":
    run()
