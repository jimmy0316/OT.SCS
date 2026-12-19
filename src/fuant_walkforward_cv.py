# =====================================================================
# FUANT — Expanding-window Walk-forward CV (종목별 가변 기간)
# =====================================================================
"""
설계 (사용자 의도 반영)
  - 각 종목의 '가용 기간 전체'를 사용합니다(2010 고정 아님). 종목마다 폴드 수가 다릅니다.
  - expanding-window: 학습 = 검증블록 '이전의 모든 과거'(시간이 갈수록 커짐).
    → 셀트리온·현대차 같은 장수주는 후반 폴드에서 학습이 ~12년에 도달합니다.
  - 검증블록 = 2년, 비겹치게(step=2년) 슬라이드. 시계열 누수 없음(학습은 검증보다 항상 과거).
  - 모델 결정 = '폴드 평균으로 일반화 추정'. 가장 좋은 폴드를 고르지 않습니다(그건 검증셋 과적합).
  - MACD는 표준 12·26·9 고정(폴드마다 재최적화하면 선택자유도가 다시 늘어 과적합).

왜 '가장 나은 폴드 선택'을 안 하나
  여러 폴드 중 검증점수 최고를 고르면 그 검증구간에 과적합됩니다. CV의 목적은
  '평균/중앙값 + 분산'으로 실제 일반화 성능을 정직하게 추정하는 것입니다.
  실제 배포 모델은 CV로 방법이 검증된 뒤, 전체(또는 최근 직전까지) 데이터로 1회 학습하면 됩니다.

전제 / 범위
  - 2년 검증이 의미 있는 일·주봉(1d/1wk)만.
  - 같은 폴더에 fuant_v8_fixed.py 필요. yfinance 네트워크 필요(실데이터).

실행
  python fuant_walkforward_cv.py --period 1일
  python fuant_walkforward_cv.py --period 1일 --min_train_years 5 --step_years 2
  python fuant_walkforward_cv.py --period 1일 --stocks 셀트리온 현대차 삼성전기 KB금융
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f


LONG_INTERVALS = ("1d", "1wk")
WIDE_FETCH_START = "2005-01-01"
FIXED_MACD = tuple(int(x) for x in f.MACD_PRIOR)
MIN_TRAIN_ROWS = 300
DEFAULT_VAL_YEARS = 2
DEFAULT_MIN_TRAIN_YEARS = 4
DEFAULT_STEP_YEARS = 2

# 진입 게이트 노브 (entry-sweep 등에서 조절). 기본값은 엔진 기본과 동일.
ENTRY_CHART_FLOOR = 0.15
ENTRY_RSI_LOW = 25
ENTRY_RSI_HIGH = 78
ENTRY_STOP_LOSS = None   # None이면 엔진 기본(trade_rule, 일봉 -3.5%) 사용. A/B에서 손절폭 조절용.
ENTRY_BB_REGIME = False  # True면 BB 재진입을 상승추세(종가>장기MA)에서만 허용.
ENTRY_BB_REGIME_MA = 200 # 레짐 판단 이동평균 길이(일봉 기준 200; 주봉은 더 짧게).


# ---------------------------------------------------------------------
# 데이터 로딩 (테스트에서 monkeypatch 가능)
# ---------------------------------------------------------------------
_hist_cache: dict = {}


def _load_full_history(ticker: str, interval: str):
    key = (ticker, interval)
    if key in _hist_cache:
        return _hist_cache[key]
    try:
        df = f.yf.Ticker(ticker).history(start=WIDE_FETCH_START, interval=interval, auto_adjust=True)
    except Exception as e:
        print(f"   [수집 실패] {ticker} {interval}: {e}")
        _hist_cache[key] = None
        return None
    if df is None or df.empty:
        _hist_cache[key] = None
        return None
    df.columns = [str(c).capitalize() for c in df.columns]
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    _hist_cache[key] = df
    return df


def _strategy_profile(period: str, stock: str) -> dict:
    sp = f.get_period_strategy_profile(period)
    sp["selected_period"] = period
    sp["selected_stock_name"] = stock
    sp["macd_chart_floor_filter"] = float(ENTRY_CHART_FLOOR)
    sp["rsi_entry_low"] = float(ENTRY_RSI_LOW)
    sp["rsi_entry_high"] = float(ENTRY_RSI_HIGH)
    if ENTRY_STOP_LOSS is not None:
        sp["stop_loss_pct"] = float(ENTRY_STOP_LOSS)
    sp["bb_regime_filter"] = bool(ENTRY_BB_REGIME)
    sp["bb_regime_ma"] = int(ENTRY_BB_REGIME_MA)
    sp["slippage_rate"] = float(f.slippage_overrides.get(stock, f.trade_rule["slippage_rate"]))
    return sp


# ---------------------------------------------------------------------
# 폴드(검증 블록) 생성 — expanding window, 비겹침
# ---------------------------------------------------------------------
def make_expanding_folds(dates: pd.DatetimeIndex, val_years: int, min_train_years: int, step_years: int) -> list:
    """각 폴드 = (val_start, val_end). 학습은 val_start 이전의 모든 과거(호출부에서 처리)."""
    if len(dates) == 0:
        return []
    start, end = dates[0], dates[-1]
    folds = []
    val_start = (start + pd.DateOffset(years=min_train_years)).normalize()
    while True:
        val_end = (val_start + pd.DateOffset(years=val_years)).normalize()
        if val_end > end:
            break
        folds.append((val_start, val_end))
        val_start = (val_start + pd.DateOffset(years=step_years)).normalize()
    return folds


# ---------------------------------------------------------------------
# 종목 전체 기간 피처 준비 (고정 MACD)
# ---------------------------------------------------------------------
def prep_stock_full(stock: str, period: str):
    cfg = f.config[period]
    full = _load_full_history(f.ticker_map[stock], cfg["interval"])
    if full is None or len(full) < MIN_TRAIN_ROWS:
        return None
    news0 = pd.Series(0.0, index=full.index)
    df = f.build_features(full, cfg["channel_window"], news0)
    df["Target"] = f.build_target_with_exit_rules(
        df, lookforward=cfg["lookforward"],
        take_profit_pct=f.trade_rule["target_profit_pct"], stop_loss_pct=f.trade_rule["stop_loss_pct"],
    )
    df = f.apply_macd_parameters(df, *FIXED_MACD)
    df, feats = f.build_macd_xgb_features(df)
    feats = [c for c in feats if not c.startswith("SEC_")]
    return df, feats


# ---------------------------------------------------------------------
# 한 종목의 walk-forward CV
# ---------------------------------------------------------------------
def run_stock_cv(stock: str, period: str, val_years: int, min_train_years: int, step_years: int) -> list:
    prep = prep_stock_full(stock, period)
    if prep is None:
        return []
    df, feats = prep
    folds = make_expanding_folds(df.index, val_years, min_train_years, step_years)
    if not folds:
        return []
    cfg = f.config[period]
    purge = int(cfg["lookforward"])
    sp = _strategy_profile(period, stock)
    mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
    sector = f.get_sector(stock)

    rows = []
    for i, (vs, ve) in enumerate(folds, start=1):
        # 학습 = vs 이전 전체 과거 (expanding), 경계 purge 적용
        train = df[df.index < vs]
        if purge > 0 and len(train) > purge:
            train = train.iloc[:-purge]
        train = train.dropna(subset=feats + ["Target"])
        if len(train) < MIN_TRAIN_ROWS or train["Target"].nunique() < 2:
            continue

        model = f.make_xgb_model()
        model.fit(train[feats].values, train["Target"].astype(int).values)

        # 한 번에 IS창([vs-val,vs))과 OOS창([vs,ve))을 예측 → 컷오프 1회 → 각각 백테스트
        is_start = (vs - pd.DateOffset(years=val_years)).normalize()
        span = df[(df.index >= is_start) & (df.index < ve)].copy().dropna(subset=feats)
        if span.empty:
            continue
        span["Final_Signal"] = model.predict_proba(span[feats].values)[:, 1]
        span["Line_Cutoff"] = f.build_rolling_cutoff(
            span["Final_Signal"], window=f.prob_cutoff_window, quantile=f.prob_cutoff_quantile, default=f.base_prob_cutoff
        )
        span = f.build_macd_strategy_signals(span, sp)
        is_slice = span[(span.index >= is_start) & (span.index < vs)].copy()
        oos_slice = span[(span.index >= vs) & (span.index < ve)].copy()
        if len(oos_slice) < 30:
            continue

        if len(is_slice) >= 30:
            _m1, _t1, is_m = f.run_trade_backtest(is_slice, max_holding_bars=mhb, strategy_profile=sp)
        else:
            is_m = {"cumulative_return": np.nan, "trade_count": 0}
        _m2, _t2, oos_m = f.run_trade_backtest(oos_slice, max_holding_bars=mhb, strategy_profile=sp)

        is_cum = float(is_m["cumulative_return"])
        oos_cum = float(oos_m["cumulative_return"])
        rows.append({
            "stock": stock, "sector": sector, "period": period, "fold": i,
            "val_window": f"{vs.date()}~{(ve - pd.Timedelta(days=1)).date()}",
            "train_years": round((vs - df.index[0]).days / 365.25, 1),
            "is_trades": int(is_m["trade_count"]), "is_cum_return": is_cum,
            "oos_trades": int(oos_m["trade_count"]), "oos_cum_return": oos_cum,
            "oos_win_rate": float(oos_m["win_rate"]),
            "oos_max_drawdown": float(oos_m["max_drawdown"]),
            "oos_profit_factor": float(oos_m["profit_factor"]),
            "is_minus_oos": (is_cum - oos_cum) if not np.isnan(is_cum) else np.nan,
        })
    return rows


# ---------------------------------------------------------------------
# 요약 (폴드 평균 = 일반화 추정)
# ---------------------------------------------------------------------
def _pct(x):
    return f"{x * 100:.2f}%"


def summarize_cv(rows: list) -> None:
    print("\n" + "=" * 80)
    print("Walk-forward CV 요약 — 폴드 평균으로 일반화 추정 (단일 폴드 cherry-pick 아님)")
    print("=" * 80)
    df = pd.DataFrame(rows)
    if df.empty:
        print("결과가 없습니다. min_train_years를 낮추거나 종목 가용기간을 확인하세요.")
        print("=" * 80)
        return

    n_stocks = df["stock"].nunique()
    print(f"종목 {n_stocks}개 · 총 폴드 {len(df)}개 (종목당 평균 {len(df)/n_stocks:.1f}개)")
    traded = df[df["oos_trades"] > 0]
    if traded.empty:
        print("거래가 발생한 폴드가 없습니다.")
        print("=" * 80)
        return

    print("\n[전체 OOS 일반화 추정] (거래 발생 폴드 기준)")
    print(f"  평균 누적수익률   : {_pct(traded['oos_cum_return'].mean())}")
    print(f"  중앙값 누적수익률 : {_pct(traded['oos_cum_return'].median())}")
    print(f"  분산(표준편차)    : {_pct(traded['oos_cum_return'].std())}   ← 클수록 불안정/덜 일반화")
    print(f"  수익난 폴드 비율  : {_pct(float((traded['oos_cum_return'] > 0).mean()))}")
    print(f"  승률 중앙값       : {_pct(traded['oos_win_rate'].median())}")
    print(f"  MDD 중앙값        : {_pct(traded['oos_max_drawdown'].median())}")

    print("\n[거래 빈도] 폴드당 OOS 거래 수 (모든 폴드 기준)")
    print(f"  중앙값 {df['oos_trades'].median():.1f} · 평균 {df['oos_trades'].mean():.1f} · "
          f"최소 {int(df['oos_trades'].min())} · 최대 {int(df['oos_trades'].max())}")
    print(f"  ≥10건 폴드 비율 {_pct(float((df['oos_trades'] >= 10).mean()))} · "
          f"0건(무거래) 폴드 {int((df['oos_trades'] == 0).sum())}개   ← 너무 적으면 진입 게이트 완화 필요")

    gap_df = traded.dropna(subset=["is_minus_oos"])
    if not gap_df.empty:
        print("\n[과적합 진단] IS(인샘플) vs OOS")
        print(f"  IS 평균 누적수익률  : {_pct(gap_df['is_cum_return'].mean())}")
        print(f"  OOS 평균 누적수익률 : {_pct(gap_df['oos_cum_return'].mean())}")
        print(f"  평균 격차(IS-OOS)   : {_pct(gap_df['is_minus_oos'].mean())}   ← 크게 +면 종목별 과적합 신호")

    print("\n[섹터별 평균 OOS 누적수익률] (거래 발생 기준)")
    g = traded.groupby("sector")["oos_cum_return"].agg(["mean", "median", "count"])
    for sector, r in g.sort_values("mean", ascending=False).iterrows():
        print(f"  {sector:<10} 평균 {_pct(r['mean']):>9}  중앙값 {_pct(r['median']):>9}  (폴드 {int(r['count'])})")

    print("\n[학습량 효과] train_years 구간별 평균 OOS (더 길수록 좋아지면 데이터가 도움)")
    bins = pd.cut(traded["train_years"], bins=[0, 4, 6, 8, 10, 100],
                  labels=["~4년", "4-6년", "6-8년", "8-10년", "10년+"])
    tg = traded.groupby(bins, observed=True)["oos_cum_return"].agg(["mean", "count"])
    for label, r in tg.iterrows():
        print(f"  {str(label):<8} 평균 {_pct(r['mean']):>9}  (폴드 {int(r['count'])})")

    print("\n해석")
    print("  - 평균·중앙값이 +이고 수익폴드 비율이 높으며 분산이 작으면 → 일반화되는 전략 신호.")
    print("  - 분산이 크고 폴드마다 들쭉날쭉하면 → 특정 구간 운에 의존(과적합). 단일 폴드 선택은 금물.")
    print("  - train_years가 길수록 OOS가 좋아지면 데이터 양이 도움 → 풀링(Phase 2)도 같이 검토.")
    print("=" * 80)


# ---------------------------------------------------------------------
# 시각화
# ---------------------------------------------------------------------
def visualize_cv(rows: list, out_png: str = "fuant_walkforward_cv.png", show: bool = True):
    plt.rcParams["axes.unicode_minus"] = False
    df = pd.DataFrame(rows)
    if df.empty:
        print("[시각화 생략] 결과가 비어 있습니다.")
        return None
    traded = df[df["oos_trades"] > 0].copy()

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("FUANT Walk-forward CV — 폴드별 OOS 일반화 (expanding window, 종목별 가변)",
                 fontsize=15, fontweight="bold")

    # (1) IS vs OOS 산점도 (대각선 아래 = OOS<IS = 과적합) ---------------------------
    ax = axes[0, 0]
    gap = traded.dropna(subset=["is_minus_oos"])
    if gap.empty:
        ax.text(0.5, 0.5, "거래 발생 폴드 없음", ha="center", va="center"); ax.set_axis_off()
    else:
        secs = list(gap["sector"].unique()); cmap = plt.get_cmap("tab10")
        for i, s in enumerate(secs):
            sub = gap[gap["sector"] == s]
            ax.scatter(sub["is_cum_return"] * 100, sub["oos_cum_return"] * 100, s=40, alpha=0.8,
                       color=cmap(i % 10), label=s, edgecolors="white", linewidths=0.4)
        allv = np.concatenate([gap["is_cum_return"].values, gap["oos_cum_return"].values]) * 100
        lim = max(np.nanmax(np.abs(allv)), 1.0) * 1.1
        ax.plot([-lim, lim], [-lim, lim], "--", color="gray", lw=1, label="IS=OOS")
        ax.axhline(0, color="black", lw=0.6); ax.axvline(0, color="black", lw=0.6)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel("IS 누적수익률 (%)"); ax.set_ylabel("OOS 누적수익률 (%)")
        ax.set_title("① IS vs OOS (대각선 아래 = 과적합)")
        ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.3)

    # (2) 학습량(train_years) vs OOS ----------------------------------------------
    ax = axes[0, 1]
    if not traded.empty:
        secs = list(traded["sector"].unique()); cmap = plt.get_cmap("tab10")
        for i, s in enumerate(secs):
            sub = traded[traded["sector"] == s]
            ax.scatter(sub["train_years"], sub["oos_cum_return"] * 100, s=40, alpha=0.8,
                       color=cmap(i % 10), label=s, edgecolors="white", linewidths=0.4)
        if len(traded) >= 3:
            z = np.polyfit(traded["train_years"], traded["oos_cum_return"] * 100, 1)
            xs = np.linspace(traded["train_years"].min(), traded["train_years"].max(), 50)
            ax.plot(xs, np.polyval(z, xs), "--", color="gray", lw=1.2, label=f"추세 {z[0]:+.1f}%/년")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("학습 기간 (년)"); ax.set_ylabel("OOS 누적수익률 (%)")
        ax.set_title("② 학습량 효과"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    else:
        ax.set_axis_off()

    # (3) 섹터별 평균 OOS ----------------------------------------------------------
    ax = axes[1, 0]
    if not traded.empty:
        g = traded.groupby("sector")["oos_cum_return"].mean().sort_values()
        ax.barh(range(len(g)), g.values * 100, color="#1565c0", alpha=0.8)
        ax.set_yticks(range(len(g))); ax.set_yticklabels(g.index, fontsize=9)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("평균 OOS 누적수익률 (%)"); ax.set_title("③ 섹터별 평균"); ax.grid(axis="x", alpha=0.3)
    else:
        ax.set_axis_off()

    # (4) 종목별 평균 OOS ± 폴드 분산 (정렬) ---------------------------------------
    ax = axes[1, 1]
    if not traded.empty:
        gstat = traded.groupby("stock")["oos_cum_return"].agg(["mean", "std"]).sort_values("mean")
        means = gstat["mean"].values * 100
        stds = np.nan_to_num(gstat["std"].values * 100, nan=0.0)
        colors = ["#c62828" if v < 0 else "#2e7d32" for v in means]
        ax.barh(range(len(gstat)), means, xerr=stds, color=colors, alpha=0.85,
                error_kw=dict(ecolor="gray", lw=1, capsize=2))
        ax.set_yticks(range(len(gstat))); ax.set_yticklabels(gstat.index, fontsize=7)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("평균 OOS 누적수익률 (%)  (막대=평균, 오차=폴드 표준편차)")
        ax.set_title("④ 종목별 평균 ± 분산")
        ax.grid(axis="x", alpha=0.3)
    else:
        ax.set_axis_off()

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    if show:
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------
def run(period: str, stocks: list, val_years: int, min_train_years: int, step_years: int,
        out_csv: str, plot: bool = True) -> pd.DataFrame:
    f.ENABLE_BOLLINGER_BUY = False
    print(f"[설정] period={period} 고정MACD={FIXED_MACD} 검증={val_years}년 "
          f"최소학습={min_train_years}년 스텝={step_years}년 ENABLE_BOLLINGER_BUY={f.ENABLE_BOLLINGER_BUY}\n")

    all_rows = []
    for idx, stock in enumerate(stocks, start=1):
        print(f"[{idx}/{len(stocks)}] {stock} CV 실행...", flush=True)
        srows = run_stock_cv(stock, period, val_years, min_train_years, step_years)
        if not srows:
            print(f"            (폴드 없음/데이터 부족 → 제외)")
        all_rows.extend(srows)

    out = pd.DataFrame(all_rows)
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n폴드별 결과 저장: {out_csv}")
    summarize_cv(all_rows)
    if plot:
        visualize_cv(all_rows, out_png=out_csv.replace(".csv", ".png"))
    return out


def parse_args():
    p = argparse.ArgumentParser(description="FUANT expanding-window walk-forward CV (종목별 가변)")
    p.add_argument("--period", type=str, default="1일")
    p.add_argument("--stocks", nargs="*", default=None, help="대상 종목 (기본 전체)")
    p.add_argument("--val_years", type=int, default=DEFAULT_VAL_YEARS, help="검증 블록 길이(년, 기본 2)")
    p.add_argument("--min_train_years", type=int, default=DEFAULT_MIN_TRAIN_YEARS, help="첫 폴드 최소 학습기간(년, 기본 4)")
    p.add_argument("--step_years", type=int, default=DEFAULT_STEP_YEARS, help="검증 블록 슬라이드 간격(년, 기본 2=비겹침)")
    p.add_argument("--out_csv", type=str, default="fuant_walkforward_cv_results.csv")
    p.add_argument("--no_plot", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.period not in f.config or f.config[args.period]["interval"] not in LONG_INTERVALS:
        raise ValueError(f"period는 일·주봉(1d/1wk)이어야 합니다. 가능: "
                         f"{[k for k in f.config if f.config[k]['interval'] in LONG_INTERVALS]}")
    stocks = args.stocks if args.stocks else list(f.ticker_map.keys())
    bad = [s for s in stocks if s not in f.ticker_map]
    if bad:
        raise ValueError(f"알 수 없는 종목: {bad}")
    run(args.period, stocks, args.val_years, args.min_train_years, args.step_years,
        args.out_csv, plot=not args.no_plot)


if __name__ == "__main__":
    main()
