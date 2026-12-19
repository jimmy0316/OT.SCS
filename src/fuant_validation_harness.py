# =====================================================================
# FUANT 검증 하네스 (Phase 1) — MACD-only 베이스라인
# =====================================================================
"""
목적
  종목 × 타임프레임별 MACD 최적화가 '과적합'인지, 아니면 보편적으로 일반화되는지
  정직한 OOS(out-of-sample) 숫자로 먼저 확인하기 위한 검증 하네스입니다.

방식
  1) 랜덤으로 (종목 × 2년 윈도우) 쌍을 표본 추출합니다.
  2) 각 2년 윈도우를 앞 1년(파라미터 선택, in-sample) / 뒤 1년(검증, out-of-sample)으로 나눕니다.
     - 선택 구간 성과로 MACD fast·slow·signal을 고릅니다.
     - 고른 값을 '뒤 1년'에 고정 적용해 진짜 성과를 측정합니다.
  3) 볼린저 '매수'는 끕니다(MACD/XGBoost 단독 = 베이스라인). 라이브 뉴스 호출도 끕니다.
  4) 쌍별 + 섹터별로 집계하고, 선택 구간(IS) 대비 검증 구간(OOS) 성과 '격차'를 리포트합니다.
     - 이 격차가 크면 과적합 신호입니다.

전제 / 범위
  - 2년 윈도우가 의미 있는 '일봉·주봉' 주기(interval 1d/1wk)만 사용합니다.
    30분·1시간·4시간(인트라데이)은 2년 데이터 자체가 없으므로 자동으로 건너뜁니다.
    (인트라데이는 짧은 윈도우용 별도 하네스가 필요하며, 베이스라인 목적과 분리합니다.)
  - 같은 폴더에 fuant_v8_fixed.py 가 있어야 합니다. 검증된 함수들을 그대로 재사용합니다.

실행
  python fuant_validation_harness.py --n_pairs 25 --seed 7
  python fuant_validation_harness.py --n_pairs 91 --seed 7        # 전체 검증 런
  python fuant_validation_harness.py --n_pairs 20 --periods 1일 5일

⚠️ 반드시 Colab 또는 로컬에서 실행하세요. 주가 수집(yfinance)에 네트워크가 필요합니다.

예상 소요(Colab CPU 기준, 대략): 일봉 1쌍당 수~수십 초. 25쌍이면 보통 몇 분 안쪽입니다.
"""

import argparse
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as fuant  # 검증된 v8.1 엔진을 그대로 재사용합니다.


# ---------------------------------------------------------------------
# 섹터 매핑 (Phase 1에서는 '라벨링/집계'에만 사용. 섹터를 피처로 넣는 건 Phase 2입니다.)
# ---------------------------------------------------------------------
SECTOR_MAP = {
    # 바이오·제약
    "셀트리온": "바이오", "삼성바이오로직스": "바이오", "알테오젠": "바이오", "HLB": "바이오",
    "에이비엘바이오": "바이오", "펩트론": "바이오", "리가켐바이오": "바이오", "보로노이": "바이오",
    "케어젠": "바이오", "코오롱티슈진": "바이오", "삼천당제약": "바이오",
    # 반도체 소부장
    "HPSP": "반도체소부장", "원익IPS": "반도체소부장", "이오테크닉스": "반도체소부장",
    "주성엔지니어링": "반도체소부장", "리노공업": "반도체소부장", "심텍": "반도체소부장",
    "파두": "반도체소부장",
    # 2차전지
    "에코프로비엠": "2차전지", "에코프로": "2차전지", "LG에너지솔루션": "2차전지", "삼성SDI": "2차전지",
    # 금융
    "KB금융": "금융", "신한지주": "금융", "삼성생명": "금융", "메리츠금융지주": "금융",
    # 자동차
    "현대차": "자동차", "기아": "자동차", "현대모비스": "자동차",
    # 산업재·조선·방산·에너지
    "두산에너빌리티": "산업재", "HD현대중공업": "산업재", "한화에어로스페이스": "산업재",
    # 전기전자·IT부품
    "삼성전기": "전기전자", "서진시스템": "전기전자",
    # 지주·로봇·음식료 등 기타 대형
    "삼성물산": "기타대형", "SK": "기타대형", "레인보우로보틱스": "로봇", "삼양식품": "음식료",
}


def get_sector(stock: str) -> str:
    return SECTOR_MAP.get(stock, "기타")


# ---------------------------------------------------------------------
# 표본 추출 설정
# ---------------------------------------------------------------------
# 2년 윈도우 + 학습 리드인이 가능한 장기 일/주봉 주기만 기본 사용
DEFAULT_PERIODS = ["1일", "5일", "20일", "60일"]
LONG_INTERVALS = ("1d", "1wk")

WIDE_FETCH_START = "2008-01-01"   # 종목별 전체 과거를 한 번에 받아 캐시 후 재사용
TEST_WINDOW_DAYS = 730            # 검증 2년 윈도우(선택 1년 + OOS 1년)
SELECTION_DAYS = 365             # 앞 1년 = 파라미터 선택(in-sample)
LABEL_BUFFER_DAYS = 30            # lookforward 라벨용 뒤쪽 여유
TRAIN_LEAD_DAYS = {              # 검증 윈도우 앞에 확보할 학습 리드인
    "1d": 900,                   # ≈ 2.5년
    "1wk": 1500,                 # ≈ 4년 (주봉은 표본 밀도가 낮으므로 더 길게)
}
MIN_FULL_BARS = 400               # 전체 과거가 이보다 적으면 표본에서 제외
MIN_SLICE_BARS = 300              # 슬라이스가 이보다 적으면 제외


_fetch_cache: dict = {}


def fetch_full_history(ticker: str, interval: str):
    """종목·주기별 전체 과거를 1회만 수집해 캐시합니다."""
    key = (ticker, interval)
    if key in _fetch_cache:
        return _fetch_cache[key]
    try:
        df = fuant.yf.Ticker(ticker).history(start=WIDE_FETCH_START, interval=interval, auto_adjust=True)
    except Exception as fetch_error:
        print(f"   [수집 실패] {ticker} {interval}: {fetch_error}")
        _fetch_cache[key] = None
        return None
    if df is None or df.empty:
        _fetch_cache[key] = None
        return None
    df.columns = [str(c).capitalize() for c in df.columns]
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    _fetch_cache[key] = df
    return df


def sample_window(full_index: pd.Index, interval: str, rng: random.Random):
    """전체 과거 안에서 학습 리드인 + 2년 검증 윈도우가 들어갈 시작점을 무작위로 고릅니다."""
    lead = pd.Timedelta(days=TRAIN_LEAD_DAYS.get(interval, 900))
    first, last = full_index[0], full_index[-1]
    earliest_test_start = first + lead
    latest_test_start = last - pd.Timedelta(days=TEST_WINDOW_DAYS + LABEL_BUFFER_DAYS)
    if latest_test_start <= earliest_test_start:
        return None
    span_days = (latest_test_start - earliest_test_start).days
    offset = rng.randint(0, max(span_days, 0))
    test_start = (earliest_test_start + pd.Timedelta(days=offset)).normalize()
    selection_end = test_start + pd.Timedelta(days=SELECTION_DAYS)
    reporting_end = test_start + pd.Timedelta(days=TEST_WINDOW_DAYS)
    return test_start, selection_end, reporting_end


# ---------------------------------------------------------------------
# 한 쌍 실행
# ---------------------------------------------------------------------
def run_one_pair(stock: str, period: str, rng: random.Random) -> dict:
    base = {"stock": stock, "sector": get_sector(stock), "period": period}
    cfg = fuant.config[period]
    interval = cfg["interval"]
    if interval not in LONG_INTERVALS:
        return {**base, "interval": interval, "status": "skip_intraday"}

    ticker = fuant.ticker_map[stock]
    full = fetch_full_history(ticker, interval)
    if full is None or len(full) < MIN_FULL_BARS:
        return {**base, "interval": interval, "status": "no_data"}

    win = sample_window(full.index, interval, rng)
    if win is None:
        return {**base, "interval": interval, "status": "window_too_short"}
    test_start, selection_end, reporting_end = win

    lead = pd.Timedelta(days=TRAIN_LEAD_DAYS.get(interval, 900))
    slice_start = test_start - lead
    slice_end = reporting_end + pd.Timedelta(days=LABEL_BUFFER_DAYS)
    df = full.loc[(full.index >= slice_start) & (full.index <= slice_end)].copy()
    if len(df) < MIN_SLICE_BARS:
        return {**base, "interval": interval, "status": "slice_too_short"}

    # 피처/타깃 생성. 라이브 뉴스 대신 0을 넣어 Score_News를 상수로 만들면 v8.1이 자동으로 피처에서 제외합니다.
    news_zero = pd.Series(0.0, index=df.index, name="Score_News")
    df = fuant.build_features(df, cfg["channel_window"], news_zero)
    df["Target"] = fuant.build_target_with_exit_rules(
        df,
        lookforward=cfg["lookforward"],
        take_profit_pct=fuant.trade_rule["target_profit_pct"],
        stop_loss_pct=fuant.trade_rule["stop_loss_pct"],
    )

    sp = fuant.get_period_strategy_profile(period)
    sp["selected_stock_name"] = stock
    sp["selected_period"] = period
    sp["macd_chart_floor_filter"] = 0.15
    max_holding_bars = int(cfg["lookforward"] * sp["max_holding_multiplier"])

    # 선택 = 앞 1년 [test_start, selection_end), 검증(OOS) = 뒤 1년 [selection_end, reporting_end)
    # 일·주봉이므로 최종 예측은 selection_end 이전까지만 학습한 정적 모델로 검증 구간을 평가합니다(OOS).
    try:
        best_params, df_test, _opt_table, opt_metrics, _feats = fuant.optimize_macd_parameters_with_xgboost(
            df_source=df,
            period=period,
            strategy_profile=sp,
            max_holding_bars=max_holding_bars,
            prediction_start=test_start,
            optimization_start=test_start,
            optimization_end=selection_end,
            final_test_start=selection_end,
            final_test_end=reporting_end,
        )
    except Exception as opt_error:
        return {
            **base, "interval": interval, "status": f"opt_error: {opt_error}",
            "selection_window": f"{test_start.date()}~{(selection_end - pd.Timedelta(days=1)).date()}",
            "reporting_window": f"{selection_end.date()}~{(reporting_end - pd.Timedelta(days=1)).date()}",
        }

    _df_marked, _trades_df, metrics = fuant.run_trade_backtest(
        df_test, max_holding_bars=max_holding_bars, strategy_profile=sp
    )

    fast, slow, signal = best_params
    is_cum = float(opt_metrics.get("cumulative_return", 0.0))
    oos_cum = float(metrics["cumulative_return"])
    return {
        **base,
        "interval": interval,
        "status": "ok",
        "selection_window": f"{test_start.date()}~{(selection_end - pd.Timedelta(days=1)).date()}",
        "reporting_window": f"{selection_end.date()}~{(reporting_end - pd.Timedelta(days=1)).date()}",
        "macd_fast": int(fast),
        "macd_slow": int(slow),
        "macd_signal": int(signal),
        # 선택 구간(in-sample) 성과: 고른 파라미터가 '훈련처럼' 본 구간
        "is_trades": int(opt_metrics.get("trade_count", 0)),
        "is_win_rate": float(opt_metrics.get("win_rate", 0.0)),
        "is_cum_return": is_cum,
        # 검증 구간(out-of-sample) 성과: 진짜 점수
        "oos_trades": int(metrics["trade_count"]),
        "oos_win_rate": float(metrics["win_rate"]),
        "oos_cum_return": oos_cum,
        "oos_avg_return": float(metrics["average_return"]),
        "oos_max_drawdown": float(metrics["max_drawdown"]),
        "oos_profit_factor": float(metrics["profit_factor"]),
        "oos_avg_bars_held": float(metrics["average_bars_held"]),
        # 과적합 진단: 선택 구간이 검증 구간보다 얼마나 더 좋아 보였는가
        "is_minus_oos_cum": is_cum - oos_cum,
    }


# ---------------------------------------------------------------------
# 드라이버
# ---------------------------------------------------------------------
def build_combos(stocks: list, periods: list) -> list:
    combos = []
    for stock in stocks:
        for period in periods:
            if fuant.config.get(period, {}).get("interval") in LONG_INTERVALS:
                combos.append((stock, period))
    return combos


def visualize_validation(results_df: pd.DataFrame, out_png: str = "fuant_validation_phase1.png", show: bool = True) -> str | None:
    """Phase 1 검증 결과를 과적합 진단 중심의 4분할 차트로 시각화하고 PNG로 저장합니다."""
    plt.rcParams["axes.unicode_minus"] = False
    if results_df is None or results_df.empty or "status" not in results_df.columns:
        print("[시각화 생략] 결과가 비어 있습니다.")
        return None
    ok = results_df[results_df["status"] == "ok"].copy()
    if ok.empty:
        print("[시각화 생략] status=ok 인 결과가 없습니다.")
        return None
    traded = ok[ok["oos_trades"] > 0].copy()

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("FUANT Phase 1 검증 — 선택구간(IS) vs 검증구간(OOS) 과적합 진단", fontsize=15, fontweight="bold")

    # (1) IS vs OOS 산점도 (대각선 아래 = OOS가 더 나쁨 = 과적합 신호) -----------------
    ax = axes[0, 0]
    if traded.empty:
        ax.text(0.5, 0.5, "거래 발생 없음", ha="center", va="center"); ax.set_axis_off()
    else:
        secs = list(traded["sector"].unique()); cmap = plt.get_cmap("tab10")
        for i, s in enumerate(secs):
            sub = traded[traded["sector"] == s]
            ax.scatter(sub["is_cum_return"] * 100, sub["oos_cum_return"] * 100,
                       s=42, alpha=0.8, color=cmap(i % 10), label=s, edgecolors="white", linewidths=0.4)
        allv = np.concatenate([traded["is_cum_return"].values, traded["oos_cum_return"].values]) * 100
        lim = max(np.nanmax(np.abs(allv)), 1.0) * 1.1
        ax.plot([-lim, lim], [-lim, lim], "--", color="gray", lw=1, label="IS=OOS")
        ax.axhline(0, color="black", lw=0.6); ax.axvline(0, color="black", lw=0.6)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_xlabel("선택구간(IS) 누적수익률 (%)"); ax.set_ylabel("검증구간(OOS) 누적수익률 (%)")
        ax.set_title("① IS vs OOS (대각선 아래 = 과적합)")
        ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.3)

    # (2) 섹터별 IS vs OOS 누적수익률 중앙값 ------------------------------------------
    ax = axes[0, 1]
    if not traded.empty:
        g = traded.groupby("sector").agg(is_med=("is_cum_return", "median"), oos_med=("oos_cum_return", "median"))
        sectors = list(g.index); x = np.arange(len(sectors)); w = 0.38
        ax.bar(x - w / 2, g["is_med"].values * 100, w, label="선택구간(IS)", color="#ffb74d")
        ax.bar(x + w / 2, g["oos_med"].values * 100, w, label="검증구간(OOS)", color="#1565c0")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(sectors, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("누적수익률 중앙값 (%)"); ax.set_title("② 섹터별 IS vs OOS")
        ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "거래 발생 없음", ha="center", va="center"); ax.set_axis_off()

    # (3) 과적합 격차 분포 (IS - OOS) ------------------------------------------------
    ax = axes[1, 0]
    if not traded.empty and "is_minus_oos_cum" in traded.columns:
        gap = traded["is_minus_oos_cum"].values * 100
        ax.hist(gap, bins=min(20, max(5, len(gap) // 2)), color="#7e57c2", alpha=0.8, edgecolor="white")
        ax.axvline(0, color="black", lw=1, label="격차 0")
        ax.axvline(float(np.median(gap)), color="red", lw=1.5, ls="--", label=f"중앙값 {np.median(gap):.1f}%p")
        ax.set_xlabel("IS - OOS 누적수익률 (%p)  (오른쪽일수록 과적합)")
        ax.set_ylabel("쌍 수"); ax.set_title("③ 과적합 격차 분포")
        ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "데이터 부족", ha="center", va="center"); ax.set_axis_off()

    # (4) 거래 발생/무거래 쌍 수 + OOS 분포 요약 ------------------------------------
    ax = axes[1, 1]
    if not traded.empty:
        box = ax.boxplot([traded["is_cum_return"].values * 100, traded["oos_cum_return"].values * 100],
                         labels=["선택구간(IS)", "검증구간(OOS)"], patch_artist=True, showmeans=True)
        for patch, c in zip(box["boxes"], ["#ffb74d", "#1565c0"]):
            patch.set_facecolor(c); patch.set_alpha(0.6)
        ax.axhline(0, color="black", lw=0.8)
        n_notrade = int((ok["oos_trades"] == 0).sum())
        ax.set_ylabel("누적수익률 (%)")
        ax.set_title(f"④ IS vs OOS 분포 (거래쌍 {len(traded)} / 무거래 {n_notrade})")
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "거래 발생 없음", ha="center", va="center"); ax.set_axis_off()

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


def run_harness(n_pairs: int, seed: int, periods: list, stocks: list, out_csv: str, plot: bool = True, full: bool = False) -> pd.DataFrame:
    # 베이스라인: 볼린저 매수 OFF (MACD/XGBoost 단독). 함수 호출 시점에 모듈 전역을 읽으므로 즉시 반영됩니다.
    fuant.ENABLE_BOLLINGER_BUY = False
    print(f"[설정] ENABLE_BOLLINGER_BUY = {fuant.ENABLE_BOLLINGER_BUY} (MACD-only 베이스라인)")

    rng = random.Random(seed)
    combos = build_combos(stocks, periods)
    if not combos:
        raise RuntimeError("표본으로 쓸 (종목 × 일·주봉 주기) 조합이 없습니다. periods 인자를 확인하세요.")
    rng.shuffle(combos)
    if full:
        chosen = combos[:]  # 전수 실행: 모든 조합을 정확히 1회씩
    elif n_pairs <= len(combos):
        chosen = combos[:n_pairs]
    else:
        chosen = combos + [rng.choice(combos) for _ in range(n_pairs - len(combos))]

    mode = "전수(full)" if full else "표본"
    print(f"[시작] {mode} {len(chosen)}쌍 (가능 조합 {len(combos)}개, seed={seed})\n")
    results = []
    for idx, (stock, period) in enumerate(chosen, start=1):
        print(f"[{idx}/{len(chosen)}] {stock} / {period} 실행 중...", flush=True)
        try:
            row = run_one_pair(stock, period, rng)
        except Exception as fatal_error:
            row = {"stock": stock, "sector": get_sector(stock), "period": period, "status": f"fatal: {fatal_error}"}
        results.append(row)

    results_df = pd.DataFrame(results)
    results_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n쌍별 결과 저장 완료: {out_csv}")
    summarize(results_df)
    if plot:
        visualize_validation(results_df, out_png=out_csv.replace(".csv", ".png"))
    return results_df


def _fmt_pct(x: float) -> str:
    return f"{x * 100:.2f}%"


def summarize(results_df: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("검증 요약 (Phase 1: MACD-only 베이스라인)")
    print("=" * 78)

    total = len(results_df)
    ok = results_df[results_df["status"] == "ok"].copy() if "status" in results_df.columns else results_df.copy()
    skipped = results_df[results_df["status"] != "ok"] if "status" in results_df.columns else results_df.iloc[0:0]
    print(f"전체 표본: {total}쌍 / 정상 실행: {len(ok)}쌍 / 제외·실패: {len(skipped)}쌍")
    if len(skipped) > 0 and "status" in skipped.columns:
        reason_counts = skipped["status"].apply(lambda s: str(s).split(":")[0]).value_counts()
        print("  제외·실패 사유:", ", ".join(f"{k}×{v}" for k, v in reason_counts.items()))
    if len(ok) == 0:
        print("정상 실행된 쌍이 없어 통계를 낼 수 없습니다.")
        print("=" * 78)
        return

    traded = ok[ok["oos_trades"] > 0].copy()
    no_trade = ok[ok["oos_trades"] == 0]
    print(f"\n[검증(OOS) 구간] 거래 발생 쌍: {len(traded)}  /  무거래(관망) 쌍: {len(no_trade)}")

    if len(traded) > 0:
        prof_ratio = float((traded["oos_cum_return"] > 0).mean())
        print("\n거래가 발생한 쌍 기준 OOS 성과")
        print(f"  누적수익률 중앙값 : {_fmt_pct(traded['oos_cum_return'].median())}")
        print(f"  누적수익률 평균   : {_fmt_pct(traded['oos_cum_return'].mean())}")
        print(f"  수익난 쌍 비율    : {_fmt_pct(prof_ratio)}")
        print(f"  승률 중앙값       : {_fmt_pct(traded['oos_win_rate'].median())}")
        print(f"  MDD 중앙값        : {_fmt_pct(traded['oos_max_drawdown'].median())}")
        print(f"  거래수 중앙값     : {traded['oos_trades'].median():.1f}")
        print(f"  손익비 중앙값     : {traded['oos_profit_factor'].median():.2f}")

        # 과적합 진단: 선택(IS) vs 검증(OOS) 격차
        print("\n과적합 진단 (선택 구간 IS vs 검증 구간 OOS)")
        print(f"  IS 누적수익률 중앙값  : {_fmt_pct(traded['is_cum_return'].median())}")
        print(f"  OOS 누적수익률 중앙값 : {_fmt_pct(traded['oos_cum_return'].median())}")
        print(f"  IS-OOS 격차 중앙값    : {_fmt_pct(traded['is_minus_oos_cum'].median())}  (클수록 과적합 신호)")
        overfit_pairs = traded[(traded["is_cum_return"] > 0) & (traded["oos_cum_return"] <= 0)]
        print(f"  IS는 +인데 OOS는 -인 쌍 : {len(overfit_pairs)} / {len(traded)}  ({_fmt_pct(len(overfit_pairs) / len(traded))})")

        # 섹터별 OOS 요약
        print("\n섹터별 OOS 요약 (거래 발생 쌍 기준)")
        sector_grp = traded.groupby("sector").agg(
            pairs=("oos_cum_return", "size"),
            oos_cum_median=("oos_cum_return", "median"),
            profitable_ratio=("oos_cum_return", lambda s: float((s > 0).mean())),
            oos_mdd_median=("oos_max_drawdown", "median"),
            oos_trades_median=("oos_trades", "median"),
        ).sort_values("oos_cum_median", ascending=False)
        for sector, r in sector_grp.iterrows():
            print(
                f"  {sector:<10} 쌍={int(r['pairs']):>2}  "
                f"OOS중앙={_fmt_pct(r['oos_cum_median']):>8}  "
                f"수익비율={_fmt_pct(r['profitable_ratio']):>7}  "
                f"MDD중앙={_fmt_pct(r['oos_mdd_median']):>8}  "
                f"거래중앙={r['oos_trades_median']:.0f}"
            )

    print("\n해석 가이드")
    print("  - 거래 발생 쌍의 OOS 누적수익률 중앙값이 비용 차감 후에도 뚜렷한 +가 아니면,")
    print("    레이어(섹터·WMA·볼린저)를 더 얹기 전에 코어(후보 축소·파라미터 공유·보유기간·비용 가정)부터 점검하세요.")
    print("  - IS-OOS 격차가 크거나 'IS +, OOS -' 쌍 비율이 높으면 셀별 MACD 최적화가 과적합 중이라는 신호입니다.")
    print("  - 무거래 쌍이 너무 많으면 진입 필터(컷오프·RSI·차트 하단)가 과하게 보수적일 수 있습니다.")
    print("=" * 78)


def parse_args():
    parser = argparse.ArgumentParser(description="FUANT Phase 1 검증 하네스 (MACD-only 베이스라인)")
    parser.add_argument("--n_pairs", type=int, default=25, help="표본으로 평가할 (종목×윈도우) 쌍 수 (기본 25)")
    parser.add_argument("--seed", type=int, default=7, help="재현용 난수 시드 (기본 7)")
    parser.add_argument("--periods", nargs="*", default=None, help=f"사용할 주기 목록 (기본 {DEFAULT_PERIODS})")
    parser.add_argument("--stocks", nargs="*", default=None, help="사용할 종목 목록 (기본 전체)")
    parser.add_argument("--out_csv", type=str, default="fuant_validation_phase1_results.csv", help="쌍별 결과 CSV 경로")
    parser.add_argument("--no_plot", action="store_true", help="차트 생성을 건너뜁니다.")
    parser.add_argument("--full", action="store_true", help="표본 대신 모든 (종목×주기) 조합을 1회씩 전수 실행합니다(--n_pairs 무시).")
    return parser.parse_args()


def main():
    args = parse_args()
    periods = args.periods if args.periods else list(DEFAULT_PERIODS)
    invalid = [p for p in periods if p not in fuant.config]
    if invalid:
        raise ValueError(f"알 수 없는 주기: {invalid}. 가능: {list(fuant.config.keys())}")
    long_only = [p for p in periods if fuant.config[p]["interval"] in LONG_INTERVALS]
    dropped = [p for p in periods if p not in long_only]
    if dropped:
        print(f"[안내] 2년 윈도우가 불가능한 인트라데이 주기는 제외합니다: {dropped}")
    if not long_only:
        raise ValueError("일·주봉 주기가 하나도 없습니다. periods에 '1일','5일','20일','60일' 중 하나 이상을 넣으세요.")

    stocks = args.stocks if args.stocks else list(fuant.ticker_map.keys())
    invalid_stocks = [s for s in stocks if s not in fuant.ticker_map]
    if invalid_stocks:
        raise ValueError(f"알 수 없는 종목: {invalid_stocks}")

    run_harness(
        n_pairs=args.n_pairs,
        seed=args.seed,
        periods=long_only,
        stocks=stocks,
        out_csv=args.out_csv,
        plot=not args.no_plot,
        full=args.full,
    )


if __name__ == "__main__":
    main()
