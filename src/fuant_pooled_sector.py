# =====================================================================
# FUANT Phase 2 — 풀링(pooled) 교차단면 모델 + 섹터 피처
# =====================================================================
"""
왜 풀링인가
  섹터 원-핫은 '단일 종목' 모델에서는 상수라 정보가 없습니다(자동으로 버려짐).
  섹터를 '제외 기준'이 아니라 '피처'로 쓰려면, 여러 종목을 한 모델로 함께 학습해야
  섹터가 변동하며 모델이 섹터 조건부 거동을 배울 수 있습니다.
  덤으로 풀링은 학습 표본을 키우고 구조를 공유시켜 '종목별 과적합'을 줄입니다(코어 보강).

무엇을 비교하나 (통제된 A/B)
  같은 OOS 윈도우·같은 고정 MACD(표준 12·26·9)·같은 기술적 피처에서
    (1) perstock  : 종목마다 따로 학습한 정적 모델 (섹터 없음)  ← Phase 1과 같은 계열
    (2) pooled_sector : 여러 종목을 함께 학습 + 섹터 원-핫        ← Phase 2
  딱 하나의 차이(종목별 vs 풀링+섹터)만 두고 OOS 성과를 섹터별로 비교합니다.
  (MACD '최적화' 효과는 Phase 1 하네스의 몫이며, 여기서는 MACD를 고정해 변수를 줄입니다.)

전제 / 범위
  - 2년 윈도우가 의미 있는 일·주봉(interval 1d/1wk)만 사용합니다.
  - 풀링은 공통 캘린더 윈도우가 필요하므로, 각 윈도우에서 '데이터가 그 구간을 덮는 종목'만 포함합니다
    (최근 상장 종목은 자기 상장 이전 윈도우에서 자동 제외 — 올바른 처리).
  - 같은 폴더에 fuant_v8_fixed.py 가 있어야 합니다.

실행 (Colab/로컬, yfinance 네트워크 필요)
  python fuant_pooled_sector.py --period 1일 --windows 4 --seed 7
  python fuant_pooled_sector.py --period 1일 --windows 6 --min_pool 10
"""

import argparse
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f


LONG_INTERVALS = ("1d", "1wk")
WIDE_FETCH_START = "2008-01-01"
FIXED_MACD = tuple(int(x) for x in f.MACD_PRIOR)   # 표준 12·26·9 고정 (per-cell MACD 자유도 제거)
OOS_DAYS = 365                                     # OOS(검증) 윈도우 길이
LABEL_BUFFER_DAYS = 30
TRAIN_LEAD_DAYS = {"1d": 900, "1wk": 1500}         # OOS 시작 전 확보할 학습 리드인
MIN_TRAIN_ROWS = 300

# 진입 게이트 노브 (의사결정 실행기에서 프리셋으로 조절). 기본값은 엔진 기본과 동일.
ENTRY_CHART_FLOOR = 0.15
ENTRY_RSI_LOW = 25
ENTRY_RSI_HIGH = 78


# ---------------------------------------------------------------------
# 데이터 로딩 (테스트에서 교체 가능하도록 분리)
# ---------------------------------------------------------------------
_hist_cache: dict = {}


def _load_full_history(ticker: str, interval: str):
    """종목·주기별 전체 과거를 1회 수집해 캐시합니다. (테스트 시 이 함수를 monkeypatch)"""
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
    sp["slippage_rate"] = float(f.slippage_overrides.get(stock, f.trade_rule["slippage_rate"]))
    return sp


# ---------------------------------------------------------------------
# 한 종목 데이터 준비 (피처 + 타깃 + 섹터 원-핫). 윈도우를 못 덮으면 None.
# ---------------------------------------------------------------------
def prep_stock(stock: str, period: str, oos_start: pd.Timestamp, oos_end: pd.Timestamp, sector_list: list):
    cfg = f.config[period]
    interval = cfg["interval"]
    lead = pd.Timedelta(days=TRAIN_LEAD_DAYS.get(interval, 900))
    need_start = oos_start - lead
    need_end = oos_end + pd.Timedelta(days=LABEL_BUFFER_DAYS)

    full = _load_full_history(f.ticker_map[stock], interval)
    if full is None or len(full) < MIN_TRAIN_ROWS:
        return None
    if full.index[0] > need_start or full.index[-1] < need_end:
        return None  # 이 종목은 윈도우를 덮지 못함(상장 이전 등) → 제외

    df = full.loc[(full.index >= need_start) & (full.index <= need_end)].copy()
    if len(df) < MIN_TRAIN_ROWS:
        return None

    news0 = pd.Series(0.0, index=df.index)
    df = f.build_features(df, cfg["channel_window"], news0)
    df["Target"] = f.build_target_with_exit_rules(
        df, lookforward=cfg["lookforward"],
        take_profit_pct=f.trade_rule["target_profit_pct"], stop_loss_pct=f.trade_rule["stop_loss_pct"],
    )
    df = f.apply_macd_parameters(df, *FIXED_MACD)
    df, feat_cols = f.build_macd_xgb_features(df)
    df, sec_cols = f.add_sector_onehot(df, f.get_sector(stock), sector_list)

    df["date"] = df.index
    df["stock"] = stock
    df["sector"] = f.get_sector(stock)
    feature_cols = list(feat_cols) + list(sec_cols)
    return df, feature_cols


def build_panel(stocks: list, period: str, oos_start: pd.Timestamp, oos_end: pd.Timestamp):
    """윈도우를 덮는 종목만 모아 패널을 구성합니다. 섹터 원-핫은 포함된 종목의 섹터 집합으로 통일합니다."""
    eligible = [s for s in stocks if _load_full_history(f.ticker_map[s], f.config[period]["interval"]) is not None]
    sector_list = sorted({f.get_sector(s) for s in eligible})

    parts, feature_cols, used = [], None, []
    for stock in eligible:
        prepped = prep_stock(stock, period, oos_start, oos_end, sector_list)
        if prepped is None:
            continue
        df, fcols = prepped
        if feature_cols is None:
            feature_cols = fcols
        elif fcols != feature_cols:
            # 피처 컬럼이 어긋나면(이론상 동일해야 함) 교집합으로 안전하게 정렬
            feature_cols = [c for c in feature_cols if c in fcols]
        parts.append(df)
        used.append(stock)

    if not parts or feature_cols is None:
        return None, None, [], sector_list
    panel = pd.concat(parts, axis=0, ignore_index=True)
    return panel, feature_cols, used, sector_list


# ---------------------------------------------------------------------
# 풀링 교차단면 예측 (날짜 기준 학습/검증 분리 + 종목별 바 purge)
# ---------------------------------------------------------------------
def pooled_predict(panel: pd.DataFrame, feature_cols: list, oos_start: pd.Timestamp, oos_end: pd.Timestamp, purge_bars: int):
    """date < oos_start 인 모든 종목 행으로 한 모델을 학습하고, OOS 구간 행을 예측합니다.
    종목별로 라벨이 경계를 넘는 마지막 purge_bars개 학습행을 제거해 누수를 막습니다.
    """
    purge_bars = max(int(purge_bars), 0)
    train = panel[panel["date"] < oos_start].copy()
    if purge_bars > 0 and not train.empty:
        train = train.sort_values(["stock", "date"])
        # 각 종목의 '마지막 purge_bars개' 학습행 제거(라벨이 OOS 경계를 넘봄). apply 없이 컬럼 보존.
        keep = train.groupby("stock", sort=False).cumcount(ascending=False) >= purge_bars
        train = train[keep]
    train = train.dropna(subset=feature_cols + ["Target"])
    test = panel[(panel["date"] >= oos_start) & (panel["date"] < oos_end)].dropna(subset=feature_cols).copy()

    if len(train) < MIN_TRAIN_ROWS or train["Target"].nunique() < 2 or test.empty:
        return None

    model = f.make_xgb_model()
    model.fit(train[feature_cols].values, train["Target"].astype(int).values)
    test["Final_Signal"] = model.predict_proba(test[feature_cols].values)[:, 1]
    return test


def _backtest_stock_rows(stock_rows: pd.DataFrame, sp: dict, max_holding_bars: int) -> dict:
    d = stock_rows.sort_values("date").set_index("date").copy()
    d["Line_Cutoff"] = f.build_rolling_cutoff(
        d["Final_Signal"], window=f.prob_cutoff_window, quantile=f.prob_cutoff_quantile, default=f.base_prob_cutoff
    )
    d = f.build_macd_strategy_signals(d, sp)
    _marked, _trades, metrics = f.run_trade_backtest(d, max_holding_bars=max_holding_bars, strategy_profile=sp)
    return metrics


def _metric_row(stock, period, oos_start, oos_end, metrics, model_name):
    return {
        "model": model_name, "stock": stock, "sector": f.get_sector(stock), "period": period,
        "oos_window": f"{pd.Timestamp(oos_start).date()}~{(pd.Timestamp(oos_end) - pd.Timedelta(days=1)).date()}",
        "oos_trades": int(metrics["trade_count"]),
        "oos_cum_return": float(metrics["cumulative_return"]),
        "oos_win_rate": float(metrics["win_rate"]),
        "oos_max_drawdown": float(metrics["max_drawdown"]),
        "oos_profit_factor": float(metrics["profit_factor"]),
    }


# ---------------------------------------------------------------------
# 윈도우 단위 실행: pooled+sector  /  perstock 베이스라인
# ---------------------------------------------------------------------
def run_pooled_window(period: str, stocks: list, oos_start: pd.Timestamp, oos_end: pd.Timestamp) -> list:
    cfg = f.config[period]
    purge = int(cfg["lookforward"])
    panel, feature_cols, used, _sector_list = build_panel(stocks, period, oos_start, oos_end)
    if panel is None or len(used) < 2:
        return []
    pred = pooled_predict(panel, feature_cols, oos_start, oos_end, purge_bars=purge)
    if pred is None:
        return []
    rows = []
    for stock in used:
        stock_pred = pred[pred["stock"] == stock]
        if stock_pred.empty:
            continue
        sp = _strategy_profile(period, stock)
        mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
        m = _backtest_stock_rows(stock_pred, sp, mhb)
        rows.append(_metric_row(stock, period, oos_start, oos_end, m, "pooled_sector"))
    return rows


def run_perstock_window(period: str, stocks: list, oos_start: pd.Timestamp, oos_end: pd.Timestamp) -> list:
    """동일 윈도우·동일 고정 MACD에서 종목마다 따로 학습한 정적 모델(섹터 없음). 통제 비교용."""
    cfg = f.config[period]
    purge = int(cfg["lookforward"])
    rows = []
    for stock in stocks:
        prepped = prep_stock(stock, period, oos_start, oos_end, sector_list=[])  # 섹터 원-핫 없음
        if prepped is None:
            continue
        df, _fcols = prepped
        df = df.set_index("date")
        # 섹터 컬럼 제거(있다면) → 순수 기술적 피처만
        feat_cols = [c for c in _fcols if not c.startswith("SEC_")]
        df = f.add_macd_xgb_predictions(df, feat_cols, prediction_start=oos_start,
                                        retrain_step=f.retrain_every, walk_forward=False, purge=purge)
        oos = f.slice_date_window(df, oos_start, oos_end)
        if oos.empty:
            continue
        sp = _strategy_profile(period, stock)
        mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
        oos = f.build_macd_strategy_signals(oos, sp)
        _marked, _trades, m = f.run_trade_backtest(oos, max_holding_bars=mhb, strategy_profile=sp)
        rows.append(_metric_row(stock, period, oos_start, oos_end, m, "perstock"))
    return rows


# ---------------------------------------------------------------------
# 공통 윈도우 샘플링
# ---------------------------------------------------------------------
def sample_common_windows(period: str, stocks: list, n_windows: int, min_pool: int, seed: int) -> list:
    interval = f.config[period]["interval"]
    lead = pd.Timedelta(days=TRAIN_LEAD_DAYS.get(interval, 900))
    spans = {}
    for s in stocks:
        full = _load_full_history(f.ticker_map[s], interval)
        if full is not None and len(full) >= MIN_TRAIN_ROWS:
            spans[s] = (full.index[0], full.index[-1])
    if len(spans) < min_pool:
        return []

    earliest = min(first for first, _ in spans.values()) + lead
    latest = max(last for _, last in spans.values()) - pd.Timedelta(days=OOS_DAYS + LABEL_BUFFER_DAYS)
    if latest <= earliest:
        return []

    rng = random.Random(seed)
    span_days = (latest - earliest).days
    windows, tries = [], 0
    while len(windows) < n_windows and tries < n_windows * 40:
        tries += 1
        oos_start = (earliest + pd.Timedelta(days=rng.randint(0, max(span_days, 0)))).normalize()
        oos_end = oos_start + pd.Timedelta(days=OOS_DAYS)
        need_end = oos_end + pd.Timedelta(days=LABEL_BUFFER_DAYS)
        eligible = [s for s, (first, last) in spans.items()
                    if first <= oos_start - lead and last >= need_end]
        if len(eligible) >= min_pool:
            windows.append((oos_start, oos_end, eligible))
    return windows


# ---------------------------------------------------------------------
# 요약/비교
# ---------------------------------------------------------------------
def _pct(x):
    return f"{x * 100:.2f}%"


def summarize_compare(all_rows: list) -> None:
    print("\n" + "=" * 80)
    print("Phase 2 비교 요약  (perstock  vs  pooled_sector)  — 동일 OOS 윈도우·동일 고정 MACD")
    print("=" * 80)
    df = pd.DataFrame(all_rows)
    if df.empty:
        print("결과가 없습니다. 윈도우 표본/풀 크기를 확인하세요.")
        print("=" * 80)
        return

    for model in ["perstock", "pooled_sector"]:
        sub = df[(df["model"] == model) & (df["oos_trades"] > 0)]
        n_all = int((df["model"] == model).sum())
        if sub.empty:
            print(f"\n[{model}] 거래 발생 없음 (총 {n_all} 종목-윈도우)")
            continue
        print(f"\n[{model}] 거래발생 {len(sub)} / 총 {n_all} 종목-윈도우")
        print(f"  OOS 누적수익률 중앙값 : {_pct(sub['oos_cum_return'].median())}")
        print(f"  수익난 비율           : {_pct(float((sub['oos_cum_return'] > 0).mean()))}")
        print(f"  승률 중앙값           : {_pct(sub['oos_win_rate'].median())}")
        print(f"  MDD 중앙값            : {_pct(sub['oos_max_drawdown'].median())}")
        print(f"  거래수 중앙값         : {sub['oos_trades'].median():.1f}")

    # 섹터별 head-to-head (거래 발생 기준 중앙값)
    print("\n섹터별 OOS 누적수익률 중앙값 (거래 발생 기준)  [perstock → pooled_sector]")
    traded = df[df["oos_trades"] > 0]
    for sector in sorted(traded["sector"].unique()):
        ps = traded[(traded["sector"] == sector) & (traded["model"] == "perstock")]["oos_cum_return"]
        pl = traded[(traded["sector"] == sector) & (traded["model"] == "pooled_sector")]["oos_cum_return"]
        ps_v = _pct(ps.median()) if len(ps) else "  NA  "
        pl_v = _pct(pl.median()) if len(pl) else "  NA  "
        arrow = ""
        if len(ps) and len(pl):
            arrow = "  ↑개선" if pl.median() > ps.median() else ("  ↓악화" if pl.median() < ps.median() else "  =")
        print(f"  {sector:<10} {ps_v:>9}  →  {pl_v:>9}   (n={len(ps)}/{len(pl)}){arrow}")

    print("\n해석 가이드")
    print("  - pooled_sector의 OOS 중앙값/수익비율이 perstock보다 높으면, 풀링+섹터가 일반화에 도움이 된다는 신호입니다.")
    print("  - 비슷하거나 더 나쁘면, 섹터 피처의 가치가 낮거나 풀링이 종목 고유 신호를 희석한다는 뜻 → 섹터 그룹 단위 풀링 등으로 후속 점검.")
    print("  - 두 모델 모두 OOS가 약하면, 피처가 아니라 더 근본(라벨 정의·비용·진입 빈도)을 봐야 합니다.")
    print("=" * 80)


# ---------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------
def visualize_results(all_rows: list, out_png: str = "fuant_phase2_compare.png", show: bool = True) -> str | None:
    """perstock vs pooled_sector 비교 결과를 4분할 차트로 시각화하고 PNG로 저장합니다.
    (Colab에서는 인라인으로도 표시됩니다.)
    """
    plt.rcParams["axes.unicode_minus"] = False
    df = pd.DataFrame(all_rows)
    if df.empty:
        print("[시각화 생략] 결과가 비어 있습니다.")
        return None

    models = ["perstock", "pooled_sector"]
    colors = {"perstock": "#90a4ae", "pooled_sector": "#1565c0"}
    traded = df[df["oos_trades"] > 0].copy()

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    fig.suptitle("FUANT Phase 2 — perstock vs pooled_sector (OOS, 동일 윈도우·고정 MACD)", fontsize=15, fontweight="bold")

    # (1) 섹터별 head-to-head: OOS 누적수익률 중앙값 -------------------------------
    ax = axes[0, 0]
    if traded.empty:
        ax.text(0.5, 0.5, "거래 발생 없음", ha="center", va="center"); ax.set_axis_off()
    else:
        g = traded.groupby(["sector", "model"])["oos_cum_return"].median().unstack("model")
        g = g.reindex(columns=models)
        sectors = list(g.index)
        x = np.arange(len(sectors)); w = 0.38
        ax.bar(x - w / 2, g["perstock"].values * 100, w, label="perstock", color=colors["perstock"])
        ax.bar(x + w / 2, g["pooled_sector"].values * 100, w, label="pooled_sector", color=colors["pooled_sector"])
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(sectors, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel("OOS 누적수익률 중앙값 (%)"); ax.set_title("① 섹터별 head-to-head")
        ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

    # (2) 페어 산점도: 같은 (종목·윈도우)에서 perstock vs pooled --------------------
    ax = axes[0, 1]
    piv = df.pivot_table(index=["stock", "oos_window", "sector"], columns="model",
                         values="oos_cum_return", aggfunc="first").reset_index()
    if set(models).issubset(piv.columns):
        both = piv.dropna(subset=models)
        if not both.empty:
            secs = list(both["sector"].unique()); cmap = plt.get_cmap("tab10")
            for i, s in enumerate(secs):
                sub = both[both["sector"] == s]
                ax.scatter(sub["perstock"] * 100, sub["pooled_sector"] * 100,
                           s=42, alpha=0.8, color=cmap(i % 10), label=s, edgecolors="white", linewidths=0.4)
            lim = np.nanmax(np.abs(np.concatenate([both["perstock"].values, both["pooled_sector"].values]))) * 100
            lim = max(lim, 1.0) * 1.1
            ax.plot([-lim, lim], [-lim, lim], "--", color="gray", lw=1)
            ax.axhline(0, color="black", lw=0.6); ax.axvline(0, color="black", lw=0.6)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
            win = int((both["pooled_sector"] > both["perstock"]).sum())
            ax.set_title(f"② 페어 비교 (대각선 위 = 풀링 우세: {win}/{len(both)})")
            ax.set_xlabel("perstock OOS 수익률 (%)"); ax.set_ylabel("pooled_sector OOS 수익률 (%)")
            ax.legend(fontsize=8, loc="best"); ax.grid(alpha=0.3)
        else:
            ax.text(0.5, 0.5, "양쪽 모두 거래한 짝 없음", ha="center", va="center"); ax.set_axis_off()
    else:
        ax.text(0.5, 0.5, "두 모델 결과가 모두 필요", ha="center", va="center"); ax.set_axis_off()

    # (3) 모델별 OOS 누적수익률 분포 -------------------------------------------------
    ax = axes[1, 0]
    if not traded.empty:
        data = [traded[traded["model"] == m]["oos_cum_return"].values * 100 for m in models]
        bp = ax.boxplot(data, labels=models, patch_artist=True, showmeans=True)
        for patch, m in zip(bp["boxes"], models):
            patch.set_facecolor(colors[m]); patch.set_alpha(0.6)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylabel("OOS 누적수익률 (%)"); ax.set_title("③ 모델별 분포 (거래 발생 기준)")
        ax.grid(axis="y", alpha=0.3)
    else:
        ax.text(0.5, 0.5, "거래 발생 없음", ha="center", va="center"); ax.set_axis_off()

    # (4) 전체 요약: 중앙 수익률 & 수익난 비율 --------------------------------------
    ax = axes[1, 1]
    med = {m: (traded[traded["model"] == m]["oos_cum_return"].median() * 100 if len(traded[traded["model"] == m]) else np.nan) for m in models}
    prof = {m: (float((traded[traded["model"] == m]["oos_cum_return"] > 0).mean()) * 100 if len(traded[traded["model"] == m]) else np.nan) for m in models}
    labels = ["OOS 중앙 수익률(%)", "수익난 비율(%)"]
    x = np.arange(len(labels)); w = 0.38
    ax.bar(x - w / 2, [med["perstock"], prof["perstock"]], w, label="perstock", color=colors["perstock"])
    ax.bar(x + w / 2, [med["pooled_sector"], prof["pooled_sector"]], w, label="pooled_sector", color=colors["pooled_sector"])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_title("④ 전체 요약"); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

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


def run(period: str, n_windows: int, min_pool: int, seed: int, stocks: list, out_csv: str, plot: bool = True):
    f.ENABLE_BOLLINGER_BUY = False  # 두 모델 모두 MACD-only로 통일(Phase 1과 동일 조건)
    print(f"[설정] period={period}  고정MACD={FIXED_MACD}  ENABLE_BOLLINGER_BUY={f.ENABLE_BOLLINGER_BUY}")

    windows = sample_common_windows(period, stocks, n_windows, min_pool, seed)
    if not windows:
        raise RuntimeError("조건(min_pool, 데이터 커버리지)을 만족하는 공통 윈도우를 찾지 못했습니다. "
                           "min_pool을 낮추거나 windows를 줄여보세요.")
    print(f"[시작] 공통 윈도우 {len(windows)}개 (각 윈도우 풀 크기 ≥ {min_pool})\n")

    all_rows = []
    for i, (oos_start, oos_end, eligible) in enumerate(windows, start=1):
        print(f"[{i}/{len(windows)}] OOS {oos_start.date()}~{(oos_end - pd.Timedelta(days=1)).date()}  "
              f"풀 {len(eligible)}종목 — perstock 학습...", flush=True)
        base_rows = run_perstock_window(period, eligible, oos_start, oos_end)
        print(f"            pooled_sector 학습...", flush=True)
        pooled_rows = run_pooled_window(period, eligible, oos_start, oos_end)
        all_rows.extend(base_rows)
        all_rows.extend(pooled_rows)

    out = pd.DataFrame(all_rows)
    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\n종목-윈도우별 결과 저장: {out_csv}")
    summarize_compare(all_rows)
    if plot:
        visualize_results(all_rows, out_png=out_csv.replace(".csv", ".png"))
    return out


def parse_args():
    p = argparse.ArgumentParser(description="FUANT Phase 2: 풀링+섹터 vs 종목별 모델 비교")
    p.add_argument("--period", type=str, default="1일", help="일·주봉 주기 (기본 1일)")
    p.add_argument("--windows", type=int, default=4, help="공통 OOS 윈도우 표본 수 (기본 4)")
    p.add_argument("--min_pool", type=int, default=8, help="각 윈도우 최소 풀 종목 수 (기본 8)")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--stocks", nargs="*", default=None, help="대상 종목 (기본 전체)")
    p.add_argument("--out_csv", type=str, default="fuant_phase2_pooled_vs_perstock.csv")
    p.add_argument("--no_plot", action="store_true", help="차트 생성을 건너뜁니다.")
    return p.parse_args()


def main():
    args = parse_args()
    if args.period not in f.config or f.config[args.period]["interval"] not in LONG_INTERVALS:
        raise ValueError(f"period는 일·주봉 주기여야 합니다(1d/1wk). 가능: "
                         f"{[k for k in f.config if f.config[k]['interval'] in LONG_INTERVALS]}")
    stocks = args.stocks if args.stocks else list(f.ticker_map.keys())
    bad = [s for s in stocks if s not in f.ticker_map]
    if bad:
        raise ValueError(f"알 수 없는 종목: {bad}")
    run(args.period, args.windows, args.min_pool, args.seed, stocks, args.out_csv, plot=not args.no_plot)


if __name__ == "__main__":
    main()
