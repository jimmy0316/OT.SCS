# =====================================================================
# FUANT — 견고성 & 포트폴리오 확장 (개선 1~4)
# =====================================================================
"""
이 모듈은 기존 엔진/CV/확정전략을 '바꾸지 않고' 위에 얹는 분석 레이어입니다.
라벨·전략·신호 로직은 그대로이며, 학습 결과의 의미를 더 정직하게 만드는 4가지를 추가합니다.

  [개선 1] 거래비용 현실화 — fee_rate 0.015%는 비현실적. 한국 현실(편도 ~0.18%대)로 올리고
           비용 수준별 OOS 민감도를 본다. (trade_rule의 두 값만 토글 → 전 코드 전파)
  [개선 2] 통계적 검정력 — 폴드별 OOS 수익에 부트스트랩 신뢰구간 + 순열검정(p값).
           "OOS 10%가 우연인가?"를 수치로 답한다. (기존 결과 불변, 얹기만)
  [개선 3] 약세장 스트레스 — 코로나(2020.2~4)·2018 약세 등 특정 구간만 떼서 성과 측정.
  [개선 4] 포트폴리오 백테스트 — 종목별 거래를 날짜축으로 합쳐 '계좌 곡선'을 만든다.
           동일가중 / 변동성 역가중 / ½켈리 사이징 비교 → Sharpe·Calmar·MDD·자본곡선.

실행 (Colab):
  import fuant_robustness as rb
  rb.cost_sensitivity(["현대차","기아","KB금융","삼성생명","현대모비스","이오테크닉스"])   # 개선1
  rb.power_analysis(["현대차","기아","KB금융","삼성생명","현대모비스","이오테크닉스"])      # 개선2
  rb.bear_stress(["현대차","기아","KB금융","삼성생명","현대모비스","이오테크닉스"])         # 개선3
  rb.portfolio_backtest(["현대차","기아","KB금융","삼성생명","현대모비스","이오테크닉스"])  # 개선4
  rb.run_all(...)   # 1~4 한 번에
"""

import contextlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf

CORE_V2 = ["현대차", "기아", "KB금융", "삼성생명", "현대모비스", "이오테크닉스"]

# 한국 주식 현실적 비용(편도). 거래세·수수료·체결 미끄러짐 포함 가정.
COST_SCENARIOS = {
    "낙관(원본)": (0.00015, 0.00050),
    "현실(편도0.12%)": (0.0012, 0.0008),
    "보수(편도0.20%)": (0.0020, 0.0012),
}
BEAR_WINDOWS = {
    "코로나(2020.2~4)": ("2020-02-17", "2020-04-30"),
    "2018약세(2018.10~12)": ("2018-10-01", "2018-12-31"),
    "긴축(2022.1~10)": ("2022-01-01", "2022-10-31"),
}
TRADING_DAYS = 252
RISK_FREE = 0.03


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


@contextlib.contextmanager
def _costs(fee, slip):
    """trade_rule의 비용을 임시 교체(컨텍스트 종료 시 원복)."""
    of, os_ = f.trade_rule["fee_rate"], f.trade_rule["slippage_rate"]
    f.trade_rule["fee_rate"], f.trade_rule["slippage_rate"] = fee, slip
    try:
        yield
    finally:
        f.trade_rule["fee_rate"], f.trade_rule["slippage_rate"] = of, os_


def _all_folds(stocks, period="1일", val_years=2, min_train_years=5, step_years=2):
    """확정전략으로 종목별 CV 폴드를 모아 하나의 DataFrame으로."""
    _apply_locked()
    rows = []
    for s in stocks:
        rows += wf.run_stock_cv(s, period, val_years, min_train_years, step_years)
    return pd.DataFrame(rows)


# =====================================================================
# 개선 1 — 거래비용 민감도
# =====================================================================
def cost_sensitivity(stocks=None, period="1일", plot=True, out_prefix="rb_cost"):
    stocks = stocks or CORE_V2
    print("=" * 78)
    print("개선 1 — 거래비용 민감도 (비용을 올리면 OOS가 얼마나 깎이나)")
    print("=" * 78)
    res = []
    for name, (fee, slip) in COST_SCENARIOS.items():
        with _costs(fee, slip):
            df = _all_folds(stocks, period)
        t = df[df["oos_trades"] > 0]
        res.append({
            "비용시나리오": name, "편도합": f"{(fee+slip)*100:.2f}%",
            "OOS중앙": float(t["oos_cum_return"].median()),
            "OOS평균": float(t["oos_cum_return"].mean()),
            "수익폴드": float((t["oos_cum_return"] > 0).mean()),
            "거래수": int(t["oos_trades"].sum()),
        })
    rd = pd.DataFrame(res)
    show = rd.copy()
    for c in ["OOS중앙", "OOS평균", "수익폴드"]:
        show[c] = show[c].map(_pct)
    print(show.to_string(index=False))
    base = rd.iloc[0]["OOS중앙"]; real = rd.iloc[1]["OOS중앙"]
    print(f"\n해석: 낙관 비용 대비 현실 비용에서 OOS중앙 {(_pct(real-base))}p 변화. "
          f"{'비용 현실화 후에도 +면 견고' if real > 0 else '비용 현실화 시 수익 소멸 — 주의'}.")
    if plot:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(rd["비용시나리오"], rd["OOS중앙"] * 100, color=["#1f8a8c", "#e0a100", "#c62828"])
        ax.axhline(0, color="black", lw=0.8); ax.set_ylabel("OOS 중앙 수익 %")
        ax.set_title("거래비용 시나리오별 OOS 중앙 수익"); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{out_prefix}.png", dpi=130); _show(fig)
    return rd


# =====================================================================
# 개선 2 — 통계적 검정력(부트스트랩 CI + 순열검정)
# =====================================================================
def power_analysis(stocks=None, period="1일", n_boot=5000, seed=42, plot=True, out_prefix="rb_power"):
    stocks = stocks or CORE_V2
    df = _all_folds(stocks, period)
    x = df.loc[df["oos_trades"] > 0, "oos_cum_return"].dropna().values
    n = len(x)
    rng = np.random.default_rng(seed)
    print("=" * 78)
    print("개선 2 — 통계적 검정력 (이 엣지가 우연인가?)")
    print("=" * 78)
    if n < 5:
        print(f"표본 부족(n={n}) — 검정 불가."); return None

    # 부트스트랩: 중앙값/평균의 95% 신뢰구간
    boot_med = np.array([np.median(rng.choice(x, n, replace=True)) for _ in range(n_boot)])
    boot_mean = np.array([np.mean(rng.choice(x, n, replace=True)) for _ in range(n_boot)])
    ci_med = np.percentile(boot_med, [2.5, 97.5])
    ci_mean = np.percentile(boot_mean, [2.5, 97.5])

    # 순열검정: 부호를 무작위로 뒤집어 '진짜 엣지 0' 귀무가설 하에서 평균>=관측 확률
    obs_mean = x.mean()
    perm = np.array([(x * rng.choice([-1, 1], n)).mean() for _ in range(n_boot)])
    p_one = float((perm >= obs_mean).mean())

    # 부호검정: 수익 폴드 비율이 50%보다 유의하게 큰가(이항검정 근사)
    wins = int((x > 0).sum()); pos_ratio = wins / n
    z = (wins - n * 0.5) / np.sqrt(n * 0.25)
    from math import erf, sqrt
    p_sign = float(1 - 0.5 * (1 + erf(z / sqrt(2))))

    print(f"폴드 표본 n={n} · OOS평균 {_pct(obs_mean)} · OOS중앙 {_pct(np.median(x))} · 수익폴드 {_pct(pos_ratio)}")
    print(f"부트스트랩 95% CI — 중앙 [{_pct(ci_med[0])}, {_pct(ci_med[1])}] · 평균 [{_pct(ci_mean[0])}, {_pct(ci_mean[1])}]")
    print(f"순열검정(평균 엣지=0 귀무) p값 = {p_one:.4f}  → {'유의(우연 아님)' if p_one < 0.05 else '유의하지 않음(우연 배제 못함)'}")
    print(f"부호검정(수익폴드>50%) 근사 p값 = {p_sign:.4f}")
    print(f"\n해석: 중앙 CI 하한이 {'+ → 견고한 양의 엣지' if ci_med[0] > 0 else '0 이하 → 엣지 불확실(표본·기간 보강 필요)'}.")
    if plot:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
        a1.hist(boot_med * 100, bins=40, color="#1f8a8c", alpha=0.85)
        a1.axvline(0, color="#c62828", lw=1.2); a1.axvline(np.median(x) * 100, color="black", lw=1.2, ls="--")
        a1.set_title("부트스트랩 OOS중앙 분포"); a1.set_xlabel("%"); a1.grid(alpha=0.3)
        a2.hist(perm * 100, bins=40, color="#bdbdbd", alpha=0.85)
        a2.axvline(obs_mean * 100, color="#2e7d32", lw=1.5, label=f"관측 평균 (p={p_one:.3f})")
        a2.set_title("순열검정 귀무분포"); a2.set_xlabel("%"); a2.legend(); a2.grid(alpha=0.3)
        fig.suptitle("FUANT 검정력 — 신뢰구간과 순열검정", fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{out_prefix}.png", dpi=130); _show(fig)
    return {"n": n, "ci_median": ci_med, "ci_mean": ci_mean, "p_perm": p_one, "p_sign": p_sign}


# =====================================================================
# 개선 3 — 약세장 스트레스
# =====================================================================
def _window_eval(stock, period, start, end):
    """특정 구간[start,end]에서 확정전략 단일 백테스트 (학습은 구간 이전 전체)."""
    _apply_locked()
    prep = wf.prep_stock_full(stock, period)
    if prep is None:
        return None
    df, feats = prep
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    cfg = f.config[period]; purge = int(cfg["lookforward"])
    sp = wf._strategy_profile(period, stock); mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
    train = df[df.index < start]
    if purge > 0 and len(train) > purge:
        train = train.iloc[:-purge]
    train = train.dropna(subset=feats + ["Target"])
    if len(train) < wf.MIN_TRAIN_ROWS or train["Target"].nunique() < 2:
        return None
    lead = (start - pd.DateOffset(years=1)).normalize()
    span = df[(df.index >= lead) & (df.index <= end)].copy().dropna(subset=feats)
    if span.empty:
        return None
    model = f.make_xgb_model()
    model.fit(train[feats].values, train["Target"].astype(int).values)
    span["Final_Signal"] = model.predict_proba(span[feats].values)[:, 1]
    span["Line_Cutoff"] = f.build_rolling_cutoff(span["Final_Signal"], window=f.prob_cutoff_window,
                                                 quantile=f.prob_cutoff_quantile, default=f.base_prob_cutoff)
    span = f.build_macd_strategy_signals(span, sp)
    win = span[(span.index >= start) & (span.index <= end)].copy()
    if len(win) < 10:
        return None
    _, tr, m = f.run_trade_backtest(win, max_holding_bars=mhb, strategy_profile=sp)
    # 같은 구간 종목 자체(매수후보유) 수익 = 벤치마크
    bench = float(win["Close"].iloc[-1] / win["Close"].iloc[0] - 1)
    # 구간 MDD: 거래 누적자본 곡선 기반(거래가 0~1건이면 0 처리). 엔진 MDD는 구간 절단 시 0이 되기 쉬움.
    if not tr.empty:
        eq = (1 + tr.sort_values("exit_date")["net_return"]).cumprod()
        mdd = float((eq / eq.cummax() - 1).min())
    else:
        mdd = 0.0
    return {"ret": float(m["cumulative_return"]), "trades": int(m["trade_count"]),
            "mdd": mdd, "bench": bench}


def bear_stress(stocks=None, period="1일", plot=True, out_prefix="rb_bear"):
    stocks = stocks or CORE_V2
    print("=" * 78)
    print("개선 3 — 약세장 스트레스 (전략 vs 단순보유 벤치마크)")
    print("=" * 78)
    rows = []
    for wname, (s, e) in BEAR_WINDOWS.items():
        strat, bench, mdds, ntr = [], [], [], 0
        for stk in stocks:
            r = _window_eval(stk, period, s, e)
            if r:
                strat.append(r["ret"]); bench.append(r["bench"]); mdds.append(r["mdd"]); ntr += r["trades"]
        if not strat:
            continue
        rows.append({"구간": wname, "전략중앙": float(np.median(strat)),
                     "벤치중앙": float(np.median(bench)), "전략MDD중앙": float(np.median(mdds)),
                     "거래수": ntr, "종목": len(strat)})
    rd = pd.DataFrame(rows)
    show = rd.copy()
    for c in ["전략중앙", "벤치중앙", "전략MDD중앙"]:
        show[c] = show[c].map(_pct)
    print(show.to_string(index=False))
    print("\n해석: 약세 구간에서 '전략중앙 > 벤치중앙'이면 하락 방어 성공(현금 비중·청산 효과). "
          "전략이 벤치보다 낙폭이 얕으면 리스크 관리가 작동한 것.")
    if plot and not rd.empty:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        x = np.arange(len(rd))
        ax.bar(x - 0.2, rd["전략중앙"] * 100, 0.4, label="전략", color="#1f8a8c")
        ax.bar(x + 0.2, rd["벤치중앙"] * 100, 0.4, label="단순보유", color="#bdbdbd")
        ax.axhline(0, color="black", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(rd["구간"], fontsize=9)
        ax.set_ylabel("구간 수익률 중앙 %"); ax.set_title("약세장 구간: 전략 vs 단순보유")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{out_prefix}.png", dpi=130); _show(fig)
    return rd


# =====================================================================
# 개선 4 — 포트폴리오 백테스트(사이징 비교)
# =====================================================================
def _collect_trades(stocks, period, holdout_start):
    """홀드아웃 구간의 종목별 실거래 리스트를 모아 ATR%(변동성)와 함께 반환."""
    _apply_locked()
    cfg = f.config[period]; purge = int(cfg["lookforward"])
    all_tr = []
    for stk in stocks:
        prep = wf.prep_stock_full(stk, period)
        if prep is None:
            continue
        df, feats = prep
        sp = wf._strategy_profile(period, stk); mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
        train = df[df.index < holdout_start]
        if purge > 0 and len(train) > purge:
            train = train.iloc[:-purge]
        train = train.dropna(subset=feats + ["Target"])
        if len(train) < wf.MIN_TRAIN_ROWS or train["Target"].nunique() < 2:
            continue
        lead = (holdout_start - pd.DateOffset(years=1)).normalize()
        span = df[df.index >= lead].copy().dropna(subset=feats)
        if span.empty:
            continue
        model = f.make_xgb_model()
        model.fit(train[feats].values, train["Target"].astype(int).values)
        span["Final_Signal"] = model.predict_proba(span[feats].values)[:, 1]
        span["Line_Cutoff"] = f.build_rolling_cutoff(span["Final_Signal"], window=f.prob_cutoff_window,
                                                     quantile=f.prob_cutoff_quantile, default=f.base_prob_cutoff)
        span = f.build_macd_strategy_signals(span, sp)
        oos = span[span.index >= holdout_start]
        if len(oos) < 30:
            continue
        _, tr, _ = f.run_trade_backtest(oos, max_holding_bars=mhb, strategy_profile=sp)
        if tr.empty:
            continue
        tr = tr.copy(); tr["stock"] = stk
        # 진입 시점 변동성(ATR%) — 역가중 사이징용
        atrp = span["ATR_Pct"] if "ATR_Pct" in span else (span["ATR"] / span["Close"])
        tr["atr_pct"] = tr["entry_date"].map(atrp).astype(float).fillna(atrp.median())
        all_tr.append(tr[["stock", "entry_date", "exit_date", "net_return", "atr_pct"]])
    if not all_tr:
        return pd.DataFrame()
    return pd.concat(all_tr, ignore_index=True).sort_values("entry_date").reset_index(drop=True)


def _equity_curve(trades, sizing, kelly_frac=0.5, max_concurrent=6):
    """거래를 날짜축으로 굴려 일일 자본곡선 생성. sizing: equal/invvol/kelly."""
    if trades.empty:
        return None
    days = pd.bdate_range(trades["entry_date"].min(), trades["exit_date"].max())
    equity = pd.Series(1.0, index=days)
    # 켈리: f* ≈ p - q/b, p=승률, b=평균승/평균패. 분수켈리 적용.
    if sizing == "kelly":
        wins = trades[trades["net_return"] > 0]["net_return"]; losses = -trades[trades["net_return"] < 0]["net_return"]
        p = len(wins) / len(trades); b = (wins.mean() / losses.mean()) if len(losses) and losses.mean() > 0 else 1.0
        kelly = max(0.0, min(1.0, p - (1 - p) / b)) * kelly_frac
    cur = 1.0
    for _, t in trades.iterrows():
        # 가중치 결정
        if sizing == "equal":
            w = 1.0 / max_concurrent
        elif sizing == "invvol":
            w = (0.02 / max(t["atr_pct"], 0.005)) / max_concurrent
            w = min(w, 1.0 / max_concurrent * 2)  # 과도 베팅 캡
        else:  # kelly
            w = kelly / max_concurrent * 3
            w = min(w, 0.5)
        cur *= (1 + w * t["net_return"])
        equity.loc[t["exit_date"]:] = cur  # 청산일 이후 자본 반영(단순 직렬 근사)
    equity = equity.ffill()
    return equity


def _curve_metrics(eq):
    if eq is None or len(eq) < 5:
        return None
    total = eq.iloc[-1] - 1
    years = len(eq) / TRADING_DAYS
    cagr = (eq.iloc[-1]) ** (1 / years) - 1 if years > 0 else np.nan
    daily = eq.pct_change().dropna()
    sharpe = ((daily.mean() * TRADING_DAYS - RISK_FREE) / (daily.std() * np.sqrt(TRADING_DAYS))) if daily.std() > 0 else np.nan
    roll_max = eq.cummax(); mdd = float((eq / roll_max - 1).min())
    calmar = (cagr / abs(mdd)) if mdd < 0 else np.nan
    return {"누적": float(total), "CAGR": float(cagr), "Sharpe": float(sharpe),
            "MDD": mdd, "Calmar": float(calmar) if calmar == calmar else np.nan}


def portfolio_backtest(stocks=None, period="1일", holdout_years=4, plot=True, out_prefix="rb_portfolio"):
    stocks = stocks or CORE_V2
    holdout_start = (pd.Timestamp.today().normalize() - pd.DateOffset(years=holdout_years)).normalize()
    print("=" * 78)
    print(f"개선 4 — 포트폴리오 백테스트 (계좌 곡선·사이징 비교) · 구간 {holdout_start.date()}~현재")
    print("=" * 78)
    trades = _collect_trades(stocks, period, holdout_start)
    if trades.empty:
        print("거래 없음 — 중단."); return None
    print(f"총 {len(trades)}건의 거래 수집(종목 {trades['stock'].nunique()}개)\n")
    curves, rows = {}, []
    for sizing, label in [("equal", "동일가중"), ("invvol", "변동성역가중"), ("kelly", "½켈리")]:
        eq = _equity_curve(trades, sizing)
        m = _curve_metrics(eq)
        if m:
            curves[label] = eq; rows.append({"사이징": label, **m})
    rd = pd.DataFrame(rows)
    show = rd.copy()
    for c in ["누적", "CAGR", "MDD"]:
        show[c] = show[c].map(_pct)
    for c in ["Sharpe", "Calmar"]:
        show[c] = show[c].map(lambda v: f"{v:.2f}" if v == v else "NA")
    print(show.to_string(index=False))
    print("\n해석: Sharpe(위험대비수익)·Calmar(수익/최대낙폭)가 높을수록 우수. "
          "동일가중 대비 변동성역가중/켈리가 Sharpe를 올리면 사이징의 가치가 입증된 것.")
    if plot and curves:
        fig, ax = plt.subplots(figsize=(11, 5.2))
        for label, eq in curves.items():
            ax.plot(eq.index, eq.values, label=label, lw=1.6)
        ax.axhline(1.0, color="black", lw=0.8, ls=":")
        ax.set_ylabel("자본(시작=1.0)"); ax.set_title(f"포트폴리오 자본곡선 — 사이징 비교 ({holdout_start.date()}~현재)")
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{out_prefix}.png", dpi=130); _show(fig)
    return rd


def _show(fig):
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


def run_all(stocks=None, period="1일"):
    stocks = stocks or CORE_V2
    cost_sensitivity(stocks, period)
    print()
    power_analysis(stocks, period)
    print()
    bear_stress(stocks, period)
    print()
    portfolio_backtest(stocks, period)


if __name__ == "__main__":
    run_all()
