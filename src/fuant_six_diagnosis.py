# =====================================================================
# FUANT 6종목 진단 — 생존편향인가, 종목 특성인가
# =====================================================================
"""
박현우의 문제 제기
  "38종목 중 6종목만 살아남았다. 이게 전략이 그 종목들에 맞는다는 뜻인가,
   아니면 충분히 테스트하면 우연히 몇 개는 통과하는 생존편향인가?"

두 가지로 진단
  [1] 분포 진단 — 38종목 OOS 결과를 모두 모아, '6'이 의미 있는 경계인지 본다.
      · 통과 종목과 탈락 종목 사이에 '명확한 갭'이 있으면 → 6은 의미 있는 경계.
      · 연속적으로 매끄럽게 떨어지면(갭 없음) → 6은 임의 컷오프, 생존편향 의심↑.
      · 통과 종목 OOS가 우연 수준(0 근처 분포)인지, 뚜렷이 양인지.

  [2] 특성 진단 — 살아남은 6 vs 탈락 종목의 특성 비교.
      · 시총(가격 프록시)·변동성(ATR%)·거래량·섹터·상장기간.
      · 공통 특성이 있으면 → "전략은 이런 성격의 종목에 작동" (적용 범위 정의 → 편향 방어).
      · 아무 공통점 없으면 → 생존이 무작위였을 가능성↑.

해석
  생존편향을 '완전히' 증명/반증할 수는 없다. 다만 두 진단으로 '어느 쪽에 무게가 실리는지'를
  정직하게 보인다. 이미 포워드 검증(미사용 2·4년)을 통과한 점이 1차 방어이고, 본 진단은 2차.

실행 (Colab/로컬)
  import fuant_six_diagnosis as dx
  dx.run_diagnosis()                 # 38종목 포워드 + 분포·특성 진단
  dx.run_diagnosis(precomputed="forward_results.csv")  # 기존 포워드 결과 재사용
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf

CORE_6 = ["현대차", "기아", "KB금융", "삼성생명", "현대모비스", "이오테크닉스"]


def _pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"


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


# ---------------------------------------------------------------------
# 38종목 포워드 OOS 결과 수집 (또는 기존 결과 로드)
# ---------------------------------------------------------------------
def collect_forward(period="1일", holdout_years=2, min_train_years=5, verbose=True):
    _apply_locked()
    stocks = list(f.ticker_map.keys())
    holdout_start = (pd.Timestamp.today().normalize() - pd.DateOffset(years=holdout_years)).normalize()
    cfg = f.config[period]; purge = int(cfg["lookforward"])
    rows = []
    for idx, s in enumerate(stocks, 1):
        try:
            prep = wf.prep_stock_full(s, period)
        except Exception:
            prep = None
        if prep is None:
            rows.append({"stock": s, "status": "제외(데이터부족)", "oos_cum": np.nan,
                         "oos_trades": 0, "gap": np.nan}); continue
        df, feats = prep
        sp = wf._strategy_profile(period, s); mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
        train = df[df.index < holdout_start]
        if purge > 0 and len(train) > purge:
            train = train.iloc[:-purge]
        train = train.dropna(subset=feats + ["Target"])
        if len(train) < wf.MIN_TRAIN_ROWS or train["Target"].nunique() < 2:
            rows.append({"stock": s, "status": "제외(데이터부족)", "oos_cum": np.nan,
                         "oos_trades": 0, "gap": np.nan}); continue
        model = f.make_xgb_model()
        model.fit(train[feats].values, train["Target"].astype(int).values)
        lead = (holdout_start - pd.DateOffset(years=1)).normalize()
        span = df[df.index >= lead].copy().dropna(subset=feats)
        span["Final_Signal"] = model.predict_proba(span[feats].values)[:, 1]
        span["Line_Cutoff"] = f.build_rolling_cutoff(span["Final_Signal"], window=f.prob_cutoff_window,
                                                     quantile=f.prob_cutoff_quantile, default=f.base_prob_cutoff)
        span = f.build_macd_strategy_signals(span, sp)
        is_slice = span[(span.index >= lead) & (span.index < holdout_start)]
        oos = span[span.index >= holdout_start]
        if len(oos) < 30:
            rows.append({"stock": s, "status": "제외(OOS부족)", "oos_cum": np.nan,
                         "oos_trades": 0, "gap": np.nan}); continue
        _, _, om = f.run_trade_backtest(oos, max_holding_bars=mhb, strategy_profile=sp)
        ism = {"cumulative_return": np.nan}
        if len(is_slice) >= 30:
            _, _, ism = f.run_trade_backtest(is_slice, max_holding_bars=mhb, strategy_profile=sp)
        oc = float(om["cumulative_return"]); ic = float(ism["cumulative_return"])
        rows.append({"stock": s, "status": "검증", "oos_cum": oc,
                     "oos_trades": int(om["trade_count"]),
                     "gap": (ic - oc) if not np.isnan(ic) else np.nan,
                     "mdd": float(om["max_drawdown"])})
        if verbose and idx % 5 == 0:
            print(f"  ...{idx}/{len(stocks)} 완료")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 종목 특성 수집 (시총 프록시·변동성·거래량·상장기간)
# ---------------------------------------------------------------------
def collect_traits(period="1일"):
    stocks = list(f.ticker_map.keys())
    rows = []
    for s in stocks:
        try:
            full = wf._load_full_history(f.ticker_map[s], f.config[period]["interval"])
        except Exception:
            full = None
        if full is None or len(full) < 50:
            rows.append({"stock": s}); continue
        recent = full.tail(252)  # 최근 1년
        close = recent["Close"]; high = recent["High"]; low = recent["Low"]
        atr_pct = ((high - low) / close).mean()
        ret = close.pct_change().dropna()
        rows.append({
            "stock": s,
            "price": float(close.iloc[-1]),                 # 주가 수준
            "avg_volume": float(recent["Volume"].mean()),   # 평균 거래량
            "dollar_vol": float((close * recent["Volume"]).mean()),  # 거래대금(유동성 프록시)
            "atr_pct": float(atr_pct),                      # 일중 변동성
            "annual_vol": float(ret.std() * np.sqrt(252)),  # 연율 변동성
            "listing_days": int(len(full)),                 # 상장 이력 길이
            "ticker": f.ticker_map[s],
            "market": "KOSDAQ" if f.ticker_map[s].endswith(".KQ") else "KOSPI",
            "sector": f.get_sector(s),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------
# 진단 1 — 분포: '6'은 의미 있는 경계인가
# ---------------------------------------------------------------------
def diagnose_distribution(fwd, plot=True, out_prefix="six_dist"):
    traded = fwd[(fwd["status"] == "검증") & (fwd["oos_trades"] > 0)].copy()
    traded = traded.sort_values("oos_cum", ascending=False).reset_index(drop=True)
    n = len(traded)
    print("=" * 90)
    print(f"진단 1 — OOS 분포: 거래 발생 {n}종목 (전체 38 중)")
    print("=" * 90)
    pos = int((traded["oos_cum"] > 0).sum())
    print(f"OOS 양수 종목: {pos}/{n} ({pos/n*100:.0f}%) · 중앙 {_pct(traded['oos_cum'].median())} · 평균 {_pct(traded['oos_cum'].mean())}")

    # 코어 6의 순위
    core_ranks = [(traded[traded["stock"] == s].index[0] + 1) if s in traded["stock"].values else None
                  for s in CORE_6]
    print(f"\n코어 6종목 순위(OOS 내림차순): "
          + ", ".join(f"{s}={r}위" for s, r in zip(CORE_6, core_ranks) if r))

    # '6번째와 7번째 사이 갭' vs 다른 인접 갭 — 6이 특별한 경계인지
    vals = traded["oos_cum"].values
    gaps = -np.diff(vals)   # 인접 순위 간 하락폭
    if len(gaps) >= 7:
        gap_6_7 = gaps[5]    # 6위→7위 갭
        median_gap = np.median(gaps)
        print(f"\n6위→7위 OOS 갭: {_pct(gap_6_7)} · 전체 인접 갭 중앙: {_pct(median_gap)}")
        if gap_6_7 > median_gap * 2:
            print("  → 6위와 7위 사이에 뚜렷한 절벽이 있다. '6'은 의미 있는 경계일 수 있음.")
        else:
            print("  → 6위 경계에 특별한 절벽이 없다. 연속적으로 떨어짐 = '6'은 임의 컷오프 성격.")

    # 상위권이 우연 수준인지: 0 근처 대칭이면 우연, 뚜렷이 +로 치우치면 신호
    top_third = traded.head(max(1, n // 3))["oos_cum"]
    print(f"\n상위 1/3 OOS 평균 {_pct(top_third.mean())} — "
          f"{'뚜렷한 양의 엣지' if top_third.mean() > 0.05 else '우연 수준에 가까움(주의)'}")

    if plot:
        fig, ax = plt.subplots(figsize=(13, 5))
        colors = ["#1f8a8c" if s in CORE_6 else ("#9 db" if False else "#bdbdbd") for s in traded["stock"]]
        colors = ["#1f8a8c" if s in CORE_6 else "#cfd8dc" for s in traded["stock"]]
        bars = ax.bar(range(n), traded["oos_cum"] * 100, color=colors)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(n)); ax.set_xticklabels(traded["stock"], rotation=90, fontsize=7)
        ax.set_ylabel("홀드아웃 OOS 누적수익 %")
        ax.set_title("38종목 OOS 분포 — 청록=코어6, 회색=나머지 (생존편향 진단)")
        # 코어6 평균선
        ax.axhline(traded[traded["stock"].isin(CORE_6)]["oos_cum"].mean() * 100,
                   color="#1f8a8c", ls="--", lw=1, alpha=0.7, label="코어6 평균")
        ax.legend(); ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(f"{out_prefix}.png", dpi=130, bbox_inches="tight")
        _show(fig)
    return traded


# ---------------------------------------------------------------------
# 진단 2 — 특성: 살아남은 6 vs 나머지
# ---------------------------------------------------------------------
def diagnose_traits(traits, fwd, plot=True, out_prefix="six_traits"):
    df = traits.merge(fwd[["stock", "status", "oos_cum", "oos_trades"]], on="stock", how="left")
    df["is_core"] = df["stock"].isin(CORE_6)
    valid = df[df.get("price").notna()].copy()
    print("\n" + "=" * 90)
    print("진단 2 — 특성 비교: 코어6 vs 나머지")
    print("=" * 90)

    metrics = [("price", "주가", "원", False), ("dollar_vol", "거래대금", "", True),
               ("atr_pct", "일변동성ATR%", "", False), ("annual_vol", "연변동성", "", False),
               ("listing_days", "상장일수", "일", False)]
    rows = []
    for col, name, unit, islog in metrics:
        if col not in valid:
            continue
        core_v = valid[valid["is_core"]][col]
        rest_v = valid[~valid["is_core"]][col]
        rows.append({"특성": name,
                     "코어6 중앙": core_v.median(), "나머지 중앙": rest_v.median(),
                     "비율(코어/나머지)": core_v.median() / rest_v.median() if rest_v.median() else np.nan})
    comp = pd.DataFrame(rows)
    show = comp.copy()
    for c in ["코어6 중앙", "나머지 중앙"]:
        show[c] = show[c].map(lambda v: f"{v:,.3f}" if v < 100 else f"{v:,.0f}")
    show["비율(코어/나머지)"] = show["비율(코어/나머지)"].map(lambda v: f"{v:.2f}x" if v == v else "NA")
    print(show.to_string(index=False))

    # 시장·섹터 분포
    print("\n코어6 시장:", valid[valid["is_core"]]["market"].value_counts().to_dict())
    print("코어6 섹터:", valid[valid["is_core"]]["sector"].value_counts().to_dict())

    # 해석: 코어6가 두드러진 특성이 있나
    print("\n[해석]")
    interp = []
    for _, r in comp.iterrows():
        ratio = r["비율(코어/나머지)"]
        if ratio == ratio and (ratio >= 1.5 or ratio <= 0.67):
            direction = "높음" if ratio >= 1.5 else "낮음"
            interp.append(f"  · 코어6는 {r['특성']}이 뚜렷이 {direction} (나머지의 {ratio:.1f}배)")
    if interp:
        print("\n".join(interp))
        print("  → 살아남은 종목에 공통 특성이 있다. '전략은 이런 성격의 종목에 작동'으로 적용범위 정의 가능(편향 방어).")
    else:
        print("  · 코어6와 나머지 사이에 뚜렷한 특성 차이가 없다.")
        print("  → 생존을 종목 특성으로 설명하기 어렵다. 생존편향 가능성을 더 진지하게 고려해야 함.")

    if plot:
        plot_metrics = [("dollar_vol", "거래대금(로그)", True), ("atr_pct", "일변동성 ATR%", False),
                        ("annual_vol", "연변동성", False), ("listing_days", "상장일수", False)]
        fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
        for ax, (col, name, islog) in zip(axes, plot_metrics):
            if col not in valid:
                continue
            core_v = valid[valid["is_core"]][col].dropna()
            rest_v = valid[~valid["is_core"]][col].dropna()
            ax.scatter(np.random.normal(0, 0.04, len(rest_v)), rest_v, color="#cfd8dc", s=40, label="나머지")
            ax.scatter(np.random.normal(1, 0.04, len(core_v)), core_v, color="#1f8a8c", s=60, label="코어6")
            if islog:
                ax.set_yscale("log")
            ax.set_xticks([0, 1]); ax.set_xticklabels(["나머지", "코어6"]); ax.set_title(name)
            ax.grid(axis="y", alpha=0.3)
        axes[0].legend(fontsize=8)
        fig.suptitle("코어6 vs 나머지 — 특성 분포 (겹치면 특성차 없음 = 편향 의심)", fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f"{out_prefix}.png", dpi=130, bbox_inches="tight")
        _show(fig)
    return comp


def _show(fig):
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


def run_diagnosis(period="1일", holdout_years=2, precomputed=None):
    if precomputed:
        print(f"기존 포워드 결과 로드: {precomputed}")
        fwd = pd.read_csv(precomputed)
    else:
        print("38종목 포워드 검증 수집 중... (몇 분 소요)")
        fwd = collect_forward(period, holdout_years)
        fwd.to_csv("six_forward_results.csv", index=False, encoding="utf-8-sig")
    print(f"\n수집 완료: 검증 {len(fwd[fwd['status']=='검증'])}종목 / 제외 {len(fwd[fwd['status']!='검증'])}종목\n")

    traded = diagnose_distribution(fwd)
    traits = collect_traits(period)
    comp = diagnose_traits(traits, fwd)

    print("\n" + "=" * 90)
    print("종합 — 6종목은 생존편향인가?")
    print("=" * 90)
    print("이 진단은 흑백 결론이 아니라 무게중심을 보인다. 분포에 절벽이 있고 코어6에 공통 특성이")
    print("있으며 상위권 OOS가 뚜렷이 양이면 → '실재하는 엣지'. 반대면 → '생존편향 가능성'.")
    print("이미 미사용 2·4년 포워드를 통과한 점이 1차 방어이며, 본 진단이 2차 증거다.")
    return {"forward": fwd, "traded": traded, "traits": traits}


if __name__ == "__main__":
    run_diagnosis()
