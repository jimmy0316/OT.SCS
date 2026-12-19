# =====================================================================
# FUANT-NLP 향후활용 ① — 뉴스 감성 '리스크 필터(거부권)' 검증
# =====================================================================
"""
질문
  "뉴스 감성을 매수 신호가 아니라 '매수 금지(거부권)'로 쓰면 — 즉 확정 전략이 매수해도
   그 시점 감성이 충분히 나쁘면 진입을 막으면 — 손실을 줄이는가?"

왜 A/B와 다른가
  3단계 A/B는 감성을 'XGBoost 피처'로 넣어 매수 예측력을 봤고 → 거절됐다.
  여기서는 감성을 '규칙(veto)'으로 쓴다. 모델을 안 바꾸고, 확정 전략의 Buy_Signal 중
  '감성이 임계값 이하인 날'의 진입만 차단한다. 매수를 늘리는 게 아니라 거르는 것.

판정 관점 (매수 신호와 다름)
  거부권의 목적은 '더 버는 것'이 아니라 '덜 잃는 것'. 따라서:
    - MDD(최대낙폭)가 줄고, 격차가 개선되며, 수익 훼손이 작으면 → 채택 후보.
    - 수익만 깎고 낙폭 개선이 없으면 → 거절.
  여러 임계값(-0.3, -0.5, -0.7)을 훑어 '얼마나 나쁜 뉴스를 차단할지'의 민감도를 본다.

누수 차단
  감성은 이미 point-in-time 정렬된 시계열(step1~2 산출). 진입일 T의 차단 판단에
  T일(장 마감 전) 감성만 쓰므로 미래 정보가 안 들어간다.

실행 (Colab/로컬; precomputed 감성 CSV 사용)
  import fuant_news_riskfilter as rf
  rf.run_riskfilter_ab(precomputed_features="news_senti_features.csv",
                       thresholds=[-0.3,-0.5,-0.7], recent_years=3)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf

CORE_V2 = ["현대차", "기아", "KB금융", "삼성생명", "현대모비스", "이오테크닉스"]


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


def _load_series(feature_csv, stocks):
    feat = pd.read_csv(feature_csv, index_col=0, parse_dates=True)
    out = {}
    for s in stocks:
        col = f"{s}__news_senti"
        out[s] = feat[col].dropna() if col in feat.columns else pd.Series(dtype=float)
    return out


def _prep(stock, period):
    """확정 전략 prep (감성 미사용 — 본체 그대로)."""
    cfg = f.config[period]
    full = wf._load_full_history(f.ticker_map[stock], cfg["interval"])
    if full is None or len(full) < wf.MIN_TRAIN_ROWS:
        return None
    news0 = pd.Series(0.0, index=full.index)
    df = f.build_features(full, cfg["channel_window"], news0)
    df["Target"] = f.build_target_with_exit_rules(
        df, lookforward=cfg["lookforward"],
        take_profit_pct=f.trade_rule["target_profit_pct"], stop_loss_pct=f.trade_rule["stop_loss_pct"])
    df = f.apply_macd_parameters(df, *wf.FIXED_MACD)
    df, feats = f.build_macd_xgb_features(df)
    feats = [c for c in feats if not c.startswith("SEC_")]
    return df, feats


def _run_cv_filtered(stock, period, senti, threshold, recent_years,
                     val_years=2, min_train_years=5, step_years=1):
    """확정 전략 워크포워드. threshold=None이면 무필터, 값이면 감성<=threshold인 날 진입 차단."""
    prep = _prep(stock, period)
    if prep is None:
        return []
    df, feats = prep
    cutoff = (pd.Timestamp.today().normalize() - pd.DateOffset(years=recent_years)).normalize()
    folds = wf.make_expanding_folds(df.index, val_years, min_train_years, step_years)
    folds = [(vs, ve) for (vs, ve) in folds if ve >= cutoff]
    if not folds:
        return []
    cfg = f.config[period]; purge = int(cfg["lookforward"])
    sp = wf._strategy_profile(period, stock); mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
    # 감성 시계열을 거래일 인덱스로
    senti_aligned = senti.reindex(df.index) if senti is not None and len(senti) else None
    rows = []
    for i, (vs, ve) in enumerate(folds, 1):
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

        # ★ 리스크 필터: 감성 <= threshold 인 날의 Buy_Signal 차단
        blocked = 0
        if threshold is not None and senti_aligned is not None:
            sa = senti_aligned.reindex(span.index)
            veto = sa <= threshold     # 감성이 임계값 이하 = 악재 → 진입 금지
            before = span["Buy_Signal"].sum()
            span.loc[veto.fillna(False), "Buy_Signal"] = False
            blocked = int(before - span["Buy_Signal"].sum())

        oos_slice = span[(span.index >= vs) & (span.index < ve)]
        is_slice = span[(span.index >= is_start) & (span.index < vs)]
        if len(oos_slice) < 20:
            continue
        if len(is_slice) >= 20:
            _, _, ism = f.run_trade_backtest(is_slice, max_holding_bars=mhb, strategy_profile=sp)
        else:
            ism = {"cumulative_return": np.nan, "trade_count": 0}
        _, _, oosm = f.run_trade_backtest(oos_slice, max_holding_bars=mhb, strategy_profile=sp)
        isc, oosc = float(ism["cumulative_return"]), float(oosm["cumulative_return"])
        rows.append({
            "stock": stock, "threshold": threshold if threshold is not None else np.nan,
            "fold": i, "blocked_entries": blocked,
            "oos_trades": int(oosm["trade_count"]), "oos_cum_return": oosc,
            "oos_win_rate": float(oosm["win_rate"]), "oos_max_drawdown": float(oosm["max_drawdown"]),
            "is_minus_oos": (isc - oosc) if not np.isnan(isc) else np.nan,
        })
    return rows


def _agg(rows, name):
    d = pd.DataFrame(rows)
    if d.empty:
        return None
    t = d[d["oos_trades"] > 0]
    g = t.dropna(subset=["is_minus_oos"])
    return {
        "구성": name, "거래폴드": len(t),
        "OOS중앙": float(t["oos_cum_return"].median()) if len(t) else np.nan,
        "수익폴드": float((t["oos_cum_return"] > 0).mean()) if len(t) else np.nan,
        "MDD중앙": float(t["oos_max_drawdown"].median()) if len(t) else np.nan,
        "MDD최악": float(t["oos_max_drawdown"].min()) if len(t) else np.nan,
        "격차": float(g["is_minus_oos"].mean()) if len(g) else np.nan,
        "차단진입": int(d["blocked_entries"].sum()),
    }


def run_riskfilter_ab(precomputed_features, stocks=None, period="1일",
                      thresholds=(-0.3, -0.5, -0.7), recent_years=3,
                      min_train_years=5, out_prefix="fuant_riskfilter", plot=True):
    stocks = stocks or CORE_V2
    _apply_locked()
    senti_map = _load_series(precomputed_features, stocks)
    print("=" * 96)
    print(f"향후활용 ① 리스크 필터(거부권) — 감성 임계값 이하 진입 차단 · 최근 {recent_years}년")
    print("=" * 96)

    # 기준선(무필터)
    base_rows = []
    for s in stocks:
        base_rows += _run_cv_filtered(s, period, senti_map.get(s), None, recent_years,
                                      min_train_years=min_train_years)
    base = _agg(base_rows, "무필터(기준)")
    if base is None:
        print("[중단] 기준선 결과 없음."); return None

    results = [base]
    per_thr = {}
    for thr in thresholds:
        rows = []
        for s in stocks:
            rows += _run_cv_filtered(s, period, senti_map.get(s), thr, recent_years,
                                     min_train_years=min_train_years)
        agg = _agg(rows, f"필터 ≤{thr:+.1f}")
        if agg:
            results.append(agg)
            per_thr[thr] = rows

    comp = pd.DataFrame(results)
    show = comp.copy()
    for c in ["OOS중앙", "수익폴드", "MDD중앙", "MDD최악", "격차"]:
        show[c] = show[c].map(_pct)
    print(show.to_string(index=False))
    print("-" * 96)

    # 판정: 기준 대비 MDD 개선 + 수익 훼손 작음
    print("판정 (거부권 목적 = 덜 잃기):")
    verdict_lines = []
    for thr in thresholds:
        if thr not in per_thr:
            continue
        row = comp[comp["구성"] == f"필터 ≤{thr:+.1f}"].iloc[0]
        d_mdd = row["MDD중앙"] - base["MDD중앙"]       # +면 낙폭 개선(덜 깊음)
        d_mdd_worst = row["MDD최악"] - base["MDD최악"]
        d_ret = row["OOS중앙"] - base["OOS중앙"]
        d_gap = row["격차"] - base["격차"]
        blocked = int(row["차단진입"])
        # 개선 판단
        mdd_better = d_mdd > 0.002 or d_mdd_worst > 0.005
        ret_ok = d_ret >= -0.01     # 수익 훼손 1%p 이내
        gap_better = d_gap <= 0
        tag = "✅채택후보" if (mdd_better and ret_ok) else ("△부분" if mdd_better else "✗효과없음")
        line = (f"  ≤{thr:+.1f}: 차단 {blocked}건 · MDD중앙 {_pct(d_mdd)}p · MDD최악 {_pct(d_mdd_worst)}p · "
                f"OOS {_pct(d_ret)}p · 격차 {_pct(d_gap)}p → {tag}")
        print(line)
        verdict_lines.append((thr, tag, d_mdd, d_ret))

    # 종합 판정
    any_adopt = any(t[1] == "✅채택후보" for t in verdict_lines)
    print("-" * 96)
    if any_adopt:
        best = max([t for t in verdict_lines if t[1] == "✅채택후보"], key=lambda x: x[2])
        print(f"✅ 리스크 필터 효과 있음 — 임계값 {best[0]:+.1f}에서 낙폭 개선 + 수익 훼손 작음. "
              f"감성은 '매수'엔 실패했지만 '악재 회피'엔 유효.")
    elif any(t[1] == "△부분" for t in verdict_lines):
        print("△ 부분적 — 낙폭은 줄지만 수익 훼손이 큼. 트레이드오프 판단 필요.")
    else:
        print("✗ 리스크 필터도 거절 — 감성 임계값 차단이 낙폭을 의미있게 줄이지 못함. "
              "감성의 긍정 편향으로 '충분히 나쁜' 날이 드물기 때문일 수 있음.")
    print("=" * 96)

    pd.DataFrame(base_rows).to_csv(f"{out_prefix}_base.csv", index=False, encoding="utf-8-sig")
    for thr, rows in per_thr.items():
        pd.DataFrame(rows).to_csv(f"{out_prefix}_thr{thr:+.1f}.csv", index=False, encoding="utf-8-sig")
    if plot:
        _plot(comp, base, f"{out_prefix}.png")
    return {"compare": comp, "base": base}


def _plot(comp, base, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4))
    fig.suptitle("향후활용 ① 뉴스 감성 리스크 필터 — 무필터 vs 임계값별 차단", fontsize=14, fontweight="bold")
    x = np.arange(len(comp))
    # 좌: OOS중앙 + MDD중앙
    a1.bar(x - 0.2, comp["OOS중앙"] * 100, 0.4, label="OOS 중앙 %", color="#1f8a8c")
    a1.bar(x + 0.2, comp["MDD중앙"] * 100, 0.4, label="MDD 중앙 %", color="#c62828")
    a1.axhline(0, color="black", lw=0.8); a1.set_xticks(x)
    a1.set_xticklabels(comp["구성"], fontsize=9, rotation=12)
    a1.set_title("① 수익 vs 낙폭"); a1.legend(); a1.grid(axis="y", alpha=0.3)
    # 우: MDD최악 (낙폭 방어 핵심)
    colors = ["#6B7A8D"] + ["#2E7D32" if m > base["MDD최악"] else "#C62828" for m in comp["MDD최악"].iloc[1:]]
    a2.bar(x, comp["MDD최악"] * 100, 0.5, color=colors)
    a2.axhline(base["MDD최악"] * 100, color="#6B7A8D", lw=1.2, ls="--", label="무필터 최악 MDD")
    a2.set_xticks(x); a2.set_xticklabels(comp["구성"], fontsize=9, rotation=12)
    a2.set_title("② 최악 MDD (위로 갈수록 방어 성공)"); a2.legend(); a2.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    print("run_riskfilter_ab(precomputed_features='news_senti_features.csv') 형태로 호출하세요.")
