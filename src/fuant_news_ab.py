# =====================================================================
# FUANT-NLP 3단계 — 뉴스 감성 A/B: "기술지표 only" vs "+뉴스 감성"
# =====================================================================
"""
질문 (FUANT-NLP의 최종 검증)
  "KR-FinBert 뉴스 감성을 피처로 추가하면, 기술지표만 쓸 때보다
   OOS가 개선되고 격차가 악화되지 않는가?"
  → 개선 & 격차 비악화면 채택, 아니면 또 하나의 정직한 거절.

왜 깨끗한 A/B인가 (엔진 무수정)
  FUANT 엔진의 build_features(df, channel_window, news_series)는 news_series로
  'Score_News' 피처를 만든다. 그리고 Score_News가 '상수'면(전부 0=뉴스없음) 자동으로
  피처에서 제외된다. 따라서:
    arm A (tech-only) : news_series = 0 상수 → Score_News 제외 → 기존 확정전략 그대로
    arm B (+news)     : news_series = 실제 KR-FinBert 감성 → Score_News 피처 포함
  바뀌는 것은 'Score_News 피처 하나'뿐. 신호·청산·라벨·CV 전부 동일.

★ 누수 차단
  뉴스 감성은 fuant_news_pipeline이 이미 point-in-time 정렬(장마감 후·주말 → 익영업일)한
  시계열이다. 그 값을 build_features에 거래일 인덱스로 주입하므로, 시점 T의 학습/예측에
  미래 뉴스가 들어가지 않는다.

검증 구간
  뉴스가 존재하는 최근 구간만(빅카인즈 5년). FUANT 일봉은 더 길지만, 감성 A/B는
  뉴스 커버 구간에서만 의미가 있으므로 recent_years로 제한.

실행 (Colab; fuant_v8_fixed, fuant_walkforward_cv, fuant_sentiment, fuant_news_pipeline 필요)
  import fuant_news_ab as ab
  # 종목별 뉴스 파일 매핑(폴더/리스트/딕셔너리 모두 가능 — 파이프라인과 동일)
  news_files = {
    "현대차": "news5y/현대차", "기아": "news5y/기아", "KB금융": "news5y/KB금융",
    "삼성생명": "news5y/삼성생명", "현대모비스": "news5y/현대모비스", "이오테크닉스": "news5y/이오테크닉스",
  }
  ab.run_news_ab(news_files=news_files, recent_years=3)
"""

from __future__ import annotations
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf
import fuant_news_pipeline as npl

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


def _resolve_files(spec):
    """종목별 뉴스 파일 경로 해석: 폴더면 재귀 glob, 리스트/단일은 그대로."""
    if isinstance(spec, (list, tuple)):
        out = []
        for s in spec:
            out += _resolve_files(s)
        return out
    if isinstance(spec, str):
        if os.path.isdir(spec):
            return sorted(glob.glob(f"{spec}/**/*.xlsx", recursive=True)
                          + glob.glob(f"{spec}/**/*.csv", recursive=True))
        return [spec]
    return []


def build_news_series_map(news_files: dict, stocks, scorer=None, economy_only=True,
                          ema_span=3, verbose=True) -> dict:
    """
    종목별 뉴스 파일 → 종목별 일자 인덱스 감성 시계열(dict[stock] = pd.Series).
    파이프라인을 재사용하되, 각 종목 파일은 그 종목으로 태깅(prefer_src)해 오염 최소화.
    """
    # dict[stock]=경로(들)을 파이프라인 dict 입력으로 변환
    path_map = {s: _resolve_files(news_files[s]) for s in stocks if s in news_files}
    if verbose:
        for s, fl in path_map.items():
            print(f"  · {s}: {len(fl)}개 파일")
    feat = npl.build_news_features_multi(path_map, stocks=stocks, scorer=scorer,
                                         economy_only=economy_only, ema_span=ema_span,
                                         use_src_stock=True, verbose=verbose)
    series = {}
    for s in stocks:
        col = f"{s}__news_senti"
        if col in feat.columns:
            series[s] = feat[col].dropna()
        else:
            series[s] = pd.Series(dtype=float)
    return series


def _prep_with_news(stock, period, news_series: pd.Series, use_news: bool):
    """prep_stock_full 복제하되 news_series를 주입(arm B) 또는 0 상수(arm A)."""
    cfg = f.config[period]
    full = wf._load_full_history(f.ticker_map[stock], cfg["interval"])
    if full is None or len(full) < wf.MIN_TRAIN_ROWS:
        return None
    if use_news and news_series is not None and len(news_series) > 0:
        ns = news_series.reindex(full.index).fillna(0.0)
    else:
        ns = pd.Series(0.0, index=full.index)
    df = f.build_features(full, cfg["channel_window"], ns)
    df["Target"] = f.build_target_with_exit_rules(
        df, lookforward=cfg["lookforward"],
        take_profit_pct=f.trade_rule["target_profit_pct"], stop_loss_pct=f.trade_rule["stop_loss_pct"])
    df = f.apply_macd_parameters(df, *wf.FIXED_MACD)
    df, feats = f.build_macd_xgb_features(df)
    feats = [c for c in feats if not c.startswith("SEC_")]
    return df, feats


def _run_cv(stock, period, news_series, use_news, recent_years,
            val_years=2, min_train_years=5, step_years=1):
    prep = _prep_with_news(stock, period, news_series, use_news)
    if prep is None:
        return []
    df, feats = prep
    has_news = "Score_News" in feats
    # 최근 구간으로 제한(뉴스 커버). 단 학습엔 과거가 필요하므로 폴드의 '검증창'만 최근으로.
    cutoff = (pd.Timestamp.today().normalize() - pd.DateOffset(years=recent_years)).normalize()
    folds = wf.make_expanding_folds(df.index, val_years, min_train_years, step_years)
    folds = [(vs, ve) for (vs, ve) in folds if ve >= cutoff]  # 검증창이 최근에 걸치는 폴드만
    if not folds:
        return []
    cfg = f.config[period]; purge = int(cfg["lookforward"])
    sp = wf._strategy_profile(period, stock); mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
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
        is_slice = span[(span.index >= is_start) & (span.index < vs)]
        oos_slice = span[(span.index >= vs) & (span.index < ve)]
        if len(oos_slice) < 20:
            continue
        if len(is_slice) >= 20:
            _, _, ism = f.run_trade_backtest(is_slice, max_holding_bars=mhb, strategy_profile=sp)
        else:
            ism = {"cumulative_return": np.nan, "trade_count": 0}
        _, _, oosm = f.run_trade_backtest(oos_slice, max_holding_bars=mhb, strategy_profile=sp)
        isc, oosc = float(ism["cumulative_return"]), float(oosm["cumulative_return"])
        rows.append({
            "stock": stock, "arm": "news" if use_news else "tech", "fold": i,
            "has_news_feat": has_news,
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
        "구성": name, "폴드": len(d), "거래폴드": len(t),
        "OOS평균": float(t["oos_cum_return"].mean()) if len(t) else np.nan,
        "OOS중앙": float(t["oos_cum_return"].median()) if len(t) else np.nan,
        "수익폴드": float((t["oos_cum_return"] > 0).mean()) if len(t) else np.nan,
        "MDD중앙": float(t["oos_max_drawdown"].median()) if len(t) else np.nan,
        "격차": float(g["is_minus_oos"].mean()) if len(g) else np.nan,
    }


def load_precomputed_series(feature_csv: str, stocks) -> dict:
    """step2가 만든 합친 감성 피처 CSV에서 종목별 news_senti 시계열을 읽어온다(재점수화 없음)."""
    import os
    if not os.path.exists(feature_csv):
        raise FileNotFoundError(f"감성 피처 파일 없음: {feature_csv} (step1→step2 먼저 실행)")
    feat = pd.read_csv(feature_csv, index_col=0, parse_dates=True)
    series = {}
    for s in stocks:
        col = f"{s}__news_senti"
        series[s] = feat[col].dropna() if col in feat.columns else pd.Series(dtype=float)
    return series


def run_news_ab(news_files: dict = None, stocks=None, period="1일", recent_years=3,
                min_train_years=5, scorer=None, economy_only=True, ema_span=3,
                precomputed_features: str = None,
                out_prefix="fuant_news_ab", plot=True):
    """
    뉴스 감성 A/B. 감성 시계열 소스 두 가지:
      - precomputed_features=경로 : step2의 합친 CSV를 읽어 재점수화 없이 바로 A/B (로컬 권장)
      - news_files=dict          : 원본 뉴스 파일에서 즉석 점수화 (Colab/소규모)
    """
    stocks = stocks or CORE_V2
    bad = [s for s in stocks if s not in f.ticker_map]
    if bad:
        raise ValueError(f"알 수 없는 종목: {bad}")
    _apply_locked()
    print("=" * 96)
    print(f"FUANT-NLP 3단계 — 뉴스 감성 A/B · 종목 {len(stocks)} · 최근 {recent_years}년 검증창")
    print("=" * 96)

    # 1) 뉴스 감성 시계열 (종목별)
    if precomputed_features:
        print(f"[1/3] 사전 계산된 감성 피처 로드: {precomputed_features}")
        series_map = load_precomputed_series(precomputed_features, stocks)
    else:
        print("[1/3] 뉴스 감성 시계열 생성 (KR-FinBert)")
        series_map = build_news_series_map(news_files, stocks, scorer=scorer,
                                           economy_only=economy_only, ema_span=ema_span, verbose=True)

    # 2) 종목별 A/B CV
    print("\n[2/3] 종목별 워크포워드 A/B")
    tech_rows, news_rows, per_stock = [], [], []
    for idx, s in enumerate(stocks, 1):
        ns = series_map.get(s, pd.Series(dtype=float))
        tr = _run_cv(s, period, ns, False, recent_years, min_train_years=min_train_years)
        nr = _run_cv(s, period, ns, True, recent_years, min_train_years=min_train_years)
        if not tr or not nr:
            print(f"  [{idx}/{len(stocks)}] {s}: 폴드 부족 → 제외")
            continue
        tech_rows += tr; news_rows += nr
        tt = pd.DataFrame(tr).query("oos_trades>0"); nt = pd.DataFrame(nr).query("oos_trades>0")
        tmed = float(tt["oos_cum_return"].median()) if len(tt) else np.nan
        nmed = float(nt["oos_cum_return"].median()) if len(nt) else np.nan
        tgap = float(pd.DataFrame(tr).dropna(subset=["is_minus_oos"])["is_minus_oos"].mean())
        ngap = float(pd.DataFrame(nr).dropna(subset=["is_minus_oos"])["is_minus_oos"].mean())
        has = bool(nr[0]["has_news_feat"])
        per_stock.append({"stock": s, "tech_med": tmed, "news_med": nmed,
                          "delta_med": nmed - tmed, "tech_gap": tgap, "news_gap": ngap,
                          "news_feat": has})
        flag = "" if has else "  (⚠뉴스피처 미포함-감성 상수)"
        print(f"  [{idx}/{len(stocks)}] {s}: OOS중앙 tech {_pct(tmed)} vs news {_pct(nmed)} "
              f"| 격차 {_pct(tgap)}→{_pct(ngap)}{flag}")

    ta = _agg(tech_rows, "기술지표 only")
    na = _agg(news_rows, "+뉴스 감성")
    if ta is None or na is None:
        print("\n[중단] 집계할 결과가 없습니다.")
        return None
    ps = pd.DataFrame(per_stock)

    # 3) 판정
    print("\n[3/3] 집계 및 판정")
    comp = pd.DataFrame([ta, na])
    show = comp.copy()
    for c in ["OOS평균", "OOS중앙", "수익폴드", "MDD중앙", "격차"]:
        show[c] = show[c].map(_pct)
    print("\n" + "=" * 96)
    print(show.to_string(index=False))
    print("-" * 96)
    d_med = na["OOS중앙"] - ta["OOS중앙"]
    d_gap = na["격차"] - ta["격차"]
    print(f"OOS중앙 변화(news−tech): {_pct(d_med)}p · 격차 변화: {_pct(d_gap)}p")
    print(f"종목별: 개선 {(ps['delta_med']>0.005).sum()} / 악화 {(ps['delta_med']<-0.005).sum()} / "
          f"무차이 {(ps['delta_med'].abs()<=0.005).sum()}")
    if (~ps["news_feat"]).any():
        miss = list(ps[~ps["news_feat"]]["stock"])
        print(f"⚠ 뉴스피처 미포함 종목(감성이 상수→A=B): {miss} — 해당 종목 뉴스 매핑 확인 필요")
    print("-" * 96)

    oos_up = d_med >= 0.005
    oos_same = abs(d_med) < 0.005
    gap_ok = d_gap <= 0.01
    if oos_up and gap_ok:
        verdict = ("✅ 뉴스 감성 채택 — OOS 개선 + 격차 비악화. 기술지표에 없는 정보를 더한다. "
                   "→ FUANT 피처로 편입 가치 있음(누수 차단 유지 전제).")
    elif oos_same and gap_ok:
        verdict = ("△ 무차이 — 뉴스 감성의 추가 가치가 미미. 단순한 기술지표 모델 유지. "
                   "(뉴스가 이미 가격에 반영됐을 가능성)")
    else:
        verdict = ("✗ 기술지표 only 유지 — 뉴스 감성이 OOS를 못 올리거나 격차를 키움. "
                   "정직한 거절. 일봉 스윙에는 뉴스 노이즈가 부담일 수 있음.")
    print(verdict)
    print("=" * 96)

    pd.DataFrame(tech_rows).to_csv(f"{out_prefix}_tech.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(news_rows).to_csv(f"{out_prefix}_news.csv", index=False, encoding="utf-8-sig")
    if plot:
        _plot(comp, ps, f"{out_prefix}.png")
    return {"compare": comp, "per_stock": ps, "verdict": verdict}


def _plot(comp, ps, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6))
    fig.suptitle("FUANT-NLP 3단계 — 기술지표 only vs +뉴스 감성", fontsize=14, fontweight="bold")
    labels = ["OOS 중앙 %", "수익폴드 %", "격차 %"]
    tech = [comp.iloc[0]["OOS중앙"] * 100, comp.iloc[0]["수익폴드"] * 100, comp.iloc[0]["격차"] * 100]
    news = [comp.iloc[1]["OOS중앙"] * 100, comp.iloc[1]["수익폴드"] * 100, comp.iloc[1]["격차"] * 100]
    x = np.arange(len(labels))
    a1.bar(x - 0.2, tech, 0.4, label="기술지표 only", color="#1f8a8c")
    a1.bar(x + 0.2, news, 0.4, label="+뉴스 감성", color="#e0a100")
    a1.axhline(0, color="black", lw=0.8); a1.set_xticks(x); a1.set_xticklabels(labels)
    a1.set_title("① 집계 비교"); a1.legend(); a1.grid(axis="y", alpha=0.3)
    d = ps.sort_values("delta_med")
    colors = ["#2e7d32" if v > 0 else "#c62828" for v in d["delta_med"]]
    a2.barh(range(len(d)), d["delta_med"] * 100, color=colors)
    a2.axvline(0, color="black", lw=0.8); a2.set_yticks(range(len(d)))
    a2.set_yticklabels(d["stock"], fontsize=9)
    a2.set_xlabel("OOS중앙 변화 %p (news − tech)"); a2.set_title("② 종목별 효과"); a2.grid(axis="x", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    print("Colab에서 news_files 매핑과 함께 run_news_ab(...)를 호출하세요.")
