# =====================================================================
# FUANT-NLP 향후활용 ② — 뉴스 '기사량 급증(이벤트)' 검증
# =====================================================================
"""
질문
  "감성 '방향'이 아니라 기사량 '급변'을 신호로 쓰면 — 평소보다 뉴스가 갑자기
   쏟아지는 날(중대 이벤트일)이 변동성을 예고하는가? 그리고 '급증일엔 진입 보류'가
   확정 전략의 낙폭을 줄이는가?"

왜 ①·A/B와 다른가
  3단계 A/B는 감성을 'XGB 피처'로 → 거절. ① 리스크 필터는 감성 '점수'를 거부권으로.
  여기 ②는 감성 점수를 아예 안 쓴다. 쓰는 것은 일별 '기사 수' 하나뿐.
  → ①의 긍정편향 문제(나쁜 날이 드뭄)에 영향받지 않는 독립 신호.

가설 (반증 가능)
  관심도(기사량) 급변 자체가 사건의 크기에 비례한다. 따라서
    (A) 급증일(평소 +2σ) 직후 k거래일의 실현변동성·|수익률| 이 평상시보다 크다.
    (B) '급증일엔 매수 보류(포지션 0)' 오버레이가 확정 전략의 MDD를 줄인다(수익 훼손은 작게).
  예측: 급증일 forward 변동성 비율 > 1 (유의), 그리고 급증-거부가 낙폭을 방어.
  귀무: 급증일이 평상일과 변동성이 다르지 않다 / 거부가 낙폭을 못 줄인다 → 거절(정보).

설계 (누수 차단)
  - 급증 판정은 '추세 롤링' 기준: spike[T] = count[T] > mean_{T-win..T-1} + sigma*std_{T-win..T-1}.
    기준 통계에 shift(1)을 줘 당일(T)을 빼므로 미래 정보가 안 들어간다(point-in-time).
  - 기사 수는 파이프라인에서 이미 장마감 후·주말 뉴스를 익영업일로 배정(누수 차단)한 값.
  - 단계 A 진단의 'forward 변동성'은 결과변수(피처 아님)라 미래 수익을 써도 무방.
  - 단계 B 오버레이는 ①과 동일 워크포워드 골격: 동일 종목·동일 폴드·동일 청산.

판정
  단계 A: 급증일 forward 변동성 비율이 의미있게 >1 이고 (풀링) 유의 → '급증=변동성 예고' 확인.
  단계 B: 거부권 목적과 동일(덜 잃기) — MDD 개선 + 수익 훼손 작음 → 채택 후보. 아니면 거절.

실행 (Colab/로컬; ①과 같은 news_senti_features.csv 사용 — '__news_count' 컬럼 이용)
  import fuant_news_eventspike as ev
  ev.run_eventspike(precomputed_features="news_senti_features.csv",
                    sigma=2.0, win=60, fwd=5,
                    veto_settings=[(2.0, 0), (2.0, 1), (1.5, 1)], recent_years=3)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf

CORE_V2 = ["현대차", "기아", "KB금융", "삼성생명", "현대모비스", "이오테크닉스"]


def _apply_locked():
    """확정전략(loose-2 + BB 재진입 + 추세 레짐) 잠금 — 다른 하네스와 동일."""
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


def _load_counts(feature_csv, stocks):
    """파이프라인 산출 CSV에서 '{종목}__news_count' 일별 기사수 시계열 로드."""
    feat = pd.read_csv(feature_csv, index_col=0, parse_dates=True)
    out = {}
    for s in stocks:
        col = f"{s}__news_count"
        out[s] = feat[col].fillna(0.0) if col in feat.columns else pd.Series(dtype=float)
    return out


def _spike_flag(count_on_index, win, sigma):
    """추세 롤링 기준 급증 플래그(point-in-time): count[T] > mean+sigma*std (T 제외)."""
    base_mean = count_on_index.rolling(win, min_periods=max(10, win // 3)).mean().shift(1)
    base_std = count_on_index.rolling(win, min_periods=max(10, win // 3)).std().shift(1)
    thr = base_mean + sigma * base_std
    return (count_on_index > thr) & thr.notna()


# ---------------------------------------------------------------------
# 단계 A — 진단: 급증일이 forward 변동성을 예고하는가 (모델 불필요)
# ---------------------------------------------------------------------
def _diagnose(stock, period, counts, win, sigma, fwd):
    cfg = f.config[period]
    full = wf._load_full_history(f.ticker_map[stock], cfg["interval"])
    if full is None or len(full) < wf.MIN_TRAIN_ROWS:
        return None
    px = full["Close"].astype(float)
    ret = px.pct_change()
    # forward 실현변동성/|수익률| (T 다음 fwd일; 결과변수)
    fwd_vol = ret.rolling(fwd, min_periods=fwd).std().shift(-fwd)
    fwd_abs = ret.abs().rolling(fwd, min_periods=fwd).mean().shift(-fwd)

    cnt = counts.reindex(px.index).fillna(0.0) if counts is not None and len(counts) else None
    if cnt is None or cnt.sum() == 0:
        return None
    spike = _spike_flag(cnt, win, sigma)

    d = pd.DataFrame({"spike": spike, "fwd_vol": fwd_vol, "fwd_abs": fwd_abs}).dropna()
    if d["spike"].sum() < 5 or (~d["spike"]).sum() < 20:
        return None
    sp_vol = d.loc[d["spike"], "fwd_vol"]; ns_vol = d.loc[~d["spike"], "fwd_vol"]
    sp_abs = d.loc[d["spike"], "fwd_abs"]; ns_abs = d.loc[~d["spike"], "fwd_abs"]

    # 유의성: forward |수익률| 분포 비교(분포 가정 약한 Mann-Whitney)
    pval = np.nan
    try:
        from scipy.stats import mannwhitneyu
        pval = float(mannwhitneyu(sp_abs, ns_abs, alternative="greater").pvalue)
    except Exception:
        pass

    avg_n = float(cnt[cnt > 0].mean()) if (cnt > 0).any() else np.nan
    return {
        "stock": stock,
        "거래일": int(len(cnt)),
        "평소기사(중앙)": float(cnt[cnt > 0].median()) if (cnt > 0).any() else np.nan,
        "급증일수": int(d["spike"].sum()),
        "급증fwd변동성": float(sp_vol.median()),
        "평상fwd변동성": float(ns_vol.median()),
        "변동성비율": float(sp_vol.median() / ns_vol.median()) if ns_vol.median() else np.nan,
        "급증fwd|ret|": float(sp_abs.median()),
        "평상fwd|ret|": float(ns_abs.median()),
        "p(급증>평상)": pval,
    }


# ---------------------------------------------------------------------
# 단계 B — 오버레이 A/B: '급증일(+이후 post일) 진입 보류'
# ---------------------------------------------------------------------
def _prep(stock, period):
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


def _run_cv_spikeveto(stock, period, counts, sigma, win, post, recent_years,
                      val_years=2, min_train_years=5, step_years=1):
    """확정 전략 워크포워드. sigma=None이면 무필터, 값이면 급증일(+post일) 진입 차단."""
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

    # 급증 플래그를 거래일 인덱스에서 미리 계산(+post일 확장)
    veto_mask = None
    if sigma is not None and counts is not None and len(counts):
        cnt = counts.reindex(df.index).fillna(0.0)
        spike = _spike_flag(cnt, win, sigma)
        m = spike.copy()
        for k in range(1, int(post) + 1):       # 급증 이후 post 거래일도 보류
            m = m | spike.shift(k).fillna(False)
        veto_mask = m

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

        blocked = 0
        if veto_mask is not None:
            vm = veto_mask.reindex(span.index).fillna(False)
            before = span["Buy_Signal"].sum()
            span.loc[vm, "Buy_Signal"] = False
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
            "stock": stock, "sigma": sigma if sigma is not None else np.nan, "post": post,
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


def run_eventspike(precomputed_features, stocks=None, period="1일",
                   sigma=2.0, win=60, fwd=5,
                   veto_settings=((2.0, 0), (2.0, 1), (1.5, 1)),
                   recent_years=3, min_train_years=5,
                   out_prefix="fuant_eventspike", plot=True):
    stocks = stocks or CORE_V2
    _apply_locked()
    counts = _load_counts(precomputed_features, stocks)

    # ---------------- 단계 A: 진단 ----------------
    print("=" * 100)
    print(f"향후활용 ② 이벤트 감지 — 단계 A 진단: 기사량 급증(+{sigma:.0f}σ, win {win}) → forward {fwd}일 변동성")
    print("=" * 100)
    diag = [r for r in (_diagnose(s, period, counts.get(s), win, sigma, fwd) for s in stocks) if r]
    if not diag:
        print("[중단] 진단 가능한 종목 없음(기사수 컬럼/데이터 확인).")
        return None
    dd = pd.DataFrame(diag)
    show = dd.copy()
    for c in ["급증fwd변동성", "평상fwd변동성", "급증fwd|ret|", "평상fwd|ret|"]:
        show[c] = show[c].map(_pct)
    show["변동성비율"] = show["변동성비율"].map(lambda x: f"{x:.2f}x" if pd.notna(x) else "NA")
    show["p(급증>평상)"] = show["p(급증>평상)"].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NA")
    print(show.to_string(index=False))
    print("-" * 100)
    ratio_med = float(dd["변동성비율"].median())
    n_sig = int((dd["p(급증>평상)"] < 0.05).sum())
    n_up = int((dd["변동성비율"] > 1.0).sum())
    print(f"풀링: 변동성비율 중앙 {ratio_med:.2f}x · 비율>1 종목 {n_up}/{len(dd)} · p<0.05 종목 {n_sig}/{len(dd)}")
    if ratio_med >= 1.15 and n_sig >= max(2, len(dd) // 2):
        print("→ ✅ 단계 A: '기사량 급증 = 변동성 예고' 확인. 급증일 직후 변동성이 유의하게 큼.")
        stageA = True
    elif ratio_med >= 1.05 and n_up >= len(dd) // 2:
        print("→ △ 단계 A: 약한 신호. 방향은 맞으나 유의성/크기 부족.")
        stageA = None
    else:
        print("→ ✗ 단계 A: 급증일과 평상일의 변동성 차이가 뚜렷하지 않음(귀무 유지).")
        stageA = False

    # ---------------- 단계 B: 오버레이 A/B ----------------
    print("\n" + "=" * 100)
    print(f"단계 B 오버레이 A/B — '급증일(+이후 post일) 진입 보류' vs 무필터 · 최근 {recent_years}년")
    print("=" * 100)
    base_rows = []
    for s in stocks:
        base_rows += _run_cv_spikeveto(s, period, counts.get(s), None, win, 0, recent_years,
                                       min_train_years=min_train_years)
    base = _agg(base_rows, "무필터(기준)")
    if base is None:
        print("[중단] 기준선 결과 없음."); return {"diagnose": dd, "stageA": stageA}

    results = [base]; per_set = {}
    for sg, post in veto_settings:
        rows = []
        for s in stocks:
            rows += _run_cv_spikeveto(s, period, counts.get(s), sg, win, post, recent_years,
                                      min_train_years=min_train_years)
        ag = _agg(rows, f"급증보류 {sg:.1f}σ+{post}d")
        if ag:
            results.append(ag); per_set[(sg, post)] = rows
    comp = pd.DataFrame(results)
    sh = comp.copy()
    for c in ["OOS중앙", "수익폴드", "MDD중앙", "MDD최악", "격차"]:
        sh[c] = sh[c].map(_pct)
    print(sh.to_string(index=False))
    print("-" * 100)

    print("판정 (거부권 목적 = 덜 잃기):")
    verdicts = []
    for (sg, post) in per_set:
        row = comp[comp["구성"] == f"급증보류 {sg:.1f}σ+{post}d"].iloc[0]
        d_mdd = row["MDD중앙"] - base["MDD중앙"]
        d_mdd_w = row["MDD최악"] - base["MDD최악"]
        d_ret = row["OOS중앙"] - base["OOS중앙"]
        d_gap = row["격차"] - base["격차"]
        blocked = int(row["차단진입"])
        mdd_better = d_mdd > 0.002 or d_mdd_w > 0.005
        ret_ok = d_ret >= -0.01
        tag = "✅채택후보" if (mdd_better and ret_ok) else ("△부분" if mdd_better else "✗효과없음")
        print(f"  {sg:.1f}σ+{post}d: 차단 {blocked}건 · MDD중앙 {_pct(d_mdd)}p · MDD최악 {_pct(d_mdd_w)}p · "
              f"OOS {_pct(d_ret)}p · 격차 {_pct(d_gap)}p → {tag}")
        verdicts.append((sg, post, tag, d_mdd))
    print("-" * 100)
    if any(v[2] == "✅채택후보" for v in verdicts):
        print("✅ ② 이벤트 오버레이 효과 있음 — 급증일 보류가 낙폭을 방어하며 수익 훼손이 작음.")
    elif any(v[2] == "△부분" for v in verdicts):
        print("△ 부분적 — 낙폭은 줄지만 수익 훼손이 큼. 트레이드오프 판단 필요.")
    else:
        print("✗ ② 오버레이 거절 — 급증일 보류가 낙폭을 의미있게 줄이지 못함"
              "(급증일에 애초에 진입이 드물거나, 급증≠손실이기 때문일 수 있음).")
    print("=" * 100)

    pd.DataFrame(diag).to_csv(f"{out_prefix}_diagnose.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(base_rows).to_csv(f"{out_prefix}_base.csv", index=False, encoding="utf-8-sig")
    for (sg, post), rows in per_set.items():
        pd.DataFrame(rows).to_csv(f"{out_prefix}_s{sg:.1f}_p{post}.csv", index=False, encoding="utf-8-sig")
    if plot:
        _plot(dd, comp, base, f"{out_prefix}.png")
    return {"diagnose": dd, "compare": comp, "base": base, "stageA": stageA}


def _plot(dd, comp, base, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4))
    fig.suptitle("향후활용 ② 이벤트 감지 — 급증일 변동성(좌) · 급증보류 오버레이 낙폭(우)",
                 fontsize=14, fontweight="bold")
    # 좌: 종목별 급증 vs 평상 forward 변동성
    x = np.arange(len(dd))
    a1.bar(x - 0.2, dd["급증fwd변동성"] * 100, 0.4, label="급증일 직후", color="#e0a100")
    a1.bar(x + 0.2, dd["평상fwd변동성"] * 100, 0.4, label="평상일", color="#6B7A8D")
    a1.set_xticks(x); a1.set_xticklabels(dd["stock"], fontsize=9, rotation=12)
    a1.set_ylabel("forward 실현변동성 %"); a1.set_title("① 급증일이 더 출렁이는가")
    a1.legend(); a1.grid(axis="y", alpha=0.3)
    # 우: 오버레이별 MDD최악
    xb = np.arange(len(comp))
    colors = ["#6B7A8D"] + ["#2E7D32" if m > base["MDD최악"] else "#C62828" for m in comp["MDD최악"].iloc[1:]]
    a2.bar(xb, comp["MDD최악"] * 100, 0.5, color=colors)
    a2.axhline(base["MDD최악"] * 100, color="#6B7A8D", lw=1.2, ls="--", label="무필터 최악 MDD")
    a2.set_xticks(xb); a2.set_xticklabels(comp["구성"], fontsize=8, rotation=14)
    a2.set_title("② 최악 MDD (위로 갈수록 방어 성공)"); a2.legend(); a2.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    print("run_eventspike(precomputed_features='news_senti_features.csv') 형태로 호출하세요.")
