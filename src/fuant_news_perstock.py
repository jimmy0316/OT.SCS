# =====================================================================
# FUANT-NLP 향후활용 ③ — 종목별 '감성 피처' 차별 적용 검증
# =====================================================================
"""
질문
  "기각된 3단계 A/B는 6종목을 뭉쳐서 효과가 '뒤죽박죽'이었다(KB금융 +5.7%p, 기아 -8.3%p).
   그 뒤죽박죽에 구조가 있는가 — 즉 '감성 균형 종목'에선 감성이 피처로 살아있고
   '포화(거의 항상 긍정) 종목'에선 노이즈인가?"

가설 (반증 가능)
  KR-FinBert의 긍정 편향이 종목마다 다르다. 균형 종목(삼성생명 63%·KB금융 75%)은
  긍/부정 변별이 살아있어 감성이 정보를 더하고, 포화 종목(기아 94%·이오테크닉스 87%)은
  거의 항상 긍정이라 변별력이 없어 감성이 과적합만 키운다.
  예측: '포화도(긍정비율)'와 '감성 추가 시 OOS 개선폭(ΔOOS)' 사이에 음의 관계.
        → 저포화 종목에서 ΔOOS > 0, 고포화 종목에서 ΔOOS ≤ 0.
  귀무: 포화도와 무관하게 ΔOOS가 0 근처에서 무작위 → 감성-피처 확정 기각.

왜 ①·②와 다른가 / 무엇을 닫는가
  ① 거부권·② 급증 보류는 모두 '기각'됐다(방어 오버레이로서). ③은 마지막 남은 용법
  '피처로서, 단 변별 가능한 종목에 한정'을 시험한다. 통하면 부분집합에서 유효(양성),
  안 통하면 감성-피처 질문이 완전히 닫힌다(인프라는 다른 용도로 보존).

설계 (공정·누수 통제)
  - df는 종목당 한 번만 만들고, 두 팔(A: 감성 없음 / B: 감성 피처 추가)이 ★동일 df·동일 폴드★를
    쓰도록 해 피처 목록만 다르게 한다(완전 1:1).
  - 감성 피처 = '{종목}__news_senti'(과거방향 EMA, point-in-time). 거래일 인덱스에 reindex 후
    ffill(무뉴스일엔 직전 감성 상태 유지)·선두 NaN은 0. EMA가 과거만 보므로 누수 없음.
  - 통계검정력 위해 최근창이 아닌 전체 히스토리 폴드를 사용(종목당 폴드 수를 출력).
  - 포화도(긍정비율) = '{종목}__news_senti_raw' 중 양수 비율.

판정 (①의 느슨함에 데여 엄격하게)
  - 종목 '수혜' 조건: ΔOOS ≥ +2%p AND 격차 비악화(Δgap ≤ 0). (둘 다여야 — 노이즈 +1%p 배제)
  - 핵심 검정: Spearman(긍정비율, ΔOOS) < 0 이고, 저포화 종목들이 실제로 수혜.
  - 종합: 저포화에서 견고 개선 + 고포화에서 무개선/악화 → '균형 종목 한정 유효'(양성).
          그렇지 않으면 → 감성-피처 확정 기각.

실행 (Colab/로컬; ①·②와 같은 news_senti_features.csv 사용)
  import fuant_news_perstock as ps
  ps.run_perstock_ab(precomputed_features="news_senti_features.csv")        # 전체 히스토리
  ps.run_perstock_ab(precomputed_features="news_senti_features.csv", recent_years=8)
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


def _load_senti(feature_csv, stocks):
    """'{종목}__news_senti'(EMA, 피처용)와 '__news_senti_raw'(포화도 계산용) 로드."""
    feat = pd.read_csv(feature_csv, index_col=0, parse_dates=True)
    out = {}
    for s in stocks:
        ema = feat[f"{s}__news_senti"] if f"{s}__news_senti" in feat.columns else pd.Series(dtype=float)
        raw = feat[f"{s}__news_senti_raw"] if f"{s}__news_senti_raw" in feat.columns else pd.Series(dtype=float)
        out[s] = (ema.dropna(), raw.dropna())
    return out


def _prep(stock, period, senti_ema):
    """확정 전략 prep. 감성 EMA가 있으면 'news_senti' 컬럼을 항상 채워 둠(팔 간 df 동일 보장)."""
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
    has_senti = senti_ema is not None and len(senti_ema) > 0
    if has_senti:
        # point-in-time: 무뉴스일엔 직전 감성상태 유지(ffill), 선두 NaN은 중립 0
        df["news_senti"] = senti_ema.reindex(df.index).ffill().fillna(0.0)
    return df, feats, has_senti


def _run_arm(stock, period, df, feats, recent_years,
             val_years=2, min_train_years=5, step_years=1):
    """주어진 feats로 워크포워드 → 폴드별 OOS·격차 행."""
    cfg = f.config[period]; purge = int(cfg["lookforward"])
    sp = wf._strategy_profile(period, stock); mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
    folds = wf.make_expanding_folds(df.index, val_years, min_train_years, step_years)
    if recent_years is not None:
        cutoff = (pd.Timestamp.today().normalize() - pd.DateOffset(years=recent_years)).normalize()
        folds = [(vs, ve) for (vs, ve) in folds if ve >= cutoff]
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
        rows.append({"fold": i, "oos_trades": int(oosm["trade_count"]),
                     "oos_cum_return": oosc, "oos_max_drawdown": float(oosm["max_drawdown"]),
                     "is_minus_oos": (isc - oosc) if not np.isnan(isc) else np.nan})
    return rows


def _summ(rows):
    d = pd.DataFrame(rows)
    if d.empty:
        return None
    t = d[d["oos_trades"] > 0]
    g = t.dropna(subset=["is_minus_oos"])
    return {
        "folds": len(t),
        "OOS중앙": float(t["oos_cum_return"].median()) if len(t) else np.nan,
        "수익폴드": float((t["oos_cum_return"] > 0).mean()) if len(t) else np.nan,
        "격차": float(g["is_minus_oos"].mean()) if len(g) else np.nan,
    }


def run_perstock_ab(precomputed_features, stocks=None, period="1일",
                    recent_years=None, min_train_years=5,
                    out_prefix="fuant_perstock", plot=True):
    stocks = stocks or CORE_V2
    _apply_locked()
    senti = _load_senti(precomputed_features, stocks)
    span_txt = "전체 히스토리" if recent_years is None else f"최근 {recent_years}년"
    print("=" * 104)
    print(f"향후활용 ③ 종목별 감성-피처 A/B — 포화도(긍정비율)별 차별 · {span_txt}")
    print("=" * 104)

    rows_out = []
    for s in stocks:
        ema, raw = senti.get(s, (None, None))
        prep = _prep(s, period, ema)
        if prep is None:
            print(f"  [skip] {s}: 데이터 부족"); continue
        df, base_feats, has_senti = prep
        if not has_senti:
            print(f"  [skip] {s}: 감성 컬럼 없음"); continue
        # 동일 df·동일 폴드, 피처 목록만 다르게
        a = _summ(_run_arm(s, period, df, base_feats, recent_years, min_train_years=min_train_years))
        b = _summ(_run_arm(s, period, df, base_feats + ["news_senti"], recent_years, min_train_years=min_train_years))
        if a is None or b is None:
            print(f"  [skip] {s}: 폴드 부족"); continue
        pos_ratio = float((raw > 0).mean()) if len(raw) else np.nan   # 포화도(긍정비율)
        d_oos = b["OOS중앙"] - a["OOS중앙"]
        d_gap = b["격차"] - a["격차"]
        benefit = (d_oos >= 0.02) and (d_gap <= 0)        # 엄격: 둘 다 충족해야 수혜
        rows_out.append({
            "종목": s, "긍정비율": pos_ratio, "폴드": a["folds"],
            "OOS_무": a["OOS중앙"], "OOS_감성": b["OOS중앙"], "ΔOOS": d_oos,
            "격차_무": a["격차"], "격차_감성": b["격차"], "Δ격차": d_gap,
            "수혜": "✅" if benefit else "—",
        })

    if not rows_out:
        print("[중단] 평가된 종목 없음(감성 CSV·컬럼 확인)."); return None
    res = pd.DataFrame(rows_out).sort_values("긍정비율").reset_index(drop=True)  # 저포화 → 고포화

    show = res.copy()
    show["긍정비율"] = show["긍정비율"].map(lambda x: f"{x*100:.0f}%" if pd.notna(x) else "NA")
    for c in ["OOS_무", "OOS_감성", "ΔOOS", "격차_무", "격차_감성", "Δ격차"]:
        show[c] = show[c].map(_pct)
    print(show.to_string(index=False))
    print("-" * 104)

    # Spearman(긍정비율, ΔOOS) — 음수면 '저포화일수록 더 수혜' 가설 지지
    rho, p = np.nan, np.nan
    valid = res.dropna(subset=["긍정비율", "ΔOOS"])
    if len(valid) >= 4:
        try:
            from scipy.stats import spearmanr
            rho, p = spearmanr(valid["긍정비율"], valid["ΔOOS"])
            rho, p = float(rho), float(p)
        except Exception:
            pass
    n_benefit = int((res["수혜"] == "✅").sum())
    low_half = res.head(max(1, len(res) // 2))      # 저포화 절반
    low_benefit = int((low_half["수혜"] == "✅").sum())

    print(f"수혜 종목 {n_benefit}/{len(res)} · 저포화 절반 중 수혜 {low_benefit}/{len(low_half)} · "
          f"Spearman(긍정비율,ΔOOS) rho={rho:.2f} p={p:.3f}" if not np.isnan(rho)
          else f"수혜 종목 {n_benefit}/{len(res)} · 저포화 절반 중 수혜 {low_benefit}/{len(low_half)}")
    print("-" * 104)
    # 종합 판정
    gate_pattern = (not np.isnan(rho)) and (rho < -0.3) and (low_benefit >= 1) and (n_benefit >= 2)
    if gate_pattern:
        print("✅ ③ 부분 유효 — 저포화(균형) 종목에서 감성 피처가 견고히 개선, 고포화에선 무효. "
              "감성은 '변별 가능한 종목 한정 피처'로 살아있음.")
    elif n_benefit >= 1:
        print("△ ③ 약함 — 일부 종목이 개선되나 포화도와의 구조적 관계가 약함. "
              "안정적 부분집합 규칙으로 보긴 이름.")
    else:
        print("✗ ③ 기각 확정 — 어느 종목도 엄격 기준(ΔOOS≥+2%p·격차 비악화)을 못 넘음. "
              "감성-피처 질문은 닫힘(인프라는 ②희소-급증·⑤매크로 등 다른 용도로 보존).")
    print("=" * 104)

    res.to_csv(f"{out_prefix}.csv", index=False, encoding="utf-8-sig")
    if plot:
        _plot(res, rho, f"{out_prefix}.png")
    return {"perstock": res, "spearman_rho": rho, "spearman_p": p}


def _plot(res, rho, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    x = res["긍정비율"] * 100
    y = res["ΔOOS"] * 100
    colors = ["#2E7D32" if v == "✅" else "#6B7A8D" for v in res["수혜"]]
    ax.scatter(x, y, c=colors, s=120, zorder=3, edgecolor="white", linewidth=1.2)
    for _, r in res.iterrows():
        ax.annotate(r["종목"], (r["긍정비율"] * 100, r["ΔOOS"] * 100),
                    textcoords="offset points", xytext=(8, 6), fontsize=10)
    ax.axhline(0, color="black", lw=0.8)
    ax.axhline(2, color="#2E7D32", lw=1.0, ls="--", alpha=0.6, label="수혜 기준 +2%p")
    title = "향후활용 ③ 종목별 감성-피처 — 포화도 vs OOS 개선폭"
    if not np.isnan(rho):
        title += f"   (Spearman rho={rho:.2f})"
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("긍정비율(포화도) %  →  오른쪽일수록 거의 항상 긍정")
    ax.set_ylabel("감성 추가 시 ΔOOS중앙 %p")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    print("run_perstock_ab(precomputed_features='news_senti_features.csv') 형태로 호출하세요.")
