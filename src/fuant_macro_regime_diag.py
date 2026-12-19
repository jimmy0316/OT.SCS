# =====================================================================
# FUANT 매크로 오버레이 — 1단계 진단: 거시 레짐별 OOS 성패 집중도
# =====================================================================
"""
질문
  "같은 MACD 시그널이 경기 국면(회복/확장/둔화/침체)에 따라 다른 수익 특성을 보이는가?
   특히 FUANT의 OOS 손실이 특정 국면 — 특히 '성장→둔화' 전환기 — 에 집중되는가?"

왜 '진단 먼저'인가 (parsimony)
  레짐 오버레이(국면별 매매 변경)를 만들기 전에, 거시 국면이 애초에 FUANT 성패를 가르는지
  데이터로 확인한다. 가르지 못하면 → 전략은 레짐-강건(그것도 결과). 가르면 → 어느 국면이
  약점인지 알고 오버레이를 설계한다. 새 파라미터 0개, 누수 0, 저비용.

설계 (누수·정직성)
  - 확정 전략 워크포워드로 코어 폴드의 OOS 수익/낙폭/격차를 산출(전략 변경 없음).
  - 각 폴드의 OOS 구간에 '동시대' 거시 레짐을 태깅(예측 아님 → 동시대 사용 정당).
  - 레짐 정의(1차, 조정 가능): 성장방향 × 수익률곡선 2×2 근사.
      성장방향 = 산업생산 INDPRO의 YoY가 가속/둔화(YoY의 3개월 변화 부호).
      곡선     = 장단기차 T10Y2Y 양(정상)/음(역전).
      → 확장(정상·가속) / 둔화(정상·둔화) / 침체우려(역전·둔화) / 후기(역전·가속).
  - ★ 본 진단은 '확정-수정(final-revised) FRED'로 충분(동시대 연관성 측정). 단 향후 '예측' 오버레이로
    확장하면 발표시차+소급정정 때문에 ALFRED 빈티지로 다시 해야 선행편향이 없다(아래 NOTE).

판정
  - 특정 국면(특히 둔화/전환기)의 OOS 중앙·수익폴드가 뚜렷이 낮거나 MDD가 깊으면 → 레짐 의존 확인
    → 2단계(국면별 오버레이) 설계 가치.
  - 국면 간 차이가 작으면 → FUANT는 레짐-강건(거시 오버레이 한계가치 낮음).

입력 (사용자가 Colab에서 FRED 취득 후 CSV로 제공)
  fred_csv: 날짜 인덱스 + 시리즈 컬럼들. 기본 컬럼명은 FRED ID(T10Y2Y, INDPRO, ...).
    예) from fredapi import Fred; fred=Fred(api_key=...)
        df = pd.concat({k: fred.get_series(k) for k in
              ["T10Y2Y","T10Y3M","INDPRO","UMCSENT","UNRATE","RSAFS"]}, axis=1)
        df.to_csv("fred.csv")

실행 (Colab/로컬; fuant_v8_fixed, fuant_walkforward_cv 필요)
  import fuant_macro_regime_diag as md
  md.run_regime_diag(fred_csv="fred.csv", recent_years=None)   # 전체 히스토리 폴드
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


FRED_SERIES = ["T10Y2Y", "INDPRO", "T10Y3M", "UMCSENT", "UNRATE"]


def fetch_fred(series=None, start="2000-01-01", out="fred.csv"):
    """FRED 시리즈를 CSV로 저장. API 키·fredapi 불필요(직접 CSV), 인터넷만 있으면 됨.
    Colab/로컬에서 실행. 결측('.')은 NaN, 월별·일별 혼재는 build_regime이 ffill로 처리."""
    series = series or FRED_SERIES
    frames = {}
    for sid in series:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        s = pd.read_csv(url, na_values=".")
        s.columns = ["date", sid]                 # 헤더명 무관하게 2열 고정
        s["date"] = pd.to_datetime(s["date"])
        frames[sid] = s.set_index("date")[sid]
    df = pd.concat(frames, axis=1)
    df = df[df.index >= start]
    df.to_csv(out)
    print(f"[fetch_fred] 저장: {out} · {df.shape}")
    return df


# ---------------------------------------------------------------------
# 확정 전략 워크포워드 → 폴드별 OOS (날짜 포함)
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


def _fold_rows(stock, period, recent_years, val_years=2, min_train_years=5, step_years=1):
    prep = _prep(stock, period)
    if prep is None:
        return []
    df, feats = prep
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
        oos = span[(span.index >= vs) & (span.index < ve)]
        iss = span[(span.index >= is_start) & (span.index < vs)]
        if len(oos) < 20:
            continue
        if len(iss) >= 20:
            _, _, ism = f.run_trade_backtest(iss, max_holding_bars=mhb, strategy_profile=sp)
        else:
            ism = {"cumulative_return": np.nan}
        _, _, oosm = f.run_trade_backtest(oos, max_holding_bars=mhb, strategy_profile=sp)
        isc, oosc = float(ism["cumulative_return"]), float(oosm["cumulative_return"])
        rows.append({"stock": stock, "fold": i, "val_start": vs, "val_end": ve,
                     "oos_trades": int(oosm["trade_count"]), "oos_return": oosc,
                     "oos_mdd": float(oosm["max_drawdown"]),
                     "gap": (isc - oosc) if not np.isnan(isc) else np.nan})
    return rows


# ---------------------------------------------------------------------
# FRED → 일별 거시 레짐(국면)
# ---------------------------------------------------------------------
def build_regime(fred_csv, curve="T10Y2Y", growth="INDPRO",
                 growth_yoy_chg_months=3):
    import os
    if not os.path.exists(fred_csv):          # 런타임 초기화 등으로 파일이 없으면 자동 취득
        print(f"[build_regime] '{fred_csv}' 없음 → FRED 자동 다운로드")
        fetch_fred(out=fred_csv)
    fred = pd.read_csv(fred_csv, index_col=0, parse_dates=True).sort_index()
    daily = fred.reindex(pd.bdate_range(fred.index.min(), pd.Timestamp.today())).ffill()

    # 성장 방향: INDPRO YoY의 최근 변화 부호(가속/둔화)
    growth_dir = pd.Series("NA", index=daily.index)
    if growth in daily.columns:
        g = daily[growth]
        yoy = g.pct_change(252)                         # 약 12개월(영업일)
        yoy_chg = yoy.diff(int(growth_yoy_chg_months * 21))  # 약 N개월 변화
        growth_dir = pd.Series(np.where(yoy_chg > 0, "가속",
                               np.where(yoy_chg < 0, "둔화", "NA")), index=daily.index)

    # 곡선: 장단기차 부호(정상/역전)
    curve_state = pd.Series("NA", index=daily.index)
    if curve in daily.columns:
        c = daily[curve]
        curve_state = pd.Series(np.where(c > 0, "정상",
                               np.where(c <= 0, "역전", "NA")), index=daily.index)

    # 2×2 국면 근사
    def _phase(gd, cs):
        if gd == "NA" or cs == "NA":
            return "미정"
        if cs == "정상" and gd == "가속": return "확장"
        if cs == "정상" and gd == "둔화": return "둔화"
        if cs == "역전" and gd == "둔화": return "침체우려"
        return "후기"   # 역전·가속
    phase = pd.Series([_phase(g, c) for g, c in zip(growth_dir, curve_state)], index=daily.index)
    return pd.DataFrame({"growth_dir": growth_dir, "curve": curve_state, "phase": phase})


def _tag_folds(fold_df, regime):
    """각 폴드 OOS 구간의 '최빈 국면'과 '전환 여부'를 태깅."""
    ph = regime["phase"]
    phases, switched = [], []
    for _, r in fold_df.iterrows():
        win = ph[(ph.index >= r["val_start"]) & (ph.index < r["val_end"])]
        win = win[win != "미정"]
        if len(win) == 0:
            phases.append("미정"); switched.append(False); continue
        phases.append(win.value_counts().idxmax())          # 최빈 국면
        switched.append(win.nunique() > 1)                  # 구간 내 국면 변화 = 전환
    out = fold_df.copy()
    out["phase"] = phases
    out["transition"] = switched
    return out


def _agg_by(df, key):
    g = df[df["oos_trades"] > 0]
    rows = []
    for k, sub in g.groupby(key):
        rows.append({key: k, "폴드": len(sub),
                     "OOS중앙": float(sub["oos_return"].median()),
                     "수익폴드": float((sub["oos_return"] > 0).mean()),
                     "MDD중앙": float(sub["oos_mdd"].median()),
                     "격차": float(sub["gap"].dropna().mean()) if sub["gap"].notna().any() else np.nan})
    return pd.DataFrame(rows)


def run_regime_diag(fred_csv, stocks=None, period="1일", recent_years=None,
                    curve="T10Y2Y", growth="INDPRO",
                    min_train_years=5, out_prefix="fuant_regime_diag", plot=True):
    stocks = stocks or CORE_V2
    _apply_locked()
    print("=" * 100)
    print(f"매크로 오버레이 1단계 진단 — 거시 레짐별 FUANT OOS 성패 ({'전체' if recent_years is None else f'최근 {recent_years}년'})")
    print("=" * 100)

    # 1) 폴드별 OOS
    rows = []
    for s in stocks:
        rows += _fold_rows(s, period, recent_years, min_train_years=min_train_years)
    if not rows:
        print("[중단] 폴드 결과 없음."); return None
    fold_df = pd.DataFrame(rows)

    # 2) 레짐 + 태깅
    regime = build_regime(fred_csv, curve=curve, growth=growth)
    tagged = _tag_folds(fold_df, regime)

    # 3) 국면별 진단
    by_phase = _agg_by(tagged, "phase").sort_values("OOS중앙")
    sp = by_phase.copy()
    for c in ["OOS중앙", "수익폴드", "MDD중앙", "격차"]:
        sp[c] = sp[c].map(_pct)
    print("[국면별 OOS]")
    print(sp.to_string(index=False))
    print("-" * 100)

    # 4) 전환기 vs 안정기
    by_tr = _agg_by(tagged.assign(상태=np.where(tagged["transition"], "전환기", "안정기")), "상태")
    st = by_tr.copy()
    for c in ["OOS중앙", "수익폴드", "MDD중앙", "격차"]:
        st[c] = st[c].map(_pct)
    print("[전환기 vs 안정기]")
    print(st.to_string(index=False))
    print("-" * 100)

    # 판정
    valid = by_phase[by_phase["phase"] != "미정"]
    spread = (valid["OOS중앙"].max() - valid["OOS중앙"].min()) if len(valid) >= 2 else np.nan
    worst = valid.iloc[0]["phase"] if len(valid) else "NA"
    tr_gap = np.nan
    if set(by_tr["상태"]) >= {"전환기", "안정기"}:
        a = by_tr.set_index("상태")["OOS중앙"]
        tr_gap = float(a["안정기"] - a["전환기"])
    print(f"국면 간 OOS중앙 격차 {_pct(spread)} (최약 국면: {worst}) · 안정−전환 OOS중앙 {_pct(tr_gap)}")
    if (not np.isnan(spread) and spread >= 0.05) or (not np.isnan(tr_gap) and tr_gap >= 0.04):
        print(f"→ ✅ 레짐 의존 시사 — 특정 국면({worst})/전환기에서 OOS가 뚜렷이 약함. "
              "2단계(국면별 오버레이) 설계 가치 있음.")
    elif (not np.isnan(spread) and spread >= 0.025):
        print("→ △ 약한 레짐 의존 — 차이는 있으나 작음. 표본·국면 정의를 보강해 재확인.")
    else:
        print("→ ✗ 레짐-강건 — 거시 국면이 FUANT OOS를 의미있게 가르지 못함(거시 오버레이 한계가치 낮음). "
              "이 자체도 유효한 결과.")
    print("=" * 100)
    print("NOTE: 본 진단은 final-revised FRED 기준. '예측' 오버레이로 확장 시 ALFRED 빈티지+발표시차 반영 필수(선행편향 차단).")
    print("=" * 100)

    tagged.to_csv(f"{out_prefix}_folds.csv", index=False, encoding="utf-8-sig")
    by_phase.to_csv(f"{out_prefix}_byphase.csv", index=False, encoding="utf-8-sig")
    if plot:
        _plot(by_phase, by_tr, f"{out_prefix}.png")
    return {"folds": tagged, "by_phase": by_phase, "by_transition": by_tr, "spread": spread}


def _plot(by_phase, by_tr, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4))
    fig.suptitle("매크로 진단 — 국면별 OOS 중앙(좌) · 전환기 vs 안정기(우)", fontsize=14, fontweight="bold")
    v = by_phase[by_phase["phase"] != "미정"]
    a1.bar(range(len(v)), v["OOS중앙"] * 100, 0.55,
           color=["#C62828" if x < 0 else "#1f8a8c" for x in v["OOS중앙"]])
    a1.axhline(0, color="black", lw=0.8); a1.set_xticks(range(len(v)))
    a1.set_xticklabels(v["phase"], fontsize=10); a1.set_ylabel("OOS 중앙 %")
    a1.set_title("① 어느 국면이 약한가"); a1.grid(axis="y", alpha=0.3)
    a2.bar(range(len(by_tr)), by_tr["OOS중앙"] * 100, 0.45,
           color=["#6B7A8D", "#e0a100"][:len(by_tr)])
    a2.axhline(0, color="black", lw=0.8); a2.set_xticks(range(len(by_tr)))
    a2.set_xticklabels(by_tr["상태"], fontsize=10); a2.set_ylabel("OOS 중앙 %")
    a2.set_title("② 전환기에 더 약한가"); a2.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    print("run_regime_diag(fred_csv='fred.csv') 형태로 호출하세요. (FRED 취득 후)")
