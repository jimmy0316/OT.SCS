# =====================================================================
# FUANT 매크로 오버레이 — 2단계-b: '둔화 진입문턱 상향' 점진 스윕
# =====================================================================
"""
배경
  2단계(전면 진입보류) 결과: 둔화 필터는 낙폭·과적합(격차)을 현실시차에서도 줄이나,
  수익을 더 많이 내줘서 위험대비수익(수익/MDD)은 평평~악화 → '알파 아닌 디레버리징'.
  원인: 둔화일 진입을 '전부' 막아 과도하게 빠짐(수천 건 차단).

이 스크립트의 질문
  "전면 차단 대신 둔화일에 '진입 문턱(컷오프)만 높이면' — 확신 높은 진입은 살리고
   약한 진입만 걸러서 — 방어를 유지하며 수익 훼손을 줄여 위험대비수익을 '개선'할 수 있는가?"

동작
  둔화로 판단된 날(발표시차 lag 적용)엔 Line_Cutoff를 +cut_delta 상향 → 그날 진입은 더
  엄격해짐. cut_delta=0 은 무필터(기준), cut_delta=inf 는 전면 차단(2단계와 동일, 상한).
  중간값(0.05·0.10·0.20)을 스윕해 효율 곡선을 본다.

판정 (핵심 = 위험대비수익)
  - 어떤 중간 문턱이 baseline보다 '수익/최악MDD'(Calmar류)를 높이면 → 진짜 개선(디레버리징 넘어섬)
    → 그 설정을 ALFRED 빈티지로 정정분까지 정직 확인.
  - 모든 문턱이 baseline 이하 효율(낙폭은 줄지만 수익을 그만큼 이상 내줌) → 능동 필터링은
    디레버리징일 뿐 → 차라리 전략 전체 비중 축소 또는 둔화 리스크 수용이 정직한 결론.

실행 (1단계 모듈·fred.csv 같은 폴더)
  import fuant_macro_overlay2 as ov2
  ov2.run_gate_sweep(fred_csv="fred.csv", recent_years=None, lag_bdays=30,
                     deltas=[0.0, 0.05, 0.10, 0.20, float('inf')])
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf
import fuant_macro_regime_diag as md1

CORE_V2 = md1.CORE_V2


def _pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"


def _run_cv(stock, period, phase, veto_phase, cut_delta, lag_bdays, recent_years,
            val_years=2, min_train_years=5, step_years=1):
    """둔화일(lag 적용) Line_Cutoff를 +cut_delta 상향. inf면 전면 차단."""
    prep = md1._prep(stock, period)
    if prep is None:
        return []
    df, feats = prep
    cfg = f.config[period]; purge = int(cfg["lookforward"])
    sp = wf._strategy_profile(period, stock); mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
    folds = wf.make_expanding_folds(df.index, val_years, min_train_years, step_years)
    if recent_years is not None:
        cutoff = (pd.Timestamp.today().normalize() - pd.DateOffset(years=recent_years)).normalize()
        folds = [(vs, ve) for (vs, ve) in folds if ve >= cutoff]

    dmask = None
    if veto_phase is not None and cut_delta and cut_delta > 0:
        ph = phase.reindex(df.index).ffill()
        flag = (ph == veto_phase)
        if lag_bdays and lag_bdays > 0:
            flag = flag.shift(lag_bdays).fillna(False)
        dmask = flag.astype(bool)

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
        if dmask is not None:
            dm = dmask.reindex(span.index).fillna(False)
            if np.isinf(cut_delta):
                span.loc[dm, "Line_Cutoff"] = 1.1            # 사실상 진입 불가(전면 차단)
            else:
                span.loc[dm, "Line_Cutoff"] = span.loc[dm, "Line_Cutoff"] + cut_delta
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
        rows.append({"stock": stock, "fold": i, "oos_trades": int(oosm["trade_count"]),
                     "oos_return": oosc, "oos_mdd": float(oosm["max_drawdown"]),
                     "gap": (isc - oosc) if not np.isnan(isc) else np.nan})
    return rows


def _agg(rows, name):
    d = pd.DataFrame(rows)
    if d.empty:
        return None
    t = d[d["oos_trades"] > 0]; g = t.dropna(subset=["gap"])
    oos = float(t["oos_return"].median()) if len(t) else np.nan
    mdd_med = float(t["oos_mdd"].median()) if len(t) else np.nan
    mdd_wst = float(t["oos_mdd"].min()) if len(t) else np.nan
    return {"문턱Δ": name, "거래폴드": len(t), "총진입": int(t["oos_trades"].sum()),
            "OOS중앙": oos, "수익폴드": float((t["oos_return"] > 0).mean()) if len(t) else np.nan,
            "MDD중앙": mdd_med, "MDD최악": mdd_wst,
            "격차": float(g["gap"].mean()) if len(g) else np.nan,
            "효율(수익/최악MDD)": (oos / abs(mdd_wst)) if mdd_wst else np.nan,
            "효율(수익/중앙MDD)": (oos / abs(mdd_med)) if mdd_med else np.nan}


def run_gate_sweep(fred_csv, stocks=None, period="1일", recent_years=None,
                   curve="T10Y2Y", growth="INDPRO", veto_phase="둔화",
                   lag_bdays=30, deltas=(0.0, 0.05, 0.10, 0.20, float("inf")),
                   min_train_years=5, out_prefix="fuant_gate", plot=True):
    stocks = stocks or CORE_V2
    md1._apply_locked()
    phase = md1.build_regime(fred_csv, curve=curve, growth=growth)["phase"]

    print("=" * 108)
    print(f"매크로 2단계-b — 둔화 진입문턱 상향 스윕 (현실시차 lag{lag_bdays}bd · {'전체' if recent_years is None else f'최근 {recent_years}년'})")
    print("=" * 108)
    results = []
    for dlt in deltas:
        name = "0(기준)" if dlt == 0 else ("∞(전면차단)" if np.isinf(dlt) else f"+{dlt:.2f}")
        rows = []
        for s in stocks:
            rows += _run_cv(s, period, phase, veto_phase, dlt, lag_bdays, recent_years,
                            min_train_years=min_train_years)
        ag = _agg(rows, name)
        if ag:
            results.append(ag)
    comp = pd.DataFrame(results)
    if comp.empty:
        print("[중단] 결과 없음."); return None
    show = comp.copy()
    for c in ["OOS중앙", "수익폴드", "MDD중앙", "MDD최악", "격차"]:
        show[c] = show[c].map(_pct)
    for c in ["효율(수익/최악MDD)", "효율(수익/중앙MDD)"]:
        show[c] = show[c].map(lambda x: f"{x:.3f}" if pd.notna(x) else "NA")
    print(show.to_string(index=False))
    print("-" * 108)

    base = comp[comp["문턱Δ"] == "0(기준)"].iloc[0]
    base_eff_w = base["효율(수익/최악MDD)"]; base_eff_m = base["효율(수익/중앙MDD)"]
    # 효율을 개선한 중간 문턱이 있는가
    mid = comp[~comp["문턱Δ"].isin(["0(기준)", "∞(전면차단)"])]
    better = mid[(mid["효율(수익/최악MDD)"] > base_eff_w) | (mid["효율(수익/중앙MDD)"] > base_eff_m)]
    print(f"기준 효율: 수익/최악MDD {base_eff_w:.3f} · 수익/중앙MDD {base_eff_m:.3f}")
    if len(better):
        best = better.sort_values("효율(수익/최악MDD)", ascending=False).iloc[0]
        print(f"→ ✅ 효율 개선 문턱 존재 — {best['문턱Δ']}: 수익/최악MDD {best['효율(수익/최악MDD)']:.3f}, "
              f"수익/중앙MDD {best['효율(수익/중앙MDD)']:.3f} (OOS {_pct(best['OOS중앙'])}, MDD최악 {_pct(best['MDD최악'])}, 격차 {_pct(best['격차'])}). "
              "이 설정을 ALFRED 빈티지로 정정분까지 확인 → 채택 후보.")
    else:
        print("→ ✗ 효율 개선 문턱 없음 — 모든 문턱이 baseline 이하 효율(낙폭만큼 또는 그 이상 수익을 내줌). "
              "둔화 능동 필터링은 디레버리징일 뿐. 차라리 전략 전체 비중 축소 또는 둔화 리스크 수용이 정직한 결론.")
    print("=" * 108)
    print("NOTE: final-revised FRED 기준(정정분 미반영, 낙관). 채택 전 ALFRED 빈티지 필수. 효율은 단순 수익/MDD 프록시(샤프 아님).")
    print("=" * 108)

    comp.to_csv(f"{out_prefix}.csv", index=False, encoding="utf-8-sig")
    if plot:
        _plot(comp, base, f"{out_prefix}.png")
    return {"compare": comp, "improved": len(better) > 0}


def _plot(comp, base, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4))
    fig.suptitle("매크로 2단계-b — 문턱 스윕: 수익 vs 낙폭(좌) · 위험대비수익 효율(우)", fontsize=13, fontweight="bold")
    x = range(len(comp))
    a1.bar([i - 0.2 for i in x], comp["OOS중앙"] * 100, 0.4, label="OOS중앙", color="#1f8a8c")
    a1.bar([i + 0.2 for i in x], comp["MDD최악"] * 100, 0.4, label="MDD최악", color="#C62828")
    a1.axhline(0, color="black", lw=0.8); a1.set_xticks(list(x))
    a1.set_xticklabels(comp["문턱Δ"], fontsize=9); a1.set_ylabel("%")
    a1.set_title("① 수익과 최악 낙폭"); a1.legend(); a1.grid(axis="y", alpha=0.3)
    eff = comp["효율(수익/최악MDD)"]
    colors = ["#2E7D32" if e > base["효율(수익/최악MDD)"] else "#6B7A8D" for e in eff]
    a2.bar(x, eff, 0.55, color=colors)
    a2.axhline(base["효율(수익/최악MDD)"], color="#6B7A8D", ls="--", lw=1.1, label="기준 효율")
    a2.set_xticks(list(x)); a2.set_xticklabels(comp["문턱Δ"], fontsize=9)
    a2.set_ylabel("수익 / |최악MDD|"); a2.set_title("② 위험대비수익(위=초록이면 개선)")
    a2.legend(); a2.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    print("run_gate_sweep(fred_csv='fred.csv', lag_bdays=30) 형태로 호출하세요.")
