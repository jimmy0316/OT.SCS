# =====================================================================
# FUANT 매크로 오버레이 — 2단계: '둔화 국면 진입 필터' A/B (예측·정직)
# =====================================================================
"""
배경
  1.5단계에서 '둔화 약점'이 종목 5/6·양 시대에 걸쳐 견고함을 확인(진짜 거시 레짐 효과).
  이제 그것에 '대응'한다: 실시간으로 둔화로 판단되면 진입을 막는(또는 줄이는) 오버레이.

★ 게임의 규칙이 바뀐다 (진단 → 예측)
  진단은 '둔화였던 시기에 나빴나?'(사후) → 동시대 확정수정 데이터 OK.
  오버레이는 '둔화를 실시간 감지해 대응 가능한가?'(예측) → 확정수정 동시대 라벨을 쓰면
  미래를 훔치는 것(소급정정+발표시차). 그래서 본 하네스는 발표시차를 명시 처리한다.

검증 구조 — 효과를 두 경계로 끼우기
  baseline : 무필터(확정 전략 그대로)
  ⓐ 완벽감지(lag=0)  : 둔화 라벨을 즉시 안다고 가정 → 가능 이득의 '상한'(낙관)
  ⓑ 현실시차(lag≈30bd): 둔화 라벨을 ~6주 늦게 안다 → 실거래에 가까움
  ⓐ−ⓑ 격차 = 조기 감지의 난이도. ⓑ가 baseline보다 나아야 실전 가치.
  ※ ⓑ도 '확정수정' 기준이라 여전히 낙관(정정분 미반영). 완전 정직은 ⓒ ALFRED 빈티지(다음 단계).

오버레이 동작(1차, 가장 단순)
  둔화로 판단된 날엔 신규 진입 보류(Buy_Signal=False). 보유/청산 로직은 불변.
  → 거부권 목적은 '덜 잃기': 둔화기의 깊은 낙폭·과적합(격차)을 줄이는지가 핵심.
  (포지션 축소·게이트 강화는 후속 변형. 진입 보류가 가장 보수적·검증이 깔끔.)

판정 (거부권 목적 = 덜 잃기)
  ⓑ 현실시차가 baseline 대비 MDD(중앙·최악)·격차를 의미있게 줄이고 OOS 훼손이 작으면 → 오버레이 유효
    → 다음 단계 ALFRED 빈티지로 정정분까지 정직하게 재확인.
  줄이지 못하면(특히 ⓐ는 되는데 ⓑ는 안 되면) → 둔화는 실재하나 '실시간 감지'가 어려워 실전가치 낮음.

실행 (1단계 모듈 fuant_macro_regime_diag.py 와 같은 폴더; 같은 fred.csv)
  import fuant_macro_overlay as ov
  ov.run_overlay_ab(fred_csv="fred.csv", recent_years=None, lag_bdays=30)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf
import fuant_macro_regime_diag as md1   # build_regime / _apply_locked / _prep 재사용

CORE_V2 = md1.CORE_V2


def _pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"


def _run_cv(stock, period, phase, veto_phase, lag_bdays, recent_years,
            val_years=2, min_train_years=5, step_years=1):
    """확정 전략 워크포워드. veto_phase가 주어지면 그 국면(lag 적용)인 날 진입 보류."""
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

    # 둔화 보류 마스크(거래일 인덱스): 발표시차 lag_bdays 적용(과거방향) → point-in-time
    veto = None
    if veto_phase is not None and phase is not None:
        ph = phase.reindex(df.index).ffill()
        flag = (ph == veto_phase)
        if lag_bdays and lag_bdays > 0:
            flag = flag.shift(lag_bdays).fillna(False)   # 라벨을 늦게 안다(발표시차)
        veto = flag.astype(bool)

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
        if veto is not None:
            vm = veto.reindex(span.index).fillna(False)
            b0 = span["Buy_Signal"].sum()
            span.loc[vm, "Buy_Signal"] = False
            blocked = int(b0 - span["Buy_Signal"].sum())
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
        rows.append({"stock": stock, "fold": i, "blocked": blocked,
                     "oos_trades": int(oosm["trade_count"]), "oos_return": oosc,
                     "oos_mdd": float(oosm["max_drawdown"]),
                     "gap": (isc - oosc) if not np.isnan(isc) else np.nan})
    return rows


def _agg(rows, name):
    d = pd.DataFrame(rows)
    if d.empty:
        return None
    t = d[d["oos_trades"] > 0]; g = t.dropna(subset=["gap"])
    return {"구성": name, "거래폴드": len(t),
            "OOS중앙": float(t["oos_return"].median()) if len(t) else np.nan,
            "수익폴드": float((t["oos_return"] > 0).mean()) if len(t) else np.nan,
            "MDD중앙": float(t["oos_mdd"].median()) if len(t) else np.nan,
            "MDD최악": float(t["oos_mdd"].min()) if len(t) else np.nan,
            "격차": float(g["gap"].mean()) if len(g) else np.nan,
            "차단진입": int(d["blocked"].sum())}


def run_overlay_ab(fred_csv, stocks=None, period="1일", recent_years=None,
                   curve="T10Y2Y", growth="INDPRO", veto_phase="둔화",
                   lag_bdays=30, min_train_years=5,
                   out_prefix="fuant_overlay", plot=True):
    stocks = stocks or CORE_V2
    md1._apply_locked()
    phase = md1.build_regime(fred_csv, curve=curve, growth=growth)["phase"]

    print("=" * 100)
    print(f"매크로 2단계 오버레이 — '{veto_phase} 국면 진입 보류' A/B ({'전체' if recent_years is None else f'최근 {recent_years}년'})")
    print("=" * 100)
    arms = [("무필터(기준)", None, 0),
            (f"ⓐ 완벽감지(lag0)", veto_phase, 0),
            (f"ⓑ 현실시차(lag{lag_bdays}bd)", veto_phase, lag_bdays)]
    results, store = [], {}
    for name, vp, lg in arms:
        rows = []
        for s in stocks:
            rows += _run_cv(s, period, phase, vp, lg, recent_years, min_train_years=min_train_years)
        ag = _agg(rows, name)
        if ag:
            results.append(ag); store[name] = rows
    comp = pd.DataFrame(results)
    if comp.empty:
        print("[중단] 결과 없음."); return None
    show = comp.copy()
    for c in ["OOS중앙", "수익폴드", "MDD중앙", "MDD최악", "격차"]:
        show[c] = show[c].map(_pct)
    print(show.to_string(index=False))
    print("-" * 100)

    base = comp[comp["구성"] == "무필터(기준)"].iloc[0]
    def _delta(name):
        r = comp[comp["구성"] == name].iloc[0]
        return {"MDD중앙": r["MDD중앙"] - base["MDD중앙"], "MDD최악": r["MDD최악"] - base["MDD최악"],
                "OOS": r["OOS중앙"] - base["OOS중앙"], "격차": r["격차"] - base["격차"],
                "차단": int(r["차단진입"])}
    print("판정 (거부권 목적 = 덜 잃기 · +면 개선):")
    verdicts = {}
    for name in [f"ⓐ 완벽감지(lag0)", f"ⓑ 현실시차(lag{lag_bdays}bd)"]:
        if name not in store:
            continue
        d = _delta(name)
        mdd_better = (d["MDD중앙"] > 0.003) or (d["MDD최악"] > 0.01)
        gap_better = d["격차"] > 0.01
        ret_ok = d["OOS"] >= -0.015
        tag = "✅개선" if (mdd_better or gap_better) and ret_ok else ("△부분" if (mdd_better or gap_better) else "✗무효")
        verdicts[name] = tag
        print(f"  {name}: 차단 {d['차단']} · MDD중앙 {_pct(d['MDD중앙'])}p · MDD최악 {_pct(d['MDD최악'])}p · "
              f"격차 {_pct(d['격차'])}p · OOS {_pct(d['OOS'])}p → {tag}")
    print("-" * 100)
    a_tag = verdicts.get(f"ⓐ 완벽감지(lag0)", "")
    b_tag = verdicts.get(f"ⓑ 현실시차(lag{lag_bdays}bd)", "")
    if b_tag == "✅개선":
        print("✅ 오버레이 실전가치 있음 — 현실 시차에서도 둔화 보류가 낙폭/과적합을 줄임. "
              "다음: ALFRED 빈티지로 소급정정까지 반영해 최종 확인.")
    elif a_tag in ("✅개선", "△부분") and b_tag in ("△부분", "✗무효"):
        print("△ 둔화는 실재하나 '실시간 감지'가 비용 — 완벽감지(ⓐ)는 도움되나 현실시차(ⓑ)에서 이득이 줄거나 사라짐. "
              "조기 감지(선행지표·더 빠른 시그널)가 관건. ALFRED 전에 감지 방식부터 개선 필요.")
    else:
        print("✗ 진입-보류 오버레이는 무효 — 둔화기 손실이 '진입 시점'이 아닌 보유 중 발생일 수 있음. "
              "포지션 축소·청산 강화 등 다른 동작을 검토.")
    print("=" * 100)
    print("NOTE: ⓐⓑ 모두 final-revised FRED 기준(정정분 미반영, 낙관). 실전 검증의 최종본은 ALFRED 빈티지(ⓒ).")
    print("=" * 100)

    for name, rows in store.items():
        pd.DataFrame(rows).to_csv(f"{out_prefix}_{name[:6]}.csv", index=False, encoding="utf-8-sig")
    if plot:
        _plot(comp, base, f"{out_prefix}.png")
    return {"compare": comp, "verdicts": verdicts}


def _plot(comp, base, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4))
    fig.suptitle("매크로 2단계 오버레이 — 최악 MDD(좌) · IS−OOS 격차(우), 위로 갈수록 방어/일반화 개선",
                 fontsize=13, fontweight="bold")
    x = range(len(comp))
    c1 = ["#6B7A8D"] + ["#2E7D32" if m > base["MDD최악"] else "#C62828" for m in comp["MDD최악"].iloc[1:]]
    a1.bar(x, comp["MDD최악"] * 100, 0.5, color=c1)
    a1.axhline(base["MDD최악"] * 100, color="#6B7A8D", ls="--", lw=1.1, label="기준 최악 MDD")
    a1.set_xticks(x); a1.set_xticklabels(comp["구성"], fontsize=8, rotation=12)
    a1.set_title("① 최악 MDD"); a1.legend(); a1.grid(axis="y", alpha=0.3)
    c2 = ["#6B7A8D"] + ["#2E7D32" if gp < base["격차"] else "#C62828" for gp in comp["격차"].iloc[1:]]
    a2.bar(x, comp["격차"] * 100, 0.5, color=c2)
    a2.axhline(base["격차"] * 100, color="#6B7A8D", ls="--", lw=1.1, label="기준 격차")
    a2.set_xticks(x); a2.set_xticklabels(comp["구성"], fontsize=8, rotation=12)
    a2.set_title("② IS−OOS 격차(낮을수록 일반화 양호)"); a2.legend(); a2.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    print("run_overlay_ab(fred_csv='fred.csv', lag_bdays=30) 형태로 호출하세요.")
