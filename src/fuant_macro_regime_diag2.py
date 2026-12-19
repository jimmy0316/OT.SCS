# =====================================================================
# FUANT 매크로 오버레이 — 1.5단계: '둔화 약점'의 교란(confound) 검증
# =====================================================================
"""
배경
  1단계 진단에서 '둔화 국면 OOS 1.3% vs 확장 11.6%, 격차 +11%' 라는 큰 신호가 나왔다.
  그러나 (a) 전환기 테스트가 깨졌고(2년 창 안엔 거의 항상 국면 변화 → 전부 '전환기'),
  (b) '둔화=약함'이 진짜 거시 효과인지, 둔화로 라벨된 '특정 연도'가 우연히 이 종목들에
  나빴던 것인지(달력/개별종목 교란) 구분되지 않는다.

이 스크립트가 하는 일 (교란 죽이기)
  1) 종목별 둔화 vs 확장 OOS — 6종목 중 몇이 같은 방향인가(소수가 끌면 교란 의심).
  2) 시대별(분할연도 기준) 둔화 vs 확장 — 여러 에피소드에 걸쳐 유지되는가(한 시대만이면 교란).
  3) 전환 테스트 수정 — '폴드 OOS 시작 직전 pre_months 내 국면 변화'로 재정의(2년 창 문제 제거).

판정
  - 격차 큼 + 6종목 중 ≥4 일관 + 양 시대 모두 일관 → ✅ 견고한 거시 레짐 효과(2단계 설계 가치).
  - 격차는 크나 종목/시대 일관성 약함 → △ 교란 의심(거시 효과로 단정 불가).
  - 격차 자체가 작아짐 → ✗ 비견고.

실행 (1단계 모듈 fuant_macro_regime_diag.py 와 같은 폴더; 같은 fred.csv 사용)
  import fuant_macro_regime_diag2 as md2
  md2.run_confound_check(fred_csv="fred.csv", recent_years=None, split_year=2018)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_macro_regime_diag as md1   # 1단계 재사용(폴드·레짐·태깅)

CORE_V2 = md1.CORE_V2


def _pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"


def _med(sub):
    return float(sub["oos_return"].median()) if len(sub) else np.nan


def run_confound_check(fred_csv, stocks=None, period="1일", recent_years=None,
                       curve="T10Y2Y", growth="INDPRO", growth_chg_months=3,
                       split_year=2018, pre_months=6,
                       out_prefix="fuant_regime_v2", plot=True):
    stocks = stocks or CORE_V2
    md1._apply_locked()

    # 폴드 + 레짐 태깅(1단계 재사용)
    rows = []
    for s in stocks:
        rows += md1._fold_rows(s, period, recent_years)
    if not rows:
        print("[중단] 폴드 결과 없음."); return None
    fold_df = pd.DataFrame(rows)
    regime = md1.build_regime(fred_csv, curve=curve, growth=growth, growth_yoy_chg_months=growth_chg_months)
    tagged = md1._tag_folds(fold_df, regime)
    g = tagged[(tagged["oos_trades"] > 0) & (tagged["phase"].isin(["둔화", "확장"]))].copy()
    if g.empty:
        print("[중단] 둔화/확장 폴드 없음(레짐 정의 확인)."); return None

    print("=" * 100)
    print(f"매크로 1.5단계 — '둔화 약점'의 교란 검증 (둔화 vs 확장 · {'전체' if recent_years is None else f'최근 {recent_years}년'})")
    print("=" * 100)
    overall = g.groupby("phase")["oos_return"].median()
    gap_all = (overall.get("확장", np.nan) - overall.get("둔화", np.nan))
    print(f"전체: 둔화 {_pct(overall.get('둔화'))} vs 확장 {_pct(overall.get('확장'))} · 확장−둔화 {_pct(gap_all)}")
    print("-" * 100)

    # 1) 종목별
    ps = []
    for s in stocks:
        ss = g[g["stock"] == s]
        d, e = _med(ss[ss.phase == "둔화"]), _med(ss[ss.phase == "확장"])
        ps.append({"종목": s, "둔화": d, "확장": e,
                   "확장-둔화": (e - d) if not (np.isnan(d) or np.isnan(e)) else np.nan,
                   "둔화폴드": int((ss.phase == "둔화").sum()), "확장폴드": int((ss.phase == "확장").sum())})
    ps = pd.DataFrame(ps)
    psd = ps.dropna(subset=["확장-둔화"])
    n_consistent = int((psd["확장-둔화"] > 0).sum())
    show = ps.copy()
    for c in ["둔화", "확장", "확장-둔화"]:
        show[c] = show[c].map(_pct)
    print("[① 종목별 둔화 vs 확장]")
    print(show.to_string(index=False))
    print(f"  → 확장>둔화 종목 {n_consistent}/{len(psd)}")
    print("-" * 100)

    # 2) 시대별
    g = g.copy()
    g["era"] = np.where(g["val_start"].dt.year < split_year, f"~{split_year-1}", f"{split_year}~")
    er = []
    for e_, sub in g.groupby("era"):
        d, ee = _med(sub[sub.phase == "둔화"]), _med(sub[sub.phase == "확장"])
        er.append({"시대": e_, "둔화": d, "확장": ee,
                   "확장-둔화": (ee - d) if not (np.isnan(d) or np.isnan(ee)) else np.nan,
                   "둔화폴드": int((sub.phase == "둔화").sum()), "확장폴드": int((sub.phase == "확장").sum())})
    er = pd.DataFrame(er)
    erd = er.dropna(subset=["확장-둔화"])
    n_era = int((erd["확장-둔화"] > 0).sum())
    showe = er.copy()
    for c in ["둔화", "확장", "확장-둔화"]:
        showe[c] = showe[c].map(_pct)
    print("[② 시대별 둔화 vs 확장]")
    print(showe.to_string(index=False))
    print(f"  → 확장>둔화 시대 {n_era}/{len(erd)}")
    print("-" * 100)

    # 3) 수정된 전환 테스트: OOS 시작 직전 pre_months 내 국면 변화
    ph = regime["phase"]
    def _trans(vs):
        win = ph[(ph.index >= vs - pd.DateOffset(months=pre_months)) & (ph.index < vs)]
        win = win[win != "미정"]
        return (win.nunique() > 1) if len(win) else False
    t = tagged[tagged["oos_trades"] > 0].copy()
    t["전환직후"] = t["val_start"].apply(_trans)
    tr = []
    for k, sub in t.groupby(np.where(t["전환직후"], "전환직후", "안정")):
        tr.append({"상태": k, "폴드": len(sub), "OOS중앙": _med(sub),
                   "수익폴드": float((sub["oos_return"] > 0).mean())})
    tr = pd.DataFrame(tr)
    showt = tr.copy()
    for c in ["OOS중앙", "수익폴드"]:
        showt[c] = showt[c].map(_pct)
    print(f"[③ 전환 테스트 수정 — OOS 시작 직전 {pre_months}개월 내 국면 변화]")
    print(showt.to_string(index=False))
    print("-" * 100)

    # 종합 판정
    robust = (not np.isnan(gap_all)) and gap_all >= 0.05 and n_consistent >= 4 and \
             (len(erd) >= 2 and n_era == len(erd))
    if robust:
        print("✅ 둔화 약점은 종목·시대에 걸쳐 견고 — 달력/개별종목 교란이 아닌 진짜 거시 레짐 효과. "
              "2단계(국면별 오버레이) 설계 가치 확정.")
    elif (not np.isnan(gap_all)) and gap_all >= 0.05:
        print(f"△ 교란 의심 — 전체 격차는 크나 일관성 부족(종목 {n_consistent}/{len(psd)}, 시대 {n_era}/{len(erd)}). "
              "소수 종목/특정 시대가 견인했을 수 있어 거시 효과로 단정 불가. 레짐 정의·표본 보강 필요.")
    else:
        print("✗ 비견고 — 교란 통제 후 둔화 약점이 약해짐. 1단계 신호는 라벨-달력 상관의 산물일 가능성.")
    print("=" * 100)
    print("NOTE: 폴드는 1년 보폭으로 겹쳐 독립이 아니므로 유효표본 < 폴드수. final-revised FRED 기준(예측 확장 시 ALFRED 필수).")
    print("=" * 100)

    ps.to_csv(f"{out_prefix}_perstock.csv", index=False, encoding="utf-8-sig")
    er.to_csv(f"{out_prefix}_perera.csv", index=False, encoding="utf-8-sig")
    if plot:
        _plot(ps, er, f"{out_prefix}.png")
    return {"overall_gap": gap_all, "per_stock": ps, "per_era": er, "transition": tr,
            "n_consistent": n_consistent, "n_era": n_era}


def _plot(ps, er, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4))
    fig.suptitle("매크로 교란 검증 — 종목별(좌)·시대별(우) '확장 − 둔화' OOS 격차", fontsize=14, fontweight="bold")
    p = ps.dropna(subset=["확장-둔화"])
    a1.bar(range(len(p)), p["확장-둔화"] * 100, 0.6,
           color=["#2E7D32" if v > 0 else "#C62828" for v in p["확장-둔화"]])
    a1.axhline(0, color="black", lw=0.8); a1.set_xticks(range(len(p)))
    a1.set_xticklabels(p["종목"], fontsize=9, rotation=12)
    a1.set_ylabel("확장 − 둔화 OOS중앙 %p"); a1.set_title("① 모든 종목에서 양수인가(견고성)")
    a1.grid(axis="y", alpha=0.3)
    e = er.dropna(subset=["확장-둔화"])
    a2.bar(range(len(e)), e["확장-둔화"] * 100, 0.5,
           color=["#2E7D32" if v > 0 else "#C62828" for v in e["확장-둔화"]])
    a2.axhline(0, color="black", lw=0.8); a2.set_xticks(range(len(e)))
    a2.set_xticklabels(e["시대"], fontsize=10); a2.set_ylabel("확장 − 둔화 OOS중앙 %p")
    a2.set_title("② 시대를 갈라도 유지되는가"); a2.grid(axis="y", alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    print("run_confound_check(fred_csv='fred.csv') 형태로 호출하세요.")
