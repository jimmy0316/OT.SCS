#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FUANT 임계값 강건성 진단 (Threshold Robustness)

목적
  종목 선별 생존규칙(median>0, pf>=0.55, gap<0.10, folds>=3)의 임계값을
  합리적 범위에서 흔들었을 때,
  (1) 선별되는 종목 집합이 안정적인지(=임계값에 안 휘둘리는지),
  (2) 집계 엣지가 모든 조합에서 양수로 유지되는지를 본다.

원칙 (중요)
  이건 '강건성 확인'이지 '최적 임계값 탐색'이 아니다.
  CV/홀드아웃 성과에 맞춰 임계값을 고르면 그게 곧 메타 과적합이며,
  실험 8(파라미터 최적화 거절)과 같은 실수를 '선별 규칙' 한 층 위에서
  반복하는 것이다. 본 스크립트는 '집계 OOS가 가장 높은 임계값'을
  제시하지 않으며, 분포의 안정성만 보고한다.

입력
  fuant_decision_loose2_cv.csv  (기존 워크포워드 CV 출력, 폴드당 1행)
  필요한 열: stock, oos_cum_return, is_minus_oos
  사용법:  python fuant_threshold_robustness.py [CSV경로]
           (일반판/베테랑판을 각각 돌려보면 보드별 안정성을 비교 가능)
"""
import sys
import itertools
import numpy as np
import pandas as pd

def _default_csv():
    # 노트북(import) 환경에서는 sys.argv가 커널 인자라 무시하고,
    # 실제 .py 명령행 인자(앞에 '-' 없는 경로)만 사용한다.
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    return arg if (arg and not arg.startswith("-")) else "fuant_decision_loose2_cv.csv"


CSV = _default_csv()

# 베이스라인 생존규칙 (현재 확정 규칙)
BASE = dict(median_min=0.0, pf_min=0.55, gap_max=0.10, folds_min=3)


def per_stock_stats(cv):
    return cv.groupby("stock").agg(
        folds=("oos_cum_return", "size"),
        median=("oos_cum_return", "median"),
        pf=("oos_cum_return", lambda s: (s > 0).mean()),
        gap=("is_minus_oos", "mean"),
    )


def survivors(stats, median_min, pf_min, gap_max, folds_min):
    m = ((stats["median"] > median_min) & (stats["pf"] >= pf_min)
         & (stats["gap"] < gap_max) & (stats["folds"] >= folds_min))
    return set(stats.index[m])


def agg_edge(cv, sel):
    """선별 집합의 집계 OOS = 종목별 OOS중앙들의 중앙 (종목 동일가중; 멤버십 효과만)."""
    if not sel:
        return np.nan
    med = cv[cv["stock"].isin(sel)].groupby("stock")["oos_cum_return"].median()
    return float(med.median())


def main(csv=None):
    path = csv or CSV
    cv = pd.read_csv(path)
    need = {"stock", "oos_cum_return", "is_minus_oos"}
    missing = need - set(cv.columns)
    if missing:
        raise SystemExit(f"CSV에 필요한 열이 없습니다: {missing} (있는 열: {list(cv.columns)})")

    stats = per_stock_stats(cv)
    base_sel = survivors(stats, **BASE)

    print("=" * 78)
    print(f"입력: {path}  ·  종목 {len(stats)}개  ·  폴드 {len(cv)}행")
    print("베이스라인 규칙: median>0, pf>=0.55, gap<0.10, folds>=3")
    print(f"베이스라인 선별: {len(base_sel)}종목  →  {sorted(base_sel)}")
    print(f"베이스라인 집계 OOS중앙: {agg_edge(cv, base_sel):.3f}")
    print("=" * 78)

    # ── [1] 종목별 선별 마진: near-miss / knife-edge 를 한 눈에 ──
    print("\n[1] 종목별 선별 마진 — 각 기준 경계로부터의 거리")
    print("    (경계에 바짝 붙은 기준이 곧 그 선별의 취약점)")
    print(f"    {'종목':<12}{'folds':>6}{'median':>9}{'pf':>7}{'gap':>8}   판정  비고")
    TIGHT = dict(median=0.02, pf=0.06, gap=0.02, folds=1)  # '경계 근접' 폭
    for s, r in stats.sort_values("median", ascending=False).iterrows():
        fails, edges = [], []
        if not (r["median"] > BASE["median_min"]):
            fails.append(f"median {r['median']:+.3f}")
        elif r["median"] - BASE["median_min"] <= TIGHT["median"]:
            edges.append("median")
        if not (r["pf"] >= BASE["pf_min"]):
            fails.append(f"pf {r['pf']:.2f}")
        elif r["pf"] - BASE["pf_min"] <= TIGHT["pf"]:
            edges.append("pf")
        if not (r["gap"] < BASE["gap_max"]):
            fails.append(f"gap {r['gap']:.3f}")
        elif BASE["gap_max"] - r["gap"] <= TIGHT["gap"]:
            edges.append("gap")
        if not (r["folds"] >= BASE["folds_min"]):
            fails.append(f"folds {int(r['folds'])}")
        elif r["folds"] - BASE["folds_min"] <= TIGHT["folds"]:
            edges.append("folds")
        verdict = "PASS" if not fails else "FAIL"
        if fails:
            note = ("근소미달: " if len(fails) == 1 else "탈락: ") + ", ".join(fails)
        elif edges:
            note = "경계근접(취약): " + ", ".join(edges)
        else:
            note = "여유 통과(견고)"
        print(f"    {s:<12}{int(r['folds']):>6}{r['median']:>9.3f}{r['pf']:>7.2f}{r['gap']:>8.3f}   {verdict:<5} {note}")

    # ── [2] 일변량 민감도 ──
    print("\n[2] 일변량 민감도 (한 번에 한 임계값만, 나머지는 베이스라인)")
    grids = {
        "gap_max":    [0.06, 0.08, 0.10, 0.12, 0.14],
        "pf_min":     [0.45, 0.50, 0.55, 0.60, 0.65],
        "median_min": [-0.02, 0.0, 0.02, 0.05],
        "folds_min":  [2, 3, 4, 5],
    }
    for key, vals in grids.items():
        print(f"  [{key}]")
        for v in vals:
            kw = dict(BASE); kw[key] = v
            sel = survivors(stats, **kw)
            keep = len(sel & base_sel)
            star = "   <- 베이스라인" if v == BASE[key] else ""
            print(f"     {key}={v:<6} -> 선별 {len(sel):2d} · 코어유지 {keep}/{len(base_sel)} · 집계OOS {agg_edge(cv, sel):.3f}{star}")

    # ── [3] 다변량 동시 섭동 ──
    print("\n[3] 다변량 동시 섭동 — 합리적 범위 격자 전체에서의 안정성")
    combos = list(itertools.product(
        [0.08, 0.10, 0.12], [0.50, 0.55, 0.60], [0.0, 0.02], [3, 4]))
    R = pd.DataFrame([
        dict(n=len(sel), keep=len(sel & base_sel), edge=agg_edge(cv, sel))
        for sel in (survivors(stats, median_min=mm, pf_min=pf, gap_max=gm, folds_min=fm)
                    for gm, pf, mm, fm in combos)
    ])
    valid = R["edge"].notna()
    print(f"  격자 {len(R)}개 조합  ·  빈 선별 조합 {int((~valid).sum())}개")
    print(f"    선별 종목수    범위 {R['n'].min()}~{R['n'].max()}  (중앙 {int(R['n'].median())})")
    print(f"    코어 유지수    범위 {R['keep'].min()}~{R['keep'].max()} / {len(base_sel)}")
    if valid.any():
        ev = R.loc[valid, "edge"]
        print(f"    집계 OOS중앙   범위 {ev.min():.3f}~{ev.max():.3f}  (중앙 {ev.median():.3f})")
        print(f"    집계 OOS 양수  {(ev > 0).mean()*100:.0f}% of (비어있지 않은) 조합")

    # ── [4] 종목별 선택 빈도 ──
    print("\n[4] 종목별 선택 빈도 (격자 전체) — 높을수록 임계값에 안 휘둘림")
    freq = {}
    for gm, pf, mm, fm in combos:
        for s in survivors(stats, median_min=mm, pf_min=pf, gap_max=gm, folds_min=fm):
            freq[s] = freq.get(s, 0) + 1
    for s, c in sorted(freq.items(), key=lambda x: -x[1]):
        tag = " [코어]" if s in base_sel else ""
        print(f"    {s:<12}{c / len(combos) * 100:5.0f}%{tag}")

    # ── 판정 가이드 ──
    print("\n[판정 가이드]")
    print("  · 집계 OOS중앙이 모든 조합에서 양수 + 범위가 좁다 -> 임계값에 안 휘둘림(강건).")
    print("  · 코어 종목이 격자 전반에서 높은 빈도로 뽑힌다 -> 멤버십 안정.")
    print("  · 집계 OOS가 조합마다 출렁이거나 코어가 자주 탈락 -> 임계값 의존(취약).")
    print("  · 임계값을 느슨하게 하면 약한 종목이 더해져 집계 OOS가 자연히 낮아진다 —")
    print("    이건 '불안정'이 아니라 당연한 현상. 봐야 할 건 '양수 유지'와 '코어 유지'다.")
    print("  ※ 금지: 이 표에서 집계 OOS가 가장 높은 임계값을 골라 채택하지 말 것.")
    print("    그건 CV에 임계값을 맞추는 메타 과적합(실험 8과 동형)이다.")


if __name__ == "__main__":
    main()
