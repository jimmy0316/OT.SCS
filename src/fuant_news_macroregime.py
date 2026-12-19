# =====================================================================
# FUANT-NLP 향후활용 ⑤ — 시장 평균 '감성 레짐' 지표 검증 (매크로 오버레이 입력)
# =====================================================================
"""
질문
  "개별 종목 감성은 직접 신호로 4번 기각됐다(①②③+A/B). 그러나 전 종목 감성을 평균 낸
   '시장 전체 뉴스 심리'(뉴스 기반 공포탐욕 프록시)는 — 레짐 차원에서 — forward 시장수익을
   가르는가? 즉 '극단 공포 → 이후 반등(역발상)', '극단 탐욕 → 이후 부진'인가?"

왜 ①②③과 다른가 (혼동 금지)
  ①②③은 '개별 종목, 매수/방어 신호'를 시험했고 전부 기각. ⑤는 차원이 다르다:
    - 집계(cross-section 평균) — 개별 노이즈가 상쇄되고 시장 공통 심리만 남는다.
    - 레짐(체제) — 매수 타이밍이 아니라 시장 국면 프록시. 역발상 가설(투자심리 문헌 근거).
  이 지표의 1차 가치는 단독 알파가 아니라, 매크로 오버레이(FRED T10Y2Y·UMCSENT 등)의
  '뉴스 심리' 레짐 입력으로 쓰는 것. 단독 검증으로 먼저 신호 유무를 확인한다.

가설 (반증 가능)
  H: 극단 공포 레짐의 forward k일 시장수익 > 극단 탐욕 레짐 (역발상).
  귀무: 레짐 간 forward 시장수익 차이가 유의하지 않다 → 뉴스 심리는 레짐 알파가 없음
        (단, 다른 매크로 지표와 함께 기술 입력으로는 보존 가능).

설계 (누수 차단)
  - 시장 감성지수 = 코어 종목 '{종목}__news_senti'(과거방향 EMA)의 일별 횡단면 평균.
  - 레짐 = 추세 z-점수: z[T] = (지수[T] - roll_mean_{win}[T-1]) / roll_std_{win}[T-1].
    roll 통계에 shift(1) → 당일 제외(point-in-time). 공포 z<=-zthr, 탐욕 z>=+zthr.
  - forward 시장수익 = 코어 종목 forward k일 수익률의 동일가중 평균(결과변수, 미래 사용 무방).
  - 지수·레짐 산출에 미래 정보 없음. 임계(z, percentile)도 홀드아웃에 맞춰 최적화하지 않음.

판정
  - 공포 forward 수익이 탐욕보다 유의하게 높고(역발상) 크기가 의미있으면 → 레짐 신호 있음
    (매크로 오버레이의 1급 입력 후보).
  - 차이 없음/역방향 → 단독 레짐 알파 없음(귀무). FRED 지표와 함께 보조 기술입력으로만 검토.

실행 (Colab/로컬; ①~③과 같은 news_senti_features.csv 사용)
  import fuant_news_macroregime as mr
  mr.run_macroregime(precomputed_features="news_senti_features.csv",
                     fwd=5, zwin=252, zthr=1.0)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf

CORE_V2 = ["현대차", "기아", "KB금융", "삼성생명", "현대모비스", "이오테크닉스"]


def _pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"


def _senti_panel(feature_csv, stocks):
    """코어 종목 '{종목}__news_senti'(EMA) 패널 로드 → 횡단면 평균용."""
    feat = pd.read_csv(feature_csv, index_col=0, parse_dates=True)
    cols = {s: f"{s}__news_senti" for s in stocks if f"{s}__news_senti" in feat.columns}
    if not cols:
        return None
    panel = pd.DataFrame({s: feat[c] for s, c in cols.items()})
    return panel


def _forward_market_return(stocks, period, fwd):
    """코어 종목 forward k일 수익률의 동일가중 평균(시장 프록시). index=거래일."""
    cfg = f.config[period]
    rets = {}
    for s in stocks:
        full = wf._load_full_history(f.ticker_map[s], cfg["interval"])
        if full is None or len(full) < 100:
            continue
        px = full["Close"].astype(float)
        # forward k일 누적수익: (P[T+fwd]/P[T]) - 1  (결과변수)
        fwd_ret = (px.shift(-fwd) / px) - 1.0
        rets[s] = fwd_ret
    if not rets:
        return None
    R = pd.DataFrame(rets)
    return R.mean(axis=1)   # 동일가중 시장 forward 수익


def run_macroregime(precomputed_features, stocks=None, period="1일",
                    fwd=5, zwin=252, zthr=1.0,
                    out_prefix="fuant_macroregime", plot=True):
    stocks = stocks or CORE_V2
    panel = _senti_panel(precomputed_features, stocks)
    if panel is None:
        print("[중단] '__news_senti' 컬럼이 없습니다."); return None

    # 1) 시장 감성지수 = 횡단면 평균(EMA들의 평균; 과거방향만 → 누수 없음)
    senti_idx = panel.mean(axis=1).dropna()
    senti_idx = senti_idx.sort_index()

    # 2) 추세 z-점수(point-in-time): roll 통계 shift(1)로 당일 제외
    rm = senti_idx.rolling(zwin, min_periods=max(40, zwin // 4)).mean().shift(1)
    rs = senti_idx.rolling(zwin, min_periods=max(40, zwin // 4)).std().shift(1)
    z = (senti_idx - rm) / rs
    regime = pd.Series(np.where(z <= -zthr, "공포",
                       np.where(z >= zthr, "탐욕", "중립")), index=senti_idx.index)

    # 3) forward 시장수익(결과변수)
    fwd_mkt = _forward_market_return(stocks, period, fwd)
    if fwd_mkt is None:
        print("[중단] 가격 데이터 로드 실패."); return None

    d = pd.DataFrame({"z": z, "regime": regime, "fwd": fwd_mkt}).dropna()
    if d.empty:
        print("[중단] 정렬 후 데이터 없음."); return None

    print("=" * 100)
    print(f"향후활용 ⑤ 시장 감성 레짐 — 극단 레짐별 forward {fwd}일 시장수익 (z창 {zwin}, |z|≥{zthr})")
    print("=" * 100)
    rep = []
    for r in ["공포", "중립", "탐욕"]:
        sub = d.loc[d["regime"] == r, "fwd"]
        rep.append({"레짐": r, "일수": int(len(sub)),
                    "fwd평균": float(sub.mean()) if len(sub) else np.nan,
                    "fwd중앙": float(sub.median()) if len(sub) else np.nan,
                    "승률": float((sub > 0).mean()) if len(sub) else np.nan})
    rd = pd.DataFrame(rep)
    show = rd.copy()
    for c in ["fwd평균", "fwd중앙", "승률"]:
        show[c] = show[c].map(_pct)
    print(show.to_string(index=False))
    print("-" * 100)

    fear = d.loc[d["regime"] == "공포", "fwd"]
    greed = d.loc[d["regime"] == "탐욕", "fwd"]
    spread = (fear.mean() - greed.mean()) if (len(fear) and len(greed)) else np.nan
    pval = np.nan
    if len(fear) >= 10 and len(greed) >= 10:
        try:
            from scipy.stats import mannwhitneyu
            pval = float(mannwhitneyu(fear, greed, alternative="greater").pvalue)  # 공포>탐욕(역발상)
        except Exception:
            pass
    print(f"역발상 스프레드(공포 - 탐욕 forward 평균): {_pct(spread)} · p(공포>탐욕)={pval:.3f}"
          if not np.isnan(pval) else f"역발상 스프레드(공포 - 탐욕): {_pct(spread)} (표본 부족으로 검정 생략)")
    print("-" * 100)
    # 판정
    if not np.isnan(spread) and spread >= 0.01 and (np.isnan(pval) or pval < 0.05):
        print("✅ ⑤ 레짐 신호 있음 — 극단 공포 이후 forward 시장수익이 탐욕보다 유의하게 높음(역발상). "
              "매크로 오버레이의 '뉴스 심리' 입력 후보.")
    elif not np.isnan(spread) and spread >= 0.005:
        print("△ ⑤ 약한 역발상 경향 — 방향은 맞으나 크기/유의성 부족. "
              "단독 알파보다 FRED 지표와 결합한 보조 입력으로만.")
    else:
        print("✗ ⑤ 단독 레짐 알파 없음 — 뉴스 심리 극단이 forward 시장수익을 유의하게 가르지 못함. "
              "지수 자체는 기술입력으로 보존하되, 레짐 판단은 FRED 등 정통 매크로 지표로.")
    print("=" * 100)

    d.to_csv(f"{out_prefix}_daily.csv", encoding="utf-8-sig")
    rd.to_csv(f"{out_prefix}_byregime.csv", index=False, encoding="utf-8-sig")
    if plot:
        _plot(rd, senti_idx, z, zthr, f"{out_prefix}.png")
    return {"byregime": rd, "spread": spread, "pval": pval, "index": senti_idx, "z": z}


def _plot(rd, senti_idx, z, zthr, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4))
    fig.suptitle("향후활용 ⑤ 시장 감성 레짐 — 레짐별 forward 수익(좌) · 심리 z 시계열(우)",
                 fontsize=14, fontweight="bold")
    # 좌: 레짐별 forward 평균
    order = {"공포": 0, "중립": 1, "탐욕": 2}
    rd2 = rd.set_index("레짐").reindex(["공포", "중립", "탐욕"])
    colors = ["#2E7D32", "#6B7A8D", "#C62828"]
    a1.bar(range(3), rd2["fwd평균"] * 100, 0.55, color=colors)
    a1.axhline(0, color="black", lw=0.8)
    a1.set_xticks(range(3)); a1.set_xticklabels(["공포", "중립", "탐욕"])
    a1.set_ylabel("forward 시장수익 평균 %"); a1.set_title("① 극단 공포가 더 버는가(역발상)")
    a1.grid(axis="y", alpha=0.3)
    # 우: z 시계열 + 임계선
    a2.plot(z.index, z.values, color="#1f8a8c", lw=0.7)
    a2.axhline(zthr, color="#C62828", lw=1.0, ls="--", label=f"탐욕 +{zthr}")
    a2.axhline(-zthr, color="#2E7D32", lw=1.0, ls="--", label=f"공포 -{zthr}")
    a2.axhline(0, color="black", lw=0.6)
    a2.set_title("② 뉴스 심리 z-점수(추세 대비)"); a2.legend(); a2.grid(alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    print("run_macroregime(precomputed_features='news_senti_features.csv') 형태로 호출하세요.")
