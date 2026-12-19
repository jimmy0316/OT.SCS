# =====================================================================
# step3_ab.py — 뉴스 감성 A/B 백테스트 (기술지표 only vs +뉴스 감성)
# =====================================================================
"""
무엇을 하나
  step2가 만든 감성 피처(news_senti_features.csv)를 FUANT에 결합해,
  "기술지표 only" vs "+뉴스 감성"을 워크포워드로 비교하고 판정합니다.
  - 감성은 이미 계산돼 있으므로 여기서는 재점수화 안 함(빠름).
  - 가격은 yfinance로 받습니다(인터넷 필요).

사용법
  python step3_ab.py
"""

import config as C
import fuant_news_ab as ab


def main():
    print("FUANT 뉴스 감성 A/B 시작")
    print(f"감성 피처: {C.MERGED_FEATURE}")
    print(f"검증: 최근 {C.RECENT_YEARS}년 · 종목 {C.CORE_STOCKS}\n")

    res = ab.run_news_ab(
        stocks=C.CORE_STOCKS,
        precomputed_features=C.MERGED_FEATURE,   # ← step2 결과 사용(재점수화 없음)
        recent_years=C.RECENT_YEARS,
        min_train_years=C.MIN_TRAIN_YEARS,
        out_prefix=C.AB_PREFIX,
        plot=True,
    )
    if res:
        print(f"\n결과 파일: {C.AB_PREFIX}.png / {C.AB_PREFIX}_tech.csv / {C.AB_PREFIX}_news.csv")


if __name__ == "__main__":
    main()
