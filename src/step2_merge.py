# =====================================================================
# step2_merge.py — 종목별 감성 피처 CSV들을 하나로 합치기
# =====================================================================
"""
무엇을 하나
  step1에서 만든 종목별 *_news_feature.csv 들을 날짜 기준으로 합쳐
  하나의 news_senti_features.csv 로 만듭니다. (모델 불필요·즉시)

사용법
  python step2_merge.py
"""

import os
import glob
import pandas as pd

import config as C


def main():
    files = sorted(glob.glob(os.path.join(C.FEATURE_DIR, "*_news_feature.csv")))
    if not files:
        print(f"[중단] {C.FEATURE_DIR} 에 피처 CSV가 없습니다. 먼저 step1_score.py를 실행하세요.")
        return

    print(f"합칠 파일 {len(files)}개:")
    merged = None
    for fp in files:
        stock = os.path.basename(fp).replace("_news_feature.csv", "")
        df = pd.read_csv(fp, index_col=0, parse_dates=True)
        print(f"  · {stock}: {len(df)}거래일, {df.shape[1]}컬럼")
        merged = df if merged is None else merged.join(df, how="outer")

    merged = merged.sort_index()
    merged.index.name = "trade_date"
    merged.to_csv(C.MERGED_FEATURE, encoding="utf-8-sig")
    print(f"\n✓ 합친 피처 저장: {C.MERGED_FEATURE}")
    print(f"  기간 {merged.index.min().date()} ~ {merged.index.max().date()} · {len(merged)}거래일 · {merged.shape[1]}컬럼")

    # 종목별 커버리지 요약
    print("\n종목별 뉴스 커버리지:")
    for s in C.CORE_STOCKS:
        col = f"{s}__news_senti"
        if col in merged.columns:
            cov = merged[col].notna().sum()
            print(f"  · {s}: {cov}/{len(merged)}일 ({cov/len(merged)*100:.0f}%)")
    print("\n다음 단계: python step3_ab.py")


if __name__ == "__main__":
    main()
