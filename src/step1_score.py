# =====================================================================
# step1_score.py — 종목별 뉴스 감성 점수화 (조각조각 실행 · 끊겨도 보존)
# =====================================================================
"""
무엇을 하나
  종목 '하나씩' 뉴스를 감성 점수화하고, 그 종목의 일자별 감성 피처를 CSV로 저장합니다.
  - 종목 단위로 저장하므로, 중간에 멈춰도 '이미 끝난 종목'은 사라지지 않습니다.
  - 종목 안에서도 캐시(news_id 기준)가 있어, 끊긴 종목을 다시 돌리면 한 만큼 건너뜁니다.

사용법 (VS Code 터미널)
  # (A) 전체 종목을 순서대로 — 한 종목 끝날 때마다 저장
  python step1_score.py

  # (B) 특정 종목만 (쪼개서 실행하고 싶을 때 권장)
  python step1_score.py 현대차
  python step1_score.py 기아
  ...

  ※ 끊겼으면 그 종목 명령만 다시 실행하면 이어서 진행됩니다.
"""

import sys
import os
import pandas as pd

import config as C
import fuant_sentiment as snt
import fuant_news_pipeline as npl


def score_one_stock(stock: str, scorer):
    folder = C.NEWS_FOLDERS.get(stock)
    if not folder or not os.path.isdir(folder):
        print(f"[{stock}] 폴더 없음: {folder} → 건너뜀")
        return False

    print("\n" + "=" * 70)
    print(f"[{stock}] 점수화 시작")
    print("=" * 70)

    # 1) 이 종목 폴더의 모든 파일 로드 + 중복 제거
    raw = npl.load_bigkinds_multi({stock: folder}, tag_stock=True)

    # 2) 레거시·경제 필터
    leg = npl.filter_legacy(raw, economy_only=C.ECONOMY_ONLY)
    print(f"[{stock}] 필터 후 {len(leg):,}건")

    # 3) 종목 매핑 (출처 종목 우선)
    mapped = npl.map_stocks(leg, [stock], prefer_src=True)
    if mapped.empty:
        print(f"[{stock}] 매칭 0건 → 건너뜀")
        return False
    print(f"[{stock}] 매핑 {len(mapped):,}건 → 감성 점수화(캐시 사용)")

    # 4) 감성 점수화 (종목별 캐시 파일 — 끊겨도 이어서)
    cache_path = os.path.join(C.CACHE_DIR, f"{stock}_senti_cache.csv")
    scored = npl.score_sentiment(mapped, scorer=scorer, cache_path=cache_path,
                                 body_chars=C.BODY_CHARS)

    # 5) 일자별 감성 피처 집계 → 종목 CSV 저장
    feat = npl.aggregate_daily(scored, [stock], ema_span=C.EMA_SPAN)
    out_csv = os.path.join(C.FEATURE_DIR, f"{stock}_news_feature.csv")
    feat.to_csv(out_csv, encoding="utf-8-sig")
    print(f"[{stock}] ✓ 저장: {out_csv}  ({len(feat)}거래일)")
    return True


def main():
    args = sys.argv[1:]
    stocks = args if args else C.CORE_STOCKS
    bad = [s for s in stocks if s not in C.CORE_STOCKS]
    if bad:
        print(f"알 수 없는 종목: {bad}\n사용 가능: {C.CORE_STOCKS}")
        return

    print(f"점수화 대상 종목: {stocks}")
    print("모델 로딩 중... (최초 1회 다운로드 ~400MB)")
    scorer = snt.KRFinBertScorer(batch_size=C.BATCH_SIZE)
    # 라벨 매핑 정상 확인
    snt.self_test(scorer, verbose=False)

    done, fail = [], []
    for s in stocks:
        try:
            ok = score_one_stock(s, scorer)
            (done if ok else fail).append(s)
        except KeyboardInterrupt:
            print(f"\n[중단] 사용자 중지 — '{s}'는 캐시에 일부 저장됨. 다시 실행하면 이어서 진행됩니다.")
            break
        except Exception as e:
            print(f"[{s}] 오류: {e}")
            fail.append(s)

    print("\n" + "=" * 70)
    print(f"완료 종목: {done}")
    if fail:
        print(f"미완/실패 종목: {fail}  → 해당 종목만 다시 실행하세요 (예: python step1_score.py {fail[0]})")
    print("다음 단계: python step2_merge.py")


if __name__ == "__main__":
    main()
