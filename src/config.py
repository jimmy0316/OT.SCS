# =====================================================================
# config.py — FUANT-NLP 로컬 실행 설정 (이 파일만 본인 환경에 맞게 수정)
# =====================================================================
"""
이 파일은 '설정'만 모아둔 곳입니다. 경로와 종목만 본인 PC에 맞게 바꾸면 됩니다.
실제 실행은 step1_score.py → step2_merge.py → step3_ab.py 순서로 합니다.
"""

import os

# ── 1) 코어 종목 ──────────────────────────────────────────────
CORE_STOCKS = ["현대차", "기아", "KB금융", "삼성생명", "현대모비스", "이오테크닉스"]

# ── 2) 종목별 뉴스 폴더 ───────────────────────────────────────
# 빅카인즈 zip을 푼 폴더 경로. 종목당 파일이 여러 개여도 폴더만 지정하면 자동으로 다 읽습니다.
# 예) newsdata/현대차/ 안에 현대차 엑셀들이 다 들어있게 정리.
NEWS_ROOT = "newsdata"   # 뉴스 폴더들의 상위 폴더
NEWS_FOLDERS = {s: os.path.join(NEWS_ROOT, s) for s in CORE_STOCKS}

# ── 3) 출력 폴더 ──────────────────────────────────────────────
OUT_DIR = "fuant_nlp_out"          # 모든 결과가 여기 저장됨
CACHE_DIR = os.path.join(OUT_DIR, "cache")     # 종목별 감성 캐시(끊겨도 보존)
FEATURE_DIR = os.path.join(OUT_DIR, "features")  # 종목별 일자 감성 피처 CSV
MERGED_FEATURE = os.path.join(OUT_DIR, "news_senti_features.csv")  # 합친 최종 피처
AB_PREFIX = os.path.join(OUT_DIR, "fuant_news_ab")  # A/B 결과 csv/png 접두사

# ── 4) 점수화 파라미터 ────────────────────────────────────────
ECONOMY_ONLY = True     # 경제 분류 기사만(스포츠/연예 자동 제외)
BODY_CHARS = 200        # 제목 + 본문 앞 N자로 감성 판단(빅카인즈 본문은 200자라 그대로)
EMA_SPAN = 3            # 감성 평활(빠른 신호; 2~5)
BATCH_SIZE = 32         # CPU 점수화 배치(크면 약간 빠름, 메모리 여유 없으면 16)

# ── 5) A/B 파라미터 ───────────────────────────────────────────
RECENT_YEARS = 3        # 최근 몇 년 구간에서 A/B 검증(뉴스 커버 구간)
MIN_TRAIN_YEARS = 5     # 워크포워드 최소 학습 연수

# 폴더 자동 생성
for _d in (OUT_DIR, CACHE_DIR, FEATURE_DIR):
    os.makedirs(_d, exist_ok=True)
