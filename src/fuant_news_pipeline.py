# =====================================================================
# FUANT-NLP 2단계 — 빅카인즈 뉴스 → 일자별 종목 감성 피처 (누수 차단)
# =====================================================================
"""
무엇을 하나
  빅카인즈에서 받은 뉴스 Excel을 입력으로:
    1) 레거시/경제 매체 필터 (찌라시 배제)
    2) 기사 → FUANT 종목 매핑 (종목명·키워드 매칭)
    3) fuant_sentiment(KR-FinBert)로 기사 감성 점수화
    4) ★ 누수 차단(point-in-time) 일자별 종목별 집계
    5) EMA 평활 → news_senti 피처 (FUANT에 병합 가능한 형태)

★ 누수 차단의 핵심 (이 프로젝트의 차별점)
  주식 백테스트에서 "그날 신호"에 그날 장 마감 이후 뉴스가 섞이면 look-ahead.
  빅카인즈 '뉴스 식별자'에 발행 시각(HHMMSS)이 들어있다(예: 01100101.20260617184605).
  → 장 마감(기본 15:30) '전'에 나온 뉴스만 거래일 T의 신호로,
    마감 후 뉴스는 다음 거래일 T+1로 배정. (보수적으로 미래 정보 차단)
  → 그래서 T일 종가/익일 시가 매매에 이 감성을 써도 누수가 없다.

데이터 입력 (빅카인즈 Excel 표준 컬럼)
  뉴스 식별자 / 일자 / 언론사 / 제목 / 통합 분류1~3 / 키워드 / 본문 / URL ...

실행 (Colab; fuant_sentiment.py 필요)
  import fuant_news_pipeline as np
  feat = np.build_news_features("NewsResult_20260317-20260617.xlsx",
                                stocks=["삼성전자","현대차","기아","SK","KB금융"])
  # feat: index=거래일, columns=종목별 news_senti (+ react/count)
  # FUANT 결합 시: 종목별로 이 시계열을 날짜 기준 merge → XGBoost 피처로 추가
"""

from __future__ import annotations
import os
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# ── 종목명 → 별칭/티커 (기사 매칭용; FUANT 유니버스 기준, 확장 가능) ──
# 'exclude'는 동일 접두 계열사 오매칭을 막는 부정 패턴(예: SK㈜ vs SK하이닉스).
STOCK_ALIASES = {
    "삼성전자": {"include": ["삼성전자", "삼전", "005930"], "exclude": ["삼성전기", "삼성SDI", "삼성바이오"]},
    "현대차": {"include": ["현대차", "현대자동차", "005380"], "exclude": ["현대모비스", "현대중공업", "현대건설", "현대글로비스", "현대제철"]},
    "기아": {"include": ["기아", "기아차", "000270"], "exclude": []},
    "SK": {"include": ["SK㈜", "SK 주식회사", "에스케이주식회사", "034730"],
           "exclude": ["하이닉스", "스퀘어", "텔레콤", "이노베이션", "스카이", "바이오", "케미칼",
                       "네트웍스", "가스", "디스커버리", "온", "씨앤씨", "아이이", "렌터카", "그룹"]},
    "삼성생명": {"include": ["삼성생명", "032830"], "exclude": []},
    "현대모비스": {"include": ["현대모비스", "모비스", "012330"], "exclude": []},
    "KB금융": {"include": ["KB금융", "케이비금융", "KB금융지주", "105560"], "exclude": []},
    "이오테크닉스": {"include": ["이오테크닉스", "039030"], "exclude": []},
    "셀트리온": {"include": ["셀트리온", "068270"], "exclude": ["셀트리온제약", "셀트리온헬스케어"]},
    "리노공업": {"include": ["리노공업", "058470"], "exclude": []},
}

# 레거시 경제·종합지 화이트리스트(빅카인즈 등록사 중 신뢰 매체). 비면 분류기반 필터만 적용.
LEGACY_PRESS = {
    "매일경제", "한국경제", "서울경제", "파이낸셜뉴스", "머니투데이", "헤럴드경제",
    "이데일리", "아시아경제", "아주경제", "조선일보", "중앙일보", "동아일보",
    "한겨레", "경향신문", "서울신문", "세계일보", "국민일보", "문화일보",
    "전자신문", "디지털타임스", "뉴스핌", "이투데이",
}

MARKET_CLOSE_HHMM = 1530     # 한국 장 마감 15:30 — 이 이후 뉴스는 익영업일로
SAFE_MODE = False            # True면 식별자 시각 신뢰하지 않고 '모든 뉴스를 익영업일'로(최대 보수)
EMA_SPAN = 3                  # 뉴스 감성 EMA 평활(빠른 신호; 2~5 권장)
KIND_COL_CANDIDATES = {
    "id": ["뉴스 식별자", "news_id", "id"],
    "date": ["일자", "date"],
    "press": ["언론사", "press", "media"],
    "title": ["제목", "title"],
    "cat": ["통합 분류1", "category", "분류"],
    "keyword": ["키워드", "keywords"],
    "body": ["본문", "content", "body"],
}


def _find_col(df, key):
    for c in KIND_COL_CANDIDATES[key]:
        if c in df.columns:
            return c
    return None


def _parse_dt(news_id, date_str):
    """뉴스식별자(매체코드.YYYYMMDDHHMMSS+seq)에서 발행 datetime 추출. 실패 시 일자 09:00."""
    m = re.search(r"\.(\d{8})(\d{6})", str(news_id))
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            pass
    d = re.sub(r"\D", "", str(date_str))[:8]
    try:
        return datetime.strptime(d, "%Y%m%d").replace(hour=9)
    except ValueError:
        return None


def _effective_trade_date(dt: datetime) -> pd.Timestamp:
    """발행 시각 → 영향 거래일. 장 마감 후/주말이면 다음 영업일로 이월(누수 차단).
    SAFE_MODE=True면 시각을 신뢰하지 않고 무조건 익영업일로(식별자 시각이 수집시각일 가능성 대비)."""
    hhmm = dt.hour * 100 + dt.minute
    day = dt.date()
    if SAFE_MODE or hhmm >= MARKET_CLOSE_HHMM:
        day = day + timedelta(days=1)
    ts = pd.Timestamp(day)
    # 주말 → 다음 월요일
    while ts.weekday() >= 5:
        ts += pd.Timedelta(days=1)
    return ts.normalize()


def load_bigkinds(path: str) -> pd.DataFrame:
    """빅카인즈 Excel/CSV 로드 → 표준 컬럼 정규화 + 발행 datetime + 거래일 배정."""
    import warnings
    if path.endswith((".xlsx", ".xls")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            df = pd.read_excel(path, sheet_name=0)
    else:
        df = pd.read_csv(path)
    cols = {k: _find_col(df, k) for k in KIND_COL_CANDIDATES}
    missing = [k for k in ("id", "date", "title") if cols[k] is None]
    if missing:
        raise KeyError(f"필수 컬럼 누락: {missing} · 보유 {list(df.columns)[:20]}")
    out = pd.DataFrame({
        "news_id": df[cols["id"]].astype(str),
        "date_raw": df[cols["date"]].astype(str),
        "press": df[cols["press"]].astype(str) if cols["press"] else "",
        "title": df[cols["title"]].fillna("").astype(str),
        "cat1": df[cols["cat"]].astype(str) if cols["cat"] else "",
        "keyword": df[cols["keyword"]].fillna("").astype(str) if cols["keyword"] else "",
        "body": df[cols["body"]].fillna("").astype(str) if cols["body"] else "",
    })
    out["pub_dt"] = [_parse_dt(i, d) for i, d in zip(out["news_id"], out["date_raw"])]
    out = out[out["pub_dt"].notna()].copy()
    out["trade_date"] = out["pub_dt"].map(_effective_trade_date)
    return out


def load_bigkinds_multi(paths, tag_stock: bool = False) -> pd.DataFrame:
    """
    여러 빅카인즈 파일을 읽어 합치고 뉴스 식별자 기준 중복 제거.
    paths:
      - 폴더 경로(str): 안의 모든 .xlsx/.csv 로드
      - 파일 경로 리스트
      - dict {종목명: 경로 or [경로들]}: 파일을 해당 종목으로 태깅(정밀 매핑용)
    tag_stock=True거나 dict 입력이면, 파일 출처 종목을 'src_stock' 컬럼에 기록.
    """
    import glob as _glob
    frames = []
    if isinstance(paths, dict):
        for stock, p in paths.items():
            plist = p if isinstance(p, (list, tuple)) else [p]
            expanded = []
            for fp in plist:
                if os.path.isdir(fp):
                    expanded += sorted(
                        _glob.glob(f"{fp.rstrip('/').rstrip(os.sep)}/*.xlsx") +
                        _glob.glob(f"{fp.rstrip('/').rstrip(os.sep)}/*.csv")
                    )
                else:
                    expanded.append(fp)
            for fp in expanded:
                d = load_bigkinds(fp)
                d["src_stock"] = stock
                frames.append(d)
    else:
        if isinstance(paths, str):
            files = sorted(_glob.glob(f"{paths.rstrip('/')}/*.xlsx") + _glob.glob(f"{paths.rstrip('/')}/*.csv"))
        else:
            files = list(paths)
        for fp in files:
            d = load_bigkinds(fp)
            if tag_stock:
                # 파일명 앞부분을 종목명으로 추정(예: '현대차 NewsResult...xlsx')
                base = os.path.basename(fp)
                d["src_stock"] = base.split(" ")[0].split("_")[0].replace(".xlsx", "").replace(".csv", "")
            frames.append(d)
    if not frames:
        raise FileNotFoundError(f"로드할 파일이 없습니다: {paths}")
    df = pd.concat(frames, ignore_index=True)
    before = len(df)
    df = df.drop_duplicates(subset=["news_id"]).reset_index(drop=True)
    print(f"[다중로드] {len(frames)}개 파일 · {before}건 → 중복제거 {len(df)}건")
    return df


EXCLUDE_CATS = ["스포츠", "연예", "문화"]   # 야구팀(기아 타이거즈)·농구팀(KB스타즈) 등 오염 제거


def filter_legacy(df: pd.DataFrame, economy_only: bool = True,
                  use_whitelist: bool = True, drop_sports: bool = True) -> pd.DataFrame:
    """레거시 매체 + (옵션)경제 분류만. 찌라시·연예·스포츠 배제."""
    d = df
    if use_whitelist and LEGACY_PRESS:
        d = d[d["press"].isin(LEGACY_PRESS)]
        # 화이트리스트가 너무 빡세게 걸러 0건이면 해제(데이터 보호)
        if len(d) < max(20, 0.05 * len(df)):
            d = df
    if drop_sports:
        # 통합분류1에 스포츠/연예 등이 있으면 제외 (기아 타이거즈, KB 스타즈 오염 차단)
        cat_bad = d["cat1"].str.contains("|".join(EXCLUDE_CATS), na=False)
        d = d[~cat_bad]
    if economy_only:
        d = d[d["cat1"].str.contains("경제", na=False)]
    return d.copy()


def map_stocks(df: pd.DataFrame, stocks: list, fields=("title", "keyword", "body"),
               prefer_src: bool = False) -> pd.DataFrame:
    """기사 → 종목 매핑. include 패턴 매칭 & exclude 패턴 미매칭이어야 채택.
    한 기사가 여러 종목 언급 시 행 복제(종목별 1행).
    prefer_src=True & 'src_stock' 컬럼 존재 시: 파일 출처 종목을 우선 매핑하되,
      본문에 다른 코어 종목이 패턴 매칭되면 그 종목에도 추가 매핑(공동 언급 허용)."""
    def _alias(s):
        a = STOCK_ALIASES.get(s, {"include": [s], "exclude": []})
        if isinstance(a, list):  # 구버전 호환
            a = {"include": a, "exclude": []}
        return a

    inc_pats, exc_pats = {}, {}
    for s in stocks:
        a = _alias(s)
        def _mk(words):
            parts = []
            for w in words:
                if re.fullmatch(r"[A-Za-z0-9㈜]+", w):
                    parts.append(rf"(?<![A-Za-z0-9]){re.escape(w)}(?![A-Za-z0-9])")
                else:
                    parts.append(re.escape(w))
            return re.compile("|".join(parts)) if parts else None
        inc_pats[s] = _mk(a["include"])
        exc_pats[s] = _mk(a["exclude"]) if a["exclude"] else None

    has_src = prefer_src and "src_stock" in df.columns
    rows = []
    for _, r in df.iterrows():
        text = " ".join(str(r[f]) for f in fields if f in r)
        matched = set()
        for s in stocks:
            ip = inc_pats[s]
            if ip is None or not ip.search(text):
                continue
            ep = exc_pats[s]
            if ep is not None and ep.search(text):
                ticker = next((w for w in _alias(s)["include"] if re.fullmatch(r"\d{6}", w)), None)
                if not (ticker and ticker in text):
                    continue
            matched.add(s)
        # 출처 종목 우선: 파일이 특정 종목 검색 결과면 그 종목은 무조건 포함
        if has_src:
            src = r.get("src_stock")
            if src in stocks:
                matched.add(src)
        for s in matched:
            rows.append({**r.to_dict(), "stock": s})
    if not rows:
        return pd.DataFrame(columns=list(df.columns) + ["stock"])
    return pd.DataFrame(rows)


def score_sentiment(df: pd.DataFrame, scorer=None, text_field: str = "title_body",
                    cache_path: str = None, body_chars: int = 200) -> pd.DataFrame:
    """fuant_sentiment로 기사 감성 점수. 제목+본문앞부분 결합해 맥락 확보.
    cache_path 지정 시 news_id 기준 디스크 캐시(끊겨도 이어서·재실행 즉시)."""
    import fuant_sentiment as snt
    if scorer is None:
        scorer = snt.KRFinBertScorer()
    d = df.copy().reset_index(drop=True)
    if text_field == "title_body":
        d["_txt"] = (d["title"].fillna("") + ". " + d["body"].fillna("").str.slice(0, body_chars)).str.strip(". ")
    else:
        d["_txt"] = d["title"].fillna("")
    if cache_path:
        scored = scorer.score_with_cache(d["news_id"].tolist(), d["_txt"].tolist(), cache_path=cache_path)
    else:
        scored = scorer.score_many(d["_txt"].tolist())
    d["senti_score"] = scored["senti_score"].values
    d["senti_react"] = scored["senti_react"].values
    d["senti_label"] = scored["senti_label"].values
    return d.drop(columns=["_txt"])


def aggregate_daily(df: pd.DataFrame, stocks: list, ema_span: int = EMA_SPAN) -> pd.DataFrame:
    """일자별 종목별 감성 집계 + EMA. 반응강도 가중평균으로 노이즈 기사 영향 축소."""
    if df.empty:
        return pd.DataFrame()
    # 반응강도 가중 평균(react가 큰 = 확신 있는 기사에 가중)
    df = df.copy()
    df["w"] = df["senti_react"].clip(lower=0.01)
    df["sw"] = df["senti_score"] * df["w"]
    g = df.groupby(["trade_date", "stock"]).agg(
        senti_sum=("sw", "sum"), w_sum=("w", "sum"), n=("senti_score", "size"),
        react_mean=("senti_react", "mean")).reset_index()
    g["news_senti"] = g["senti_sum"] / g["w_sum"]

    # 종목별로 거래일 연속축에 reindex + EMA(과거방향만; 누수 없음)
    out = {}
    all_days = pd.bdate_range(df["trade_date"].min(), df["trade_date"].max())
    for s in stocks:
        sub = g[g["stock"] == s].set_index("trade_date").reindex(all_days)
        raw = sub["news_senti"]
        ema = raw.ewm(span=ema_span, adjust=False, ignore_na=True).mean()
        out[f"{s}__news_senti"] = ema
        out[f"{s}__news_senti_raw"] = raw
        out[f"{s}__news_react"] = sub["react_mean"]
        out[f"{s}__news_count"] = sub["n"].fillna(0)
    res = pd.DataFrame(out, index=all_days)
    res.index.name = "trade_date"
    return res


def build_news_features(path: str, stocks: list, scorer=None,
                        economy_only: bool = True, ema_span: int = EMA_SPAN,
                        cache_path: str = None, verbose: bool = True) -> pd.DataFrame:
    """엔드투엔드(단일 파일): 빅카인즈 Excel → 일자별 종목별 news_senti 피처."""
    raw = load_bigkinds(path)
    return _features_from_raw(raw, stocks, scorer, economy_only, ema_span, verbose, cache_path=cache_path)


def build_news_features_multi(paths, stocks: list, scorer=None,
                              economy_only: bool = True, ema_span: int = EMA_SPAN,
                              use_src_stock: bool = True, cache_path: str = None,
                              verbose: bool = True) -> pd.DataFrame:
    """
    엔드투엔드(다중 파일): 폴더/리스트/딕셔너리의 종목별 빅카인즈 파일 → news_senti 피처.

    paths 예시:
      "newsdata/"                                    # 폴더 안 모든 파일(파일명으로 종목 추정)
      {"현대차":"현대차.xlsx", "기아":["기아_24.xlsx","기아_25.xlsx"]}   # 종목별 명시

    use_src_stock=True: 파일이 특정 종목으로 태깅돼 있으면, 그 파일의 기사는 해당 종목에만
      매핑(교차 오염 방지). 예: '기아.xlsx'의 기사는 현대차로 매핑되지 않음.
      단 본문에 다른 코어 종목이 분명히 언급되면 그 종목에도 매핑(공동 언급 허용).
    """
    is_tagged = isinstance(paths, dict)
    raw = load_bigkinds_multi(paths, tag_stock=True)
    if use_src_stock and "src_stock" in raw.columns:
        # 파일 태깅이 있으면, 매핑을 '해당 종목 우선'으로 좁혀 오염↓ (map_stocks가 src_stock 활용)
        return _features_from_raw(raw, stocks, scorer, economy_only, ema_span, verbose,
                                  prefer_src=True, cache_path=cache_path)
    return _features_from_raw(raw, stocks, scorer, economy_only, ema_span, verbose,
                              cache_path=cache_path)


def _features_from_raw(raw, stocks, scorer, economy_only, ema_span, verbose, prefer_src=False, cache_path=None):
    if verbose:
        print(f"[로드] {len(raw)}건 · 기간 {raw['trade_date'].min().date()}~{raw['trade_date'].max().date()}")
    leg = filter_legacy(raw, economy_only=economy_only)
    if verbose:
        print(f"[필터] 레거시·{'경제' if economy_only else '전체'}·스포츠제외 → {len(leg)}건")
    mapped = map_stocks(leg, stocks, prefer_src=prefer_src)
    if verbose:
        hit = mapped["stock"].value_counts().to_dict() if not mapped.empty else {}
        print(f"[종목매핑] {len(mapped)}건 매칭 · 종목별 {hit}")
    if mapped.empty:
        print("[중단] 매칭된 기사가 없습니다. 종목 별칭(STOCK_ALIASES)·기간을 확인하세요.")
        return pd.DataFrame()
    scored = score_sentiment(mapped, scorer=scorer, cache_path=cache_path)
    if verbose:
        pos = int((scored["senti_label"] == "positive").sum())
        neg = int((scored["senti_label"] == "negative").sum())
        print(f"[감성] 긍정 {pos} / 부정 {neg} / 중립 {len(scored)-pos-neg} · "
              f"평균 score {scored['senti_score'].mean():+.3f}")
    feat = aggregate_daily(scored, stocks, ema_span=ema_span)
    if verbose:
        nonzero = {s: int(feat[f"{s}__news_count"].sum()) for s in stocks if f"{s}__news_count" in feat}
        print(f"[집계] {len(feat)}거래일 · 종목별 기사수 {nonzero}")
        print(f"       누수 차단: 장마감({MARKET_CLOSE_HHMM//100}:{MARKET_CLOSE_HHMM%100:02d}) 후·주말 뉴스는 익영업일 배정"
              f"{' · SAFE_MODE' if SAFE_MODE else ''}")
    return feat


def merge_into_fuant(price_df: pd.DataFrame, news_feat: pd.DataFrame, stock: str) -> pd.DataFrame:
    """
    FUANT 종목 가격 프레임(index=거래일)에 해당 종목 news_senti를 left-merge.
    뉴스 없는 날은 0(=중립)으로 채움. → XGBoost 피처로 바로 사용.
    """
    col = f"{stock}__news_senti"
    if col not in news_feat.columns:
        price_df["News_Senti"] = 0.0
        return price_df
    s = news_feat[col].reindex(price_df.index).fillna(0.0)
    price_df = price_df.copy()
    price_df["News_Senti"] = s.values
    price_df["News_Senti_React"] = news_feat[f"{stock}__news_react"].reindex(price_df.index).fillna(0.0).values
    return price_df


if __name__ == "__main__":
    import sys
    p = sys.argv[1] if len(sys.argv) > 1 else "NewsResult.xlsx"
    f = build_news_features(p, stocks=list(STOCK_ALIASES.keys()))
    print(f.tail(10))
