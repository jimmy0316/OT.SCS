# =====================================================================
# FUANT-NLP — 1단계: KR-FinBERT 한국어 금융 감성 스코어러
# =====================================================================
"""
무엇을 하나
  한국어 금융 텍스트(증권사 리포트 제목/요약, 뉴스 헤드라인)를 KR-FinBERT-SC로
  감성 분류(긍정/부정/중립)하고, 매매 신호 피처로 쓸 수 있는 '부호형 감성 점수'를 산출.

  점수 정의 (velog 등 표준 관행 따름):
    label  = argmax(positive, negative, neutral)
    score  = P(positive) - P(negative)        ∈ [-1, +1]   (피처용 연속값)
    react  = max(P(positive), P(negative))    ∈ [0, 1]     (반응 강도; 중립일수록 0에 가까움)

왜 KR-FinBert-SC인가
  - 금융 도메인 특화: 72개 매체 경제뉴스 + 16개 증권사 애널리스트 리포트로 학습.
  - Auto-RA가 수집하는 '증권사 리포트'와 동일 도메인이라 분포가 맞음.
  - 일반 감성모델(KcBERT 등)은 영화리뷰/댓글 톤이라 금융 텍스트에서 오분류가 많음.

이 모듈의 범위 (1단계)
  - 감성 엔진 자체를 만들고 검증한다. (FUANT 결합·백테스트는 2~3단계, 별도)
  - Auto-RA 산출물(리포트 메타+abstract)에 감성 컬럼을 붙이는 어댑터를 제공한다.
  - ⚠ 시점별 뉴스 누수(look-ahead)는 2단계 과제. 1단계는 '지금 시점' 텍스트 스코어링만.

환경
  - Colab 권장 (HuggingFace 모델 다운로드 필요). 첫 실행 시 모델 ~400MB 캐시.
  - 설치: pip install transformers torch pandas
  - GPU 있으면 자동 사용(없어도 동작, 느릴 뿐).

빠른 시작 (Colab)
  import fuant_sentiment as snt
  scorer = snt.KRFinBertScorer()          # 모델 로드(최초 1회 다운로드)
  snt.self_test(scorer)                    # 내장 금융 문장으로 동작·정확도 점검
  scorer.score_text("삼성전자 목표주가 상향, 실적 개선 기대")   # 단건
  df = scorer.score_frame(my_df, text_col="abstract")          # 데이터프레임 일괄
  # Auto-RA 연동:
  out = snt.attach_sentiment_to_autora("brief_output.json")    # 리포트 JSON에 감성 부착
"""

from __future__ import annotations
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MODEL_NAME = "snunlp/KR-FinBert-SC"
MAX_LEN = 256          # 리포트 제목+요약 한 토막 기준. 길면 잘림.
BATCH_SIZE = 16
# KR-FinBert-SC 라벨 인덱스 → 표준 키. (config.json의 id2label 기준; 로드시 자동 보정)
_DEFAULT_ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}


@dataclass
class KRFinBertScorer:
    model_name: str = MODEL_NAME
    max_len: int = MAX_LEN
    batch_size: int = BATCH_SIZE
    device: str = field(default="auto")
    neutral_band: float = 0.50   # |senti_score|<이 값이면 중립으로 보정(KR-FinBert 긍정편향 완화)
    _tok: object = field(default=None, repr=False)
    _model: object = field(default=None, repr=False)
    _id2label: dict = field(default_factory=dict, repr=False)
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._load()

    # ---- 모델 로드 ----
    def _load(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        # CPU면 멀티스레드 최대 활용(i5-12500H 등 다코어 CPU 가속)
        if self.device == "cpu":
            try:
                n = os.cpu_count() or 4
                torch.set_num_threads(n)
                print(f"[KR-FinBert] CPU 멀티스레드 {n} 활성화")
            except Exception:
                pass
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self.device).eval()
        # 라벨 매핑: 모델 config 우선, 없으면 기본값
        cfg = getattr(self._model, "config", None)
        id2 = getattr(cfg, "id2label", None) if cfg else None
        if id2:
            # config 라벨을 표준 키(positive/negative/neutral)로 정규화
            norm = {}
            for i, lab in id2.items():
                l = str(lab).lower()
                if "pos" in l or l in ("긍정", "1", "label_2"):
                    norm[int(i)] = "positive"
                elif "neg" in l or l in ("부정",):
                    norm[int(i)] = "negative"
                elif "neu" in l or l in ("중립",):
                    norm[int(i)] = "neutral"
                else:
                    norm[int(i)] = l
            # 표준 3종이 다 잡혔는지 확인, 아니면 기본 매핑으로 폴백
            if set(norm.values()) >= {"positive", "negative", "neutral"}:
                self._id2label = norm
            else:
                self._id2label = dict(_DEFAULT_ID2LABEL)
        else:
            self._id2label = dict(_DEFAULT_ID2LABEL)
        print(f"[KR-FinBert] 로드 완료 · device={self.device} · 라벨={self._id2label}")

    # ---- 핵심: 텍스트 리스트 → 확률 행렬 ----
    def _predict_proba(self, texts: list) -> np.ndarray:
        import torch
        probs_all = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = [self._clean(t) for t in texts[i:i + self.batch_size]]
                enc = self._tok(batch, padding=True, truncation=True,
                                max_length=self.max_len, return_tensors="pt").to(self.device)
                logits = self._model(**enc).logits
                p = torch.softmax(logits, dim=-1).cpu().numpy()
                probs_all.append(p)
        return np.vstack(probs_all) if probs_all else np.empty((0, 3))

    @staticmethod
    def _clean(t) -> str:
        if t is None or (isinstance(t, float) and np.isnan(t)):
            return ""
        return str(t).replace("\n", " ").strip()[:1000]

    def _row_from_proba(self, p: np.ndarray) -> dict:
        # 인덱스→라벨로 확률 분배
        d = {self._id2label.get(i, str(i)): float(p[i]) for i in range(len(p))}
        pos = d.get("positive", 0.0)
        neg = d.get("negative", 0.0)
        neu = d.get("neutral", 0.0)
        raw_label = max(d, key=d.get)
        score = pos - neg
        # KR-FinBert-SC는 중립을 잘 안 쓰고 긍정으로 치우치는 경향이 있다.
        # |score|가 작으면(긍/부 확률이 비슷) 사실상 방향성이 약한 것 → 중립으로 보정.
        # senti_label은 보정 라벨, senti_label_raw는 모델 원본 argmax(둘 다 보존).
        if abs(score) < self.neutral_band:
            label = "neutral"
        else:
            label = "positive" if score > 0 else "negative"
        return {
            "senti_label": label,            # 중립밴드 보정 라벨(실무용)
            "senti_label_raw": raw_label,    # 모델 원본 argmax(참고용)
            "p_pos": round(pos, 4), "p_neg": round(neg, 4), "p_neu": round(neu, 4),
            "senti_score": round(score, 4),     # 피처용 부호 점수 [-1,1] (보정 무관, 원값)
            "senti_react": round(max(pos, neg), 4),  # 반응 강도 [0,1]
        }

    # ---- 단건 ----
    def score_text(self, text: str) -> dict:
        key = self._clean(text)
        if key in self._cache:
            return self._cache[key]
        p = self._predict_proba([key])
        out = self._row_from_proba(p[0]) if len(p) else self._empty_row()
        out["text"] = key
        self._cache[key] = out
        return out

    # ---- 다건 (리스트) ----
    def score_many(self, texts: list) -> pd.DataFrame:
        uniq = [self._clean(t) for t in texts]
        proba = self._predict_proba(uniq)
        rows = [self._row_from_proba(proba[i]) for i in range(len(proba))]
        df = pd.DataFrame(rows)
        df.insert(0, "text", uniq)
        return df

    # ---- 데이터프레임 ----
    def score_frame(self, df: pd.DataFrame, text_col: str = "abstract",
                    prefix: str = "") -> pd.DataFrame:
        if text_col not in df.columns:
            raise KeyError(f"'{text_col}' 컬럼이 없습니다. 보유 컬럼: {list(df.columns)}")
        res = self.score_many(df[text_col].tolist())
        res = res.drop(columns=["text"]).reset_index(drop=True)
        if prefix:
            res = res.add_prefix(prefix)
        return pd.concat([df.reset_index(drop=True), res], axis=1)

    @staticmethod
    def _empty_row() -> dict:
        return {"senti_label": "neutral", "senti_label_raw": "neutral",
                "p_pos": 0.0, "p_neg": 0.0, "p_neu": 1.0,
                "senti_score": 0.0, "senti_react": 0.0}

    # ---- 디스크 캐시 점수화 (로컬 1회 점수화 핵심) ----
    def score_with_cache(self, ids: list, texts: list, cache_path: str,
                         flush_every: int = 2000, verbose: bool = True) -> pd.DataFrame:
        """
        (news_id, text) 목록을 점수화하되, cache_path(parquet/csv)에 이미 있는 id는 재사용.
        중간 저장(flush_every)으로 끊겨도 이어서 진행 가능. 본문 포함 텍스트 그대로 점수화.
        반환: ids 순서에 맞춘 점수 DataFrame.
        """
        import time
        cache = {}
        if cache_path and os.path.exists(cache_path):
            try:
                prev = pd.read_parquet(cache_path) if cache_path.endswith(".parquet") else pd.read_csv(cache_path)
                for _, r in prev.iterrows():
                    cache[str(r["news_id"])] = r.to_dict()
                if verbose:
                    print(f"[캐시] 기존 {len(cache):,}건 로드 ({cache_path})")
            except Exception as e:
                print(f"[캐시] 로드 실패(무시): {e}")

        todo_idx = [i for i, nid in enumerate(ids) if str(nid) not in cache]
        if verbose:
            print(f"[점수화] 전체 {len(ids):,}건 · 캐시히트 {len(ids)-len(todo_idx):,} · 신규 {len(todo_idx):,}건")

        t0 = time.time()
        done = 0
        new_rows = []
        for bstart in range(0, len(todo_idx), self.batch_size):
            chunk = todo_idx[bstart:bstart + self.batch_size]
            btexts = [self._clean(texts[i]) for i in chunk]
            proba = self._predict_proba(btexts)
            for k, i in enumerate(chunk):
                row = self._row_from_proba(proba[k])
                row["news_id"] = str(ids[i])
                cache[row["news_id"]] = row
                new_rows.append(row)
            done += len(chunk)
            # 중간 저장
            if cache_path and len(new_rows) >= flush_every:
                self._flush_cache(cache, cache_path)
                new_rows = []
            if verbose and done % (self.batch_size * 50) < self.batch_size:
                el = time.time() - t0
                rate = done / el if el > 0 else 0
                eta = (len(todo_idx) - done) / rate / 60 if rate > 0 else 0
                print(f"   진행 {done:,}/{len(todo_idx):,} · {rate:.0f}건/초 · ETA {eta:.0f}분")
        if cache_path and new_rows:
            self._flush_cache(cache, cache_path)
        if verbose:
            print(f"[점수화] 완료 · 소요 {(time.time()-t0)/60:.1f}분 · 캐시 저장 {cache_path}")

        # ids 순서로 결과 정렬
        out = [cache.get(str(nid), self._empty_row()) for nid in ids]
        df = pd.DataFrame(out)
        return df

    @staticmethod
    def _flush_cache(cache: dict, path: str):
        df = pd.DataFrame(list(cache.values()))
        try:
            if path.endswith(".parquet"):
                df.to_parquet(path, index=False)
            else:
                df.to_csv(path, index=False, encoding="utf-8-sig")
        except Exception as e:
            # parquet 엔진 없으면 csv로 폴백
            alt = path.rsplit(".", 1)[0] + ".csv"
            df.to_csv(alt, index=False, encoding="utf-8-sig")
            print(f"[캐시] {path} 저장 실패 → {alt}로 저장 ({e})")


# =====================================================================
# 자가 검증 — 내장 금융 문장으로 동작·정확도 점검
# =====================================================================
_TEST_SET = [
    # (텍스트, 기대 라벨)
    ("삼성전자 목표주가 상향, 2분기 실적 시장 기대치 상회 전망", "positive"),
    ("현대차 신차 판매 호조에 영업이익 개선세 지속", "positive"),
    ("반도체 업황 회복으로 수출 증가, 매수 의견 유지", "positive"),
    ("실적 부진에 목표주가 하향, 투자의견 중립으로 강등", "negative"),
    ("공장 가동 중단과 수요 둔화로 적자 폭 확대 우려", "negative"),
    ("환율 급등과 원자재 가격 상승으로 마진 압박 심화", "negative"),
    ("3분기 실적은 전년과 유사한 수준에서 횡보할 전망", "neutral"),
    ("배당 정책은 기존과 동일하게 유지될 것으로 예상", "neutral"),
    ("신제품 출시를 앞두고 시장 반응을 관망하는 분위기", "neutral"),
]


def self_test(scorer: KRFinBertScorer, verbose: bool = True) -> dict:
    texts = [t for t, _ in _TEST_SET]
    gold = [g for _, g in _TEST_SET]
    df = scorer.score_many(texts)
    df["기대"] = gold

    # 두 가지 정확도를 분리해서 본다:
    #  (1) 방향 정확도 — 긍/부 문장의 부호가 맞는가. ★ FUANT 피처로 중요한 건 이것.
    #  (2) 3분류 정확도 — 중립밴드 보정 라벨까지 포함해 3종을 다 맞히는가(참고).
    dir_mask = df["기대"].isin(["positive", "negative"])
    df_dir = df[dir_mask].copy()
    df_dir["부호정답"] = ((df_dir["기대"] == "positive") & (df_dir["senti_score"] > 0)) | \
                       ((df_dir["기대"] == "negative") & (df_dir["senti_score"] < 0))
    dir_acc = float(df_dir["부호정답"].mean()) if len(df_dir) else float("nan")

    df["3분류정답"] = df["senti_label"] == df["기대"]
    cls_acc = float(df["3분류정답"].mean())

    # 라벨 매핑 sanity: 긍/부 문장의 부호가 다 맞으면 매핑은 정상.
    mapping_ok = dir_acc >= 0.99 if len(df_dir) else False

    if verbose:
        print("=" * 84)
        print(f"KR-FinBert 자가 검증 — 방향 정확도 {dir_acc*100:.0f}% (긍/부 부호) · "
              f"3분류 정확도 {cls_acc*100:.0f}% (중립밴드 {scorer.neutral_band:g})")
        print("=" * 84)
        for _, r in df.iterrows():
            mark = "✓" if r["3분류정답"] else "·"
            print(f"  {mark} [{r['senti_label']:8s}|raw {r['senti_label_raw']:8s}|기대 {r['기대']:8s}] "
                  f"score={r['senti_score']:+.2f}  {r['text'][:34]}")
        print("-" * 84)
        if mapping_ok:
            print("✅ 라벨 매핑 정상 — 긍정/부정 문장의 부호가 모두 올바릅니다. "
                  "senti_score를 FUANT 피처로 써도 안전합니다.")
        else:
            print("⚠ 라벨 매핑 의심 — 긍/부 문장의 부호가 틀립니다. scorer._id2label를 확인하세요.")
        # 중립 처리 안내
        neu_raw_pos = int(((df["기대"] == "neutral") & (df["senti_label_raw"] == "positive")).sum())
        if neu_raw_pos > 0:
            print(f"ℹ 참고: 중립 문장 {neu_raw_pos}개를 모델 원본은 긍정으로 봤습니다(KR-FinBert의 알려진 긍정 편향). "
                  f"중립밴드(|score|<{scorer.neutral_band:g})로 보정해 senti_label에서는 중립 처리됩니다.\n"
                  f"   → 밴드를 키우려면: scorer.neutral_band=0.7 처럼 조정. 단 FUANT 피처는 보정 무관한 senti_score(연속값)를 쓰므로 영향 없음.")
    return {"dir_accuracy": dir_acc, "cls_accuracy": cls_acc, "mapping_ok": mapping_ok, "detail": df}


# =====================================================================
# Auto-RA 연동 어댑터 — 리포트 메타+abstract에 감성 컬럼 부착
# =====================================================================
def _load_autora_records(path: str) -> pd.DataFrame:
    """Auto-RA 산출물(JSON/CSV) → DataFrame. collect_daily.py / pipeline_v2 출력 호환."""
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        # 다양한 구조 허용: list / {"reports":[...]} / {"items":[...]} / {date:{reports:[...]}}
        if isinstance(data, list):
            recs = data
        elif isinstance(data, dict):
            if "reports" in data:
                recs = data["reports"]
            elif "items" in data:
                recs = data["items"]
            else:
                # 날짜 키 구조면 전부 펼침
                recs = []
                for v in data.values():
                    if isinstance(v, dict) and "reports" in v:
                        recs += v["reports"]
                    elif isinstance(v, list):
                        recs += v
                if not recs:
                    recs = [data]
        else:
            raise ValueError("알 수 없는 JSON 구조")
        return pd.DataFrame(recs)
    elif path.endswith((".csv", ".tsv")):
        sep = "\t" if path.endswith(".tsv") else ","
        return pd.read_csv(path, sep=sep)
    raise ValueError("지원 형식: .json / .csv / .tsv")


def attach_sentiment_to_autora(path: str, scorer: KRFinBertScorer = None,
                               text_fields=("abstract", "summary", "title", "headline"),
                               out_path: str = None) -> pd.DataFrame:
    """
    Auto-RA 리포트 산출물을 읽어 감성 컬럼을 부착해 반환(+저장).
    텍스트는 text_fields 우선순위로 첫 존재 컬럼 사용(제목+요약 결합이 이상적).
    """
    df = _load_autora_records(path)
    # 점수 대상 텍스트 컬럼 선택: 존재하는 것 중 가장 내용이 풍부한 것(제목+요약 결합)
    present = [c for c in text_fields if c in df.columns]
    if not present:
        raise KeyError(f"감성 대상 텍스트 컬럼을 찾지 못했습니다. 후보 {text_fields}, 보유 {list(df.columns)}")
    # 제목과 요약이 둘 다 있으면 결합(맥락↑)
    title_col = next((c for c in ("title", "headline") if c in df.columns), None)
    body_col = next((c for c in ("abstract", "summary") if c in df.columns), None)
    if title_col and body_col:
        df["_senti_input"] = (df[title_col].fillna("").astype(str) + ". "
                              + df[body_col].fillna("").astype(str)).str.strip(". ")
        text_col = "_senti_input"
    else:
        text_col = present[0]

    if scorer is None:
        scorer = KRFinBertScorer()
    out = scorer.score_frame(df, text_col=text_col)
    if "_senti_input" in out.columns:
        out = out.drop(columns=["_senti_input"])

    # 요약 통계
    n = len(out)
    pos = int((out["senti_label"] == "positive").sum())
    neg = int((out["senti_label"] == "negative").sum())
    neu = int((out["senti_label"] == "neutral").sum())
    print(f"[Auto-RA 연동] {n}건 감성 부착 · 긍정 {pos} / 부정 {neg} / 중립 {neu} · "
          f"평균 score {out['senti_score'].mean():+.3f}")

    out_path = out_path or path.rsplit(".", 1)[0] + "_sentiment.csv"
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"저장: {out_path}")
    return out


if __name__ == "__main__":
    s = KRFinBertScorer()
    self_test(s)
