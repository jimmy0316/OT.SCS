# OT.SCS Improved ver

**[Phase 4 결과와 재검증](improved/evidence/phase4/README.md)** · [Windows 집계](improved/evidence/phase4/windows/summary.csv) · [실행 안내](improved/WINDOWS.md)

2020~2025년 어깨 청산 21개 전략의 비용 후 누적 수익률 중앙값은 +45.24%였습니다. 같은 기간 KOSPI 가격지수(+91.76%)를 넘은 전략은 2개였습니다. 사후에 선정한 38종목에서 얻은 결과이며, 저변동성 순위 대비 머신러닝의 추가 효과는 확인되지 않았습니다.

## 초기 검증 기록

[검증 보고서](improved/REPORT.md) · [설치와 실행](improved/README.md) · [실험 결과](improved/evidence)

38종목의 일봉으로 체결과 계좌 계산을 재구축하고 2020~2025년을 연도별로 검증했습니다. 청산 방식과 거래비용에 따라 결과가 크게 달라졌고, XGBoost의 추가 효과는 통계적으로 확인되지 않았습니다. 실거래 적용은 보류합니다.

> [!WARNING]
> 아래는 구버전의 기록입니다. 라벨·청산 규칙 불일치와 체결·계좌 처리 오류가 있어 아래의 Sharpe 1.03, MDD −6.0%, p = 0.0012를 개선판의 성과로 인용할 수 없습니다.

---

# OT.SCS — 과적합 통제 중심의 한국 주식 매매 신호 분류 시스템

MACD가 만든 매수 후보 신호를 XGBoost 분류기로 거르는 시스템입니다. 목표는 수익률을 최대로 만드는 것이 아니라 **처음 보는 데이터에서도 유지되는 신호**를 만드는 것이고, 그래서 모든 설계 선택을 학습 구간과 검증 구간 성과의 차이(IS-OOS 격차)를 기준으로 채택하거나 거절했습니다.

> FLIP 퀀트 스터디에서 진행한 FUANT 프로젝트(2026년 6월)를 개인 프로젝트로 이어받아 정리한 저장소입니다. 파일 이름의 `fuant_` 접두어는 그때의 이름입니다.

## 설계

- **문제 정의**: 신호가 난 날부터 5거래일 안에 손절선(−3.5%)보다 목표 수익(+5%)에 먼저 닿으면 1, 아니면 0인 이진 분류. 모델은 가격을 예측하지 않고, 전통 지표가 만든 후보 신호의 질만 판별합니다.
- **데이터**: KOSPI·KOSDAQ 38개 종목의 일봉 OHLCV(yfinance, 실행할 때 내려받음). 종목당 최장 약 15년.
- **피처**: MACD(12·26·9)·시그널·히스토그램, RSI(14), ATR, 볼린저 밴드, 252일 회귀채널 안의 위치, 차트 패턴 점수 등 약 20개. 지표 파라미터는 표준값으로 고정했습니다(실험 8에서 근거 확인).
- **모델**: 용량을 작게 묶은 XGBoost — `max_depth=3`, `n_estimators=80`, `learning_rate=0.035`, 행·열 서브샘플링 0.9, L1·L2 규제, `random_state=42`.
- **검증**: 종목별 확장창(expanding-window) 워크포워드 교차검증. 학습 구간은 항상 검증 구간보다 과거이고, 두 구간 경계에는 라벨이 내다보는 기간만큼 데이터를 비워(purge) 미래 정보가 새지 않게 했습니다. 성적이 좋은 폴드만 고르지 않고 전부 집계합니다.
- **채택 기준**: "OOS 성과가 좋아지고 격차가 나빠지지 않을 때만 채택" 하나.

## 실험: 채택 3건, 거절 8건

| 판정 | 내용 | 근거 | 코드 |
|---|---|---|---|
| 채택 | 진입 게이트 완화(확률 분위수 0.65). 가장 엄격한 게이트는 폴드당 거래가 3건뿐이라 오히려 격차가 가장 컸음 | 실험 1 | `fuant_entry_sweep.py` |
| 채택 | 볼린저 하단 재진입 매수를 상승추세(종가 > 200일선)에서만 허용 | 실험 4·5 | `fuant_strategy_ab.py` |
| 채택 | 1일봉(보유 약 1주) 단일 운용. 5·20·60일 보유는 격차 11.7~13.5%로 탈락 | 실험 6 | `fuant_validation_harness.py` |
| 거절 | 여러 종목 데이터를 합친 풀링 학습(+섹터 피처). 상장 이력이 짧은 종목까지 넣으면 격차 12.38% | 실험 2 | `fuant_pooled_sector.py`, `fuant_decision_run.py` |
| 거절 | 손절폭 최적화. 대부분 거래가 손절 전에 MACD 청산으로 끝나 결과가 거의 같음 | 실험 4 | `fuant_strategy_ab.py` |
| 거절 | 여러 보유기간 동시 운용 | 실험 6 | `fuant_validation_harness.py` |
| 거절 | WMA 추세 피처 3개 추가. OOS 중앙은 그대로(+0.25%p), 격차 2.55% → 4.43% | 실험 7 | 엔진의 `ENABLE_WMA_FEATURES` |
| 거절 | MACD 파라미터 폴드 내 최적화. 내부 검증에서는 76% 폴드에서 이겼지만 OOS 중앙 6.6% → 3.6%, 격차 11.8% → 20.2% (38종목 173폴드) | 실험 8 | `fuant_macd_anchor_cv.py` |
| 거절 | 종목 변동성(ATR)에 맞춘 라벨. OOS 중앙 −5.6%p, 격차 +5.0%p | 실험 9 | `fuant_atr_label_ab.py` |
| 거절 | 라벨 채점 기간 연장(10·20일). 격차 2.15% → 7.90% → 9.10% | 실험 10 | `fuant_label_window_ab.py` |
| 거절 | 뉴스 감성 피처(KR-FinBERT, 빅카인즈 기사 632,922건). OOS 중앙 −0.83%p, 격차 +1.44%p, 종목마다 효과 방향이 달랐음. 후속 활용 방안 다섯 가지 중 넷은 기각, 하나는 분봉 데이터가 없어 보류 | 확장 | `step1~3`, `fuant_news_*.py` |

## 결과

아래 수치는 2026년 6월 실행 결과이고, 실험별 표와 그림은 [결과보고서](docs/결과보고서.pdf)(23쪽)에 있습니다. 주가 데이터는 실행할 때마다 새로 받으므로 다시 돌리면 값이 조금 달라질 수 있습니다.

**확정 전략** (1차 코어 6종목: 현대차·기아·SK·KB금융·셀트리온·삼성생명, 워크포워드 전 폴드)
- IS-OOS 격차 약 3%, OOS 중앙 수익 약 10%/2년(낙관적 비용 가정), 수익 폴드 비율 약 70%

**강건성 검증** (유니버스 v2 코어 6종목: 현대차·기아·KB금융·삼성생명·현대모비스·이오테크닉스, 45폴드)
- 거래비용: 낙관·현실·보수 시나리오에서 OOS 중앙 11.84% / 5.30% / 1.96%
- 통계 검정: 부트스트랩 95% 신뢰구간(OOS 중앙, 5,000회) [3.41%, 16.11%], 순열검정 p = 0.0012
- 약세장: 코로나 구간(2020.2~4) 전략 +13.7%, 단순보유 −28.3%
- 포트폴리오(최근 4년): 동일가중 Sharpe 1.03·MDD −6.0%, 변동성 역가중 Calmar 2.30

**선택편향 통제**: 종목 선별은 OOS 성과를 보고 했기 때문에, 선별에 쓰지 않은 최근 2년·4년을 떼어 두고 다시 검증했습니다. 후보 16종목과 38종목 모두에서 선별 통과 종목이 탈락 종목보다 나았지만 38종목 2년 창의 차이는 +1.0%p로 얇았습니다. 규칙을 통과하고도 홀드아웃에서 두 번 모두 손실이 난 반례(리노공업)도 함께 기록했습니다.

## 저장소 구성

모든 코드는 `src/` 한 폴더에 있고 서로 import합니다.

| 구분 | 파일 |
|---|---|
| 엔진 | `fuant_v8_fixed.py` — 데이터 수집, 피처, 라벨, 모델, 진입·청산, 백테스트 |
| 검증 틀 | `fuant_walkforward_cv.py`(확장창 워크포워드 + purge), `fuant_validation_harness.py`(IS/OOS 하네스, 보유기간 비교) |
| 설계 A/B | `fuant_entry_sweep.py`, `fuant_pooled_sector.py`, `fuant_decision_run.py`, `fuant_strategy_ab.py`, `fuant_macd_anchor_cv.py`, `fuant_atr_label_ab.py`, `fuant_label_window_ab.py` |
| 선택편향 통제 | `fuant_forward_validation.py`, `fuant_six_diagnosis.py`, `fuant_threshold_robustness.py` |
| 강건성 | `fuant_robustness.py`(비용, 검정력, 약세장, 포트폴리오) |
| 거시 국면 | `fuant_macro_regime_diag.py`, `fuant_macro_regime_diag2.py`, `fuant_macro_overlay.py`, `fuant_macro_overlay2.py` |
| 뉴스 감성 | `config.py`, `step1_score.py`, `step2_merge.py`, `step3_ab.py`, `fuant_sentiment.py`, `fuant_news_pipeline.py`, `fuant_news_ab.py` / 후속 검증 `fuant_news_riskfilter.py`, `fuant_news_eventspike.py`, `fuant_news_perstock.py`, `fuant_news_macroregime.py` |
| 도구 | `fuant_target_viz.py`(최근 신호의 진입가·손절가·목표가·손익비 표시) |
| `results/` | 뉴스 감성 A/B의 폴드별 결과 |
| `docs/` | 결과보고서(PDF) |

## 실행

파이썬 3.10 이상.

```
pip install -r requirements.txt
cd src
python fuant_walkforward_cv.py --period 1일 --min_train_years 5 --stocks 현대차 기아 KB금융 삼성생명 현대모비스 이오테크닉스
python fuant_validation_harness.py --n_pairs 25 --seed 7
python fuant_robustness.py
```

- 주가를 yfinance로 받으므로 인터넷 연결이 필요합니다.
- 엔진은 import될 때 빠진 패키지를 pip으로 설치하려고 합니다(Colab에서 쓰려고 넣은 기능).
- 함수로 호출하는 분석도 있습니다. 사용법은 각 파일 맨 위 설명에 있습니다.

**뉴스 감성(선택)**: `pip install torch transformers openpyxl` 후, 빅카인즈에서 종목별 뉴스를 엑셀로 내려받아 `src/newsdata/<종목명>/`에 넣고 `step1_score.py` → `step2_merge.py` → `step3_ab.py` 순서로 실행합니다. 경로와 종목은 `config.py`에서 바꿉니다.

**거시 국면(선택)**: FRED의 `T10Y2Y`, `T10Y3M`, `INDPRO`, `UMCSENT`, `UNRATE`, `RSAFS`를 `fred.csv`로 저장한 뒤 `import fuant_macro_regime_diag as md; md.run_regime_diag(fred_csv="fred.csv")`.

주가 데이터와 뉴스 원문·감성 캐시는 저장소에 넣지 않았습니다(뉴스는 빅카인즈 이용 조건).

## 한계

- 과거 데이터 검증입니다. yfinance 무료 데이터는 정정·조정될 수 있고, 실제로 데이터를 하루 갱신한 것만으로 경계 종목(SK·셀트리온)의 판정이 바뀐 적이 있습니다.
- 검증 구간이 대체로 강세장으로 끝나서 긴 약세장에서의 동작은 확인하지 못했습니다.
- 경기 둔화 국면에서 성과가 구조적으로 약합니다. 진입을 줄이는 방식으로 대응하면 위험과 수익이 함께 줄어 단순한 비중 축소에 그쳤기 때문에, 거래 신호가 아니라 비중을 정할 때 참고하는 정보로만 씁니다.
- 선별된 종목 사이에서도 성과 편차가 커서 소수 종목이 평균을 끌어올립니다.
- 방법론 연구이며 투자 권유가 아닙니다.
