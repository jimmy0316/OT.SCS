# Phase 4 자동 실행

[전체 실행 결과와 추가 검증](evidence/phase4/README.md) · [Windows 실행과 예약](WINDOWS.md)

[인증 없는 예비 결과](PHASE4_PREVIEW.md) · [기존 검증](REPORT.md)

## 로컬 실행

저장소의 improved 디렉터리에서 Linux x86-64, Python 3.12와 curl을 사용한다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python phase4.py
```

처음에는 시세를 자동 수집한다. 이미 data에 있는 파일은 재사용한다. 2020~2025년을 다시 평가하며 2026년은 외부 평가에 넣지 않는다. 실행 환경의 비밀 관리 기능을 이용해 필요한 이름만 설정한다. 키, 비밀번호와 원시 데이터를 저장소나 채팅에 올리지 않는다.

|목적|필요한 설정|명령|
|---|---|---|
|기존 일봉만으로 2020년 점검|없음, 빈 캐시 기준|python phase4.py --smoke|
|공시와 빈티지 추가|DART_API_KEY, FRED_API_KEY|python phase4.py --collect dart alfred|
|KRX 수급 추가|KRX_ID, KRX_PW 및 pykrx 설치|python phase4.py --collect krx|
|세 자료원 모두 수집 및 검증|위 네 설정|python phase4.py --collect krx dart alfred --full|
|로컬 보관 자료로 재검증|아래 규격의 세 자료원|python phase4.py --full|

KRX 연동을 사용할 때만 `python -m pip install pykrx==1.2.10`을 실행한다. [pykrx](https://github.com/sharebook-kr/pykrx)는 비공식 라이브러리다. 회원 로그인과 이용 조건, 제공 방식 변경에 따라 수집이 실패할 수 있다. 개인 계정 비밀번호의 외부 실행 환경 등록이 부담되면 로컬에서만 수집하거나 파일을 직접 준비한다. 수집은 단일 요청씩 진행하며 정상 저장한 파일은 재시작할 때 건너뛴다. 결측 또는 잘못된 파일이 있으면 해당 파일을 별도 보관하고 교체한다.

## 자료 규격

모든 파일은 data/phase4 하위 UTF-8 CSV다. 날짜는 정수 YYYYMMDD, 종목코드는 여섯 자리다. 캐시를 다르게 구성하여 비교할 때 실행별 폴더를 먼저 보관한다.

- [KRX 개별종목](https://data.krx.co.kr/contents/MDC/MDI/outerLoader/index.cmd?screenId=MDCSTAT023) 자료는 krx/005380_2020.csv와 같은 이름으로 둔다. 열은 date,foreign,institution,shares,amount다. 순매수량은 외국인 합계와 기관 합계의 주 단위 부호 있는 수량, 거래량은 주, 거래대금은 원이다. 원본 다운로드 파일은 이 규격으로 변환해야 한다. 상장 이후 시세상 거래량이 있는 날의 누락은 허용하지 않는다. 최근 1·5·20개 거래가 있었던 날 기준으로 계산하고 한 거래일 지연한다. 거래정지 중에는 직전 유효 값을 유지한다.
- [OpenDART](https://opendart.fss.or.kr/) 자료는 dart/005380.csv 형식이며 date,id,name은 접수일, 접수번호, 보고서명이다. 정정 이력을 유지한다. 접수 다음 거래일 이후 최근 20일의 공시, 계약, 자본 변동, 정정과 실적 키워드 건수를 사용한다. 명칭에 기반한 근사 분류다.
- [FRED](https://fred.stlouisfed.org/docs/api/fred/series_observations.html) 자료는 macro/CPIAUCSL.csv, UNRATE.csv, FEDFUNDS.csv다. date,realtime_start,realtime_end,value에 관측일과 효력 구간, 값을 보관한다. 신호일 전날 유효한 최신 관측치만 사용한다. 미국 발표 시각을 특정하지 못하므로 당일 빈티지는 제외한다.
- 선택 자료 sector.csv는 date,code,sector_return20을 받는다. 당시 업종 소속으로 계산한 업종지수 20거래일 수익률을 소수로 제공한다. 이 파일이 없으면 업종 상대강도를 제외한다. 업종 이력은 자동 수집 대상이 아니다.

## 분석과 판정

공통 후보를 확보한 뒤 M0 기술지표, M1 외국인, M2 기관, M3 두 수급, M4 시장 지표 및 거래대금, M5 공시, M6 미국 지표, M7 수급과 시장, M8 전체, M9 내부 검증 선택을 비교한다. M4는 KRX 미연결 시 종가×거래량을 사용한다. M9는 매년 직전 두 내부 검증 연도의 후보 평균 순수익을 기준으로 각 모델의 피처 조합을 선택한다. XGBoost와 로지스틱 회귀, MACD 기준과 무작위 30개 계좌를 두 청산 방식과 세 비용에서 계산한다. 연도별 학습 경계에서 청산이 확인되지 않은 라벨은 제외한다. 종목·연도별 공통 후보 유지율이 90% 미만이면 중단한다.

phase4_runs의 smoke, available, full 중 실행 모드별 디렉터리에 REPORT.md와 manifest.json을 생성한다. fixed와 shoulder에 실제 사용 변수, 검증 경계, 후보 수, 예측, 계좌별 일간 수익률, 요약, DSR·PBO, 10·20·60일 블록 검정과 Holm 보정 결과를 저장한다. 보정 범위는 청산·비용·블록별 비교군이다. 기존 기간에 대한 탐색 결과이며 별도 미사용 구간 검증이 필요하다. --full은 세 자료원 결합을 요구하며 업종 파일 유무는 blocks.json에서 확인한다.

## 검증 범위

기존 38종목 일봉으로 인증 없는 예비 분석을 실행했다. 단위 테스트는 경계 시점, 주말 공시, 빈티지 정정, 수급 지연 및 M9 선택을 포함한다. 추가 자료를 모의 입력한 2020년 결합 시험은 306개 계좌의 실행 경로를 점검했다. 이후 Windows에서 세 자료원을 결합한 전체 보고서를 생성했다. 공개한 집계의 검증 범위와 재현 한계는 [추가 검증](evidence/phase4/README.md)에 정리했다.
