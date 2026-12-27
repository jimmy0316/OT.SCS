# Phase 4 Windows 실행 안내

[전체 실행 결과와 한계](evidence/phase4/README.md) · [공개 집계 확인](evidence/phase4/verify_snapshot.py)

현재 Daily는 최신 거래일 자료의 수집과 대조를 수행한다. 거래 주문을 전송하거나 모델 순위를 전향적으로 기록하지 않는다.

Windows PowerShell 5.1, 사용자 홈 아래 OT.SCS의 기존 Python 3.12 가상환경을 기준으로 한다. improved 폴더에서 실행한다.

```powershell
& "$env:USERPROFILE\OT.SCS\.venv\Scripts\python.exe" -m pip install -r requirements-windows.txt --progress-bar off
powershell.exe -NoProfile -File .\phase4_windows.ps1 Test
powershell.exe -NoProfile -File .\phase4_windows.ps1 Setup
powershell.exe -NoProfile -File .\phase4_windows.ps1 Pilot
powershell.exe -NoProfile -File .\phase4_windows.ps1 History
powershell.exe -NoProfile -File .\phase4_windows.ps1 Analysis
```

각 단계의 종료 코드가 0일 때 다음 명령을 실행한다. 실행 정책이 차단하면 조직 정책과 파일 출처를 확인한다. Setup은 KRX_ID, KRX_PW, KRX_API_KEY, DART_API_KEY, FRED_API_KEY, KIS_APP_KEY, KIS_APP_SECRET 순으로 입력받는다. GitHub Secrets와 별도다. 같은 PC와 사용자 전용인 SecureString을 %LOCALAPPDATA%\OT.SCS\phase4.xml에 저장하며 재설정 시 교체한다. 이 파일과 원자료는 공유하지 않는다. 실행 중에는 프로세스 환경변수로 전달되므로 신뢰하는 코드만 실행한다. KIS는 실전 서버 토큰 발급과 KRX 일별 종목별 투자자 조회만 호출한다. 주문 기능이 없더라도 발급 키 자체의 권한은 별도로 확인한다. LS는 향후 확장용으로만 남겼다.

- Pilot은 기존 두 종목의 파일을 대조하고 새 체크포인트로 이전한다. 현대차 2020년 말 기준 KRX 공식 7종 및 KIS 조회를 확인한다. KIS가 오래된 날짜를 제공하지 않으면 해당 비교만 실패할 수 있다.
- History는 2015년부터 2026년 12월 18일까지 기존 38종목의 PyKRX 수급과 거래 정보를 연도별로 수집한다. 기존 collect.py의 네이버 시세와 KRX 연말별 기본정보를 이용한다. 이전상장 시 과거 거래 증거를 우선한다. 기초 시세의 달력 누락은 수집을 중단하므로 해당 CSV를 별도 백업 후 다시 받는다. 3회 연속 작업 실패 시 중단한다. data/phase4/windows_failures.csv에는 최종 실패한 수급 작업만 기록된다. 재실행하면 해시가 맞는 완료 파일은 건너뛴다. 동시에 여러 수집기를 실행하지 않는다.
- 공식 7종은 기본적으로 마지막 거래일을 저장한다. 지수는 전체, 주식은 연구 종목만 보관한다. 모든 거래일을 추가하려면 Setup 후 아래 별도 명령을 실행한다. 로컬 공식 API 요청은 한국 시간 하루 9,000회에서 멈추며 다음 날 같은 명령으로 재개한다. 외부 호출은 집계하지 않는다.
- OpenDART와 ALFRED의 연구 종료일은 2025년 말이다. KIS는 종목당 기준일 한 응답 구간만 비교한다. Kis 모드로 비교만 재실행할 수 있다. data/phase4/kis 아래 comparison 파일에서 두 delta 열과 겹치는 일수를 확인한다. 차이는 자동 보정하지 않는다. 시세와 수급은 집계 시장 및 투자자 분류가 다를 수 있다.
- Analysis는 기존 phase4.py --full을 실행한다. 공식 스냅샷과 KIS는 별도 검증 자료이며 모델 입력을 덮어쓰지 않는다. 장기 수집이 성공한 뒤 실행한다. 결과는 phase4_runs/full에 생성된다.
- Schedule은 로그인한 사용자로 PC 현지 시각 매일 20시 30분에 Daily를 실행한다. 최신 거래일의 공식 7종과 38종목 수급 및 KIS 비교를 data/phase4/daily와 official에 저장한다. 동결된 연구 자료는 갱신하지 않는다. 휴일에는 직전 거래일을 재사용한다. 로그는 %LOCALAPPDATA%\OT.SCS\daily.log에서 확인한다. 등록 전 Daily를 한 번 실행한다. Remove는 예약만 해제한다. 인증 파일은 별도로 삭제한다.

```powershell
powershell.exe -NoProfile -File .\phase4_windows.ps1 OfficialHistory
powershell.exe -NoProfile -File .\phase4_windows.ps1 Daily
powershell.exe -NoProfile -File .\phase4_windows.ps1 Schedule
```

## 전체 분석 후 Daily에서 중단된 경우

`finish.log`에 `Passed Analysis` 다음 `Starting Daily`가 찍혔거나 `Daily exit 1`로 끝났다면 기존 PowerShell 작업이 중단된 것을 확인한 뒤 아래 명령을 한 번 실행한다. 기존 작업이 다음 날 재개 시각을 표시하며 대기 중이면 그대로 둔다.

```powershell
Set-Location "$env:USERPROFILE\OT.SCS\repository\improved" -ErrorAction Stop
& "$env:USERPROFILE\OT.SCS\.venv\Scripts\python.exe" -X utf8 .\finish_phase4.py --resume-daily
```

- 기존 전체 분석 보고서와 두 분석 방식의 결과, 분석 코드와 입력 파일의 해시, 과거 데이터의 체크포인트를 확인한다. `Local verification`은 저장한 자료를 읽는 과정이다. 과거 자료 수집과 모델 학습은 건너뛴다. 검사에 실패하면 등록을 중단한다.
- 최신 거래일은 KOSPI 시세에서 확인한다. 두 번 모두 실패하면 한국투자증권의 현대차 일별 투자자 조회 결과에서 최근 날짜를 가져온다. 주말이나 미래 날짜, 7일을 초과한 과거 날짜는 거부한다. 해당 날짜의 KRX 공식 7종과 38종목 수집 검증은 그대로 수행한다.
- 화면과 `%LOCALAPPDATA%\OT.SCS\daily.log`에 진행 단계와 오류를 남긴다. 직전 실행 기록은 `daily.previous.log`에 보관한다. 데이터가 온전한 종목은 건너뛴다. 자동 진행 중 자체 KRX 한도에 도달하면 다음 날 한국 시각 00:05까지 대기한다.
- `Daily completed` 이후 `Step 6 verified`가 표시되어야 매일 20:30 예약까지 확인된 것이다. 작업은 현재 Windows 계정에 로그인했을 때 실행된다. 기존 예약 설정이 예상과 다르면 덮어쓰지 않는다.

오류가 나면 다음 명령으로 두 로그의 끝부분을 확인한다. 인증 파일과 전체 로그는 공유하지 않는다.

```powershell
Get-Content "$env:USERPROFILE\OT.SCS\repository\improved\data\phase4\finish.log" -Encoding UTF8 -Tail 12
Get-Content "$env:LOCALAPPDATA\OT.SCS\daily.log" -Encoding UTF8 -Tail 16
```
