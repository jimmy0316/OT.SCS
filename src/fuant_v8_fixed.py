# =====================================================================
# FUANT v8.1 (정리본)
# - v8 코드에서 죽은 MA 교차 최적화 계통 제거
# - 단기봉(30분·1시간) 전용 ATR·EMA 청산 복구 (main의 exit_mode 강제 덮어쓰기 제거)
# - 단기봉도 파라미터 선택 구간과 최종 검증 구간을 분리 (in-sample 과최적화 방지)
# - 과거 뉴스 점수가 없으면 Score_News를 모델 피처에서 자동 제외
# - 워크포워드/정적 학습 시 학습셋 끝 lookforward개 행 purge (경계 라벨 누수 방지)
# - profit_factor inf 저장 방지, 타깃 생성 범위, 미사용 변수/인자 정리
# =====================================================================

"""
[Colab 실행 안내]
필수 Python 패키지와 한글 차트 폰트는 코드 상단에서 자동 설치·등록됩니다.
별도 설치 셀 없이 이 파일 전체를 하나의 코드 셀에 붙여넣고 실행하면 됩니다.

[로컬 설치 예시]
pip install yfinance feedparser requests mplfinance xgboost scikit-learn pandas numpy matplotlib
"""


# =====================================================================
# 0. Colab/Jupyter 필수 패키지 자동 설치 구역
# =====================================================================
import sys as _fuant_sys
import subprocess as _fuant_subprocess
import importlib.util as _fuant_importlib_util

_FUANT_REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "requests": "requests",
    "feedparser": "feedparser",
    "yfinance": "yfinance",
    "matplotlib": "matplotlib",
    "mplfinance": "mplfinance",
    "xgboost": "xgboost",
    "sklearn": "scikit-learn",
}

_fuant_missing_packages = [
    pip_name
    for import_name, pip_name in _FUANT_REQUIRED_PACKAGES.items()
    if _fuant_importlib_util.find_spec(import_name) is None
]

if _fuant_missing_packages:
    print("[FUANT] 누락 패키지 자동 설치:", ", ".join(_fuant_missing_packages))
    _fuant_subprocess.check_call([
        _fuant_sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        *_fuant_missing_packages,
    ])
    print("[FUANT] 패키지 설치 완료. 계속 실행합니다.")

_fuant_nanum_font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
try:
    import os as _fuant_os
    if not _fuant_os.path.exists(_fuant_nanum_font_path):
        print("[FUANT] 한글 폰트(NanumGothic) 자동 설치를 시도합니다.")
        _fuant_subprocess.run(["apt-get", "update", "-qq"], check=False, stdout=_fuant_subprocess.DEVNULL, stderr=_fuant_subprocess.DEVNULL)
        _fuant_subprocess.run(["apt-get", "install", "-y", "-qq", "fonts-nanum", "fontconfig"], check=False, stdout=_fuant_subprocess.DEVNULL, stderr=_fuant_subprocess.DEVNULL)
        _fuant_subprocess.run(["fc-cache", "-fv", "-q"], check=False, stdout=_fuant_subprocess.DEVNULL, stderr=_fuant_subprocess.DEVNULL)
except Exception as _fuant_font_install_error:
    print(f"[FUANT] 한글 폰트 자동 설치를 건너뜁니다: {_fuant_font_install_error}")

del _fuant_sys, _fuant_subprocess, _fuant_importlib_util
try:
    del _fuant_os, _fuant_nanum_font_path
except NameError:
    pass
try:
    del _fuant_missing_packages
except NameError:
    pass

import os
import re
import sys
import math
import argparse
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from email.utils import parsedate_to_datetime

import numpy as np
import pandas as pd
import requests
import feedparser
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import mplfinance as mpf
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# =====================================================================
# 1. 사용자 설정 구역
# =====================================================================

# 입력값은 두 가지 모두 '선택형'입니다.
#  - Colab: 아래 두 줄의 #@param 덕분에 셀 상단 폼에 드롭다운이 나타납니다. 거기서 고르면 됩니다.
#  - 로컬 터미널/주피터: 실행하면 '번호 선택 메뉴'가 떠서 번호만 입력하면 됩니다(직접 타이핑 불필요).
#  - 명령행: --holding_period / --stock_selection 인자로 직접 지정할 수도 있습니다.
holding_period = "1일"  #@param ["30분", "1시간", "4시간", "1일", "5일", "20일", "60일"]
stock_selection = "두산에너빌리티"  #@param ["현대차", "삼성전기", "LG에너지솔루션", "삼성생명", "두산에너빌리티", "HD현대중공업", "삼성물산", "삼성바이오로직스", "한화에어로스페이스", "기아", "KB금융", "현대모비스", "삼성SDI", "신한지주", "SK", "셀트리온", "에코프로비엠", "에코프로", "알테오젠", "레인보우로보틱스", "주성엔지니어링", "코오롱티슈진", "삼천당제약", "리노공업", "이오테크닉스", "HLB", "에이비엘바이오", "파두", "펩트론", "원익IPS", "리가켐바이오", "보로노이", "심텍", "서진시스템", "케어젠", "HPSP", "메리츠금융지주", "삼양식품"]
# Colab도 tty도 아닌 환경(예: 일부 주피터)에서도 번호 선택 메뉴를 강제로 띄우려면 True로 두세요.
force_menu_selection = False

ticker_map = {
    # 기존 검증 5종목
    "LG에너지솔루션": "373220.KS",
    "두산에너빌리티": "034020.KS",
    "셀트리온": "068270.KS",
    "메리츠금융지주": "138040.KS",
    "삼양식품": "003230.KS",

    # KOSPI 확장 종목
    "현대차": "005380.KS",
    "삼성전기": "009150.KS",
    "삼성생명": "032830.KS",
    "HD현대중공업": "329180.KS",
    "삼성물산": "028260.KS",
    "삼성바이오로직스": "207940.KS",
    "한화에어로스페이스": "012450.KS",
    "기아": "000270.KS",
    "KB금융": "105560.KS",
    "현대모비스": "012330.KS",
    "삼성SDI": "006400.KS",
    "신한지주": "055550.KS",
    "SK": "034730.KS",

    # KOSDAQ 확장 종목
    "에코프로비엠": "247540.KQ",
    "에코프로": "086520.KQ",
    "알테오젠": "196170.KQ",
    "레인보우로보틱스": "277810.KQ",
    "주성엔지니어링": "036930.KQ",
    "코오롱티슈진": "950160.KQ",
    "삼천당제약": "000250.KQ",
    "리노공업": "058470.KQ",
    "이오테크닉스": "039030.KQ",
    "HLB": "028300.KQ",
    "에이비엘바이오": "298380.KQ",
    "파두": "440110.KQ",
    "펩트론": "087010.KQ",
    "원익IPS": "240810.KQ",
    "리가켐바이오": "141080.KQ",
    "보로노이": "310210.KQ",
    "심텍": "222800.KQ",
    "서진시스템": "178320.KQ",
    "케어젠": "214370.KQ",
    "HPSP": "403870.KQ",
}

# 섹터 매핑. Phase 2의 '풀링(pooled) 교차단면 모델'에서 섹터 원-핫 피처로 사용합니다.
# (단일 종목 모델에서는 섹터가 상수라 정보가 없으므로, 섹터를 '제외' 기준이 아니라 '피처'로 쓰려면 풀링이 필요합니다.)
sector_map = {
    "셀트리온": "바이오", "삼성바이오로직스": "바이오", "알테오젠": "바이오", "HLB": "바이오",
    "에이비엘바이오": "바이오", "펩트론": "바이오", "리가켐바이오": "바이오", "보로노이": "바이오",
    "케어젠": "바이오", "코오롱티슈진": "바이오", "삼천당제약": "바이오",
    "HPSP": "반도체소부장", "원익IPS": "반도체소부장", "이오테크닉스": "반도체소부장",
    "주성엔지니어링": "반도체소부장", "리노공업": "반도체소부장", "심텍": "반도체소부장", "파두": "반도체소부장",
    "에코프로비엠": "2차전지", "에코프로": "2차전지", "LG에너지솔루션": "2차전지", "삼성SDI": "2차전지",
    "KB금융": "금융", "신한지주": "금융", "삼성생명": "금융", "메리츠금융지주": "금융",
    "현대차": "자동차", "기아": "자동차", "현대모비스": "자동차",
    "두산에너빌리티": "산업재", "HD현대중공업": "산업재", "한화에어로스페이스": "산업재",
    "삼성전기": "전기전자", "서진시스템": "전기전자",
    "삼성물산": "기타대형", "SK": "기타대형", "레인보우로보틱스": "로봇", "삼양식품": "음식료",
}
SECTOR_LIST = sorted(set(sector_map.values()))


def get_sector(name: str) -> str:
    return sector_map.get(name, "기타")


def add_sector_onehot(df: pd.DataFrame, sector: str, sector_list: list | None = None) -> tuple[pd.DataFrame, list]:
    """주어진 섹터에 대한 원-핫 컬럼(SEC_*)을 추가합니다. 풀링 패널에서 섹터 정보를 모델에 넣는 용도입니다."""
    cols = list(sector_list) if sector_list is not None else list(SECTOR_LIST)
    out = df.copy()
    onehot_cols = []
    for s in cols:
        col = f"SEC_{s}"
        out[col] = 1.0 if s == sector else 0.0
        onehot_cols.append(col)
    return out, onehot_cols


config = {
    "30분": {"train_start": "2026-03-01", "test_start": "2026-05-01", "interval": "15m", "lookforward": 10, "channel_window": 96},
    "1시간": {"train_start": "2026-02-01", "test_start": "2026-04-15", "interval": "30m", "lookforward": 10, "channel_window": 96},
    "4시간": {"train_start": "2025-09-01", "test_start": "2026-03-01", "interval": "1h", "lookforward": 20, "channel_window": 120},
    "1일": {"train_start": "2010-01-01", "test_start": "2023-01-01", "interval": "1d", "lookforward": 5, "channel_window": 252},
    "5일": {"train_start": "2010-01-01", "test_start": "2023-01-01", "interval": "1d", "lookforward": 15, "channel_window": 252},
    "20일": {"train_start": "2010-01-01", "test_start": "2023-01-01", "interval": "1d", "lookforward": 40, "channel_window": 252},
    "60일": {"train_start": "2010-01-01", "test_start": "2023-01-01", "interval": "1wk", "lookforward": 24, "channel_window": 104},
}

candle_spec_map = {
    "30분": "15분봉",
    "1시간": "30분봉",
    "4시간": "1시간봉",
    "1일": "1일봉",
    "5일": "1일봉",
    "20일": "1일봉",
    "60일": "주봉",
}

# 거래 규칙: MACD 12·26·9 기반 어깨 매도/손절/비용 파라미터
trade_rule = {
    # 학습 라벨 생성용 목표 수익률입니다. 실제 매도에서는 고정 익절을 사용하지 않습니다.
    "target_profit_pct": 0.050,

    # 실제 거래 청산 규칙입니다.
    "take_profit_pct": None,                # 고정 익절 비활성화: 수익은 MACD가 꺾일 때까지 보유
    "stop_loss_pct": 0.035,                 # 초기 방어 손절: 진입가 대비 -3.5%
    "profit_activation_pct": 0.030,         # +3% 이상부터 MACD 어깨 매도 모드 활성화
    "shoulder_drawdown_pct": 0.035,         # 최고가 대비 -3.5% 되돌림이면 어깨 후보
    "hist_weak_bars": 2,                    # MACD 히스토그램 연속 약화 확인 봉 수
    "min_holding_bars_before_macd_exit": 2, # 진입 직후 노이즈성 데드크로스 방지
    "max_holding_multiplier": 6,            # 기존 lookforward보다 길게 보유해 큰 추세를 먹기 위함

    # MACD 기본값: 사용자가 제시한 12·26·9 설정
    "macd_fast": 12,
    "macd_slow": 26,
    "macd_signal": 9,

    "fee_rate": 0.00015,           # 편도 수수료/세금 추정치. 환경에 맞게 조정 필요
    "slippage_rate": 0.00050,      # 체결 미끄러짐 추정치
    "exit_signal_ratio": 0.80,     # 보조 조건으로만 유지. MACD 청산이 우선입니다.
    "max_consecutive_signals": 3,  # 연속 신호 과열 방지
}

# 종목별 슬리피지 오버라이드 (비용 현실화).
# 코스닥 소형주·일부 바이오처럼 호가 스프레드가 넓은 종목은 기본 0.05%가 낙관적일 수 있습니다.
# 필요 시 종목명: 편도 슬리피지(소수) 형태로 채워 넣으세요. 비어 있으면 기본값을 그대로 사용합니다.
# 예) slippage_overrides = {"펩트론": 0.0015, "보로노이": 0.0015, "파두": 0.0020}
slippage_overrides: dict = {}


def _in_colab() -> bool:
    """현재 실행 환경이 Google Colab인지 판별합니다."""
    return "google.colab" in sys.modules


def _select_from_menu(title: str, options: list, default: str) -> str:
    """번호로 고르는 선택형 입력. 그냥 엔터를 치면 기본값이 선택됩니다."""
    default_idx = options.index(default) + 1 if default in options else 1
    print(f"\n[{title}] 번호로 선택하세요 (엔터 = 기본값).")
    for i, opt in enumerate(options, start=1):
        mark = "   ← 기본" if opt == default else ""
        print(f"  {i:>2}. {opt}{mark}")
    while True:
        try:
            raw = input(f"{title} 번호 입력 [기본 {default_idx}. {default}]: ").strip()
        except EOFError:
            print(f"  (입력을 받을 수 없는 환경 → 기본값 '{default}' 사용)")
            return default
        if raw == "":
            return default
        if raw.isdigit() and 1 <= int(raw) <= len(options):
            return options[int(raw) - 1]
        if raw in options:  # 번호 대신 정확한 이름을 입력한 경우도 허용
            return raw
        print(f"  → 1~{len(options)} 사이 번호(또는 정확한 이름)로 다시 입력하세요.")


def resolve_runtime_inputs() -> tuple[str, str]:
    """holding_period와 stock_selection을 환경에 맞는 '선택형'으로 결정합니다.

    우선순위: 명령행 인자 > (Colab) 상단 #@param 드롭다운 > 번호 선택 메뉴 > 기본값
    """
    valid_periods = list(config.keys())
    valid_stocks = list(ticker_map.keys())

    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("--holding_period", choices=valid_periods, default=None)
    parser.add_argument("--stock_selection", choices=valid_stocks, default=None)
    parser.add_argument("--interactive", action="store_true", help="번호 선택 메뉴를 강제로 띄웁니다.")
    parser.add_argument("--no_menu", action="store_true", help="메뉴 없이 기본값/명령행 인자만 사용합니다.")
    args, _unknown = parser.parse_known_args()

    selected_period = args.holding_period or holding_period
    selected_stock = args.stock_selection or stock_selection
    cli_given = args.holding_period is not None or args.stock_selection is not None

    if cli_given or args.no_menu:
        # 명령행에서 직접 지정했거나 메뉴를 끈 경우: 위에서 정한 값을 그대로 사용합니다.
        pass
    elif _in_colab():
        # Colab: 셀 상단 폼의 드롭다운에서 고른 값을 그대로 사용합니다(별도 타이핑 불필요).
        print("[안내] Colab 환경: 상단 폼 드롭다운의 선택값을 사용합니다.")
    elif args.interactive or force_menu_selection or (sys.stdin is not None and sys.stdin.isatty()):
        # 로컬 터미널 등: 번호로 고르는 선택형 메뉴를 띄웁니다.
        selected_period = _select_from_menu("홀딩기간 (holding_period)", valid_periods, selected_period)
        selected_stock = _select_from_menu("종목 (stock_selection)", valid_stocks, selected_stock)
    else:
        # Colab도 tty도 아닌 비대화형 환경: 기본값을 사용합니다.
        # 이런 환경(일부 주피터 등)에서도 메뉴를 원하면 force_menu_selection=True 로 두세요.
        print(f"[안내] 비대화형 환경: 기본값 사용 (holding_period={selected_period}, stock_selection={selected_stock})")

    if selected_period not in config:
        raise ValueError(f"holding_period는 {valid_periods} 중 하나여야 합니다. 입력값: {selected_period}")

    normalized_stock = normalize_stock_name(selected_stock, ticker_map)
    if normalized_stock not in ticker_map:
        raise ValueError(f"stock_selection은 {valid_stocks} 중 하나여야 합니다. 입력값: {selected_stock}")

    print(f"[입력 확정] holding_period={selected_period}, stock_selection={normalized_stock}")
    return selected_period, normalized_stock


def get_period_strategy_profile(period: str) -> dict:
    """holding_period 하나로 매수 필터와 매도 알고리즘을 자동 선택합니다."""
    base = {
        "entry_cutoff_quantile": prob_cutoff_quantile,
        "chart_floor_filter": chart_floor_filter,
        "max_consecutive_signals": trade_rule["max_consecutive_signals"],
        "fee_rate": trade_rule["fee_rate"],
        "slippage_rate": trade_rule["slippage_rate"],
        "macd_fast": trade_rule["macd_fast"],
        "macd_slow": trade_rule["macd_slow"],
        "macd_signal": trade_rule["macd_signal"],
        "stop_loss_pct": trade_rule["stop_loss_pct"],
        "profit_activation_pct": trade_rule["profit_activation_pct"],
        "shoulder_drawdown_pct": trade_rule["shoulder_drawdown_pct"],
        "hist_weak_bars": trade_rule["hist_weak_bars"],
        "min_holding_bars_before_macd_exit": trade_rule["min_holding_bars_before_macd_exit"],
        "max_holding_multiplier": trade_rule["max_holding_multiplier"],
    }

    if period in ["30분", "1시간"]:
        # 초단기 구간은 MACD 청산이 느릴 수 있으므로 ATR·EMA 기반으로 빠르게 어깨를 잡습니다.
        short_defaults = {
            "entry_mode": "intraday_rebound",
            "exit_mode": "intraday_atr_ema",
            "stop_loss_pct": 0.020 if period == "30분" else 0.025,
            "profit_activation_pct": 0.010 if period == "30분" else 0.015,
            "atr_initial_stop_mult": 1.20 if period == "30분" else 1.40,
            "atr_trail_mult": 1.80 if period == "30분" else 2.20,
            "ema_exit_col": "EMA_8" if period == "30분" else "EMA_13",
            "min_holding_bars_before_exit": 2,
            "max_holding_multiplier": 2.0 if period == "30분" else 2.5,
            "momentum_score_min": 2,
            "allow_macd_buy_below_zero": True,
        }
        base.update(short_defaults)
        return base

    # 4시간 이상은 사용자가 선택한 MACD 12·26·9 어깨 매도를 기본으로 사용합니다.
    long_defaults = {
        "entry_mode": "macd_recovery",
        "exit_mode": "macd_shoulder",
        "stop_loss_pct": trade_rule["stop_loss_pct"],
        "profit_activation_pct": trade_rule["profit_activation_pct"],
        "shoulder_drawdown_pct": trade_rule["shoulder_drawdown_pct"],
        "hist_weak_bars": trade_rule["hist_weak_bars"],
        "min_holding_bars_before_macd_exit": trade_rule["min_holding_bars_before_macd_exit"],
        "max_holding_multiplier": trade_rule["max_holding_multiplier"],
        "momentum_score_min": 1,
        "allow_macd_buy_below_zero": True,
    }
    base.update(long_defaults)
    return base

# 검증 설정
use_walk_forward = True
retrain_every = 60                # 테스트 구간에서 60개 봉마다 재학습
prob_cutoff_quantile = 0.90       # 과거 예측 확률 상위 10% 기준
prob_cutoff_window = 120          # 컷오프 산출에 사용할 과거 예측 확률 창
base_prob_cutoff = 0.60           # 과거 확률 샘플이 부족할 때 기본 컷오프
chart_floor_filter = 0.88         # 채널 하단 근접 필터

# 3점 기준 피보나치 채널 설정
fib_channel_levels = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
show_fibonacci_channel = True
show_fib_anchor_points = True
fib_channel_anchor_mode = "auto"  # "auto" 또는 "manual"
fib_channel_auto_lookback_bars = 240

fib_manual_point1_date = ""
fib_manual_point1_price = None
fib_manual_point2_date = ""
fib_manual_point2_price = None
fib_manual_point3_date = ""
fib_manual_point3_price = None

# 3점 피보나치 채널은 시각화 도구 성격이 강하므로 기본적으로 ML 피처에는 넣지 않습니다.
use_score_fib_in_model = False

# MA 10·30 라인 표시 설정 (차트 시각화 전용)
# v8.1: MA 교차 매수/매도 신호 및 관련 임계값 최적화 계통은 실제 실행 경로에서 사용하지 않으므로 제거했습니다.
#       MA_10·MA_30 라인 자체는 차트 참고용으로 계속 표시합니다.
show_ma_10_30 = True
ma_fast_window = 10
ma_slow_window = 30

# OOS(out-of-sample) 분리 검증 설정 (일봉·주봉처럼 장기 과거 조회가 가능한 봉에서 사용)
# 2010~2023 구간에서 MACD 3개 값을 선택하고, 2024~2025 구간에 고정 적용해 최종 성과를 확인합니다.
# 30분·1시간 등 초단기 봉은 Yahoo Finance 조회 제한 때문에 테스트 구간 내부를 절반으로 분리합니다.
oos_optimization_start = "2010-01-01"
oos_optimization_end = "2024-01-01"   # 2023-12-31까지 포함하기 위해 종료일은 2024-01-01 미만으로 처리합니다.
oos_test_start = "2024-01-01"
oos_test_end = "2026-01-01"            # 2025-12-31까지 포함하기 위해 종료일은 2026-01-01 미만으로 처리합니다.

# 날짜별 뉴스 점수 CSV 옵션
# 파일 형식: date,score   예: 2023-01-02,0.25
# 파일이 없으면 과거 뉴스 점수가 비어 Score_News가 상수가 되므로, 그 경우 모델 피처에서 자동 제외됩니다.
historical_news_csv = "historical_news_scores.csv"

# =====================================================================
# 2. 기본 유틸리티
# =====================================================================

def setup_korean_font() -> str:
    """Colab과 로컬 환경에서 사용 가능한 한글 폰트를 찾아 Matplotlib에 등록합니다."""
    font_candidates = [
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]

    for font_path in font_candidates:
        if os.path.exists(font_path):
            try:
                fm.fontManager.addfont(font_path)
                font_name = fm.FontProperties(fname=font_path).get_name()
                plt.rc("font", family=font_name)
                plt.rcParams["font.family"] = font_name
                plt.rcParams["axes.unicode_minus"] = False
                return font_name
            except Exception:
                continue

    fallback_font = "DejaVu Sans"
    plt.rc("font", family=fallback_font)
    plt.rcParams["font.family"] = fallback_font
    plt.rcParams["axes.unicode_minus"] = False
    print("[FUANT] 한글 폰트를 찾지 못해 DejaVu Sans를 사용합니다. 차트 한글이 깨지면 런타임을 다시 시작하거나 fonts-nanum을 설치하세요.")
    return fallback_font


korean_font_family = setup_korean_font()


def normalize_stock_name(name: str, mapping: dict) -> str:
    """느슨한 문자열 매칭을 줄이고, 명시 매핑을 우선 적용합니다."""
    name = str(name).strip()
    if name in mapping:
        return name

    aliases = {
        "LG에너지솔루션": ["LG", "엘지", "에너지솔루션"],
        "두산에너빌리티": ["두산", "에너빌리티"],
        "셀트리온": ["셀트리온", "셀트"],
        "메리츠금융지주": ["메리츠", "금융지주"],
        "삼양식품": ["삼양", "식품"],
        "현대차": ["현대차", "현대자동차"],
        "삼성전기": ["삼성전기"],
        "삼성생명": ["삼성생명"],
        "HD현대중공업": ["HD현대중공업", "현대중공업"],
        "삼성물산": ["삼성물산"],
        "삼성바이오로직스": ["삼성바이오", "삼성바이오로직스"],
        "한화에어로스페이스": ["한화에어로", "한화에어로스페이스"],
        "기아": ["기아", "기아차"],
        "KB금융": ["KB", "KB금융", "국민은행"],
        "현대모비스": ["현대모비스", "모비스"],
        "삼성SDI": ["삼성SDI", "SDI"],
        "신한지주": ["신한", "신한지주"],
        "SK": ["SK"],
        "에코프로비엠": ["에코프로비엠", "비엠"],
        "에코프로": ["에코프로"],
        "알테오젠": ["알테오젠"],
        "레인보우로보틱스": ["레인보우", "레인보우로보틱스"],
        "주성엔지니어링": ["주성", "주성엔지니어링"],
        "코오롱티슈진": ["코오롱", "코오롱티슈진", "티슈진"],
        "삼천당제약": ["삼천당", "삼천당제약"],
        "리노공업": ["리노", "리노공업"],
        "이오테크닉스": ["이오", "이오테크닉스"],
        "HLB": ["HLB", "에이치엘비"],
        "에이비엘바이오": ["에이비엘", "에이비엘바이오", "ABL"],
        "파두": ["파두"],
        "펩트론": ["펩트론"],
        "원익IPS": ["원익", "원익IPS", "IPS"],
        "리가켐바이오": ["리가켐", "리가켐바이오", "레고켐"],
        "보로노이": ["보로노이"],
        "심텍": ["심텍"],
        "서진시스템": ["서진", "서진시스템"],
        "케어젠": ["케어젠"],
        "HPSP": ["HPSP"],
    }
    for canonical, keys in aliases.items():
        if canonical in mapping and any(k in name for k in keys):
            return canonical

    print(f"[경고] '{name}'을 찾지 못해 첫 번째 종목으로 대체합니다.")
    return list(mapping.keys())[0]


def calculate_native_rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window=length, min_periods=length).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=length, min_periods=length).mean()
    rs = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))


def calculate_atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    high_low = df["High"] - df["Low"]
    high_close = (df["High"] - df["Close"].shift()).abs()
    low_close = (df["Low"] - df["Close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(length, min_periods=length).mean()


def calculate_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD 12·26·9 지표를 계산합니다."""
    ema_fast = close.ewm(span=fast, adjust=False, min_periods=fast).mean()
    ema_slow = close.ewm(span=slow, adjust=False, min_periods=slow).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal, adjust=False, min_periods=signal).mean()
    macd_hist = macd - macd_signal
    return pd.DataFrame({
        "EMA_Fast": ema_fast,
        "EMA_Slow": ema_slow,
        "MACD": macd,
        "MACD_Signal": macd_signal,
        "MACD_Hist": macd_hist,
    }, index=close.index)


def calculate_ma_lines(close: pd.Series, fast_window: int = 10, slow_window: int = 30) -> pd.DataFrame:
    """차트 표시용 MA 10·30 라인만 계산합니다 (매매 신호 없음)."""
    fast_window = int(fast_window)
    slow_window = int(slow_window)
    out = pd.DataFrame(index=close.index)
    out["MA_10"] = close.rolling(window=fast_window, min_periods=fast_window).mean()
    out["MA_30"] = close.rolling(window=slow_window, min_periods=slow_window).mean()
    return out


# =====================================================================
# 3. 뉴스 분석 모듈
# =====================================================================

class LexiconNewsAnalyzer:
    def __init__(self):
        self.positive_keywords = [
            "수주", "계약", "공급", "서프라이즈", "흑자", "성장", "양산", "독점",
            "상승", "최고", "확대", "유치", "체결", "사자", "매수", "개선",
        ]
        self.negative_keywords = [
            "쇼크", "횡령", "배임", "분쟁", "소송", "적자", "과징금", "이탈",
            "우려", "하락", "감소", "위기", "취소", "매도", "악화",
        ]

    def parse_rss_date(self, raw_date_str: str) -> str:
        if not raw_date_str:
            return "최신 속보"
        try:
            dt = parsedate_to_datetime(raw_date_str)
            kst_dt = dt.astimezone(timezone(timedelta(hours=9)))
            return kst_dt.strftime("%Y년 %m월 %d일 %H시 %M분 업로드")
        except Exception:
            pass
        try:
            match = re.search(r"(\d{4})[-/]?(\d{2})[-/]?(\d{2})\s+(\d{2}):(\d{2})", raw_date_str)
            if match:
                return f"{match.group(1)}년 {match.group(2)}월 {match.group(3)}일 {match.group(4)}시 {match.group(5)}분 업로드"
        except Exception:
            pass
        return "장중 실시간"

    def fetch_news(self, company_name: str) -> list:
        news_items = []
        headers = {"User-Agent": "Mozilla/5.0"}
        urls = [
            f"https://news.google.com/rss/search?q={company_name}+주식&hl=ko&gl=KR&ceid=KR:ko",
            f"https://news.google.com/rss/search?q={company_name}&hl=ko&gl=KR&ceid=KR:ko",
        ]
        seen_titles = set()
        now = datetime.now(timezone.utc)
        seven_days_ago = now - timedelta(days=7)

        for url in urls:
            try:
                resp = requests.get(url, headers=headers, timeout=5)
                if resp.status_code != 200:
                    continue
                feed = feedparser.parse(resp.content)
                for entry in feed.entries:
                    title = entry.get("title", "")
                    published = entry.get("published", "")
                    if not title or not published:
                        continue
                    dt = parsedate_to_datetime(published)
                    if dt < seven_days_ago:
                        continue
                    if title not in seen_titles:
                        seen_titles.add(title)
                        news_items.append({"title": title, "date": self.parse_rss_date(published)})
                    if len(news_items) >= 10:
                        break
            except Exception:
                continue
            if len(news_items) >= 10:
                break
        return news_items

    def score_by_lexicon(self, news_list: list) -> dict:
        raw_score = 0.0
        detected_pos, detected_neg = set(), set()
        for item in news_list:
            headline = item.get("title", "")
            for pos in self.positive_keywords:
                if pos in headline:
                    raw_score += 0.25
                    detected_pos.add(pos)
            for neg in self.negative_keywords:
                if neg in headline:
                    raw_score -= 0.25
                    detected_neg.add(neg)
        score = math.tanh(raw_score)
        if score > 0.15:
            sentiment, reason = "긍정", "최근 뉴스 호재 키워드 우세"
        elif score < -0.15:
            sentiment, reason = "부정", "최근 뉴스 악재 키워드 우세"
        else:
            sentiment, reason = "중립", "뚜렷한 뉴스 방향성 부족"
        return {
            "score": score,
            "reason": reason,
            "sentiment": sentiment,
            "positive_words": sorted(detected_pos),
            "negative_words": sorted(detected_neg),
        }

    def get_news_score(self, company_name: str) -> dict:
        all_news = self.fetch_news(company_name)
        while len(all_news) < 10:
            all_news.append({"title": "장중 속보 없음", "date": "실시간"})
        lex_res = self.score_by_lexicon(all_news[:10])
        return {
            "score": lex_res["score"],
            "reason": lex_res["reason"],
            "sentiment": lex_res["sentiment"],
            "positive_words": lex_res["positive_words"],
            "negative_words": lex_res["negative_words"],
            "news_data": all_news[:10],
        }


# =====================================================================
# 4. 미래 데이터 누수 방지형 팩터 생성
# =====================================================================

def build_rolling_regression_channel(close: pd.Series, window: int, width: float = 1.5) -> pd.DataFrame:
    """각 시점에서 과거 window개 데이터만 사용해 회귀 채널을 계산합니다."""
    trend = np.full(len(close), np.nan)
    upper = np.full(len(close), np.nan)
    lower = np.full(len(close), np.nan)
    values = close.values.astype(float)

    for i in range(window - 1, len(close)):
        y = values[i - window + 1:i + 1]
        x = np.arange(window)
        slope, intercept = np.polyfit(x, y, 1)
        fitted = slope * x + intercept
        residual_std = np.std(y - fitted)
        trend_value = slope * (window - 1) + intercept
        trend[i] = trend_value
        upper[i] = trend_value + width * residual_std
        lower[i] = trend_value - width * residual_std

    return pd.DataFrame({
        "Channel_Trend": trend,
        "Channel_Upper": upper,
        "Channel_Lower": lower,
    }, index=close.index)


def fib_level_to_column(level: float) -> str:
    """피보나치 채널 레벨을 안전한 컬럼명으로 변환합니다."""
    label = f"{float(level):g}".replace("-", "m").replace(".", "_")
    return f"Fib_Channel_{label}"


def _nearest_position_by_date(index: pd.Index, date_value: str) -> int:
    if not date_value:
        raise ValueError("manual 모드에서는 날짜를 입력해야 합니다.")
    ts = pd.Timestamp(date_value)
    index_ts = pd.to_datetime(index)
    diffs = np.abs(index_ts - ts)
    return int(np.argmin(diffs))


def _detect_local_extrema(values: np.ndarray, mode: str, order: int) -> list[int]:
    values = np.asarray(values, dtype=float)
    pivots: list[int] = []
    if len(values) < order * 2 + 1:
        return pivots

    for i in range(order, len(values) - order):
        window = values[i - order:i + order + 1]
        center = values[i]
        if not np.isfinite(center):
            continue
        if mode == "low" and center == np.nanmin(window):
            pivots.append(i)
        elif mode == "high" and center == np.nanmax(window):
            pivots.append(i)
    return pivots


def _choose_two_base_points(values: np.ndarray, pivots: list[int], mode: str, min_sep: int) -> tuple[int, int]:
    n = len(values)
    if len(pivots) < 2:
        first_zone = np.arange(0, max(1, int(n * 0.45)))
        second_zone = np.arange(max(1, int(n * 0.45)), n)
        if mode == "low":
            p1 = int(first_zone[np.nanargmin(values[first_zone])])
            p2 = int(second_zone[np.nanargmin(values[second_zone])])
        else:
            p1 = int(first_zone[np.nanargmax(values[first_zone])])
            p2 = int(second_zone[np.nanargmax(values[second_zone])])
        return min(p1, p2), max(p1, p2)

    best_pair = None
    best_score = -np.inf
    for a_i, p1 in enumerate(pivots[:-1]):
        for p2 in pivots[a_i + 1:]:
            sep = p2 - p1
            if sep < min_sep:
                continue
            distance_score = sep / max(n, 1)
            if mode == "low":
                price_score = -((values[p1] + values[p2]) / 2.0) / max(np.nanmedian(values), 1e-9)
            else:
                price_score = ((values[p1] + values[p2]) / 2.0) / max(np.nanmedian(values), 1e-9)
            score = distance_score + 0.15 * price_score
            if score > best_score:
                best_score = score
                best_pair = (int(p1), int(p2))

    if best_pair is not None:
        return best_pair

    p1, p2 = pivots[0], pivots[-1]
    return int(min(p1, p2)), int(max(p1, p2))


def _manual_fib_anchors(df: pd.DataFrame) -> dict:
    x1 = _nearest_position_by_date(df.index, fib_manual_point1_date)
    x2 = _nearest_position_by_date(df.index, fib_manual_point2_date)
    x3 = _nearest_position_by_date(df.index, fib_manual_point3_date)

    if x2 == x1:
        raise ValueError("피보나치 채널 1번 점과 2번 점의 날짜가 같으면 기준 추세선을 만들 수 없습니다.")

    y1 = float(fib_manual_point1_price) if fib_manual_point1_price is not None else float(df["Low"].iloc[x1])
    y2 = float(fib_manual_point2_price) if fib_manual_point2_price is not None else float(df["Low"].iloc[x2])
    base_at_x3_default = y1 + ((y2 - y1) / (x2 - x1)) * (x3 - x1)
    if fib_manual_point3_price is not None:
        y3 = float(fib_manual_point3_price)
    else:
        y3 = float(df["High"].iloc[x3]) if float(df["Close"].iloc[-1]) >= float(df["Close"].iloc[0]) else float(df["Low"].iloc[x3])
        if abs(y3 - base_at_x3_default) < 1e-9:
            y3 = float(df["High"].iloc[x3])

    return {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "x3": x3, "y3": y3, "mode": "manual"}


def _auto_fib_anchors(df: pd.DataFrame, lookback_bars: int) -> dict:
    source = df[["Open", "High", "Low", "Close"]].dropna().copy()
    if len(source) < 20:
        raise ValueError("피보나치 채널을 만들 데이터가 부족합니다.")

    lookback = min(max(int(lookback_bars), 30), len(source))
    start_abs = len(source) - lookback
    work = source.iloc[start_abs:].copy()
    n = len(work)
    x = np.arange(n, dtype=float)
    close_values = work["Close"].to_numpy(dtype=float)
    low_values = work["Low"].to_numpy(dtype=float)
    high_values = work["High"].to_numpy(dtype=float)

    slope = np.polyfit(x, close_values, 1)[0] if n >= 2 else 0.0
    up_channel = slope >= 0
    base_mode = "low" if up_channel else "high"
    base_values = low_values if up_channel else high_values
    opposite_values = high_values if up_channel else low_values

    order = max(3, min(20, n // 24))
    min_sep = max(10, n // 5)
    pivots = _detect_local_extrema(base_values, base_mode, order)
    p1_rel, p2_rel = _choose_two_base_points(base_values, pivots, base_mode, min_sep)

    if p2_rel == p1_rel:
        p1_rel, p2_rel = 0, n - 1
    if p2_rel < p1_rel:
        p1_rel, p2_rel = p2_rel, p1_rel

    y1 = float(base_values[p1_rel])
    y2 = float(base_values[p2_rel])
    base_slope = (y2 - y1) / max((p2_rel - p1_rel), 1)
    base_line = y1 + base_slope * (x - p1_rel)
    offsets = opposite_values - base_line

    if up_channel:
        valid_offsets = np.where(offsets > 0, offsets, np.nan)
        if np.all(np.isnan(valid_offsets)):
            p3_rel = int(np.nanargmax(np.abs(offsets)))
        else:
            p3_rel = int(np.nanargmax(valid_offsets))
    else:
        valid_offsets = np.where(offsets < 0, offsets, np.nan)
        if np.all(np.isnan(valid_offsets)):
            p3_rel = int(np.nanargmax(np.abs(offsets)))
        else:
            p3_rel = int(np.nanargmin(valid_offsets))

    y3 = float(opposite_values[p3_rel])
    return {
        "x1": int(start_abs + p1_rel), "y1": y1,
        "x2": int(start_abs + p2_rel), "y2": y2,
        "x3": int(start_abs + p3_rel), "y3": y3,
        "mode": "auto_up" if up_channel else "auto_down",
    }


def build_three_point_fibonacci_channel(df: pd.DataFrame, levels: list[float] | None = None) -> tuple[pd.DataFrame, pd.Series, dict]:
    """3점 기준 피보나치 채널을 계산합니다."""
    if levels is None:
        levels = fib_channel_levels
    if len(df) < 3:
        empty = pd.DataFrame(index=df.index)
        return empty, pd.Series(np.nan, index=df.index, name="Fib_Anchor_Mark"), {}

    if str(fib_channel_anchor_mode).lower() == "manual":
        anchors = _manual_fib_anchors(df)
    else:
        anchors = _auto_fib_anchors(df, fib_channel_auto_lookback_bars)

    x_all = np.arange(len(df), dtype=float)
    x1, y1 = float(anchors["x1"]), float(anchors["y1"])
    x2, y2 = float(anchors["x2"]), float(anchors["y2"])
    x3, y3 = float(anchors["x3"]), float(anchors["y3"])

    slope = (y2 - y1) / (x2 - x1)
    base_line = y1 + slope * (x_all - x1)
    base_at_x3 = y1 + slope * (x3 - x1)
    channel_width = y3 - base_at_x3
    if abs(channel_width) < 1e-9:
        channel_width = np.nan

    fib_df = pd.DataFrame(index=df.index)
    for level in levels:
        fib_df[fib_level_to_column(level)] = base_line + channel_width * float(level)

    anchor_mark = pd.Series(np.nan, index=df.index, name="Fib_Anchor_Mark")
    for key_x, key_y in [("x1", "y1"), ("x2", "y2"), ("x3", "y3")]:
        pos = int(anchors[key_x])
        if 0 <= pos < len(anchor_mark):
            anchor_mark.iloc[pos] = float(anchors[key_y])

    anchors["channel_width"] = float(channel_width) if np.isfinite(channel_width) else np.nan
    return fib_df, anchor_mark, anchors


def load_historical_news_scores(df: pd.DataFrame, csv_path: str, live_news_score: float) -> tuple[pd.Series, bool]:
    """날짜별 뉴스 점수가 있으면 병합하고, 없으면 과거는 중립값으로 둡니다.

    반환값의 두 번째 항목은 '실제 과거 뉴스 점수가 있었는지' 여부입니다.
    과거 점수가 없으면 Score_News는 사실상 상수가 되므로 모델 피처에서 제외됩니다.
    """
    scores = pd.Series(0.0, index=df.index, name="Score_News")
    has_history = False

    if os.path.exists(csv_path):
        news_df = pd.read_csv(csv_path)
        if {"date", "score"}.issubset(news_df.columns):
            news_df = news_df.copy()
            news_df["date"] = pd.to_datetime(news_df["date"]).dt.strftime("%Y-%m-%d")
            news_df["score"] = pd.to_numeric(news_df["score"], errors="coerce").fillna(0.0).clip(-1, 1)
            mapper = dict(zip(news_df["date"], news_df["score"]))
            date_key = df.index.strftime("%Y-%m-%d")
            scores = pd.Series([mapper.get(d, 0.0) for d in date_key], index=df.index, name="Score_News")
            has_history = bool((scores != 0.0).any())

    # 실시간 판단용으로 마지막 봉에는 현재 뉴스 점수를 반영합니다.
    # 과거 전체에 현재 뉴스를 주입하지 않는 것이 핵심입니다.
    if len(scores) > 0:
        scores.iloc[-1] = float(np.clip(live_news_score, -1, 1))
    return scores, has_history


def build_target_with_exit_rules(df: pd.DataFrame, lookforward: int, take_profit_pct: float, stop_loss_pct: float) -> pd.Series:
    """향후 기간 내 익절이 손절보다 먼저 발생하면 1, 아니면 0으로 학습 라벨을 만듭니다."""
    target = np.zeros(len(df), dtype=int)
    close = df["Close"].values
    high = df["High"].values
    low = df["Low"].values

    for i in range(len(df) - lookforward):
        entry_price = close[i]
        take_price = entry_price * (1 + take_profit_pct)
        stop_price = entry_price * (1 - stop_loss_pct)
        for j in range(i + 1, i + lookforward + 1):
            stop_hit = low[j] <= stop_price
            take_hit = high[j] >= take_price
            if stop_hit and take_hit:
                # 같은 봉에서 둘 다 닿으면 보수적으로 손절 우선 처리
                target[i] = 0
                break
            if stop_hit:
                target[i] = 0
                break
            if take_hit:
                target[i] = 1
                break
    return pd.Series(target, index=df.index, name="Target")


def build_features(df: pd.DataFrame, channel_window: int, news_score_series: pd.Series) -> pd.DataFrame:
    channel = build_rolling_regression_channel(df["Close"], window=channel_window, width=1.5)
    df = pd.concat([df, channel], axis=1)

    channel_range = (df["Channel_Upper"] - df["Channel_Lower"]).replace(0, np.nan)
    df["Score_Chart"] = (1.0 - ((df["Close"] - df["Channel_Lower"]) / channel_range)).clip(0, 1)

    # 3점 피보나치 채널은 시각화 전용이므로 기본 Score_Fib는 중립값으로 둡니다.
    # use_score_fib_in_model=True일 때만 모델 피처로 사용됩니다.
    df["Score_Fib"] = 0.5
    df["RSI"] = calculate_native_rsi(df["Close"])
    df["ATR"] = calculate_atr(df)
    macd_df = calculate_macd(
        df["Close"],
        fast=trade_rule["macd_fast"],
        slow=trade_rule["macd_slow"],
        signal=trade_rule["macd_signal"],
    )
    df = pd.concat([df, macd_df], axis=1)
    df["EMA_5"] = df["Close"].ewm(span=5, adjust=False, min_periods=5).mean()
    df["EMA_8"] = df["Close"].ewm(span=8, adjust=False, min_periods=8).mean()
    df["EMA_13"] = df["Close"].ewm(span=13, adjust=False, min_periods=13).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False, min_periods=20).mean()
    ma_lines = calculate_ma_lines(df["Close"], fast_window=ma_fast_window, slow_window=ma_slow_window)
    df = pd.concat([df, ma_lines], axis=1)
    df["Score_Indicator"] = ((100 - df["RSI"]) / 100).clip(0, 1)

    volatility = df["Close"].pct_change().rolling(10, min_periods=10).std()
    df["Score_Option"] = (0.5 - volatility * 5).clip(0, 1)
    df["Score_News"] = news_score_series.reindex(df.index).fillna(0.0)

    for col in ["Score_Chart", "Score_Fib", "Score_Indicator", "Score_Option", "Score_News"]:
        df[col] = df[col].fillna(0.5 if col != "Score_News" else 0.0)
    return df


# =====================================================================
# 5. 워크포워드 예측 및 동적 컷오프
# =====================================================================

def make_xgb_model() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=80,
        max_depth=3,
        learning_rate=0.035,
        subsample=0.90,
        colsample_bytree=0.90,
        random_state=42,
        eval_metric="logloss",
    )


def walk_forward_predict(df: pd.DataFrame, features: list, test_start: str, retrain_step: int, purge: int = 0) -> pd.Series:
    """블록 단위 워크포워드 예측.

    purge: 학습셋의 마지막 purge개 행을 제거합니다. 라벨이 lookforward만큼 미래를 보기 때문에,
    학습셋 끝부분 라벨이 예측 블록과 겹쳐 발생하는 경계 누수를 막습니다.
    """
    probs = pd.Series(np.nan, index=df.index, name="Final_Signal")
    test_start_ts = pd.Timestamp(test_start)
    test_positions = np.where(df.index >= test_start_ts)[0]
    if len(test_positions) == 0:
        return probs.fillna(0.0)

    purge = max(int(purge), 0)
    start_pos = test_positions[0]
    for block_start in range(start_pos, len(df), retrain_step):
        block_end = min(block_start + retrain_step, len(df))
        train_end = max(0, block_start - purge)
        train_df = df.iloc[:train_end].copy()
        pred_df = df.iloc[block_start:block_end].copy()

        train_df = train_df.dropna(subset=features + ["Target"])
        if len(train_df) < 200 or train_df["Target"].nunique() < 2:
            probs.iloc[block_start:block_end] = base_prob_cutoff
            continue

        model = make_xgb_model()
        model.fit(train_df[features].values, train_df["Target"].astype(int).values)
        probs.iloc[block_start:block_end] = model.predict_proba(pred_df[features].values)[:, 1]
    return probs.fillna(0.0)


def static_train_predict(df: pd.DataFrame, features: list, test_start: str, purge: int = 0) -> pd.Series:
    purge = max(int(purge), 0)
    train_df = df[df.index < pd.Timestamp(test_start)]
    if purge > 0 and len(train_df) > purge:
        train_df = train_df.iloc[:-purge]
    train_df = train_df.dropna(subset=features + ["Target"])
    test_df = df[df.index >= pd.Timestamp(test_start)]
    probs = pd.Series(np.nan, index=df.index, name="Final_Signal")

    if len(train_df) < 200 or train_df["Target"].nunique() < 2 or len(test_df) == 0:
        return probs.fillna(0.0)

    model = make_xgb_model()
    model.fit(train_df[features].values, train_df["Target"].astype(int).values)
    probs.loc[test_df.index] = model.predict_proba(test_df[features].values)[:, 1]
    return probs.fillna(0.0)


def build_rolling_cutoff(prob_series: pd.Series, window: int, quantile: float, default: float) -> pd.Series:
    cutoffs = np.full(len(prob_series), default, dtype=float)
    vals = prob_series.values
    for i in range(len(vals)):
        start = max(0, i - window)
        history = vals[start:i]
        history = history[~np.isnan(history)]
        history = history[history > 0]
        if len(history) >= 30:
            cutoffs[i] = float(np.quantile(history, quantile))
    return pd.Series(cutoffs, index=prob_series.index, name="Line_Cutoff")


# =====================================================================
# 6. 거래 백테스트 엔진 (공통 유틸)
# =====================================================================

@dataclass
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    entry_price: float
    exit_price: float
    net_return: float
    bars_held: int
    exit_reason: str


def _safe_profit_factor(value: float) -> float:
    if value is None or not np.isfinite(value):
        return 10.0
    return float(value)


def slice_date_window(df: pd.DataFrame, start, end=None) -> pd.DataFrame:
    """시작일 이상, 종료일 미만 조건으로 시계열 구간을 자릅니다."""
    start_ts = pd.Timestamp(start)
    mask = df.index >= start_ts
    if end is not None:
        mask &= df.index < pd.Timestamp(end)
    return df.loc[mask].copy()


def format_date_window(start, end) -> str:
    """종료일 미만 방식의 내부 구간을 사람이 읽는 기간 문자열로 바꿉니다."""
    start_ts = pd.Timestamp(start)
    end_inclusive = pd.Timestamp(end) - pd.Timedelta(days=1)
    return f"{start_ts.date()} ~ {end_inclusive.date()}"


# =====================================================================
# 6-A. MACD 3개 입력값 XGBoost 최적화 엔진
# =====================================================================

macd_parameter_candidates_by_period = {
    "30분": [
        (4, 13, 4), (5, 15, 5), (6, 18, 5), (8, 21, 7), (10, 24, 8), (12, 26, 9),
    ],
    "1시간": [
        (5, 16, 5), (6, 18, 6), (8, 21, 7), (10, 24, 8), (12, 26, 9), (14, 30, 9),
    ],
    "4시간": [
        (6, 18, 5), (8, 21, 7), (10, 24, 8), (12, 26, 9), (14, 30, 9), (16, 35, 12),
    ],
    "1일": [
        (8, 21, 5), (10, 24, 7), (12, 26, 9), (14, 30, 9), (16, 35, 12), (18, 40, 12),
        (10, 30, 9), (12, 35, 9), (15, 40, 10), (20, 50, 12),
    ],
    "5일": [
        (8, 24, 7), (10, 30, 9), (12, 35, 9), (15, 40, 10), (18, 45, 12), (20, 50, 12),
        (24, 60, 15), (12, 26, 9),
    ],
    "20일": [
        (10, 30, 9), (12, 35, 9), (15, 45, 12), (20, 50, 12), (24, 60, 15), (30, 75, 18),
        (12, 26, 9),
    ],
    "60일": [
        (12, 35, 9), (15, 45, 12), (20, 50, 12), (24, 60, 15), (30, 75, 18), (36, 90, 24),
        (12, 26, 9),
    ],
}

# 과적합 방지용 코어 설정 (v8.1+)
MACD_PRIOR = (12, 26, 9)            # 표준 MACD = 사전(prior). 선택의 기준점이자 폴백입니다.
macd_selection_margin = 0.03        # 후보가 prior의 '선택 점수'를 이 값 이상 능가해야 prior 대신 채택합니다.
                                    #   값을 키우면 더 보수적(표준값 고수), 0으로 두면 앵커링 해제(항상 최고점수 채택).
macd_optimizer_min_trades = 5       # 거래 표본이 이보다 적은 후보는 신뢰 불가로 제외(노이즈 방지). 과거값 2.
save_macd_parameter_optimization_table = True


def is_macd_parameter_split_supported(cfg: dict) -> bool:
    """2010~2023 최적화 및 2024~2025 최종 테스트를 적용할 수 있는 봉인지 판단합니다."""
    return bool(cfg.get("interval") in ["1d", "1wk"])


def get_macd_parameter_candidates(period: str) -> list[tuple[int, int, int]]:
    """홀딩기간별 MACD 후보군을 반환합니다. fast < slow 조건을 강제합니다."""
    raw_candidates = macd_parameter_candidates_by_period.get(period, macd_parameter_candidates_by_period["1일"])
    candidates: list[tuple[int, int, int]] = []
    for fast, slow, signal in raw_candidates:
        fast, slow, signal = int(fast), int(slow), int(signal)
        if fast >= 2 and slow > fast and signal >= 2:
            candidates.append((fast, slow, signal))
    return sorted(set(candidates), key=lambda x: (x[0], x[1], x[2]))


def apply_macd_parameters(df: pd.DataFrame, fast: int, slow: int, signal: int) -> pd.DataFrame:
    """기존 데이터프레임에 MACD 내부 3개 값을 적용해 관련 컬럼을 재계산합니다."""
    out = df.copy()
    for col in ["EMA_Fast", "EMA_Slow", "MACD", "MACD_Signal", "MACD_Hist"]:
        if col in out.columns:
            out = out.drop(columns=[col])
    macd_df = calculate_macd(out["Close"], fast=fast, slow=slow, signal=signal)
    out = pd.concat([out, macd_df], axis=1)
    out["Applied_MACD_Fast_Length"] = int(fast)
    out["Applied_MACD_Slow_Length"] = int(slow)
    out["Applied_MACD_Signal_Length"] = int(signal)
    return out


def build_macd_xgb_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """XGBoost가 MACD 상태를 학습할 수 있도록 MACD 중심 피처를 생성합니다."""
    out = df.copy()
    close = out["Close"].replace(0, np.nan)
    volume_ma = out["Volume"].rolling(20, min_periods=5).mean().replace(0, np.nan)
    out["MACD_Pct"] = out["MACD"] / close
    out["MACD_Signal_Pct"] = out["MACD_Signal"] / close
    out["MACD_Hist_Pct"] = out["MACD_Hist"] / close
    out["MACD_Delta_Pct"] = out["MACD"].diff() / close
    out["MACD_Hist_Delta_Pct"] = out["MACD_Hist"].diff() / close
    out["MACD_Above_Signal"] = (out["MACD"] > out["MACD_Signal"]).astype(float)
    out["MACD_Above_Zero"] = (out["MACD"] > 0).astype(float)
    out["MACD_Cross_Up"] = ((out["MACD"].shift(1) <= out["MACD_Signal"].shift(1)) & (out["MACD"] > out["MACD_Signal"])).astype(float)
    out["MACD_Cross_Down"] = ((out["MACD"].shift(1) >= out["MACD_Signal"].shift(1)) & (out["MACD"] < out["MACD_Signal"])).astype(float)
    out["EMA_Fast_Distance"] = (out["Close"] - out["EMA_Fast"]) / close
    out["EMA_Slow_Distance"] = (out["Close"] - out["EMA_Slow"]) / close
    out["ATR_Pct"] = out["ATR"] / close
    out["Volume_Ratio"] = out["Volume"] / volume_ma
    feature_cols = [
        "MACD_Pct", "MACD_Signal_Pct", "MACD_Hist_Pct", "MACD_Delta_Pct", "MACD_Hist_Delta_Pct",
        "MACD_Above_Signal", "MACD_Above_Zero", "MACD_Cross_Up", "MACD_Cross_Down",
        "EMA_Fast_Distance", "EMA_Slow_Distance", "RSI", "ATR_Pct", "Volume_Ratio",
        "Score_Chart", "Score_Indicator", "Score_Option", "Score_News",
    ]
    if use_score_fib_in_model and "Score_Fib" in out.columns:
        feature_cols.append("Score_Fib")

    if ENABLE_WMA_FEATURES:
        w20 = _wma(close, 20)
        out["WMA_Ratio"] = close / w20 - 1.0            # 가격이 WMA 위/아래 얼마나
        out["WMA_Slope"] = w20 / w20.shift(5) - 1.0      # WMA 추세 방향(5봉)
        out["WMA_Fast_Slow"] = _wma(close, 10) / _wma(close, 30) - 1.0  # 빠른/느린 WMA 정렬
        feature_cols += ["WMA_Ratio", "WMA_Slope", "WMA_Fast_Slow"]

    # 과거 뉴스 점수가 실제로 없으면 Score_News는 마지막 봉 외에는 모두 0인 상수에 가깝습니다.
    # 이런 죽은 피처는 모델 입력에서 제외합니다.
    if "Score_News" in feature_cols and len(out) > 1 and out["Score_News"].iloc[:-1].nunique() <= 1:
        feature_cols.remove("Score_News")

    out[feature_cols] = out[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out, feature_cols


def add_macd_xgb_predictions(df: pd.DataFrame, features: list[str], prediction_start: str, retrain_step: int, walk_forward: bool = True, purge: int = 0) -> pd.DataFrame:
    """MACD 피처 기반 XGBoost 예측 확률과 동적 컷오프를 추가합니다."""
    out = df.copy()
    if walk_forward:
        out["Final_Signal"] = walk_forward_predict(out, features, prediction_start, retrain_step, purge=purge)
    else:
        out["Final_Signal"] = static_train_predict(out, features, prediction_start, purge=purge)
    out["Line_Cutoff"] = build_rolling_cutoff(
        out["Final_Signal"],
        window=prob_cutoff_window,
        quantile=prob_cutoff_quantile,
        default=base_prob_cutoff,
    )
    return out


# Bollinger Band fixed inputs from the user's reference image.
BOLLINGER_LENGTH = 20
BOLLINGER_MA_TYPE = "SMA"
BOLLINGER_SOURCE = "Close"
BOLLINGER_STD_MULTIPLIER = 2.0
BOLLINGER_OFFSET = 0

# 볼린저밴드 매수 신호 사용 여부.
# True(기본)면 기존과 동일하게 MACD/XGBoost 매수와 볼린저 하단 회복 매수를 합집합으로 사용합니다.
# False면 매수 신호를 MACD/XGBoost 단독으로 제한합니다(검증 하네스의 MACD-only 베이스라인용).
# 어느 경우든 볼린저 상단 돌파 '청산' 보호 규칙(_apply_bollinger_exit_override)은 동일하게 적용됩니다.
ENABLE_BOLLINGER_BUY = True

# True면 build_macd_xgb_features가 WMA(가중이동평균) 기반 추세 피처를 모델 입력에 추가합니다.
# 기본 False → 기존 피처셋과 동일(동작 불변). 전략 A/B에서 토글로 사용.
ENABLE_WMA_FEATURES = False


def _wma(series: pd.Series, length: int) -> pd.Series:
    """선형 가중 이동평균(최근 봉에 큰 가중). 인과적(미래 미사용)."""
    w = np.arange(1, length + 1, dtype=float)
    return series.rolling(length, min_periods=length).apply(lambda x: np.dot(x, w) / w.sum(), raw=True)


def add_bollinger_band_signals(df: pd.DataFrame) -> pd.DataFrame:
    """이미지 설정값(길이 20, SMA, 종가, 표준편차 2, 오프셋 0)으로 볼린저밴드와 별도 매수·매도 신호를 추가합니다."""
    out = df.copy()
    source = out[BOLLINGER_SOURCE].astype(float)
    basis = source.rolling(BOLLINGER_LENGTH, min_periods=BOLLINGER_LENGTH).mean()
    deviation = source.rolling(BOLLINGER_LENGTH, min_periods=BOLLINGER_LENGTH).std(ddof=0) * BOLLINGER_STD_MULTIPLIER

    out["BB_Middle"] = basis.shift(BOLLINGER_OFFSET)
    out["BB_Upper"] = (basis + deviation).shift(BOLLINGER_OFFSET)
    out["BB_Lower"] = (basis - deviation).shift(BOLLINGER_OFFSET)

    prev_source = source.shift(1)
    prev_lower = out["BB_Lower"].shift(1)
    prev_upper = out["BB_Upper"].shift(1)

    # 매수: 종가가 하단밴드 아래에 있다가 다시 하단밴드를 상향 돌파할 때.
    out["Bollinger_Buy_Signal"] = ((prev_source < prev_lower) & (source >= out["BB_Lower"])).fillna(False)
    # 매도: 종가가 상단밴드를 상향 돌파할 때.
    out["Bollinger_Sell_Signal"] = ((prev_source <= prev_upper) & (source > out["BB_Upper"])).fillna(False)
    return out


def build_macd_strategy_signals(df_test: pd.DataFrame, strategy_profile: dict) -> pd.DataFrame:
    """MACD/XGBoost 매수 신호와 볼린저밴드 신호를 별도 보존한 뒤 합집합 매수 신호를 생성합니다."""
    df_test = add_bollinger_band_signals(df_test)
    macd_cross_up = (df_test["MACD"].shift(1) <= df_test["MACD_Signal"].shift(1)) & (df_test["MACD"] > df_test["MACD_Signal"])
    hist_turn_up = (df_test["MACD_Hist"] > df_test["MACD_Hist"].shift(1)) & (df_test["MACD_Hist"] > 0)
    zero_reclaim = (df_test["MACD"].shift(1) <= 0) & (df_test["MACD"] > 0)
    macd_recovery = macd_cross_up | hist_turn_up | zero_reclaim
    xgb_filter = df_test["Final_Signal"] >= df_test["Line_Cutoff"]
    rsi_lo = float(strategy_profile.get("rsi_entry_low", 25))
    rsi_hi = float(strategy_profile.get("rsi_entry_high", 78))
    rsi_filter = df_test["RSI"].between(rsi_lo, rsi_hi)
    chart_filter = df_test["Score_Chart"] >= float(strategy_profile.get("macd_chart_floor_filter", 0.15))
    raw_signal = (xgb_filter & macd_recovery & rsi_filter & chart_filter).fillna(False)

    approved = []
    consecutive = 0
    max_consecutive = int(strategy_profile.get("max_consecutive_signals", 3))
    for value in raw_signal.values:
        if bool(value):
            consecutive += 1
            approved.append(consecutive <= max_consecutive)
        else:
            consecutive = 0
            approved.append(False)

    macd_xgb_buy_signal = pd.Series(approved, index=df_test.index).fillna(False)
    bollinger_buy_signal = df_test["Bollinger_Buy_Signal"].fillna(False)

    df_test["Raw_Buy_Signal"] = raw_signal
    df_test["Momentum_Filter"] = macd_recovery.fillna(False)
    df_test["MACD_XGB_Buy_Signal"] = macd_xgb_buy_signal
    if ENABLE_BOLLINGER_BUY:
        bb_sig = bollinger_buy_signal
        if strategy_profile.get("bb_regime_filter", False):
            ma_len = int(strategy_profile.get("bb_regime_ma", 200))
            regime_ma = df_test["Close"].rolling(ma_len, min_periods=ma_len).mean()
            regime_up = (df_test["Close"] > regime_ma).fillna(False)
            bb_sig = (bb_sig & regime_up).fillna(False)
        df_test["Buy_Signal"] = (macd_xgb_buy_signal | bb_sig).fillna(False)
        df_test["Buy_Signal_Source"] = np.select(
            [macd_xgb_buy_signal & bb_sig, macd_xgb_buy_signal, bb_sig],
            ["MACD_XGB+BOLLINGER", "MACD_XGB", "BOLLINGER"],
            default=""
        )
    else:
        df_test["Buy_Signal"] = macd_xgb_buy_signal.fillna(False)
        df_test["Buy_Signal_Source"] = np.where(macd_xgb_buy_signal, "MACD_XGB", "")
    return df_test


def score_macd_parameter_candidate(metrics: dict) -> float:
    """MACD 후보 조합의 백테스트 결과를 단일 점수로 환산합니다."""
    trade_count = int(metrics.get("trade_count", 0))
    if trade_count < int(macd_optimizer_min_trades):
        return -np.inf
    cumulative_return = float(metrics.get("cumulative_return", 0.0))
    average_return = float(metrics.get("average_return", 0.0))
    win_rate = float(metrics.get("win_rate", 0.0))
    max_drawdown = abs(float(metrics.get("max_drawdown", 0.0)))
    profit_factor = min(_safe_profit_factor(metrics.get("profit_factor", 0.0)), 5.0)
    # 단일 구간 누적수익률(노이즈가 큼) 의존을 낮추고, 거래당 기대값·승률·손익비를 함께 반영합니다.
    # MDD 페널티를 강화해 '한 번 크게 먹은 운 좋은 곡선'을 과대평가하지 않도록 합니다.
    trade_bonus = min(trade_count, 20) * 0.001
    return (
        0.55 * cumulative_return
        + 0.80 * average_return
        + 0.15 * win_rate
        + 0.03 * profit_factor
        + trade_bonus
        - 0.70 * max_drawdown
    )


def optimize_macd_parameters_with_xgboost(
    df_source: pd.DataFrame,
    period: str,
    strategy_profile: dict,
    max_holding_bars: int,
    prediction_start: str,
    optimization_start,
    optimization_end,
    final_test_start,
    final_test_end,
) -> tuple[tuple[int, int, int], pd.DataFrame, pd.DataFrame, dict, list[str]]:
    """후보 MACD 3개 값을 XGBoost 예측과 백테스트로 평가하고 최종 테스트 데이터프레임을 반환합니다."""
    candidates = get_macd_parameter_candidates(period)
    if tuple(int(x) for x in MACD_PRIOR) not in candidates:
        candidates = candidates + [tuple(int(x) for x in MACD_PRIOR)]  # prior가 후보에 없으면 추가
    purge_bars = int(config.get(period, {}).get("lookforward", 0))
    rows = []
    best_score = -np.inf
    best_params = candidates[0]
    best_opt_metrics: dict = {}
    score_by_params: dict = {}
    metrics_by_params: dict = {}

    for fast, slow, signal in candidates:
        candidate_full = apply_macd_parameters(df_source, fast, slow, signal)
        candidate_full, candidate_features = build_macd_xgb_features(candidate_full)
        candidate_full = add_macd_xgb_predictions(candidate_full, candidate_features, prediction_start, retrain_every, walk_forward=True, purge=purge_bars)
        candidate_opt = slice_date_window(candidate_full, optimization_start, optimization_end)
        if candidate_opt.empty:
            continue
        candidate_opt = build_macd_strategy_signals(candidate_opt, strategy_profile)
        _, candidate_trades, candidate_metrics = run_trade_backtest(candidate_opt, max_holding_bars=max_holding_bars, strategy_profile=strategy_profile)
        score = score_macd_parameter_candidate(candidate_metrics)
        _key = (int(fast), int(slow), int(signal))
        score_by_params[_key] = float(score) if np.isfinite(score) else float("-inf")
        metrics_by_params[_key] = candidate_metrics
        rows.append({
            "macd_fast_length": int(fast),
            "macd_slow_length": int(slow),
            "macd_signal_length": int(signal),
            "buy_signal_count": int(candidate_opt.get("Buy_Signal", pd.Series(False, index=candidate_opt.index)).sum()),
            "trade_count": int(candidate_metrics.get("trade_count", 0)),
            "win_rate": float(candidate_metrics.get("win_rate", 0.0)),
            "cumulative_return": float(candidate_metrics.get("cumulative_return", 0.0)),
            "average_return": float(candidate_metrics.get("average_return", 0.0)),
            "max_drawdown": float(candidate_metrics.get("max_drawdown", 0.0)),
            "profit_factor": _safe_profit_factor(candidate_metrics.get("profit_factor", 0.0)),
            "score": float(score) if np.isfinite(score) else -999999.0,
        })
        if score > best_score:
            best_score = score
            best_params = (int(fast), int(slow), int(signal))
            best_opt_metrics = candidate_metrics

    result_table = pd.DataFrame(rows)
    if result_table.empty:
        raise RuntimeError("MACD 후보 조합 평가 결과가 없습니다. 데이터 기간과 후보군을 확인하십시오.")
    result_table = result_table.sort_values(["score", "cumulative_return"], ascending=[False, False]).reset_index(drop=True)

    # --- 사전(prior) 앵커링: 표준 12·26·9를 'margin 이상' 능가하지 못하면 prior를 채택해 과적합을 억제 ---
    anchored_to_prior = False
    prior_key = tuple(int(x) for x in MACD_PRIOR)
    prior_score = score_by_params.get(prior_key, float("-inf"))
    if score_by_params:
        best_key = max(score_by_params, key=lambda k: score_by_params[k])
        if np.isfinite(prior_score) and best_key != prior_key and \
                score_by_params[best_key] < prior_score + float(macd_selection_margin):
            best_key = prior_key
            anchored_to_prior = True
        if np.isfinite(score_by_params.get(best_key, float("-inf"))):
            best_params = best_key
            best_opt_metrics = metrics_by_params[best_key]
            best_score = score_by_params[best_key]
    strategy_profile["macd_anchored_to_prior"] = bool(anchored_to_prior)

    if not np.isfinite(best_score):
        fallback = result_table.sort_values(["cumulative_return", "trade_count"], ascending=[False, False]).iloc[0]
        best_params = (int(fallback["macd_fast_length"]), int(fallback["macd_slow_length"]), int(fallback["macd_signal_length"]))
        best_opt_metrics = {
            "trade_count": int(fallback["trade_count"]),
            "win_rate": float(fallback["win_rate"]),
            "cumulative_return": float(fallback["cumulative_return"]),
            "average_return": float(fallback["average_return"]),
            "max_drawdown": float(fallback["max_drawdown"]),
            "profit_factor": float(fallback["profit_factor"]),
            "average_bars_held": 0.0,
        }

    fast, slow, signal = best_params
    final_full = apply_macd_parameters(df_source, fast, slow, signal)
    final_full, final_features = build_macd_xgb_features(final_full)
    # 최종 테스트는 선택된 MACD 값만 고정하고, 장기 일봉·주봉은 최종 테스트 직전까지만 학습한 정적 모델로 평가합니다.
    final_walk_forward = not is_macd_parameter_split_supported(config.get(period, {}))
    final_prediction_start = final_test_start
    final_full = add_macd_xgb_predictions(final_full, final_features, final_prediction_start, retrain_every, walk_forward=final_walk_forward, purge=purge_bars)
    final_test = slice_date_window(final_full, final_test_start, final_test_end)
    if final_test.empty:
        raise RuntimeError("최종 테스트 구간 데이터가 없습니다. 기간 설정을 확인하십시오.")
    final_test = build_macd_strategy_signals(final_test, strategy_profile)
    return best_params, final_test, result_table, best_opt_metrics, final_features


def run_trade_backtest(df_test: pd.DataFrame, max_holding_bars: int, strategy_profile: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = df_test.copy()
    df["Entry_Mark"] = np.nan
    df["MACD_Exit_Mark"] = np.nan
    df["Intraday_Exit_Mark"] = np.nan
    df["Time_Exit_Mark"] = np.nan
    df["Bollinger_Exit_Mark"] = np.nan
    df["MACD_XGB_Buy_Mark"] = np.where(df.get("MACD_XGB_Buy_Signal", False), df["Low"] * 0.965, np.nan)
    df["Bollinger_Buy_Mark"] = np.where(df.get("Bollinger_Buy_Signal", False), df["Low"] * 0.950, np.nan)
    df["Bollinger_Sell_Signal_Mark"] = np.where(df.get("Bollinger_Sell_Signal", False), df["High"] * 1.050, np.nan)

    trades: list[Trade] = []
    i = 0
    n = len(df)

    fee = strategy_profile["fee_rate"]
    slip = strategy_profile["slippage_rate"]

    while i < n - 1:
        if not bool(df["Buy_Signal"].iloc[i]):
            i += 1
            continue

        entry_idx = i + 1
        entry_date = df.index[entry_idx]
        entry_price = float(df["Open"].iloc[entry_idx]) * (1 + slip)
        entry_price_after_fee = entry_price * (1 + fee)
        highest_high = float(df["High"].iloc[entry_idx])
        exit_idx = min(entry_idx + max_holding_bars, n - 1)
        exit_price = float(df["Close"].iloc[exit_idx]) * (1 - slip)
        exit_reason = "TIME_EXIT"

        if strategy_profile["exit_mode"] == "intraday_atr_ema":
            exit_idx, exit_price, exit_reason = _simulate_intraday_exit(
                df, entry_idx, max_holding_bars, entry_price, highest_high, strategy_profile, slip
            )
        else:
            exit_idx, exit_price, exit_reason = _simulate_macd_shoulder_exit(
                df, entry_idx, max_holding_bars, entry_price, highest_high, strategy_profile, slip
            )

        exit_idx, exit_price, exit_reason = _apply_bollinger_exit_override(
            df, entry_idx, exit_idx, exit_price, exit_reason, slip
        )

        exit_date = df.index[exit_idx]
        exit_price_after_fee = exit_price * (1 - fee)
        net_return = (exit_price_after_fee / entry_price_after_fee) - 1
        bars_held = exit_idx - entry_idx + 1

        trades.append(Trade(entry_date, exit_date, entry_price, exit_price, net_return, bars_held, exit_reason))
        df.loc[entry_date, "Entry_Mark"] = df.loc[entry_date, "Low"] * 0.985
        if "MACD" in exit_reason:
            df.loc[exit_date, "MACD_Exit_Mark"] = df.loc[exit_date, "High"] * 1.035
        elif "INTRADAY" in exit_reason:
            df.loc[exit_date, "Intraday_Exit_Mark"] = df.loc[exit_date, "High"] * 1.035
        elif "BOLLINGER" in exit_reason:
            df.loc[exit_date, "Bollinger_Exit_Mark"] = df.loc[exit_date, "High"] * 1.055
        elif exit_reason == "TIME_EXIT":
            df.loc[exit_date, "Time_Exit_Mark"] = df.loc[exit_date, "High"] * 1.030

        i = exit_idx + 1

    trades_df = pd.DataFrame([t.__dict__ for t in trades])
    metrics = calculate_trade_metrics(trades_df)
    return df, trades_df, metrics


def _apply_bollinger_exit_override(df: pd.DataFrame, entry_idx: int, exit_idx: int, exit_price: float, exit_reason: str, slip: float):
    """기존 청산 후보보다 먼저 발생한 볼린저밴드 상단 돌파 매도 신호를 합집합 청산 조건으로 반영합니다."""
    if "Bollinger_Sell_Signal" not in df.columns:
        return exit_idx, exit_price, exit_reason
    search_end = min(int(exit_idx), len(df) - 1)
    for j in range(int(entry_idx), search_end + 1):
        if bool(df["Bollinger_Sell_Signal"].iloc[j]):
            return j, float(df["Close"].iloc[j]) * (1 - slip), "BOLLINGER_UPPER_BREAK_EXIT"
    return exit_idx, exit_price, exit_reason


def _simulate_intraday_exit(df: pd.DataFrame, entry_idx: int, max_holding_bars: int, entry_price: float, highest_high: float, strategy_profile: dict, slip: float):
    """30분·1시간 전용: ATR 트레일링과 EMA 이탈로 단기 어깨를 잡습니다."""
    n = len(df)
    stop_loss_pct = strategy_profile["stop_loss_pct"]
    profit_activation_pct = strategy_profile["profit_activation_pct"]
    atr_initial_mult = strategy_profile["atr_initial_stop_mult"]
    atr_trail_mult = strategy_profile["atr_trail_mult"]
    ema_col = strategy_profile["ema_exit_col"]
    min_hold = int(strategy_profile["min_holding_bars_before_exit"])

    fixed_stop = entry_price * (1 - stop_loss_pct)
    exit_idx = min(entry_idx + max_holding_bars, n - 1)
    exit_price = float(df["Close"].iloc[exit_idx]) * (1 - slip)
    exit_reason = "TIME_EXIT"
    trail_armed = False

    for j in range(entry_idx, min(entry_idx + max_holding_bars, n - 1) + 1):
        high = float(df["High"].iloc[j])
        low = float(df["Low"].iloc[j])
        close = float(df["Close"].iloc[j])
        atr = float(df["ATR"].iloc[j]) if pd.notna(df["ATR"].iloc[j]) else entry_price * stop_loss_pct
        highest_high = max(highest_high, high)
        peak_profit = (highest_high / entry_price) - 1
        current_profit = (close / entry_price) - 1
        bars_held_now = j - entry_idx + 1

        atr_initial_stop = entry_price - atr * atr_initial_mult
        initial_stop = max(fixed_stop, atr_initial_stop)
        if low <= initial_stop and not trail_armed:
            return j, initial_stop * (1 - slip), "INTRADAY_INITIAL_STOP"

        if peak_profit >= profit_activation_pct:
            trail_armed = True

        if not trail_armed or bars_held_now < min_hold:
            continue

        trail_stop = highest_high - atr * atr_trail_mult
        if low <= trail_stop and current_profit > 0:
            return j, trail_stop * (1 - slip), "INTRADAY_ATR_TRAIL_EXIT"

        ema_now = float(df[ema_col].iloc[j]) if pd.notna(df[ema_col].iloc[j]) else np.nan
        ema_prev = float(df[ema_col].iloc[j - 1]) if j > 0 and pd.notna(df[ema_col].iloc[j - 1]) else np.nan
        close_prev = float(df["Close"].iloc[j - 1]) if j > 0 else np.nan
        ema_break = pd.notna(ema_now) and pd.notna(ema_prev) and close_prev >= ema_prev and close < ema_now
        if ema_break and current_profit > 0:
            return j, close * (1 - slip), "INTRADAY_EMA_BREAK_EXIT"

    return exit_idx, exit_price, exit_reason


def _simulate_macd_shoulder_exit(df: pd.DataFrame, entry_idx: int, max_holding_bars: int, entry_price: float, highest_high: float, strategy_profile: dict, slip: float):
    """4시간 이상 전용: MACD 12·26·9 기반 어깨 매도."""
    n = len(df)
    stop_loss_pct = strategy_profile["stop_loss_pct"]
    profit_activation_pct = strategy_profile["profit_activation_pct"]
    shoulder_drawdown_pct = strategy_profile["shoulder_drawdown_pct"]
    hist_weak_bars = int(strategy_profile["hist_weak_bars"])
    min_holding_bars_before_macd_exit = int(strategy_profile["min_holding_bars_before_macd_exit"])
    fixed_stop_price = entry_price * (1 - stop_loss_pct)
    macd_exit_armed = False

    exit_idx = min(entry_idx + max_holding_bars, n - 1)
    exit_price = float(df["Close"].iloc[exit_idx]) * (1 - slip)
    exit_reason = "TIME_EXIT"

    for j in range(entry_idx, min(entry_idx + max_holding_bars, n - 1) + 1):
        high = float(df["High"].iloc[j])
        low = float(df["Low"].iloc[j])
        close = float(df["Close"].iloc[j])
        highest_high = max(highest_high, high)
        peak_profit = max((highest_high / entry_price) - 1, 0)
        current_profit = (close / entry_price) - 1
        drawdown_from_peak = (close / highest_high) - 1 if highest_high > 0 else 0.0
        bars_held_now = j - entry_idx + 1

        if peak_profit >= profit_activation_pct:
            macd_exit_armed = True

        if low <= fixed_stop_price and not macd_exit_armed:
            return j, fixed_stop_price * (1 - slip), "INITIAL_STOP"

        if low <= entry_price * (1 - stop_loss_pct) and macd_exit_armed and current_profit < 0:
            return j, entry_price * (1 - stop_loss_pct) * (1 - slip), "PROFIT_GAVE_BACK_STOP"

        if not macd_exit_armed or bars_held_now < min_holding_bars_before_macd_exit:
            continue

        macd_now = float(df["MACD"].iloc[j]) if pd.notna(df["MACD"].iloc[j]) else np.nan
        signal_now = float(df["MACD_Signal"].iloc[j]) if pd.notna(df["MACD_Signal"].iloc[j]) else np.nan
        macd_prev = float(df["MACD"].iloc[j - 1]) if j > 0 and pd.notna(df["MACD"].iloc[j - 1]) else np.nan
        signal_prev = float(df["MACD_Signal"].iloc[j - 1]) if j > 0 and pd.notna(df["MACD_Signal"].iloc[j - 1]) else np.nan

        dead_cross = pd.notna(macd_now) and pd.notna(signal_now) and pd.notna(macd_prev) and pd.notna(signal_prev) and macd_prev >= signal_prev and macd_now < signal_now
        zero_break = pd.notna(macd_now) and pd.notna(macd_prev) and macd_prev >= 0 and macd_now < 0 and current_profit > 0

        hist_weak = False
        if j - hist_weak_bars >= 0:
            recent_hist = df["MACD_Hist"].iloc[j - hist_weak_bars:j + 1].astype(float)
            if recent_hist.notna().all():
                hist_weak = bool(all(recent_hist.iloc[k] < recent_hist.iloc[k - 1] for k in range(1, len(recent_hist))))

        shoulder_pullback = drawdown_from_peak <= -shoulder_drawdown_pct
        if shoulder_pullback and hist_weak and current_profit > 0:
            return j, close * (1 - slip), "MACD_HIST_WEAK_EXIT"
        if dead_cross and current_profit > 0:
            return j, close * (1 - slip), "MACD_DEAD_CROSS_EXIT"
        if zero_break:
            return j, close * (1 - slip), "MACD_ZERO_BREAK_EXIT"

    return exit_idx, exit_price, exit_reason


def calculate_trade_metrics(trades_df: pd.DataFrame) -> dict:
    if trades_df.empty:
        return {
            "trade_count": 0,
            "win_rate": 0.0,
            "cumulative_return": 0.0,
            "average_return": 0.0,
            "max_drawdown": 0.0,
            "profit_factor": 0.0,
            "average_bars_held": 0.0,
        }

    returns = trades_df["net_return"].astype(float)
    equity = (1 + returns).cumprod()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    gross_profit = returns[returns > 0].sum()
    gross_loss = abs(returns[returns < 0].sum())

    return {
        "trade_count": int(len(trades_df)),
        "win_rate": float((returns > 0).mean()),
        "cumulative_return": float(equity.iloc[-1] - 1),
        "average_return": float(returns.mean()),
        "max_drawdown": float(drawdown.min()),
        "profit_factor": float(gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0),
        "average_bars_held": float(trades_df["bars_held"].mean()),
    }


# =====================================================================
# 7. 시각화 및 리포트
# =====================================================================

def render_dashboard(df_test: pd.DataFrame, stock_name: str, holding_period: str, real_candle_spec: str) -> None:
    korean_style = mpf.make_mpf_style(
        marketcolors=mpf.make_marketcolors(up="red", down="blue", inherit=True),
        gridcolor="#f0f0f0",
        rc={"font.family": korean_font_family, "axes.unicode_minus": False},
    )

    apds = [
        mpf.make_addplot(df_test["Channel_Lower"], color="green", linestyle="--", width=1.0, panel=0),
        mpf.make_addplot(df_test["Channel_Upper"], color="red", linestyle="--", width=1.0, panel=0),
        mpf.make_addplot(df_test["Channel_Trend"], color="purple", linestyle=":", width=0.9, alpha=0.6, panel=0),
    ]
    if "BB_Lower" in df_test.columns and not df_test["BB_Lower"].isna().all():
        apds.append(mpf.make_addplot(df_test["BB_Lower"], color="#00bcd4", linestyle="--", width=1.05, panel=0))
    if "BB_Middle" in df_test.columns and not df_test["BB_Middle"].isna().all():
        apds.append(mpf.make_addplot(df_test["BB_Middle"], color="#607d8b", linestyle=":", width=0.95, panel=0))
    if "BB_Upper" in df_test.columns and not df_test["BB_Upper"].isna().all():
        apds.append(mpf.make_addplot(df_test["BB_Upper"], color="#ff9800", linestyle="--", width=1.05, panel=0))

    if show_ma_10_30:
        if "MA_10" in df_test.columns and not df_test["MA_10"].isna().all():
            apds.append(mpf.make_addplot(df_test["MA_10"], color="#111111", width=1.15, panel=0))
        if "MA_30" in df_test.columns and not df_test["MA_30"].isna().all():
            apds.append(mpf.make_addplot(df_test["MA_30"], color="#ff7f0e", width=1.15, panel=0))

    if show_fibonacci_channel:
        fib_colors = {-0.5: "#6c757d", 0.0: "#b42b5f", 0.5: "#b42b5f", 1.0: "#b42b5f", 1.5: "#b42b5f", 2.0: "#b42b5f"}
        try:
            fib_channel_df, fib_anchor_mark, fib_anchor_info = build_three_point_fibonacci_channel(df_test, fib_channel_levels)
            for level in fib_channel_levels:
                col = fib_level_to_column(level)
                if col in fib_channel_df.columns and not fib_channel_df[col].isna().all():
                    apds.append(
                        mpf.make_addplot(
                            fib_channel_df[col],
                            color=fib_colors.get(float(level), "#b42b5f"),
                            linestyle="-",
                            width=1.15 if float(level) in [0.0, 1.0] else 0.95,
                            alpha=0.78 if float(level) in [0.0, 1.0] else 0.60,
                            panel=0,
                        )
                    )
            if show_fib_anchor_points and not fib_anchor_mark.isna().all():
                apds.append(
                    mpf.make_addplot(
                        fib_anchor_mark,
                        type="scatter",
                        markersize=95,
                        marker="o",
                        color="#b42b5f",
                        panel=0,
                    )
                )
        except Exception as fib_error:
            print(f"[경고] 3점 피보나치 채널 생성 실패: {fib_error}")

    apds.extend([
        mpf.make_addplot(
            df_test["Final_Signal"],
            type="bar",
            color=[
                "#7b1fa2" if bool(m) and bool(bb) else "darkblue" if bool(m) else "#0097a7" if bool(bb) else "gray"
                for m, bb in zip(
                    df_test.get("MACD_XGB_Buy_Signal", pd.Series(False, index=df_test.index)),
                    df_test.get("Bollinger_Buy_Signal", pd.Series(False, index=df_test.index)),
                )
            ],
            panel=1,
            ylabel="XGB Prob",
        ),
        mpf.make_addplot(df_test["Line_Cutoff"], color="#ff9f43", linestyle="--", width=1.1, panel=1),
        mpf.make_addplot(df_test["MACD"], color="purple", width=1.0, panel=2, ylabel="MACD"),
        mpf.make_addplot(df_test["MACD_Signal"], color="orange", width=1.0, panel=2),
        mpf.make_addplot(df_test["MACD_Hist"], type="bar", color="gray", alpha=0.35, panel=2),
    ])

    if "MACD_XGB_Buy_Mark" in df_test.columns and not df_test["MACD_XGB_Buy_Mark"].isna().all():
        apds.append(mpf.make_addplot(df_test["MACD_XGB_Buy_Mark"], type="scatter", markersize=85, marker="^", color="darkblue", panel=0))
    if "Bollinger_Buy_Mark" in df_test.columns and not df_test["Bollinger_Buy_Mark"].isna().all():
        apds.append(mpf.make_addplot(df_test["Bollinger_Buy_Mark"], type="scatter", markersize=95, marker="^", color="#00bcd4", panel=0))
    if "Bollinger_Sell_Signal_Mark" in df_test.columns and not df_test["Bollinger_Sell_Signal_Mark"].isna().all():
        apds.append(mpf.make_addplot(df_test["Bollinger_Sell_Signal_Mark"], type="scatter", markersize=105, marker="v", color="#ff9800", panel=0))

    if not df_test["Entry_Mark"].isna().all():
        apds.append(mpf.make_addplot(df_test["Entry_Mark"], type="scatter", markersize=80, marker="^", color="red", panel=0))
    if "MACD_Exit_Mark" in df_test.columns and not df_test["MACD_Exit_Mark"].isna().all():
        apds.append(mpf.make_addplot(df_test["MACD_Exit_Mark"], type="scatter", markersize=110, marker="v", color="purple", panel=0))
    if "Intraday_Exit_Mark" in df_test.columns and not df_test["Intraday_Exit_Mark"].isna().all():
        apds.append(mpf.make_addplot(df_test["Intraday_Exit_Mark"], type="scatter", markersize=110, marker="v", color="brown", panel=0))
    if "Bollinger_Exit_Mark" in df_test.columns and not df_test["Bollinger_Exit_Mark"].isna().all():
        apds.append(mpf.make_addplot(df_test["Bollinger_Exit_Mark"], type="scatter", markersize=125, marker="v", color="#ff9800", panel=0))
    if "Time_Exit_Mark" in df_test.columns and not df_test["Time_Exit_Mark"].isna().all():
        apds.append(mpf.make_addplot(df_test["Time_Exit_Mark"], type="scatter", markersize=95, marker="v", color="gray", panel=0))

    title = f"\nFUANT v8.1 MACD XGBoost Parameter Backtest ({stock_name}) | {holding_period}({real_candle_spec})"
    mpf.plot(
        df_test,
        type="candle",
        addplot=apds,
        volume=False,
        style=korean_style,
        figsize=(15, 9),
        panel_ratios=(2, 1, 1),
        show_nontrading=False,
        title=title,
    )


def print_report(stock_name: str, ticker_symbol: str, cfg: dict, news_res: dict, metrics: dict, trades_df: pd.DataFrame, strategy_profile: dict) -> None:
    print("\n" + "=" * 80)
    print("FUANT v8.1 MACD XGBoost 파라미터 최적화 리포트")
    print(f"대상 종목: {stock_name} ({ticker_symbol})")
    print(f"전략 주기: {strategy_profile.get('selected_period', holding_period)} / 데이터 봉: {candle_spec_map[strategy_profile.get('selected_period', holding_period)]}")
    print(f"청산 모드: {strategy_profile.get('exit_mode', 'N/A')}")
    print(f"최적화(선택) 구간: {strategy_profile.get('macd_parameter_optimization_window', 'N/A')}")
    print(f"최종 테스트 구간: {strategy_profile.get('macd_parameter_test_window', 'N/A')} / lookforward: {cfg['lookforward']}")
    print("-" * 80)
    print("적용 개선 사항 (v8.1)")
    print("1. 사용자 입력값은 주식종목과 홀딩기간 2개만 사용")
    print("2. 홀딩기간별 MACD 후보군에서 XGBoost 예측 확률과 거래 백테스트를 결합해 fast·slow·signal 3개 값을 선택")
    print("3. 선택된 MACD 3개 값은 분리된 최종 테스트 구간에 고정 적용 (단기봉은 테스트 구간 내부 분리)")
    print("4. 30분·1시간은 ATR·EMA 단기 청산을, 4시간 이상은 MACD 어깨 매도를 사용")
    print("5. 과거 뉴스 점수가 없으면 Score_News를 모델 피처에서 자동 제외")
    print("6. 볼린저밴드(20, SMA, 종가, 표준편차 2, 오프셋 0) 매수·매도 신호를 합집합으로 별도 반영")
    print("-" * 80)
    best_fast = strategy_profile.get("optimized_macd_fast_length", trade_rule["macd_fast"])
    best_slow = strategy_profile.get("optimized_macd_slow_length", trade_rule["macd_slow"])
    best_signal = strategy_profile.get("optimized_macd_signal_length", trade_rule["macd_signal"])
    print("XGBoost가 선택한 MACD 내부 3개 값")
    print(f"패스트 길이: {best_fast}")
    print(f"슬로우 길이: {best_slow}")
    print(f"시그널 길이: {best_signal}")
    opt_metrics = strategy_profile.get("macd_parameter_optimization_metrics", {})
    if opt_metrics:
        print(
            "최적화 구간 선택값 성과: "
            f"거래 {int(opt_metrics.get('trade_count', 0))}건, "
            f"승률 {float(opt_metrics.get('win_rate', 0.0)) * 100:.2f}%, "
            f"누적수익률 {float(opt_metrics.get('cumulative_return', 0.0)) * 100:.2f}%"
        )
    print("-" * 80)
    print("최종 테스트셋 백테스트 성과")
    print(f"거래 수: {metrics['trade_count']}")
    print(f"승률: {metrics['win_rate'] * 100:.2f}%")
    print(f"누적 수익률: {metrics['cumulative_return'] * 100:.2f}%")
    print(f"평균 거래 수익률: {metrics['average_return'] * 100:.2f}%")
    print(f"최대 낙폭(MDD): {metrics['max_drawdown'] * 100:.2f}%")
    print(f"손익비(Profit Factor): {metrics['profit_factor']:.2f}")
    print(f"평균 보유 봉 수: {metrics['average_bars_held']:.2f}")
    print("-" * 80)
    print("최근 뉴스 감성")
    print(f"감성: {news_res['sentiment']} / 점수: {news_res['score']:.3f} / 사유: {news_res['reason']}")
    print(f"긍정 키워드: {news_res['positive_words']}")
    print(f"부정 키워드: {news_res['negative_words']}")
    for i, item in enumerate(news_res["news_data"], start=1):
        print(f"[{i:02d}] {item['title']} | {item['date']}")
    print("-" * 80)
    if not trades_df.empty:
        print("최근 거래 10건")
        display_cols = ["entry_date", "exit_date", "entry_price", "exit_price", "net_return", "bars_held", "exit_reason"]
        print(trades_df[display_cols].tail(10).to_string(index=False))
    else:
        print("테스트 구간에서 조건을 만족한 거래가 없습니다.")
    print("=" * 80)


# =====================================================================
# 8. 메인 실행
# =====================================================================

def main() -> None:
    selected_period, stock_name = resolve_runtime_inputs()
    ticker_symbol = ticker_map[stock_name]
    cfg = config[selected_period]
    real_candle_spec = candle_spec_map[selected_period]
    strategy_profile = get_period_strategy_profile(selected_period)
    strategy_profile["selected_stock_name"] = stock_name
    strategy_profile["selected_period"] = selected_period
    strategy_profile["macd_chart_floor_filter"] = 0.15
    strategy_profile["slippage_rate"] = float(slippage_overrides.get(stock_name, trade_rule["slippage_rate"]))
    # 주의: 봉별 청산(exit_mode)은 get_period_strategy_profile에서 정한 값을 그대로 사용합니다.
    #       (30분·1시간 → intraday_atr_ema, 4시간 이상 → macd_shoulder)

    split_enabled = is_macd_parameter_split_supported(cfg)
    if split_enabled:
        optimization_start = oos_optimization_start
        optimization_end = oos_optimization_end
        final_test_start = oos_test_start
        final_test_end = oos_test_end
        prediction_start = optimization_start
        strategy_profile["macd_parameter_optimization_window"] = format_date_window(optimization_start, optimization_end)
        strategy_profile["macd_parameter_test_window"] = format_date_window(final_test_start, final_test_end)
        strategy_profile["macd_parameter_mode_label"] = "2010~2023 MACD 3값 최적화 후 2024~2025 고정 테스트"
    else:
        # 임시값. df 확보 후 테스트 구간을 선택/검증으로 분리합니다.
        optimization_start = cfg["test_start"]
        optimization_end = None
        final_test_start = cfg["test_start"]
        final_test_end = None
        prediction_start = cfg["test_start"]
        strategy_profile["macd_parameter_optimization_window"] = f"{pd.Timestamp(optimization_start).date()} 이후"
        strategy_profile["macd_parameter_test_window"] = f"{pd.Timestamp(final_test_start).date()} 이후"
        strategy_profile["macd_parameter_mode_label"] = "단기봉 테스트 구간 분리"

    print(f"[엔진 가동] {stock_name}({ticker_symbol}) | 전략 주기: {selected_period}({real_candle_spec})")
    print(f"청산 모드: {strategy_profile.get('exit_mode')}")
    print("주가 데이터 수집 중...")

    if cfg["interval"] in ["15m", "30m"]:
        df = yf.Ticker(ticker_symbol).history(period="60d", interval=cfg["interval"], auto_adjust=True)
    else:
        history_end = final_test_end if split_enabled else None
        df = yf.Ticker(ticker_symbol).history(start=cfg["train_start"], end=history_end, interval=cfg["interval"], auto_adjust=True)
    if df.empty:
        raise RuntimeError("주가 데이터를 가져오지 못했습니다. 티커, 기간, interval을 확인하십시오.")

    df.columns = [str(c).capitalize() for c in df.columns]
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    print("뉴스 점수 계산 중...")
    news_analyzer = LexiconNewsAnalyzer()
    news_res = news_analyzer.get_news_score(stock_name)
    news_scores, news_has_history = load_historical_news_scores(df, historical_news_csv, news_res["score"])
    if not news_has_history:
        print("[안내] 과거 날짜별 뉴스 점수 CSV가 없어 Score_News는 백테스트에서 상수로 처리되며, 모델 피처에서 자동 제외됩니다.")

    print("팩터 생성 중...")
    df = build_features(df, cfg["channel_window"], news_scores)
    df["Target"] = build_target_with_exit_rules(
        df,
        lookforward=cfg["lookforward"],
        take_profit_pct=trade_rule["target_profit_pct"],
        stop_loss_pct=trade_rule["stop_loss_pct"],
    )

    # 단기봉(일·주봉 외)은 장기 캘린더 분리가 불가능하므로,
    # 과최적화 방지를 위해 테스트 구간을 선택용(앞 절반)과 최종 보고용(뒤 절반)으로 분리합니다.
    if not split_enabled:
        post_test = df[df.index >= pd.Timestamp(cfg["test_start"])]
        if len(post_test) >= 40:
            split_pos = len(post_test) // 2
            split_ts = post_test.index[split_pos]
            optimization_start = cfg["test_start"]
            optimization_end = split_ts
            final_test_start = split_ts
            final_test_end = None
            strategy_profile["macd_parameter_optimization_window"] = (
                f"{pd.Timestamp(cfg['test_start']).date()} ~ {(split_ts - pd.Timedelta(days=1)).date()}"
            )
            strategy_profile["macd_parameter_test_window"] = f"{split_ts.date()} 이후 (선택 구간과 분리)"
            strategy_profile["macd_parameter_mode_label"] = "단기봉 테스트 구간 분리(앞 절반 선택 / 뒤 절반 검증)"
        else:
            print("[경고] 테스트 표본이 적어 선택/검증 구간 분리를 건너뜁니다. 결과는 in-sample 성격이 강하므로 참고용으로만 보십시오.")

    max_holding_bars = int(cfg["lookforward"] * strategy_profile["max_holding_multiplier"])
    print("XGBoost 기반 MACD 3개 입력값 탐색 중...")
    best_params, df_test, optimization_table, opt_metrics, features = optimize_macd_parameters_with_xgboost(
        df_source=df,
        period=selected_period,
        strategy_profile=strategy_profile,
        max_holding_bars=max_holding_bars,
        prediction_start=prediction_start,
        optimization_start=optimization_start,
        optimization_end=optimization_end,
        final_test_start=final_test_start,
        final_test_end=final_test_end,
    )
    best_fast, best_slow, best_signal = best_params
    strategy_profile["optimized_macd_fast_length"] = best_fast
    strategy_profile["optimized_macd_slow_length"] = best_slow
    strategy_profile["optimized_macd_signal_length"] = best_signal
    strategy_profile["macd_parameter_optimization_table"] = optimization_table
    strategy_profile["macd_parameter_optimization_metrics"] = opt_metrics

    print(
        f"선택된 MACD 입력값: fast={best_fast}, slow={best_slow}, signal={best_signal} | "
        f"최적화 구간 누적수익률 {opt_metrics.get('cumulative_return', 0.0) * 100:.2f}%, 거래 {int(opt_metrics.get('trade_count', 0))}건"
    )
    if strategy_profile.get("macd_anchored_to_prior"):
        print(f"  (앵커링: 어떤 후보도 표준 {MACD_PRIOR}를 margin({macd_selection_margin}) 이상 능가하지 못해 표준값을 채택했습니다.)")
    print("MACD 후보 상위 5개")
    print(optimization_table[["macd_fast_length", "macd_slow_length", "macd_signal_length", "trade_count", "win_rate", "cumulative_return", "max_drawdown", "score"]].head(5).to_string(index=False))

    print("최종 테스트셋 거래 백테스트 실행 중...")
    df_test, trades_df, metrics = run_trade_backtest(df_test, max_holding_bars=max_holding_bars, strategy_profile=strategy_profile)
    if not trades_df.empty:
        trades_df["optimized_macd_fast_length"] = best_fast
        trades_df["optimized_macd_slow_length"] = best_slow
        trades_df["optimized_macd_signal_length"] = best_signal
        trades_df["macd_parameter_mode"] = "xgboost_oos_split" if split_enabled else "xgboost_intraday_split"
        trades_df["macd_parameter_optimization_window"] = strategy_profile["macd_parameter_optimization_window"]
        trades_df["macd_parameter_test_window"] = strategy_profile["macd_parameter_test_window"]

    print_report(stock_name, ticker_symbol, cfg, news_res, metrics, trades_df, strategy_profile)
    render_dashboard(df_test, stock_name, selected_period, real_candle_spec)

    safe_name = stock_name.replace(" ", "_")
    safe_period = selected_period.replace(" ", "_")
    result_suffix = "_2024_2025_oos" if split_enabled else "_intraday_split"
    signals_file = f"fuant_v81_macd_xgb_{safe_name}_{safe_period}{result_suffix}_signals.csv"
    trades_file = f"fuant_v81_macd_xgb_{safe_name}_{safe_period}{result_suffix}_trades.csv"
    opt_file = f"fuant_v81_macd_xgb_optimization_{safe_name}_{safe_period}{result_suffix}.csv"
    df_test.to_csv(signals_file, encoding="utf-8-sig")
    trades_df.to_csv(trades_file, index=False, encoding="utf-8-sig")
    if bool(save_macd_parameter_optimization_table) and isinstance(optimization_table, pd.DataFrame) and not optimization_table.empty:
        optimization_table.to_csv(opt_file, index=False, encoding="utf-8-sig")
        print(f"MACD 파라미터 최적화 표 저장 완료: {opt_file}")
    print(f"최종 테스트 누적수익률: {metrics['cumulative_return'] * 100:.2f}% / 승률: {metrics['win_rate'] * 100:.2f}% / 거래 수: {metrics['trade_count']}")
    print(f"최종 적용 MACD 입력값: fast={best_fast}, slow={best_slow}, signal={best_signal}")
    print(f"결과 저장 완료: {signals_file}, {trades_file}")
    print("저장 CSV 컬럼 안내: signals/trades 파일에는 optimized/applied MACD fast·slow·signal 값이 포함됩니다.")


if __name__ == "__main__":
    main()
