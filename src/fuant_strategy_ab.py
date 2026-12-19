# =====================================================================
# FUANT — 전략 A/B: BB 재진입 매수 + 기계적 손절 (선별 유니버스)
# =====================================================================
"""
목적
  검증된 코어 유니버스 위에서, 로드맵 다음 요소인
  'BB 재진입(reclaim) 매수' + '기계적 손절(failure-stop)'이
  MACD-only 대비 OOS를 개선하는지 walk-forward CV로 A/B 비교합니다.

고정 / 변동
  - 고정: 진입 게이트는 loose-2(분위수 0.65·chart 0.05·RSI 15~85), 고정 MACD(12·26·9).
  - 변동: BB 재진입 on/off, 손절폭(stop_loss_pct).
    * BB on이면 Buy = (MACD·XGB 신호) OR (볼린저 하단 회복 신호) → 진입이 늘고 성격이 다른 매수가 섞임.
    * 기계적 손절은 엔진에 이미 있음(일봉 -3.5%). 폭만 조절해 BB 진입의 리스크 방어를 함께 검증.

CONFIG
  A: MACD-only            (BB off, 손절 3.5%)   ← 현재 베이스라인
  B: +BB 재진입           (BB on,  손절 3.5%)
  C: +BB +타이트손절       (BB on,  손절 2.5%)   ← 위험한 BB 진입을 더 빨리 자름
  D: 타이트손절만          (BB off, 손절 2.5%)   ← 손절 효과 분리

읽는 법
  - B/C가 A보다 OOS 평균·중앙값·수익폴드↑ 이고 격차·MDD가 안 나빠지면 → BB 재진입이 도움.
  - B가 A보다 나쁘면(특히 MDD 악화) → BB 진입이 칼받이(낙하 매수). C(타이트손절)가 그걸 구제하는지 확인.
  - D vs A로 손절폭 단독 효과를 봅니다.

실행 (Colab)
  python fuant_strategy_ab.py --period 1일
  python fuant_strategy_ab.py --period 1일 --stocks 현대차 기아 SK KB금융 셀트리온 삼성생명
"""

import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf


# 검증으로 추려낸 코어 유니버스 (자동차+금융 중심 + 셀트리온/SK)
CORE_UNIVERSE = ["현대차", "기아", "SK", "KB금융", "셀트리온", "삼성생명"]

# loose-2 진입 게이트 (모든 config 공통 고정)
LOOSE2 = {"quantile": 0.65, "base": 0.50, "chart": 0.05, "rsi": (15, 85)}

CONFIGS = [
    {"name": "A:MACD-only", "bb": False, "stop": 0.035},
    {"name": "B:+BB재진입", "bb": True, "stop": 0.035},
    {"name": "C:+BB+손절2.5", "bb": True, "stop": 0.025},
    {"name": "D:손절2.5만", "bb": False, "stop": 0.025},
]

# 레짐 A/B: BB를 상승추세(종가>200일선)에서만 허용하면 낙폭이 줄어드는가?
CONFIGS_REGIME = [
    {"name": "A:MACD-only", "bb": False, "stop": 0.035, "regime": False},
    {"name": "B:+BB(추세무관)", "bb": True, "stop": 0.035, "regime": False},
    {"name": "B+레짐:상승만BB", "bb": True, "stop": 0.035, "regime": True},
]


def _pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"


def _apply(cfg: dict):
    # 공통 loose-2
    f.prob_cutoff_quantile = LOOSE2["quantile"]
    f.base_prob_cutoff = LOOSE2["base"]
    wf.ENTRY_CHART_FLOOR = LOOSE2["chart"]
    wf.ENTRY_RSI_LOW, wf.ENTRY_RSI_HIGH = LOOSE2["rsi"]
    # 변동분
    f.ENABLE_BOLLINGER_BUY = bool(cfg["bb"])
    wf.ENTRY_STOP_LOSS = float(cfg["stop"])
    wf.ENTRY_BB_REGIME = bool(cfg.get("regime", False))


def _summary(df: pd.DataFrame, name: str) -> dict:
    if df.empty:
        return {"config": name, "folds": 0}
    traded = df[df["oos_trades"] > 0]
    gap = traded.dropna(subset=["is_minus_oos"])
    return {
        "config": name, "folds": len(df), "traded": len(traded),
        "trades_med": float(df["oos_trades"].median()),
        "oos_mean": float(traded["oos_cum_return"].mean()) if len(traded) else np.nan,
        "oos_median": float(traded["oos_cum_return"].median()) if len(traded) else np.nan,
        "oos_std": float(traded["oos_cum_return"].std()) if len(traded) else np.nan,
        "profit_ratio": float((traded["oos_cum_return"] > 0).mean()) if len(traded) else np.nan,
        "mdd_med": float(traded["oos_max_drawdown"].median()) if len(traded) else np.nan,
        "gap_mean": float(gap["is_minus_oos"].mean()) if len(gap) else np.nan,
    }


def run_ab(period, stocks, val_years, min_train_years, step_years, configs, out_prefix, plot=True):
    print(f"[설정] period={period} 고정MACD={wf.FIXED_MACD} 진입=loose-2 종목 {len(stocks)}개 · config {len(configs)}개")
    print(f"       유니버스: {stocks}\n")

    summaries, all_rows = [], []
    for cfg in configs:
        _apply(cfg)
        probe = wf._strategy_profile(period, stocks[0])
        eff_stop = float(probe.get("stop_loss_pct", float("nan")))
        eff_reg = bool(probe.get("bb_regime_filter", False))
        warn = "  ⚠️실효≠지정(옛 모듈?)" if abs(eff_stop - cfg["stop"]) > 1e-6 or eff_reg != bool(cfg.get("regime", False)) else ""
        print(f"[{cfg['name']}] BB={cfg['bb']} 레짐={eff_reg} 손절(지정 {cfg['stop']*100:.1f}% / 실효 {eff_stop*100:.1f}%){warn} → CV 실행...", flush=True)
        fold_rows = []
        for stock in stocks:
            fold_rows.extend(wf.run_stock_cv(stock, period, val_years, min_train_years, step_years))
        for r in fold_rows:
            r["config"] = cfg["name"]
        all_rows.extend(fold_rows)
        s = _summary(pd.DataFrame(fold_rows), cfg["name"])
        summaries.append(s)
        if s.get("folds"):
            print(f"   → 거래중앙 {s['trades_med']:.1f} · OOS평균 {_pct(s['oos_mean'])} · 중앙 {_pct(s['oos_median'])} · "
                  f"수익폴드 {_pct(s['profit_ratio'])} · MDD {_pct(s['mdd_med'])} · 격차 {_pct(s['gap_mean'])}\n")

    pd.DataFrame(all_rows).to_csv(f"{out_prefix}_folds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(f"{out_prefix}_summary.csv", index=False, encoding="utf-8-sig")

    print("=" * 98)
    print("전략 A/B 결과  (BB 재진입 + 손절폭이 MACD-only를 개선하는가?)")
    print("=" * 98)
    print(f"{'config':<14}{'거래중앙':>8}{'OOS평균':>9}{'OOS중앙':>9}{'분산':>9}{'수익폴드':>9}{'MDD중앙':>9}{'격차':>9}")
    for s in summaries:
        if not s.get("folds"):
            print(f"{s['config']:<14}  (폴드 없음)"); continue
        print(f"{s['config']:<14}{s['trades_med']:>8.1f}{_pct(s['oos_mean']):>9}{_pct(s['oos_median']):>9}"
              f"{_pct(s['oos_std']):>9}{_pct(s['profit_ratio']):>9}{_pct(s['mdd_med']):>9}{_pct(s['gap_mean']):>9}")
    print("=" * 98)

    base = next((s for s in summaries if s["config"].startswith("A") and s.get("folds")), None)
    if base:
        print(f"기준 A: OOS중앙 {_pct(base['oos_median'])} · 수익폴드 {_pct(base['profit_ratio'])} · MDD {_pct(base['mdd_med'])}")
        for s in summaries:
            if s["config"].startswith("A") or not s.get("folds"):
                continue
            d_med = s["oos_median"] - base["oos_median"]
            d_prof = s["profit_ratio"] - base["profit_ratio"]
            d_mdd = s["mdd_med"] - base["mdd_med"]  # 더 0에 가까우면(+) 개선
            verdict = "개선" if (d_med > 0.002 and d_prof >= -0.02 and d_mdd >= -0.01) else \
                      ("악화" if (d_med < -0.002 or d_mdd < -0.02) else "무차이")
            print(f"  {s['config']:<14} 중앙 {d_med*100:+.2f}%p · 수익폴드 {d_prof*100:+.1f}%p · MDD {d_mdd*100:+.2f}%p  → {verdict}")
        print("\n해석: A 대비 중앙·수익폴드↑ 이고 MDD 안 나빠지면 채택. BB가 MDD를 키우면 C(타이트손절)가 막는지 보세요.")
    print("=" * 98)

    if plot:
        _plot_ab(summaries, f"{out_prefix}.png")
    return pd.DataFrame(summaries), pd.DataFrame(all_rows)


def _plot_ab(summaries, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    rows = [s for s in summaries if s.get("folds")]
    if not rows:
        print("[시각화 생략]"); return None
    names = [s["config"] for s in rows]
    x = np.arange(len(names)); w = 0.6

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5))
    fig.suptitle("FUANT 전략 A/B — BB 재진입 + 손절 (선별 유니버스)", fontsize=14, fontweight="bold")

    # 좌: OOS 중앙/평균
    ax1.bar(x - 0.18, [s["oos_median"] * 100 for s in rows], 0.36, label="OOS 중앙", color="#1565c0")
    ax1.bar(x + 0.18, [s["oos_mean"] * 100 for s in rows], 0.36, label="OOS 평균", color="#90caf9")
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(names, fontsize=8, rotation=12)
    ax1.set_ylabel("%"); ax1.set_title("① OOS 수익"); ax1.legend(fontsize=9); ax1.grid(axis="y", alpha=0.3)

    # 우: 수익폴드(%) 및 MDD(%)
    ax2.bar(x - 0.18, [s["profit_ratio"] * 100 for s in rows], 0.36, label="수익폴드 %", color="#2e7d32")
    ax2.bar(x + 0.18, [s["mdd_med"] * 100 for s in rows], 0.36, label="MDD 중앙 %", color="#c62828")
    ax2.axhline(0, color="black", lw=0.8); ax2.axhline(50, color="gray", ls=":", lw=1)
    ax2.set_xticks(x); ax2.set_xticklabels(names, fontsize=8, rotation=12)
    ax2.set_ylabel("%"); ax2.set_title("② 일관성 / 낙폭"); ax2.legend(fontsize=9); ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)
    return out_png


# =====================================================================
# 2a. 타임프레임 생존 검사 — 확정전략(B+레짐)이 어느 TF에서 generalize하는가
# =====================================================================
LOCKED_CONFIG = {"bb": True, "stop": 0.035, "regime": True}   # 채택한 B+레짐
SURVIVAL_PERIODS = ["1일", "5일", "20일", "60일"]


def _regime_ma_for(period: str) -> int:
    try:
        return 40 if f.config[period]["interval"] == "1wk" else 200
    except Exception:
        return 200


def run_tf_survival(periods, stocks, val_years=2, min_train_years=5, step_years=2,
                    out_prefix="fuant_tf_survival", plot=True):
    print(f"[설정] 확정전략 B+레짐(loose-2 + BB재진입 + 추세레짐, 손절 3.5%) · 종목 {len(stocks)}개")
    print(f"       유니버스: {stocks}\n")
    summaries, all_folds = [], []
    for period in periods:
        if period not in f.config or f.config[period]["interval"] not in wf.LONG_INTERVALS:
            print(f"[{period}] 일·주봉 아님 → 건너뜀\n"); continue
        _apply(LOCKED_CONFIG)
        wf.ENTRY_BB_REGIME_MA = _regime_ma_for(period)
        print(f"[{period}] interval={f.config[period]['interval']} lookforward={f.config[period]['lookforward']} "
              f"레짐MA={wf.ENTRY_BB_REGIME_MA} → CV 실행...", flush=True)
        fold_rows = []
        for stock in stocks:
            fold_rows.extend(wf.run_stock_cv(stock, period, val_years, min_train_years, step_years))
        for r in fold_rows:
            r["period"] = period
        all_folds.extend(fold_rows)
        s = _summary(pd.DataFrame(fold_rows), period)
        summaries.append(s)
        if s.get("folds"):
            print(f"   → 폴드 {s['folds']} · 거래중앙 {s['trades_med']:.1f} · OOS중앙 {_pct(s['oos_median'])} · "
                  f"수익폴드 {_pct(s['profit_ratio'])} · MDD {_pct(s['mdd_med'])} · 격차 {_pct(s['gap_mean'])}\n")
        else:
            print("   → 폴드 없음(데이터/표본 부족)\n")

    pd.DataFrame(all_folds).to_csv(f"{out_prefix}_folds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(f"{out_prefix}_summary.csv", index=False, encoding="utf-8-sig")

    def _survives(s):
        return bool(s.get("folds") and s["oos_median"] > 0 and s["profit_ratio"] >= 0.55
                    and not np.isnan(s["gap_mean"]) and s["gap_mean"] < 0.10)

    print("=" * 96)
    print("타임프레임 생존 판정  (확정전략으로 OOS가 일반화되는 TF는?)")
    print("=" * 96)
    print(f"{'TF':<7}{'폴드':>6}{'거래중앙':>9}{'OOS평균':>9}{'OOS중앙':>9}{'분산':>9}{'수익폴드':>9}{'MDD중앙':>9}{'격차':>9}{'판정':>7}")
    for s in summaries:
        if not s.get("folds"):
            print(f"{s['config']:<7}{0:>6}  (데이터/표본 부족)"); continue
        print(f"{s['config']:<7}{s['folds']:>6}{s['trades_med']:>9.1f}{_pct(s['oos_mean']):>9}{_pct(s['oos_median']):>9}"
              f"{_pct(s['oos_std']):>9}{_pct(s['profit_ratio']):>9}{_pct(s['mdd_med']):>9}{_pct(s['gap_mean']):>9}"
              f"{'✅생존' if _survives(s) else '✗탈락':>7}")
    print("=" * 96)
    survivors = [s["config"] for s in summaries if _survives(s)]
    print(f"[생존 타임프레임] {survivors if survivors else '없음'}   ← 이 TF에만 다음 단계(WMA 피처) 적용")
    print("기준: OOS중앙>0 · 수익폴드≥55% · IS-OOS격차<10%  (전체를 함께 보고 최종 판단)")
    print("=" * 96)

    if plot:
        _plot_tf(summaries, f"{out_prefix}.png")
    return pd.DataFrame(summaries), pd.DataFrame(all_folds)


def _plot_tf(summaries, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    rows = [s for s in summaries if s.get("folds")]
    if not rows:
        print("[시각화 생략] 결과 없음"); return None
    names = [s["config"] for s in rows]
    x = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle("FUANT 타임프레임 생존 — 확정전략(B+레짐)의 TF별 OOS", fontsize=14, fontweight="bold")

    ax1.bar(x - 0.18, [s["oos_median"] * 100 for s in rows], 0.36, label="OOS 중앙", color="#1565c0")
    ax1.bar(x + 0.18, [s["oos_mean"] * 100 for s in rows], 0.36, label="OOS 평균", color="#90caf9")
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(names)
    ax1.set_ylabel("%"); ax1.set_title("① OOS 수익 (TF별)"); ax1.legend(fontsize=9); ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x - 0.18, [s["profit_ratio"] * 100 for s in rows], 0.36, label="수익폴드 %", color="#2e7d32")
    ax2.bar(x + 0.18, [(s["gap_mean"] * 100 if not np.isnan(s["gap_mean"]) else 0) for s in rows], 0.36,
            label="IS-OOS 격차 %", color="#c62828")
    ax2.axhline(0, color="black", lw=0.8); ax2.axhline(55, color="gray", ls=":", lw=1)
    ax2.set_xticks(x); ax2.set_xticklabels(names)
    ax2.set_ylabel("%"); ax2.set_title("② 일관성 / 과적합"); ax2.legend(fontsize=9); ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)
    return out_png


# =====================================================================
# 2b. WMA 피처 A/B — 확정전략(B+레짐) 위에서 WMA 피처가 OOS를 개선하는가 (1일)
# =====================================================================
WMA_CONFIGS = [
    {"name": "B+레짐(WMA off)", "wma": False},
    {"name": "B+레짐 +WMA", "wma": True},
]


def run_wma_ab(stocks, period="1일", val_years=2, min_train_years=5, step_years=2,
               out_prefix="fuant_wma", plot=True):
    print(f"[설정] 확정전략 B+레짐 위에 WMA 피처 토글 · period={period} · 종목 {len(stocks)}개")
    print(f"       유니버스: {stocks}\n")
    summaries, all_rows = [], []
    for cfg in WMA_CONFIGS:
        _apply(LOCKED_CONFIG)
        wf.ENTRY_BB_REGIME_MA = _regime_ma_for(period)
        f.ENABLE_WMA_FEATURES = bool(cfg["wma"])
        try:
            _probe = wf.prep_stock_full(stocks[0], period)
            wma_in = bool(_probe and any(c.startswith("WMA_") for c in _probe[1]))
        except Exception:
            wma_in = None
        warn = "" if wma_in == cfg["wma"] else "  ⚠️WMA피처 상태 불일치(옛 엔진?)"
        print(f"[{cfg['name']}] WMA피처={wma_in}{warn} → CV 실행...", flush=True)
        fold_rows = []
        for stock in stocks:
            fold_rows.extend(wf.run_stock_cv(stock, period, val_years, min_train_years, step_years))
        for r in fold_rows:
            r["config"] = cfg["name"]
        all_rows.extend(fold_rows)
        s = _summary(pd.DataFrame(fold_rows), cfg["name"])
        summaries.append(s)
        if s.get("folds"):
            print(f"   → 폴드 {s['folds']} · 거래중앙 {s['trades_med']:.1f} · OOS중앙 {_pct(s['oos_median'])} · "
                  f"수익폴드 {_pct(s['profit_ratio'])} · MDD {_pct(s['mdd_med'])} · 격차 {_pct(s['gap_mean'])}\n")
    f.ENABLE_WMA_FEATURES = False  # 원복

    pd.DataFrame(all_rows).to_csv(f"{out_prefix}_folds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(f"{out_prefix}_summary.csv", index=False, encoding="utf-8-sig")

    print("=" * 92)
    print("WMA 피처 A/B  (확정전략에 WMA를 더하면 OOS가 좋아지는가?)")
    print("=" * 92)
    print(f"{'config':<16}{'거래중앙':>8}{'OOS평균':>9}{'OOS중앙':>9}{'분산':>9}{'수익폴드':>9}{'MDD중앙':>9}{'격차':>9}")
    for s in summaries:
        if not s.get("folds"):
            print(f"{s['config']:<16}  (폴드 없음)"); continue
        print(f"{s['config']:<16}{s['trades_med']:>8.1f}{_pct(s['oos_mean']):>9}{_pct(s['oos_median']):>9}"
              f"{_pct(s['oos_std']):>9}{_pct(s['profit_ratio']):>9}{_pct(s['mdd_med']):>9}{_pct(s['gap_mean']):>9}")
    print("=" * 92)
    base = next((s for s in summaries if "off" in s["config"] and s.get("folds")), None)
    wma = next((s for s in summaries if "+WMA" in s["config"] and s.get("folds")), None)
    if base and wma:
        d_med = wma["oos_median"] - base["oos_median"]
        d_prof = wma["profit_ratio"] - base["profit_ratio"]
        d_gap = wma["gap_mean"] - base["gap_mean"]
        verdict = "개선(채택)" if (d_med > 0.002 and d_prof >= -0.02 and d_gap <= 0.02) else \
                  ("악화" if (d_med < -0.002 or d_gap > 0.03) else "무차이(미채택)")
        print(f"WMA 추가 효과: OOS중앙 {d_med*100:+.2f}%p · 수익폴드 {d_prof*100:+.1f}%p · 격차 {d_gap*100:+.2f}%p  → {verdict}")
        print("해석: 중앙·수익폴드↑ 이고 격차가 안 커지면 WMA 채택. 격차만 키우면 과적합이니 미채택.")
    print("=" * 92)

    if plot:
        _plot_ab(summaries, f"{out_prefix}.png")
    return pd.DataFrame(summaries), pd.DataFrame(all_rows)


def parse_args():
    p = argparse.ArgumentParser(description="FUANT 전략 A/B (BB 재진입 + 손절)")
    p.add_argument("--period", type=str, default="1일")
    p.add_argument("--stocks", nargs="*", default=None, help="기본=검증 코어 유니버스")
    p.add_argument("--stocks", nargs="*", default=None, help="기본=검증 코어 유니버스")
    p.add_argument("--val_years", type=int, default=wf.DEFAULT_VAL_YEARS)
    p.add_argument("--min_train_years", type=int, default=5)
    p.add_argument("--step_years", type=int, default=wf.DEFAULT_STEP_YEARS)
    p.add_argument("--out_prefix", type=str, default="fuant_strategy_ab")
    p.add_argument("--no_plot", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.period not in f.config or f.config[args.period]["interval"] not in wf.LONG_INTERVALS:
        raise ValueError(f"period는 일·주봉(1d/1wk)이어야 합니다.")
    stocks = args.stocks if args.stocks else CORE_UNIVERSE
    bad = [s for s in stocks if s not in f.ticker_map]
    if bad:
        raise ValueError(f"알 수 없는 종목: {bad}")
    run_ab(args.period, stocks, args.val_years, args.min_train_years, args.step_years,
           CONFIGS, args.out_prefix, plot=not args.no_plot)


if __name__ == "__main__":
    main()
