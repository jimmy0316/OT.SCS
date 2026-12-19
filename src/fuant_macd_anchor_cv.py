# =====================================================================
# FUANT — 실험 8: MACD prior-anchoring 최적화 vs 고정(12·26·9) A/B
# =====================================================================
"""
질문
  "종목별로 MACD 파라미터를 (XGBoost 평가로) 깎아 쓰면 — 표준을 충분히 이길 때만 채택하고
   아니면 표준으로 회귀(prior-anchoring) — 고정 12·26·9보다 OOS가 좋아지는가?"

설계 (누수 차단이 핵심)
  각 워크포워드 폴드 안에서:
    학습구간 [................][ inner_val ][   OOS   ]
              └ inner_train ┘  └ 선택용 ┘   └ 검정용 ┘
  1) 선택: 후보 MACD들을 inner_train으로 학습 → inner_val 백테스트 점수(score_macd_parameter_candidate)로 평가.
     prior(12·26·9)를 margin(0.03) 이상 이겨야 채택, 아니면 prior로 회귀. ← OOS는 선택에 절대 안 쓰임.
  2) 검정: 선택된 파라미터로 학습구간 전체 재학습 → 그 폴드 OOS에서 성과 측정.
  → 고정 arm(wf.run_stock_cv)과 동일 폴드·동일 전략(확정 B+레짐)으로 비교.

부산물 (질문에 직접 답함)
  - 채택률: 폴드 중 몇 %가 표준 회귀 vs 종목별 파라미터 채택?
  - 파라미터 안정성: 같은 종목에서 폴드마다 '최적'이 같은가, 점프하는가?
    (= "종목 성격이 지속되어 최적 파라미터도 지속된다"는 전제의 직접 검증)
  - 구제 종목: 고정에선 생존규칙 탈락이지만 앵커에선 통과 → 유니버스 확장 후보.

실행 (Colab)
  import fuant_macd_anchor_cv as ma
  ma.run_ab()                                        # 기본: 전체 38종목 (오래 걸림 — 진행률 출력)
  ma.run_ab(stocks=["현대차","기아","SK"])            # 부분 실행
  ma.CANDIDATES = ma.FULL_CANDIDATES; ma.run_ab(...)  # 후보 10개 전체로(더 무거움)
"""

import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fuant_v8_fixed as f
import fuant_walkforward_cv as wf

# 빠름→느림 스펙트럼 6개(prior 포함; 엔진 후보의 부분집합 → 일관성 유지)
CANDIDATES = [(8, 21, 5), (10, 24, 7), (12, 26, 9), (14, 30, 9), (16, 35, 12), (20, 50, 12)]
FULL_CANDIDATES = None  # run 시점에 엔진 후보 전체로 채움
PRIOR = tuple(int(x) for x in f.MACD_PRIOR)
INNER_VAL_YEARS = 2     # 폴드 내부 '선택용' 구간 길이
STOP_PCT = 0.035

# 생존 규칙(포워드 검증과 동일 기준 — 전체 폴드에 적용)
PASS_MIN_FOLDS = 3
PASS_MEDIAN_MIN = 0.0
PASS_PROFIT_MIN = 0.55
PASS_GAP_MAX = 0.10

_raw_cache: dict = {}
_frame_cache: dict = {}


def _apply_locked():
    f.prob_cutoff_quantile = 0.65
    f.base_prob_cutoff = 0.50
    wf.ENTRY_CHART_FLOOR = 0.05
    wf.ENTRY_RSI_LOW, wf.ENTRY_RSI_HIGH = 15, 85
    wf.ENTRY_STOP_LOSS = STOP_PCT
    wf.ENTRY_BB_REGIME = True
    wf.ENTRY_BB_REGIME_MA = 200
    f.ENABLE_BOLLINGER_BUY = True
    f.ENABLE_WMA_FEATURES = False


def _pct(x):
    return "NA" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.2f}%"


def _ptxt(p):
    return f"{p[0]}·{p[1]}·{p[2]}"


# ---------------------------------------------------------------------
# 데이터 준비: MACD 적용 '이전' 원판 1회 + 후보별 프레임 캐시
# ---------------------------------------------------------------------
def _prep_raw(stock: str, period: str):
    key = (stock, period)
    if key in _raw_cache:
        return _raw_cache[key]
    cfg = f.config[period]
    full = wf._load_full_history(f.ticker_map[stock], cfg["interval"])
    if full is None or len(full) < wf.MIN_TRAIN_ROWS:
        _raw_cache[key] = None
        return None
    news0 = pd.Series(0.0, index=full.index)
    df = f.build_features(full, cfg["channel_window"], news0)
    df["Target"] = f.build_target_with_exit_rules(
        df, lookforward=cfg["lookforward"],
        take_profit_pct=f.trade_rule["target_profit_pct"], stop_loss_pct=f.trade_rule["stop_loss_pct"],
    )
    _raw_cache[key] = df
    return df


def _frame_for(stock: str, period: str, cand: tuple):
    key = (stock, period, cand)
    if key in _frame_cache:
        return _frame_cache[key]
    raw = _prep_raw(stock, period)
    if raw is None:
        _frame_cache[key] = None
        return None
    df = f.apply_macd_parameters(raw, *cand)
    df, feats = f.build_macd_xgb_features(df)
    feats = [c for c in feats if not c.startswith("SEC_")]
    _frame_cache[key] = (df, feats)
    return _frame_cache[key]


def _fit_predict_bt(df, feats, train_end, span_start, span_end, sp, mhb, purge):
    """train: [..., train_end) → span [span_start, span_end) 예측·신호·백테스트."""
    train = df[df.index < train_end]
    if purge > 0 and len(train) > purge:
        train = train.iloc[:-purge]
    train = train.dropna(subset=feats + ["Target"])
    if len(train) < wf.MIN_TRAIN_ROWS or train["Target"].nunique() < 2:
        return None
    span = df[(df.index >= span_start) & (df.index < span_end)].copy().dropna(subset=feats)
    if len(span) < 30:
        return None
    model = f.make_xgb_model()
    model.fit(train[feats].values, train["Target"].astype(int).values)
    span["Final_Signal"] = model.predict_proba(span[feats].values)[:, 1]
    span["Line_Cutoff"] = f.build_rolling_cutoff(
        span["Final_Signal"], window=f.prob_cutoff_window,
        quantile=f.prob_cutoff_quantile, default=f.base_prob_cutoff,
    )
    span = f.build_macd_strategy_signals(span, sp)
    _, _, m = f.run_trade_backtest(span, max_holding_bars=mhb, strategy_profile=sp)
    return span, m


# ---------------------------------------------------------------------
# 앵커 arm: 폴드별 (선택 → 검정)
# ---------------------------------------------------------------------
def run_stock_cv_anchor(stock: str, period: str = "1일",
                        val_years: int = wf.DEFAULT_VAL_YEARS,
                        min_train_years: int = 5,
                        step_years: int = wf.DEFAULT_STEP_YEARS,
                        inner_val_years: int = INNER_VAL_YEARS,
                        candidates=None) -> list:
    cands = list(candidates) if candidates else list(CANDIDATES)
    if PRIOR not in cands:
        cands.append(PRIOR)
    base = _frame_for(stock, period, PRIOR)
    if base is None:
        return []
    df0, _ = base
    folds = wf.make_expanding_folds(df0.index, val_years, min_train_years, step_years)
    if not folds:
        return []
    cfg = f.config[period]
    purge = int(cfg["lookforward"])
    sp = wf._strategy_profile(period, stock)
    mhb = int(cfg["lookforward"] * sp["max_holding_multiplier"])
    sector = f.get_sector(stock)
    margin = float(f.macd_selection_margin)

    rows = []
    for i, (vs, ve) in enumerate(folds, start=1):
        inner_vs = (vs - pd.DateOffset(years=inner_val_years)).normalize()
        # ── 1) 선택: inner_train → inner_val 점수 ──
        scores = {}
        for cand in cands:
            fr = _frame_for(stock, period, cand)
            if fr is None:
                continue
            dfc, feats = fr
            out = _fit_predict_bt(dfc, feats, inner_vs, inner_vs, vs, sp, mhb, purge)
            scores[cand] = -np.inf if out is None else float(f.score_macd_parameter_candidate(out[1]))
        prior_score = scores.get(PRIOR, -np.inf)
        finite = {k: v for k, v in scores.items() if np.isfinite(v)}
        anchored = True
        chosen = PRIOR
        if finite:
            best = max(finite, key=finite.get)
            if best != PRIOR and np.isfinite(prior_score):
                if finite[best] >= prior_score + margin:
                    chosen, anchored = best, False
            elif best != PRIOR and not np.isfinite(prior_score):
                chosen, anchored = best, False  # prior 평가불가(거래부족 등) → 유일한 유효 후보 채택
        # ── 2) 검정: chosen으로 학습구간 전체 재학습 → IS/OOS ──
        fr = _frame_for(stock, period, chosen)
        if fr is None:
            continue
        dfc, feats = fr
        is_start = (vs - pd.DateOffset(years=val_years)).normalize()
        out = _fit_predict_bt(dfc, feats, vs, is_start, ve, sp, mhb, purge)
        if out is None:
            continue
        span, _ = out
        is_slice = span[(span.index >= is_start) & (span.index < vs)].copy()
        oos_slice = span[(span.index >= vs) & (span.index < ve)].copy()
        if len(oos_slice) < 30:
            continue
        if len(is_slice) >= 30:
            _, _, is_m = f.run_trade_backtest(is_slice, max_holding_bars=mhb, strategy_profile=sp)
        else:
            is_m = {"cumulative_return": np.nan, "trade_count": 0}
        _, _, oos_m = f.run_trade_backtest(oos_slice, max_holding_bars=mhb, strategy_profile=sp)
        is_cum = float(is_m["cumulative_return"])
        oos_cum = float(oos_m["cumulative_return"])
        rows.append({
            "stock": stock, "sector": sector, "period": period, "fold": i,
            "val_window": f"{vs.date()}~{(ve - pd.Timedelta(days=1)).date()}",
            "chosen": _ptxt(chosen), "anchored": bool(anchored),
            "n_eval": int(len(finite)),
            "is_trades": int(is_m["trade_count"]), "is_cum_return": is_cum,
            "oos_trades": int(oos_m["trade_count"]), "oos_cum_return": oos_cum,
            "oos_win_rate": float(oos_m["win_rate"]),
            "oos_max_drawdown": float(oos_m["max_drawdown"]),
            "oos_profit_factor": float(oos_m["profit_factor"]),
            "is_minus_oos": (is_cum - oos_cum) if not np.isnan(is_cum) else np.nan,
        })
    return rows


# ---------------------------------------------------------------------
# 집계·판정
# ---------------------------------------------------------------------
def _agg(rows, name):
    d = pd.DataFrame(rows)
    if d.empty:
        return None, d
    t = d[d["oos_trades"] > 0]
    g = t.dropna(subset=["is_minus_oos"])
    out = {
        "config": name, "folds": len(d), "traded": len(t),
        "trades_med": float(t["oos_trades"].median()) if len(t) else np.nan,
        "oos_mean": float(t["oos_cum_return"].mean()) if len(t) else np.nan,
        "oos_median": float(t["oos_cum_return"].median()) if len(t) else np.nan,
        "oos_std": float(t["oos_cum_return"].std()) if len(t) else np.nan,
        "profit_ratio": float((t["oos_cum_return"] > 0).mean()) if len(t) else np.nan,
        "mdd_med": float(t["oos_max_drawdown"].median()) if len(t) else np.nan,
        "gap_mean": float(g["is_minus_oos"].mean()) if len(g) else np.nan,
    }
    return out, d


def _passes(stock_rows) -> bool:
    d = pd.DataFrame(stock_rows)
    if len(d) < PASS_MIN_FOLDS:
        return False
    t = d[d["oos_trades"] > 0]
    if t.empty:
        return False
    med = float(t["oos_cum_return"].median())
    prof = float((t["oos_cum_return"] > 0).mean())
    g = t.dropna(subset=["is_minus_oos"])
    gap = float(g["is_minus_oos"].mean()) if len(g) else np.nan
    return med > PASS_MEDIAN_MIN and prof >= PASS_PROFIT_MIN and (not np.isnan(gap)) and gap < PASS_GAP_MAX


def run_ab(stocks=None, period: str = "1일", min_train_years: int = 5,
           inner_val_years: int = INNER_VAL_YEARS, candidates=None,
           out_prefix: str = "fuant_macd_anchor", plot: bool = True):
    global FULL_CANDIDATES
    FULL_CANDIDATES = f.get_macd_parameter_candidates(period)
    stocks = stocks if stocks else list(f.ticker_map.keys())
    bad = [s for s in stocks if s not in f.ticker_map]
    if bad:
        raise ValueError(f"알 수 없는 종목: {bad}")
    _apply_locked()
    cands = list(candidates) if candidates else list(CANDIDATES)
    print(f"[설정] 확정전략 B+레짐 · period={period} · 종목 {len(stocks)}개")
    print(f"       후보 {len(cands)}개: {[_ptxt(c) for c in cands]}")
    print(f"       prior={_ptxt(PRIOR)} · margin={f.macd_selection_margin} · inner_val={inner_val_years}년 (선택은 학습구간 내부에서만)\n")

    fixed_rows, anchor_rows = [], []
    per_stock = []
    t0 = time.time()
    for idx, s in enumerate(stocks, 1):
        ts = time.time()
        fr = wf.run_stock_cv(s, period, wf.DEFAULT_VAL_YEARS, min_train_years, wf.DEFAULT_STEP_YEARS)
        ar = run_stock_cv_anchor(s, period, wf.DEFAULT_VAL_YEARS, min_train_years, wf.DEFAULT_STEP_YEARS,
                                 inner_val_years, cands)
        if not fr or not ar:
            print(f"[{idx}/{len(stocks)}] {s}: 폴드 부족 → 제외 ({time.time()-ts:.0f}s)")
            continue
        fixed_rows += fr
        anchor_rows += ar
        ad = pd.DataFrame(ar)
        n_custom = int((~ad["anchored"]).sum())
        params = ad.loc[~ad["anchored"], "chosen"].tolist()
        mode_p = max(set(ad["chosen"]), key=ad["chosen"].tolist().count)
        fx_med = float(pd.DataFrame(fr).query("oos_trades>0")["oos_cum_return"].median())
        an_med = float(ad.query("oos_trades>0")["oos_cum_return"].median())
        per_stock.append({
            "stock": s, "folds": len(ad), "custom_folds": n_custom,
            "adopt_rate": n_custom / len(ad),
            "n_unique_params": int(ad["chosen"].nunique()),
            "mode_param": mode_p,
            "fixed_med": fx_med, "anchor_med": an_med, "delta": an_med - fx_med,
            "pass_fixed": _passes(fr), "pass_anchor": _passes(ar),
        })
        print(f"[{idx}/{len(stocks)}] {s}: 폴드{len(ad)} · 종목별채택 {n_custom}/{len(ad)}"
              f"{' '+str(sorted(set(params))) if params else ''} · OOS중앙 고정 {_pct(fx_med)} vs 앵커 {_pct(an_med)}"
              f" ({time.time()-ts:.0f}s)")
    print(f"\n총 소요 {((time.time()-t0)/60):.1f}분")

    fa, fdf = _agg(fixed_rows, f"고정 {_ptxt(PRIOR)}")
    aa, adf = _agg(anchor_rows, "prior-anchor 최적화")
    if fa is None or aa is None:
        print("[중단] 집계할 결과가 없습니다.")
        return None
    ps = pd.DataFrame(per_stock)
    fdf.to_csv(f"{out_prefix}_fixed.csv", index=False, encoding="utf-8-sig")
    adf.to_csv(f"{out_prefix}_anchor.csv", index=False, encoding="utf-8-sig")
    ps.to_csv(f"{out_prefix}_per_stock.csv", index=False, encoding="utf-8-sig")

    comp = pd.DataFrame([fa, aa])
    print("\n" + "=" * 100)
    print("실험 8 — MACD prior-anchoring 최적화 vs 고정 (폴드 내부 선택 · OOS 검정)")
    print("=" * 100)
    show = comp[["config", "folds", "trades_med", "oos_mean", "oos_median", "oos_std", "profit_ratio", "mdd_med", "gap_mean"]].copy()
    for c in ["oos_mean", "oos_median", "oos_std", "profit_ratio", "mdd_med", "gap_mean"]:
        show[c] = show[c].map(_pct)
    print(show.rename(columns={"trades_med": "거래중앙", "oos_mean": "OOS평균", "oos_median": "OOS중앙",
                               "oos_std": "분산", "profit_ratio": "수익폴드", "mdd_med": "MDD중앙",
                               "gap_mean": "격차"}).to_string(index=False))
    print("-" * 100)
    total_folds = int(ps["folds"].sum())
    total_custom = int(ps["custom_folds"].sum())
    print(f"채택률: 전체 {total_folds}폴드 중 종목별 파라미터 채택 {total_custom} ({total_custom/total_folds*100:.0f}%) · "
          f"표준 회귀 {total_folds-total_custom} ({(total_folds-total_custom)/total_folds*100:.0f}%)")
    multi = ps[ps["custom_folds"] >= 2]
    stable = multi[multi["n_unique_params"] <= 2]
    print(f"파라미터 안정성: 종목별 채택 2회 이상인 종목 {len(multi)}개 중, 채택값이 일관(고유≤2)인 종목 {len(stable)}개")
    d_med = float(ps["delta"].median())
    print(f"종목별 OOS중앙 변화(앵커−고정): 중앙 {_pct(d_med)} · 개선 종목 {(ps['delta']>0.005).sum()} / 악화 {(ps['delta']<-0.005).sum()} / 무차이 {((ps['delta'].abs()<=0.005)).sum()}")

    rescued = ps[(~ps["pass_fixed"]) & (ps["pass_anchor"])]["stock"].tolist()
    lost = ps[(ps["pass_fixed"]) & (~ps["pass_anchor"])]["stock"].tolist()
    both = ps[(ps["pass_fixed"]) & (ps["pass_anchor"])]["stock"].tolist()
    print(f"생존규칙 통과 — 양쪽 모두: {both}")
    print(f"앵커로 '구제'된 종목(고정✗→앵커✅): {rescued if rescued else '없음'}")
    print(f"앵커로 '상실'된 종목(고정✅→앵커✗): {lost if lost else '없음'}")
    print("-" * 100)

    oos_up = aa["oos_median"] >= fa["oos_median"] + 0.005
    oos_same = abs(aa["oos_median"] - fa["oos_median"]) < 0.005
    gap_ok = aa["gap_mean"] <= fa["gap_mean"] + 0.01
    if (oos_up and gap_ok):
        verdict = ("✅ 앵커 최적화 우세 — OOS가 개선되고 격차가 늘지 않음. 채택 후보. "
                   "단, '구제 종목'은 반드시 포워드 검증(앵커 모드) 통과 후 유니버스 편입.")
    elif (oos_same and gap_ok):
        verdict = ("△ 무차이 — OOS 이득이 없으니 단순한 쪽(고정)을 유지. 앵커링이 잘 작동해 "
                   "대부분 표준으로 회귀했다면, 이는 '표준이 이미 충분히 강건하다'는 증거.")
    else:
        verdict = ("✗ 고정 유지 — 앵커가 OOS를 못 올리거나 격차를 키움(과적합 경향). "
                   "종목별 파라미터에 지속성이 없다는 신호 → 고정 12·26·9 확정.")
    print(verdict)
    print("=" * 100)

    if plot:
        _plot(comp, ps, f"{out_prefix}.png")
    return {"compare": comp, "per_stock": ps, "fixed": fdf, "anchor": adf,
            "rescued": rescued, "lost": lost}


def _plot(comp, ps, out_png):
    plt.rcParams["axes.unicode_minus"] = False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0))
    fig.suptitle("FUANT 실험 8 — MACD prior-anchoring 최적화 vs 고정 12·26·9", fontsize=14, fontweight="bold")

    labels = ["OOS 중앙 %", "수익폴드 %", "격차 %"]
    fx = [comp.iloc[0]["oos_median"] * 100, comp.iloc[0]["profit_ratio"] * 100, comp.iloc[0]["gap_mean"] * 100]
    an = [comp.iloc[1]["oos_median"] * 100, comp.iloc[1]["profit_ratio"] * 100, comp.iloc[1]["gap_mean"] * 100]
    x = np.arange(len(labels))
    ax1.bar(x - 0.2, fx, 0.4, label="고정 12·26·9", color="#1f8a8c")
    ax1.bar(x + 0.2, an, 0.4, label="앵커 최적화", color="#e0a100")
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(x); ax1.set_xticklabels(labels, fontsize=10)
    ax1.set_title("① 집계 비교"); ax1.legend(fontsize=9); ax1.grid(axis="y", alpha=0.3)

    d = ps.sort_values("delta")
    colors = ["#2e7d32" if v > 0 else "#c62828" for v in d["delta"]]
    ax2.barh(range(len(d)), d["delta"] * 100, color=colors)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_yticks(range(len(d))); ax2.set_yticklabels(d["stock"], fontsize=7.5)
    ax2.set_xlabel("OOS중앙 변화 %p (앵커 − 고정)")
    ax2.set_title("② 종목별 효과"); ax2.grid(axis="x", alpha=0.3)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    print(f"시각화 저장: {out_png}")
    try:
        plt.show()
    except Exception:
        pass
    plt.close(fig)


if __name__ == "__main__":
    run_ab()
