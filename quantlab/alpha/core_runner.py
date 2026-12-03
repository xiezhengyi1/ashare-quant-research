"""Authoritative experiment runner on the frozen ``quantlab.core``.

Pipeline::

    v2data.build_base        Panel -> PIT universe -> wide frames (+ cache)
    v2data.build_features    numpy Alpha158-style long design matrix (+ cache)
    v2data.build_label       point-in-time forward label
    core.cv.make_folds       purged + embargoed walk-forward  (never hand-rolled)
    per fold                 fold-fitted preprocessing -> LightGBM -> test predictions
    core.backtest            cost/friction-aware backtest
    core.metrics             performance + Newey-West + PSR + DSR + bootstrap CI

Every experiment writes ``experiments/alpha_lab/<name>/{config.json,metrics.json,
pred.parquet,report.parquet,folds.csv}`` and appends one row to the shared
``trials.jsonl`` multiple-testing ledger that ``LEADERBOARD.md`` is built from.

Data-provenance audit trail: every experiment records ``audit`` with the exact
date ranges used for training/validation, the untouched hold-out window, and the
canonical fold scheme -- so the auditor can check that 2024+ was never touched.
"""

from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import CostModel, PortfolioSpec, benchmark_code
from ..core import cv as core_cv
from ..core import metrics as core_metrics
from ..core.backtest import BacktestConfig, run_backtest
from ..core.io import Panel
from . import models as model_mod
from . import portfolios as port_mod
from . import v2data as vd

OUT_ROOT = Path(__file__).resolve().parent.parent.parent / "experiments" / "alpha_lab"
LEDGER = OUT_ROOT / "trials.jsonl"
HOLDOUT_START = "2024-01-01"   # must never be used for any model-selection decision
HOLDOUT_END = "2026-09-29"


# --------------------------------------------------------------------------- #
def _prep_key(cfg: dict) -> str:
    f = cfg["features"]
    return vd._hash("prep", f.get("winsor_mad"), f.get("cs_norm"), f.get("neutralize"),
                    f.get("ts_norm"), len(cfg["features"].get("extra") or []))


def shared_preprocess(base: vd.BaseData, X: np.ndarray, cfg: dict, verbose=True):
    """Fold-independent (leak-free) transform, cached on disk because it is the
    most expensive non-feature step and is shared by every experiment that only
    varies the model/portfolio."""
    f = cfg["features"]
    key = vd._hash(_prep_key(cfg), base.meta["base_key"], json.dumps(cfg["features"], sort_keys=True))
    cache = vd.ALPHA_CACHE / f"Xs_{key}_{X.shape[0]}_{X.shape[1]}.npy"
    if cache.exists():
        Xs = np.load(cache, mmap_mode="r")
        if verbose:
            print(f"[prep] cache hit {cache.name} {Xs.shape}")
        return Xs, None
    P = None
    if f.get("neutralize", "none") != "none":
        names = vd._PROXY_SETS[f["neutralize"]]
        P = vd.build_proxies(base, names)
    if verbose:
        print("[prep] applying shared transform ...")
    t0 = time.time()
    Xs = np.asarray(X, dtype=np.float32)
    if f.get("winsor_mad") is not None:
        Xs = vd.cs_winsor(Xs, base.long, float(f["winsor_mad"]))
    if f.get("cs_norm") == "zscore":
        Xs = vd.cs_zscore(Xs, base.long)
    elif f.get("cs_norm") == "rank":
        Xs = vd.cs_rank(Xs, base.long)
    if f.get("neutralize", "none") != "none":
        Xs = vd.cs_zscore(vd.cs_residualize(Xs, P, base.long), base.long)
    Xs = np.ascontiguousarray(Xs, dtype=np.float32)
    vd.ALPHA_CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache, Xs)
    if verbose:
        print(f"[prep] done {Xs.shape} in {time.time()-t0:.0f}s -> {cache.name}")
    return Xs, P


def fit_fold_preprocess(Xs, y, lp, train_rows, names, fcfg, verbose=False):
    """Fold-dependent part: dead-column drop, time-series stats, feature selection."""
    f = np.ones(Xs.shape[1], dtype=bool)
    diag = {}
    if fcfg.get("drop_dead", True):
        tr = Xs[train_rows]
        frac = np.isfinite(tr).mean(axis=0)
        sd = np.nanstd(np.asarray(tr, dtype=np.float32), axis=0)
        f &= (frac >= 0.05) & np.isfinite(sd) & (sd > 0)
        diag["n_dropped_dead"] = int((~f).sum())
    ts_stats = None
    if fcfg.get("ts_norm", "none") == "robust_z":
        tr = np.asarray(Xs[train_rows], dtype=np.float64)
        med = np.nanmedian(tr, axis=0)
        q75 = np.nanpercentile(tr, 75, axis=0)
        q25 = np.nanpercentile(tr, 25, axis=0)
        iqr = q75 - q25
        iqr = np.where((iqr == 0) | ~np.isfinite(iqr), np.nan, iqr)
        ts_stats = (med, iqr)
    sel = fcfg.get("select", "none")
    if sel != "none":
        ic = _train_ic(Xs, y, lp, train_rows)
        diag["train_abs_ic_mean"] = float(np.nanmean(np.abs(ic)))
        order = np.argsort(-np.nan_to_num(np.abs(ic), nan=-1.0))
        if sel == "ic_topk":
            keep = np.zeros_like(f)
            keep[order[: int(min(fcfg.get("select_k", 100), int(f.sum())))]] = True
            f &= keep
        elif sel == "ic_thresh":
            f &= np.isfinite(ic) & (np.abs(ic) >= float(fcfg.get("select_ic_min", 0.005)))
        else:
            raise ValueError(f"unknown select {sel!r}")
    if f.sum() == 0:
        raise RuntimeError("feature selection removed every feature")
    diag["n_features"] = int(f.sum())
    return f, ts_stats, diag


def _train_ic(X, y, lp, train_rows) -> np.ndarray:
    mask = np.zeros(X.shape[0], dtype=bool)
    mask[train_rows] = True
    acc = np.zeros(X.shape[1])
    cnt = np.zeros(X.shape[1])
    for _t, s, e in lp.blocks():
        m = mask[s:e] & np.isfinite(y[s:e])
        if m.sum() < 20:
            continue
        b = np.asarray(X[s:e][m], dtype=np.float64)
        yy = np.asarray(y[s:e][m], dtype=np.float64)
        b = b - np.nanmean(b, axis=0, keepdims=True)
        yy0 = yy - yy.mean()
        den = np.sqrt(np.nansum(b ** 2, axis=0)) * np.sqrt((yy0 ** 2).sum())
        den = np.where((den == 0) | ~np.isfinite(den), np.nan, den)
        ic = np.nansum(b * yy0[:, None], axis=0) / den
        ok = np.isfinite(ic)
        acc[ok] += ic[ok]
        cnt[ok] += 1
    return acc / np.where(cnt == 0, np.nan, cnt)


def apply_fold_preprocess(Xs, rows, keep, ts_stats):
    out = np.asarray(Xs[rows], dtype=np.float32)
    if ts_stats is not None:
        med, iqr = ts_stats
        out = (out - med) / iqr
        np.clip(out, -3.0, 3.0, out=out)
    return np.ascontiguousarray(out[:, keep], dtype=np.float32)


def make_sample_weights(kind, dates, anchor, cfg):
    if kind in (None, "none"):
        return None
    if kind == "exp_decay":
        ages = (pd.Timestamp(anchor) - pd.DatetimeIndex(dates)).days.to_numpy(dtype=float)
        hl = float(cfg.get("half_life_years", 3.0)) * 365.25
        w = 0.5 ** (np.clip(ages, 0, None) / max(hl, 1.0))
        return w / w.mean()
    raise ValueError(f"unknown sample_weight kind {kind!r}")


# --------------------------------------------------------------------------- #
def run_experiment(cfg: dict, verbose: bool = True) -> dict:
    t_start = time.time()
    cfg = vd.deep_update(vd.default_cfg(), cfg)
    name = cfg["name"]
    out_dir = OUT_ROOT / name
    lg = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)

    base = vd.build_base(cfg, verbose=verbose)
    X, names = vd.build_features(base, cfg["features"], verbose=verbose)
    y = vd.build_label(base, cfg["label"])

    cvc = cfg["cv"]
    folds = core_cv.make_folds(
        base.calendar,
        test_start=cvc["test_start"], test_end=cvc["test_end"],
        train_span=cvc["train_span"], valid_span=cvc["valid_span"], test_span=cvc["test_span"],
        step=cvc["step"], embargo_days=cvc["embargo_days"], label_horizon=cvc["label_horizon"],
        mode=cvc["mode"], min_train=cvc["min_train"],
    )
    for f in folds:
        core_cv.assert_no_leakage(f, cvc["label_horizon"], cvc["embargo_days"])
    lg(f"[{name}] {len(folds)} folds; {folds[0].describe(base.calendar)}")
    lg(f"          {folds[-1].describe(base.calendar)}")
    # The hold-out window must never be reached by an experiment that is still
    # making selection decisions.  Only an explicitly flagged, one-shot final
    # evaluation may cross it, and the flag is recorded in the audit block.
    allow_holdout = bool((cfg.get("audit") or {}).get("allow_holdout", False))
    if not allow_holdout:
        assert base.calendar[folds[-1].test.stop - 1] < pd.Timestamp(HOLDOUT_START), (
            "fold test window reaches into the hold-out period; set audit.allow_holdout "
            "only for the single frozen final evaluation"
        )

    Xs, _P = shared_preprocess(base, X, cfg, verbose=verbose)
    lp = base.long
    n_dates, n_codes = lp.n_dates, lp.n_codes
    pred_wide = np.full((n_dates, n_codes), np.nan, dtype=np.float32)
    fold_rows = []
    for f in folds:
        tr_dates = base.calendar[f.train]
        va_dates = base.calendar[f.valid]
        te_dates = base.calendar[f.test]
        in_tr = np.zeros(n_dates, dtype=bool); in_tr[f.train.start:f.train.stop] = True
        in_va = np.zeros(n_dates, dtype=bool); in_va[f.valid.start:f.valid.stop] = True
        in_te = np.zeros(n_dates, dtype=bool); in_te[f.test.start:f.test.stop] = True
        r_tr = np.flatnonzero(in_tr[lp.t_idx] & np.isfinite(y))
        r_va = np.flatnonzero(in_va[lp.t_idx] & np.isfinite(y))
        r_te = np.flatnonzero(in_te[lp.t_idx])
        if len(r_tr) < 500 or len(r_va) < 50:
            raise RuntimeError(f"fold {f.index}: insufficient rows ({len(r_tr)}, {len(r_va)})")

        keep, ts_stats, diag = fit_fold_preprocess(Xs, y, lp, r_tr, names, cfg["features"])
        Xtr = apply_fold_preprocess(Xs, r_tr, keep, ts_stats)
        Xva = apply_fold_preprocess(Xs, r_va, keep, ts_stats)
        Xte = apply_fold_preprocess(Xs, r_te, keep, ts_stats)
        w_tr = make_sample_weights(cfg["sample_weight"]["kind"], base.calendar[lp.t_idx[r_tr]],
                                   tr_dates[-1], cfg["sample_weight"])
        model = model_mod.build_model(cfg["model"])
        t0 = time.time()
        model.fit(Xtr, y[r_tr], sample_weight=w_tr, X_valid=Xva, y_valid=y[r_va])
        p_te = np.asarray(model.predict(Xte), dtype=np.float32)
        pred_wide[lp.t_idx[r_te], lp.j_idx[r_te]] = p_te

        sub_p = pd.DataFrame(
            {"p": p_te, "y": y[r_te]},
            index=pd.MultiIndex.from_arrays(
                [base.calendar[lp.t_idx[r_te]], np.asarray(base.codes, dtype=object)[lp.j_idx[r_te]]],
                names=["datetime", "instrument"],
            ),
        )
        pw = sub_p["p"].unstack("instrument")
        yw = sub_p["y"].unstack("instrument")
        ic = core_metrics.cross_sectional_ic(pw, yw, method="pearson")
        ric = core_metrics.cross_sectional_ic(pw, yw, method="spearman")
        fold_rows.append({
            "fold": f.index, "train": f"{tr_dates[0].date()}..{tr_dates[-1].date()}",
            "valid": f"{va_dates[0].date()}..{va_dates[-1].date()}",
            "test": f"{te_dates[0].date()}..{te_dates[-1].date()}",
            "n_train": len(r_tr), "n_valid": len(r_va), "n_test": len(r_te),
            "n_features": int(keep.sum()),
            "ic": core_metrics.ic_summary(ic)["ic"], "rank_ic": core_metrics.ic_summary(ric)["ic"],
            "icir": core_metrics.ic_summary(ic)["icir"],
            "best_iteration": model.info().get("best_iteration", np.nan),
            "seconds": round(time.time() - t0, 1),
        })
        lg(f"    fold {f.index}: n_tr={len(r_tr)} n_feat={int(keep.sum())} "
           f"IC={fold_rows[-1]['ic']:.4f} RIC={fold_rows[-1]['rank_ic']:.4f} [{time.time()-t0:.0f}s] "
           f"{model.info()}")
        del Xtr, Xva, Xte, model

    # ---- signal + score post-processing ---------------------------------
    test_lo = folds[0].test.start
    test_hi = folds[-1].test.stop
    dates = base.calendar[test_lo:test_hi]
    sig = pred_wide[test_lo:test_hi]
    sig_df = pd.DataFrame(sig, index=dates, columns=base.codes)
    sig_df = _apply_score_post(sig_df, base, cfg, test_lo, test_hi)

    # ---- label frame for IC (same horizon as training) -------------------
    label_wide = lp.scatter(y)[test_lo:test_hi]
    label_df = pd.DataFrame(label_wide, index=dates, columns=base.codes)

    ic = core_metrics.cross_sectional_ic(sig_df, label_df, method="pearson")
    ric = core_metrics.cross_sectional_ic(sig_df, label_df, method="spearman")
    s_ic = core_metrics.ic_summary(ic)
    s_ric = core_metrics.ic_summary(ric)

    # ---- backtest --------------------------------------------------------
    res, perf = run_core_backtest(sig_df, base, cfg, verbose=verbose)

    # ---- significance ----------------------------------------------------
    ppy = core_metrics.periods_per_year(res.returns.dropna().index)
    bench_ret, bench_raw = load_benchmark_returns(base, dates)
    pool_ret = pool_ew_returns(base, dates, list(sig_df.columns))
    exc = core_metrics.excess_statistics(res.returns, bench_ret)
    exc_pool = core_metrics.excess_statistics(res.returns, pool_ret)
    n_trials = _n_trials_so_far()
    dsr = core_metrics.deflated_sharpe_ratio(excess_series(res, bench_ret), n_trials=n_trials, ppy=ppy)
    dsr_abs = core_metrics.deflated_sharpe_ratio(res.returns, n_trials=n_trials, ppy=ppy)
    dsr_pool = core_metrics.deflated_sharpe_ratio(excess_series(res, pool_ret), n_trials=n_trials, ppy=ppy)

    result = {
        "name": name,
        "config": cfg,
        "signal": {
            "ic": s_ic["ic"], "ic_std": s_ic["ic_std"], "icir": s_ic["icir"],
            "ic_t_nw": s_ic["ic_t_nw"], "ic_positive_rate": s_ic["ic_positive_rate"],
            "rank_ic": s_ric["ic"], "rank_icir": s_ric["icir"], "rank_ic_t_nw": s_ric["ic_t_nw"],
            "ic_n": s_ic["ic_n"],
        },
        "portfolio": {
            "ann_return": perf.ann_return, "ann_vol": perf.ann_vol, "sharpe": perf.sharpe,
            "sortino": perf.sortino, "max_drawdown": perf.max_drawdown, "calmar": perf.calmar,
            "win_rate": perf.win_rate, "n_days": perf.n_days,
            "avg_daily_turnover": perf.avg_daily_turnover,
            "total_cost_ratio": perf.total_cost_ratio,
            "ann_cost_drag": perf.total_cost_ratio / max(perf.n_days, 1) * ppy,
            "n_holdings_mean": float(res.n_holdings.mean()),
            "blocked_buys_total": float(res.blocked_buys.sum()),
            "blocked_sells_total": float(res.blocked_sells.sum()),
            # auditor acceptance gate: cash_shortfall_days must be 0
            "cash_shortfall_days": int(res.meta.get("cash_shortfall_days", -1)),
            "min_cash": float(res.meta.get("min_cash", np.nan)),
            "signal_lag": res.meta.get("signal_lag"),
            "deal_price": res.meta.get("deal_price"),
            "rebalance_mode": res.meta.get("rebalance_mode"),
        },
        "excess": {**exc, "bench_ann_return": _ann_return(bench_ret, ppy)},
        "excess_vs_pool": {**exc_pool, "pool_ann_return": _ann_return(pool_ret, ppy),
                           "pool_ann_vol": core_metrics.ann_vol(pool_ret, ppy)},
        "significance": {"ppy": ppy, "n_trials": n_trials, "dsr_excess": dsr, "dsr_abs": dsr_abs,
                         "dsr_excess_vs_pool": dsr_pool},
        "folds": fold_rows,
        "audit": {
            "train_valid_test_span": [folds[0].describe(base.calendar), folds[-1].describe(base.calendar)],
            "holdout_reserved": [HOLDOUT_START, HOLDOUT_END],
            "holdout_touched": bool(allow_holdout),
            "cv": cfg["cv"],
            "label": cfg["label"],
            "purge_days": folds[0].purge,
            "universe": cfg["data"]["universe"],
            "base_market": cfg["data"].get("base_market"),
            "instrument_sha256": base.meta["instrument_sha256"],
            "execution": res.meta,
            "feature_names_used": [n for n, k in zip(names, np.ones(len(names), dtype=bool))][:0],
            "data_start": cfg["data"]["start"], "data_end": cfg["data"]["end"],
        },
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    sig_df.to_parquet(out_dir / "pred.parquet")
    res.nav.to_frame("nav").to_parquet(out_dir / "nav.parquet")
    pd.DataFrame({"returns": res.returns, "turnover": res.turnover, "cost": res.cost,
                  "bench": bench_ret.reindex(res.returns.index)}).to_parquet(out_dir / "report.parquet")
    pd.DataFrame(fold_rows).to_csv(out_dir / "folds.csv", index=False)
    _append_ledger(result)

    lg(f"[{name}] IC={s_ic['ic']:.4f} RIC={s_ric['ic']:.4f} ICIR={s_ic['icir']:.3f} | "
       f"ann={perf.ann_return*100:.2f}% sharpe={perf.sharpe:.3f} beta={exc.get('beta', float('nan')):.2f} "
       f"vol={perf.ann_vol*100:.1f}% mdd={perf.max_drawdown*100:.2f}% turn={perf.avg_daily_turnover*100:.2f}% | "
       f"exc/CSI300={exc['excess_ann_return']*100:.2f}% IR={exc['information_ratio']:.3f} "
       f"t_NW={exc['excess_t_nw']:.2f} | exc/POOL={exc_pool['excess_ann_return']*100:.2f}% "
       f"IR={exc_pool['information_ratio']:.3f} | {result['elapsed_sec']}s")
    return result


def _apply_score_post(sig_df: pd.DataFrame, base, cfg, lo, hi) -> pd.DataFrame:
    sc = cfg.get("score", {})
    out = sig_df
    if sc.get("scale", 1.0) != 1.0:
        # decisive sign control: a negated signal must perform far worse
        out = out * float(sc["scale"])
    if sc.get("neutralize", "none") != "none":
        from . import signals as sig_mod

        names = vd._PROXY_SETS[sc["neutralize"]]
        P = vd.build_proxies(base, names)          # [n_rows, k]
        Pw = np.full((base.long.n_dates, base.long.n_codes, len(names)), np.nan, dtype=np.float32)
        Pw[base.long.t_idx, base.long.j_idx] = P
        Pw = Pw[lo:hi]
        long_p = out.stack(dropna=False)
        long_p.index = long_p.index.set_names(["datetime", "instrument"])
        # residualise per date on the proxy panel
        arr = out.to_numpy(dtype=np.float64)
        res = np.full_like(arr, np.nan)
        for t in range(arr.shape[0]):
            y = arr[t]
            A = Pw[t]
            ok = np.isfinite(y) & np.isfinite(A).all(axis=1)
            if ok.sum() < len(names) + 3:
                res[t] = y
                continue
            A1 = np.column_stack([np.ones(int(ok.sum())), A[ok]])
            G = A1.T @ A1 + 1e-8 * np.eye(A1.shape[1])
            try:
                beta = np.linalg.solve(G, A1.T @ y[ok])
            except np.linalg.LinAlgError:
                res[t] = y
                continue
            res[t][ok] = y[ok] - A1 @ beta
        out = pd.DataFrame(res, index=out.index, columns=out.columns)
    post = sc.get("post", "none")
    if post == "rank":
        out = out.rank(axis=1, pct=True) - 0.5
    elif post == "winsor":
        med = out.median(axis=1)
        mad = (out.sub(med, axis=0)).abs().median(axis=1)
        lo_b = med - 5 * 1.4826 * mad
        hi_b = med + 5 * 1.4826 * mad
        out = out.clip(lower=lo_b, upper=hi_b, axis=0)
    return out.astype(np.float32)


def run_core_backtest(sig_df: pd.DataFrame, base: vd.BaseData, cfg: dict, verbose=True):
    dates = sig_df.index
    codes = list(sig_df.columns)
    f = base.frames
    sl = lambda k: f[k].reindex(index=dates, columns=codes)  # noqa: E731
    c = cfg["cost"]
    cost = CostModel(buy_cost=c["buy_cost"], sell_cost=c["sell_cost"],
                     min_cost=c["min_cost"], slippage_bps=c["slippage_bps"]).scaled(c.get("scale", 1.0))
    p = cfg["portfolio"]
    spec = PortfolioSpec(
        top_k=int(p["top_k"]), n_drop=int(p["n_drop"]), max_weight=p.get("max_weight"),
        participation_limit=p.get("participation_limit", 0.10), signal_lag=int(p.get("signal_lag", 1)),
        deal_price=p.get("deal_price", "open"), risk_degree=float(p.get("risk_degree", 0.95)),
        rebalance_mode=p.get("rebalance_mode", "set_change"),
    )
    close_adj = sl("close"); open_adj = sl("open")
    factor = sl("factor"); volume = sl("volume")
    # volume is in lots in cn_data_v2 -> real CNY turnover needs the detected scale
    amount = close_adj * volume * base.volume_scale
    eligible = base.wide_universe().reindex(index=dates, columns=codes)
    ctx = {}
    if p.get("weight_fn", "topk_dropout") in ("topk_invvol",):
        ctx["vol"] = port_mod.trailing_vol({"close": close_adj})
    wfn = port_mod.make_weight_fn(p, ctx)
    btcfg = BacktestConfig(spec=spec, cost=cost, initial_cash=float(cfg.get("initial_cash", 1e8)),
                           enforce_capacity=cfg.get("enforce_capacity", True))
    # NOTE: `change=` is deliberately NOT passed.  cn_data_v2's `change.day.bin`
    # is an UNADJUSTED return and would mis-flag split/dividend days as limit-down
    # (~1441 false limit-down days measured by data-builder).  Passing None makes
    # the engine derive it from close_adj.pct_change(), which is correct.
    res = run_backtest(sig_df, close_adj=close_adj, open_adj=open_adj, change=None,
                       factor=factor, amount=amount, eligible=eligible, config=btcfg, weight_fn=wfn)
    perf = core_metrics.performance_report(res.returns, res.nav, turnover=res.turnover, cost=res.cost)
    return res, perf


def load_benchmark_returns(base: vd.BaseData, dates) -> tuple[pd.Series, pd.Series]:
    bcode = benchmark_code()
    bc = base.panel.load("close", codes=[bcode], start=dates[0], end=dates[-1])
    s = bc[bcode]
    r = s.pct_change()
    return r.reindex(dates), s.reindex(dates)


def pool_ew_returns(base: vd.BaseData, dates, codes) -> pd.Series:
    """Equal-weight return of the *investable pool itself*, close-to-close.

    The strategy trades inside the pool, so comparing it against CSI300 mixes two
    different opportunity sets.  This is the fair internal reference: it isolates
    selection skill from the pool's own drift.
    """
    c = base.frames["close"].reindex(index=dates, columns=codes)
    elig = base.wide_universe().reindex(index=dates, columns=codes)
    r = c.pct_change(fill_method=None).where(elig.shift(1, fill_value=False))
    return r.mean(axis=1)


def excess_series(res, bench_ret: pd.Series) -> pd.Series:
    s, b = res.returns.align(bench_ret, join="inner")
    return (s - b).dropna()


def _ann_return(r: pd.Series, ppy: float) -> float:
    return core_metrics.ann_return(r, ppy)


def _n_trials_so_far() -> int:
    if not LEDGER.exists():
        return 1
    n = 0
    with open(LEDGER, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return max(1, n)


def _append_ledger(result: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    p, s, e = result["portfolio"], result["signal"], result["excess"]
    row = {
        "name": result["name"], "ts": pd.Timestamp.now().isoformat(timespec="seconds"),
        "ic": s["ic"], "rank_ic": s["rank_ic"], "icir": s["icir"], "rank_icir": s["rank_icir"],
        "ic_t_nw": s["ic_t_nw"],
        "ann_return": p["ann_return"], "sharpe": p["sharpe"], "max_drawdown": p["max_drawdown"],
        "avg_daily_turnover": p["avg_daily_turnover"], "ann_cost_drag": p["ann_cost_drag"],
        "excess_ann_return": e["excess_ann_return"], "information_ratio": e["information_ratio"],
        "excess_t_nw": e["excess_t_nw"],
        "dsr_excess": result["significance"]["dsr_excess"]["dsr"],
        "n_trials": result["significance"]["n_trials"],
        "elapsed_sec": result["elapsed_sec"],
        "label": result["config"]["label"], "features": result["config"]["features"],
        "model": result["config"]["model"].get("kind"), "portfolio": result["config"]["portfolio"],
        "sample_weight": result["config"]["sample_weight"], "cost": result["config"]["cost"],
        "universe": result["config"]["data"]["universe"], "cv": result["config"]["cv"],
    }
    with open(LEDGER, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def run_matrix(base_cfg: dict, variants: list[dict], continue_on_error: bool = True) -> list[dict]:
    out = []
    for v in variants:
        cfg = vd.deep_update(base_cfg, v)
        try:
            out.append(run_experiment(cfg))
        except Exception as exc:
            print(f"[FAIL] {cfg.get('name')}: {exc}")
            traceback.print_exc()
            if not continue_on_error:
                raise
            out.append({"name": cfg.get("name"), "error": str(exc)})
    return out
