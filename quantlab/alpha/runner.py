"""Experiment runner.

One config dict -> one experiment directory containing ``config.json``,
``metrics.json``, a per-fold table, the test predictions, and a line appended to
the shared ``trials.jsonl`` multiple-testing ledger.

Layering / switchability
------------------------
Every knob lives in the config, so a single baseline run and each ablation differ
only by the fields listed in the config diff recorded in ``metrics.json``:

  data.*        provider / market / date range / feature set
  features.*    winsor, ts_norm, cs_norm, neutralize, select
  label.*       horizon, delay, kind, vol_window
  cv.*          walk-forward scheme, window, purge, test years
  model.*       lgbm / ridge / mlp / ensemble + params
  sample_weight.*  recency decay / regime similarity (simplified DDG-DA)
  score.*       prediction post-processing (rank / neutralise / winsor)
  portfolio.*   topk_dropout or weight_target
  costs.*       fee multipliers
"""

from __future__ import annotations

import copy
import json
import os
import time
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt_mod
from . import cv as cv_mod
from . import expy
from . import features as feat_mod
from . import labels as lab_mod
from . import metrics as met_mod
from . import models as model_mod
from . import panel as panel_mod
from . import portfolio as port_mod
from . import qdata
from . import signals as sig_mod

OUT_ROOT = expy.WORKSPACE_ROOT / "experiments" / "alpha_lab"
LEDGER = OUT_ROOT / "trials.jsonl"


# --------------------------------------------------------------------------- #
# default config
# --------------------------------------------------------------------------- #
def default_config(name: str = "unnamed") -> dict:
    return {
        "name": name,
        "seed": 42,
        "data": {
            "provider_uri": str(expy.DEFAULT_PROVIDER_URI),
            "market": "csi300",
            "benchmark": "SH000300",
            "start": "2007-01-01",
            "end": "2020-08-31",
            "feature_set": "alpha158",
            "feature_overrides": None,
        },
        "features": {
            "winsor_mad": 5.0,
            "ts_norm": "none",
            "cs_norm": "zscore",
            "neutralize": "none",
            "select": "none",
            "select_k": 100,
            "select_ic_min": 0.005,
            "corr_thresh": 0.95,
            "drop_dead": True,
        },
        "label": {"horizon": 1, "delay": 1, "kind": "raw", "vol_window": 20, "winsor_mad": None},
        "cv": {
            "first_test_year": 2017,
            "last_test_year": 2020,
            "train_start": "2008-01-01",
            "scheme": "expanding",
            "valid_years": 1.0,
            "rolling_years": None,
        },
        "model": {
            "kind": "lgbm",
            "params": {},
            "num_boost_round": 1000,
            "early_stopping_rounds": 50,
        },
        "sample_weight": {"kind": "none", "half_life_years": 3.0, "sim_scale": 1.0},
        "score": {"post": "none", "neutralize": "none"},
        "portfolio": {"kind": "topk_dropout", "topk": 50, "n_drop": 5, "hold_thresh": 1},
        "costs": {"open_cost": 0.0005, "close_cost": 0.0015, "min_cost": 5.0, "limit_threshold": 0.095, "deal_price": "close", "scale": 1.0},
        "backtest": {"account": 100_000_000.0, "start": None, "end": None},
    }


def deep_update(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


# --------------------------------------------------------------------------- #
# sample weights
# --------------------------------------------------------------------------- #
def market_state(panel: panel_mod.Panel, close: np.ndarray) -> np.ndarray:
    """Per-date market state vector: [ann vol, mean return, cross-sec dispersion]."""
    ret = np.full_like(close, np.nan)
    ret[1:] = close[1:] / close[:-1] - 1.0
    st = np.full((close.shape[0], 3), np.nan)
    st[:, 0] = np.nanstd(ret, axis=1)
    st[:, 1] = np.nanmean(ret, axis=1)
    st[:, 2] = np.nanstd(ret, axis=1)
    return st


def make_sample_weights(kind: str, date_codes: np.ndarray, calendar, anchor_date, close,
                        panel, cfg: dict) -> np.ndarray | None:
    if kind in (None, "none"):
        return None
    if kind == "exp_decay":
        ages = (pd.Timestamp(anchor_date) - pd.DatetimeIndex(calendar)[date_codes]).days.to_numpy(dtype=float)
        hl = float(cfg.get("half_life_years", 3.0)) * 365.25
        w = 0.5 ** (np.clip(ages, 0, None) / max(hl, 1.0))
        return w / w.mean()
    if kind == "regime_sim":
        st = market_state(panel, close)
        valid_mask = st[:, 0] > 0
        anchor_code = int(np.searchsorted(np.asarray(calendar), pd.Timestamp(anchor_date)))
        lo = max(0, anchor_code - 252)
        ref = st[lo:anchor_code]
        good = np.isfinite(ref).all(axis=1)
        if good.sum() < 20:
            return None
        mu = ref[good].mean(axis=0)
        sd = ref[good].std(axis=0)
        sd = np.where(sd == 0, 1.0, sd)
        z = (st - mu) / sd
        d2 = np.nansum(z ** 2, axis=1)
        scale = float(cfg.get("sim_scale", 1.0))
        wd = np.exp(-d2 / (2.0 * max(scale, 1e-3)))
        wd = np.where(np.isfinite(wd), wd, 0.0)
        return wd[date_codes]
    raise ValueError(f"unknown sample_weight kind {kind!r}")


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
@dataclass
class RunContext:
    cfg: dict
    out_dir: Path


def run_experiment(cfg: dict, save: bool = True, verbose: bool = True) -> dict:
    t_start = time.time()
    cfg = deep_update(default_config(cfg.get("name", "unnamed")), cfg)
    name = cfg["name"]
    out_dir = OUT_ROOT / name
    log = (lambda *a: print(*a, flush=True)) if verbose else (lambda *a: None)

    expy.bootstrap()
    d = cfg["data"]
    uri = expy.resolve_path(d["provider_uri"])
    expy.init_qlib(str(uri))

    # ---- data ----------------------------------------------------------
    cal = qdata.get_calendar(uri, d["start"], d["end"])
    insts = qdata.universe_instruments(uri, d["market"], d["start"], d["end"])
    mask = qdata.membership_mask(uri, d["market"], cal)
    mask = mask[insts]
    log(f"[{name}] calendar {cal[0].date()}..{cal[-1].date()} n={len(cal)} universe={len(insts)}")

    stacked = mask.to_numpy().T  # [n_inst, n_date]
    ii, ti = np.nonzero(stacked)
    order = np.lexsort((ii, ti))
    ti, ii = ti[order], ii[order]
    index = pd.MultiIndex.from_arrays(
        [cal.to_numpy()[ti], np.asarray(insts, dtype=object)[ii]], names=["datetime", "instrument"]
    )
    panel = panel_mod.Panel(cal, insts, index)
    log(f"[{name}] panel rows={len(index)} dates_present={panel.n_dates_present}")

    raw = qdata.load_raw(uri, insts, d["start"], d["end"])
    raw = raw.reindex(index)
    t0 = time.time()
    feat = qdata.load_features(uri, d["feature_set"], d["market"], d["start"], d["end"],
                               overrides=d.get("feature_overrides"))
    feat = feat.reindex(index)
    fnames = list(feat.columns)
    X = np.ascontiguousarray(feat.to_numpy(dtype=np.float32, na_value=np.nan))
    del feat
    log(f"[{name}] features {X.shape} f={len(fnames)} loaded in {time.time()-t0:.0f}s")

    # ---- label ---------------------------------------------------------
    lc = cfg["label"]
    y_series = lab_mod.make_label(
        raw, panel, horizon=lc["horizon"], delay=lc["delay"], kind=lc["kind"],
        vol_window=lc.get("vol_window", 20), winsor_mad=lc.get("winsor_mad"),
    )
    y = y_series.to_numpy(dtype=np.float64)
    finite_frac = float(np.isfinite(y).mean())
    log(f"[{name}] label {lc} finite={finite_frac:.3f}")

    # ---- folds ---------------------------------------------------------
    cvcfg = cfg["cv"]
    purge = lab_mod.label_consumption_days(lc["horizon"], lc["delay"])
    folds = cv_mod.make_folds(
        cal, cvcfg["first_test_year"], cvcfg["last_test_year"], train_start=cvcfg["train_start"],
        valid_years=cvcfg["valid_years"], purge_days=purge, scheme=cvcfg["scheme"],
        rolling_years=cvcfg.get("rolling_years"),
    )
    cv_mod.assert_no_overlap(folds)
    log(f"[{name}] folds={[f.name for f in folds]} purge={purge}")
    for f in folds:
        log(f"    {f.name}: train {f.train_start}..{f.train_end} | valid {f.valid_start}..{f.valid_end} | test {f.test_start}..{f.test_end}")

    # ---- shared (fold independent) feature transform --------------------
    fcfg = feat_mod.FeatureConfig.from_dict(cfg["features"])
    proxies = None
    if fcfg.neutralize != "none":
        pnames = feat_mod.PROXY_SETS[fcfg.neutralize]
        proxies = feat_mod.build_proxies(raw, panel, pnames)
    fp_shared = feat_mod.FeatureProcessor(cfg=fcfg, proxies=proxies)
    t0 = time.time()
    Xs = fp_shared.transform_shared(X, panel)
    del X
    log(f"[{name}] shared feature transform done in {time.time()-t0:.0f}s shape={Xs.shape}")

    close_grid = lab_mod.close_grid(raw, panel)

    # ---- per-fold train / predict ---------------------------------------
    dates = cal.to_numpy()
    date_codes = panel.date_codes
    pred_full = np.full(len(index), np.nan, dtype=np.float64)
    fold_rows = []
    train_ic_train = []
    for f in folds:
        tr = f.mask(cal, "train")
        va = f.mask(cal, "valid")
        te = f.mask(cal, "test")
        r_tr = np.nonzero(tr[date_codes] & np.isfinite(y))[0]
        r_va = np.nonzero(va[date_codes] & np.isfinite(y))[0]
        r_te = np.nonzero(te[date_codes])[0]
        if len(r_tr) < 500 or len(r_va) < 50:
            raise RuntimeError(f"{f.name}: not enough train/valid rows ({len(r_tr)}, {len(r_va)})")

        fp = feat_mod.FeatureProcessor(cfg=fcfg, proxies=proxies)
        fp.fit_fold(Xs, y, panel, r_tr, fnames)
        Xtr = fp.transform_fold(Xs[r_tr])
        Xva = fp.transform_fold(Xs[r_va])
        Xte = fp.transform_fold(Xs[r_te])
        kept = fp.kept_names()

        swcfg = cfg["sample_weight"]
        w_tr = make_sample_weights(
            swcfg["kind"], date_codes[r_tr], cal,
            pd.Timestamp(f.train_end), close_grid, panel, swcfg,
        )

        model = model_mod.build_model(cfg["model"])
        t0 = time.time()
        model.fit(Xtr, y[r_tr], sample_weight=w_tr, X_valid=Xva, y_valid=y[r_va])
        p_te = np.asarray(model.predict(Xte), dtype=np.float64)
        pred_full[r_te] = p_te
        ms = met_mod.signal_metrics(
            pd.Series(p_te, index=index[r_te]), pd.Series(y[r_te], index=index[r_te])
        )
        tr_ic = met_mod.signal_metrics(
            pd.Series(np.asarray(model.predict(Xtr))[:200000], index=index[r_tr][:200000]),
            pd.Series(y[r_tr][:200000], index=index[r_tr][:200000]),
        )
        train_ic_train.append(tr_ic["ic"])
        fold_rows.append(
            {
                "fold": f.name,
                "n_train": int(len(r_tr)),
                "n_valid": int(len(r_va)),
                "n_test": int(len(r_te)),
                "n_features": len(kept),
                "train_ic": tr_ic["ic"],
                "test_ic": ms["ic"],
                "test_rank_ic": ms["rank_ic"],
                "test_icir": ms["icir"],
                "seconds": round(time.time() - t0, 1),
                "model": model.info(),
            }
        )
        log(f"    {f.name}: n_tr={len(r_tr)} n_feat={len(kept)} train_ic={tr_ic['ic']:.4f} test_ic={ms['ic']:.4f} test_ric={ms['rank_ic']:.4f} [{time.time()-t0:.0f}s]")
        del Xtr, Xva, Xte, fp, model

    test_rows = np.nonzero(np.isfinite(pred_full))[0]
    pred = pd.Series(pred_full[test_rows], index=index[test_rows], name="score")
    label_te = pd.Series(y[test_rows], index=index[test_rows], name="label")

    # ---- score post-processing (point-in-time, cross-sectional) ---------
    sc = cfg.get("score", {})
    pred_raw = pred.copy()
    if sc.get("post") == "rank":
        pred = sig_mod.rank_transform(pred)
    elif sc.get("post") == "winsor":
        pred = sig_mod.winsorize_score(pred, 5.0)
    if sc.get("neutralize", "none") != "none":
        pnames = feat_mod.PROXY_SETS[sc["neutralize"]]
        pm = pd.DataFrame(
            feat_mod.build_proxies(raw, panel, pnames)[test_rows], index=index[test_rows], columns=pnames
        )
        pred = sig_mod.neutralize_score(pred, pm)

    sig = met_mod.signal_metrics(pred, label_te)

    # ---- backtest --------------------------------------------------------
    costs = bt_mod.CostConfig(
        open_cost=cfg["costs"]["open_cost"],
        close_cost=cfg["costs"]["close_cost"],
        min_cost=cfg["costs"]["min_cost"],
        limit_threshold=cfg["costs"]["limit_threshold"],
        deal_price=cfg["costs"]["deal_price"],
    ).scale(cfg["costs"].get("scale", 1.0))
    strat_cfg = port_mod.strategy_config(cfg["portfolio"])

    bt_start = cfg["backtest"].get("start") or str(pred.index.get_level_values(0).min().date())
    bt_end = cfg["backtest"].get("end")
    report, port, positions = bt_mod.run_backtest(
        pred, strat_cfg, benchmark=d["benchmark"], start_time=bt_start, end_time=bt_end,
        account=cfg["backtest"]["account"], costs=costs,
    )

    # ---- multiple-testing statistics ------------------------------------
    ex = met_mod.excess_return_series(report)
    dsr = met_mod.deflated_sharpe_ratio(ex, n_trials=1)

    result = {
        "name": name,
        "config": cfg,
        "signal": sig,
        "portfolio": port,
        "dsr_selfonly": dsr,
        "folds": fold_rows,
        "data_summary": {
            "n_rows": int(len(index)),
            "n_features_raw": len(fnames),
            "n_features_used_last_fold": fold_rows[-1]["n_features"],
            "label_finite_frac": finite_frac,
            "purge_days": purge,
            "folds": [f.as_dict() for f in folds],
            "feature_set": d["feature_set"],
        },
        "feature_diag": fp_shared.diag_,
        "elapsed_sec": round(time.time() - t_start, 1),
    }

    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "config.json", "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2, ensure_ascii=False, default=str)
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False, default=str)
        pred.to_pickle(out_dir / "pred.pkl")
        label_te.to_pickle(out_dir / "label.pkl")
        report.to_parquet(out_dir / "report_normal.parquet")
        pd.DataFrame(fold_rows).to_csv(out_dir / "folds.csv", index=False)
        _append_ledger(result)

    log(
        f"[{name}] IC={sig['ic']:.4f} RIC={sig['rank_ic']:.4f} ICIR={sig['icir']:.3f} | "
        f"excess(cost)={port['excess_ann_return_with_cost']*100:.2f}% IR={port['excess_ir_with_cost']:.3f} "
        f"MDD={port['excess_max_drawdown_with_cost']*100:.2f}% turn={port['daily_turnover']*100:.2f}% "
        f"cost={port['ann_cost_drag']*100:.2f}% | {result['elapsed_sec']}s"
    )
    return result


def _append_ledger(result: dict) -> None:
    """Append one summary row per trial -- the honest multiple-testing ledger."""
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    port = result["portfolio"]
    sig = result["signal"]
    ex_sharpe = None
    try:
        rep = pd.read_parquet(OUT_ROOT / result["name"] / "report_normal.parquet")
        e = met_mod.excess_return_series(rep).dropna()
        ex_sharpe = float(e.mean() / e.std(ddof=1)) if len(e) > 5 and e.std(ddof=1) > 0 else None
    except Exception:
        pass
    row = {
        "name": result["name"],
        "ts": pd.Timestamp.now().isoformat(timespec="seconds"),
        "ic": sig["ic"],
        "rank_ic": sig["rank_ic"],
        "icir": sig["icir"],
        "rank_icir": sig["rank_icir"],
        "excess_ann_return_with_cost": port["excess_ann_return_with_cost"],
        "excess_ir_with_cost": port["excess_ir_with_cost"],
        "excess_max_drawdown_with_cost": port["excess_max_drawdown_with_cost"],
        "daily_turnover": port["daily_turnover"],
        "ann_cost_drag": port["ann_cost_drag"],
        "ann_return_with_cost": port["ann_return_with_cost"],
        "excess_sharpe_daily": ex_sharpe,
        "elapsed_sec": result["elapsed_sec"],
        "label": result["config"]["label"],
        "feature_set": result["config"]["data"]["feature_set"],
        "features": result["config"]["features"],
        "cv": result["config"]["cv"],
        "model": result["config"]["model"].get("kind"),
        "sample_weight": result["config"]["sample_weight"],
        "score": result["config"].get("score"),
        "portfolio": result["config"]["portfolio"],
        "costs": result["config"]["costs"],
    }
    with open(LEDGER, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


# --------------------------------------------------------------------------- #
# driver helpers
# --------------------------------------------------------------------------- #
def run_matrix(base: dict, variants: list[dict], continue_on_error: bool = True) -> list[dict]:
    results = []
    for v in variants:
        cfg = deep_update(base, v)
        try:
            results.append(run_experiment(cfg))
        except Exception as exc:  # keep the batch alive
            print(f"[FAIL] {cfg.get('name')}: {exc}")
            traceback.print_exc()
            if not continue_on_error:
                raise
            results.append({"name": cfg.get("name"), "error": str(exc)})
    return results
