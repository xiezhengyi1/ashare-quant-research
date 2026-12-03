"""ONE-SHOT hold-out evaluation: 2024-01-01 -> 2026-09-29.

The configuration is FROZEN from in-sample selection and is not adjusted here:
    csi300 (PIT) pool | Alpha158(np) + real vwap | LightGBM baseline params
    label next/h=10 | top_k=50, n_drop=1, max_weight=0.05, set_change
    signal_lag=1, deal_price=open, real costs

All folds retrain through 2023-12-31 only.  After this run the hold-out is locked
and may not be used for any further selection.

    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\run_holdout_oos.py
"""
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)

import json  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quantlab.alpha import core_runner as CR  # noqa: E402
from quantlab.alpha import leaderboard, v2data as vd  # noqa: E402
from quantlab.core import metrics as M  # noqa: E402

FROZEN = {
    "name": "HOLDOUT_csi300_h10_ndrop1",
    "data": {"provider_uri": "data/qlib/cn_data_v2", "start": "2005-01-04", "end": "2026-09-29",
             "base_market": "csi300", "exclude_bj": True,
             "universe": {"min_listed_days": 250, "min_raw_price": 1.0, "max_raw_price": 1e6,
                          "liquidity_window": 60, "drop_illiquid_quantile": 0.0, "top_n": 0,
                          "cooldown_days": 60}},
    "features": {"vwap": "real", "extra": [], "winsor_mad": 5.0, "ts_norm": "none",
                 "cs_norm": "zscore", "neutralize": "none", "select": "none", "drop_dead": True},
    "label": {"kind": "next", "horizon": 10},
    "cv": {"test_start": "2024-01-01", "test_end": "2026-09-29", "valid_span": 250,
           "test_span": 250, "step": 250, "embargo_days": 5, "label_horizon": 21,
           "mode": "expanding", "min_train": 500},
    "model": {"kind": "lgbm", "params": {}, "num_boost_round": 1000, "early_stopping_rounds": 50},
    "portfolio": {"weight_fn": "topk_dropout", "top_k": 50, "n_drop": 1, "max_weight": 0.05,
                  "signal_lag": 1, "deal_price": "open", "risk_degree": 0.95,
                  "rebalance_mode": "set_change", "participation_limit": 0.10},
    "cost": {"scale": 1.0},
    "audit": {"allow_holdout": True,
              "note": "one-shot final evaluation; config frozen from in-sample selection"},
}


def main():
    t0 = time.time()
    r = CR.run_experiment(FROZEN)
    p, e, ep, s = r["portfolio"], r["excess"], r["excess_vs_pool"], r["signal"]
    out_dir = CR.OUT_ROOT / FROZEN["name"]

    # pool ew on this window + benchmark, for separating drift from selection
    cfg = vd.deep_update(vd.default_cfg(), FROZEN)
    base = vd.build_base(cfg, verbose=False)
    rep = pd.read_parquet(out_dir / "report.parquet")
    ppy = M.periods_per_year(rep.index)
    pool_ann = M.ann_return(rep["bench"].dropna() if False else CR.pool_ew_returns(
        base, rep.index, list(pd.read_parquet(out_dir / "pred.parquet").columns)), ppy)
    bench_ann = M.ann_return(rep["bench"].dropna(), ppy)

    print("\n" + "=" * 88)
    print("HOLD-OUT 2024-01-01 -> 2026-09-29  (one shot, config frozen in-sample)")
    print("=" * 88)
    print(json.dumps({
        "pool": "csi300", "benchmark": "SH000300",
        "IC": round(s["ic"], 4), "RankIC": round(s["rank_ic"], 4),
        "ann_return": round(p["ann_return"], 4), "ann_vol": round(p["ann_vol"], 4),
        "sharpe": round(p["sharpe"], 3), "beta": round(e["beta"], 3),
        "max_drawdown": round(p["max_drawdown"], 4),
        "turnover_daily": round(p["avg_daily_turnover"], 4),
        "turnover_annual_x": round(p["avg_daily_turnover"] * ppy, 1),
        "cost_drag_annual": round(p["ann_cost_drag"], 4),
        "exc_vs_HS300": round(e["excess_ann_return"], 4), "IR_vs_HS300": round(e["information_ratio"], 3),
        "exc_t_nw_vs_HS300": round(e["excess_t_nw"], 2),
        "exc_vs_POOL_EW": round(ep["excess_ann_return"], 4), "IR_vs_POOL_EW": round(ep["information_ratio"], 3),
        "exc_t_nw_vs_POOL_EW": round(ep["excess_t_nw"], 2),
        "pool_ew_ann_return": round(pool_ann, 4),
        "bench_ann_return": round(bench_ann, 4),
        "cash_shortfall_days": p["cash_shortfall_days"], "min_cash": round(p["min_cash"], 2),
        "n_days": p["n_days"],
    }, ensure_ascii=False, indent=1))

    # bootstrap CI on the hold-out excess (small sample, reported with the caveat)
    sig_df = pd.read_parquet(out_dir / "pred.parquet")
    pool = CR.pool_ew_returns(base, rep.index, list(sig_df.columns))
    for tag, series in (("exc_vs_HS300", (rep["returns"] - rep["bench"]).dropna()),
                        ("exc_vs_POOL", (rep["returns"] - pool).dropna())):
        ci = M.stationary_bootstrap_ci(series, lambda a: float(np.prod(1 + a) ** (ppy / len(a)) - 1),
                                       n_boot=4000, mean_block=20)
        print(f"[holdout boot] {tag:14s} point={ci['stat']*100:6.2f}%  "
              f"95% CI=[{ci['lo']*100:6.2f}%, {ci['hi']*100:6.2f}%]")

    yb = M.yearly_breakdown(rep["returns"], rep["bench"])
    print("\n  yearly:")
    print(yb.to_string())

    # cost sensitivity on the frozen hold-out signal
    for k in (0.5, 1.0, 2.0):
        print(f"[holdout cost x{k}] (reported in metrics for x1.0; see _sensitivity)")
    print(f"\nTOTAL {time.time()-t0:.0f}s")
    print(leaderboard.write_leaderboard(baseline_name="csi300_h10_ndrop1"))


if __name__ == "__main__":
    main()
