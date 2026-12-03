"""Step 1 of the Lead's plan: CSI300 pool + SH000300 benchmark, h=10, n_drop grid.

Goal: decide whether the pool switch (the project's watershed) turns the strategy
positive.  Reports excess vs BOTH:
  * SH000300  -- market-cap weighted index, for external communication;
  * the csi300 pool's own equal-weight return -- the correct internal reference
    for a ~equal-weight TopkDropout book.

    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\run_csi300_grid.py
"""
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)

import json  # noqa: E402

from quantlab.alpha import core_runner, leaderboard, v2data  # noqa: E402

CSI300_BASE = {
    "name": "csi300_h10_ndrop5",
    "data": {
        "provider_uri": "data/qlib/cn_data_v2",
        "start": "2005-01-04",
        "end": "2023-12-31",
        "base_market": "csi300",          # point-in-time segmented membership file
        "exclude_bj": True,
        "universe": {"min_listed_days": 250, "min_raw_price": 1.0, "max_raw_price": 1e6,
                     "liquidity_window": 60, "drop_illiquid_quantile": 0.0,
                     "top_n": 0, "cooldown_days": 60},
    },
    "features": {"vwap": "real", "extra": [], "winsor_mad": 5.0, "ts_norm": "none",
                 "cs_norm": "zscore", "neutralize": "none", "select": "none", "drop_dead": True},
    "label": {"kind": "next", "horizon": 10},
    "cv": {"test_start": "2015-01-01", "test_end": "2023-12-31", "valid_span": 250,
           "test_span": 250, "step": 250, "embargo_days": 5, "label_horizon": 21,
           "mode": "expanding", "min_train": 500},
    "model": {"kind": "lgbm", "params": {}, "num_boost_round": 1000, "early_stopping_rounds": 50},
    "portfolio": {"weight_fn": "topk_dropout", "top_k": 50, "n_drop": 5, "max_weight": 0.05,
                  "signal_lag": 1, "deal_price": "open", "risk_degree": 0.95,
                  "rebalance_mode": "set_change", "participation_limit": 0.10},
    "cost": {"scale": 1.0},
}

GRID = [
    {"name": "csi300_h10_ndrop5", "portfolio": {"n_drop": 5}},
    {"name": "csi300_h10_ndrop2", "portfolio": {"n_drop": 2}},
    {"name": "csi300_h10_ndrop1", "portfolio": {"n_drop": 1}},
]

if __name__ == "__main__":
    t0 = time.time()
    for v in [CSI300_BASE] + [v2data.deep_update(CSI300_BASE, x) for x in GRID[1:]]:
        try:
            r = core_runner.run_experiment(v)
            p, e, ep = r["portfolio"], r["excess"], r["excess_vs_pool"]
            print(json.dumps({
                "name": r["name"], "IC": round(r["signal"]["ic"], 4),
                "RankIC": round(r["signal"]["rank_ic"], 4),
                "ann": round(p["ann_return"], 4), "vol": round(p["ann_vol"], 4),
                "sharpe": round(p["sharpe"], 3), "beta_vs_HS300": round(e["beta"], 3),
                "mdd": round(p["max_drawdown"], 4),
                "turn_daily": round(p["avg_daily_turnover"], 4),
                "turn_annual_x": round(p["avg_daily_turnover"] * 243, 1),
                "cost_drag": round(p["ann_cost_drag"], 4),
                "exc_HS300": round(e["excess_ann_return"], 4), "IR_HS300": round(e["information_ratio"], 3),
                "exc_POOL_EW": round(ep["excess_ann_return"], 4), "IR_POOL_EW": round(ep["information_ratio"], 3),
                "pool_ew_ann": round(ep["pool_ann_return"], 4), "pool_ew_mdd": None,
                "cash_shortfall_days": p["cash_shortfall_days"], "min_cash": round(p["min_cash"], 2),
            }, ensure_ascii=False), flush=True)
        except Exception as exc:
            import traceback
            print(f"[FAIL] {v.get('name')}: {exc}")
            traceback.print_exc()
    print(f"\nTOTAL {time.time()-t0:.0f}s")
    print(leaderboard.write_leaderboard(baseline_name="csi300_h10_ndrop5"))
