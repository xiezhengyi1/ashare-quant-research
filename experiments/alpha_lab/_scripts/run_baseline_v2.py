"""Minimal end-to-end closure on the new dataset (data/qlib/cn_data_v2).

Baseline: point-in-time liquidity universe -> numpy Alpha158 -> LightGBM ->
quantlab.core walk-forward + cost-aware backtest + significance.

Run:
    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\run_baseline_v2.py
"""
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)

from quantlab.alpha import core_runner, leaderboard, v2data  # noqa: E402

BASE = {
    "name": "v2_base_alpha158_lgbm",
    "data": {
        "provider_uri": "data/qlib/cn_data_v2",
        "start": "2005-01-04",
        "end": "2023-12-31",
        # verified by the Lead: exactly 300 names/day, indices removed, ~no BJ
        "base_market": "univ_liquid300",
        "universe": {"min_listed_days": 250, "min_raw_price": 1.0, "max_raw_price": 1e6,
                     "liquidity_window": 60, "drop_illiquid_quantile": 0.0,
                     "top_n": 0, "cooldown_days": 60},
    },
    # cn_data_v2 carries a real `vwap` field (verified vwap == amount*10/volume to
    # float32 precision), so the 31 Alpha158 vwap columns are LIVE here -- unlike
    # the legacy dump where they were 100% NaN.
    "features": {"vwap": "real", "extra": [], "winsor_mad": 5.0, "ts_norm": "none",
                 "cs_norm": "zscore", "neutralize": "none", "select": "none", "drop_dead": True},
    "label": {"kind": "oc", "horizon": 1},
    "cv": {"test_start": "2015-01-01", "test_end": "2023-12-31", "valid_span": 250,
           "test_span": 250, "step": 250, "embargo_days": 5, "label_horizon": 21,
           "mode": "expanding", "min_train": 500},
    "model": {"kind": "lgbm", "params": {}, "num_boost_round": 1000, "early_stopping_rounds": 50},
    "portfolio": {"weight_fn": "topk_dropout", "top_k": 50, "n_drop": 5, "max_weight": 0.05,
                  "signal_lag": 1, "deal_price": "open", "risk_degree": 0.95,
                  "rebalance_mode": "set_change", "participation_limit": 0.10},
    "cost": {"scale": 1.0},
}

if __name__ == "__main__":
    t0 = time.time()
    res = core_runner.run_experiment(BASE)
    print(f"\nTOTAL {time.time()-t0:.0f}s")
    p = leaderboard.write_leaderboard(baseline_name="v2_base_alpha158_lgbm")
    print("leaderboard ->", p)
