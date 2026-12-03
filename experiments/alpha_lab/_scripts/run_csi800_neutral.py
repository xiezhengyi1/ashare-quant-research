"""Complete the pre-registered csi800 set: the `neutral` arm (3 seeds).

The first attempt died on a broadcasting bug in ``cs_residualize`` (residual rows
were written back against the un-masked block), not on a result.  Re-running to
complete the pre-registered configuration list.

    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\run_csi800_neutral.py
"""
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quantlab.alpha import core_runner as CR  # noqa: E402
from quantlab.alpha import leaderboard, v2data as vd  # noqa: E402

CFG = {
    "name": "csi800_neutral_s42",
    "data": {"provider_uri": "data/qlib/cn_data_v2", "start": "2005-01-04", "end": "2023-12-31",
             "base_market": "csi800", "exclude_bj": True,
             "universe": {"min_listed_days": 250, "min_raw_price": 1.0, "max_raw_price": 1e6,
                          "liquidity_window": 60, "drop_illiquid_quantile": 0.0, "top_n": 0,
                          "cooldown_days": 60}},
    "features": {"vwap": "real", "extra": [], "winsor_mad": 5.0, "ts_norm": "none",
                 "cs_norm": "zscore", "neutralize": "style", "select": "none", "drop_dead": True},
    "label": {"kind": "next", "horizon": 10},
    "cv": {"test_start": "2015-01-01", "test_end": "2023-12-31", "valid_span": 250,
           "test_span": 250, "step": 250, "embargo_days": 5, "label_horizon": 21,
           "mode": "expanding", "min_train": 500},
    "model": {"kind": "lgbm", "params": {}, "num_boost_round": 1000, "early_stopping_rounds": 50},
    "portfolio": {"weight_fn": "topk_dropout", "top_k": 50, "n_drop": 1, "max_weight": 0.05,
                  "signal_lag": 1, "deal_price": "open", "risk_degree": 0.95,
                  "rebalance_mode": "set_change", "participation_limit": 0.10},
    "cost": {"scale": 1.0},
}
SEEDS = [42, 7, 2024]

if __name__ == "__main__":
    t0 = time.time()
    rows = []
    for s in SEEDS:
        cfg = vd.deep_update(CFG, {"name": f"csi800_neutral_s{s}", "seed": s,
                                   "model": {"params": {"seed": s, "bagging_seed": s + 1,
                                                        "feature_fraction_seed": s + 2,
                                                        "data_random_seed": s + 3}}})
        try:
            r = CR.run_experiment(cfg)
        except Exception:
            import traceback
            traceback.print_exc()
            continue
        p, e, ep = r["portfolio"], r["excess"], r["excess_vs_pool"]
        rows.append(dict(config="csi800_neutral", seed=s, ic=r["signal"]["ic"],
                         ann=p["ann_return"], exc_hs300=e["excess_ann_return"],
                         exc_pool=ep["excess_ann_return"], ir_pool=ep["information_ratio"],
                         t_nw=ep["excess_t_nw"], mdd=p["max_drawdown"], turn=p["avg_daily_turnover"]))
        print(f"[csi800_neutral s{s}] IC={r['signal']['ic']:.4f} ann={p['ann_return']*100:6.2f}% "
              f"excPOOL={ep['excess_ann_return']*100:6.2f}% IR={ep['information_ratio']:6.3f} "
              f"t={ep['excess_t_nw']:5.2f} mdd={p['max_drawdown']*100:6.2f}%", flush=True)
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(CR.OUT_ROOT / "_sensitivity" / "csi800_neutral.csv", index=False)
        print(f"\n  csi800_neutral mean exc_pool = {df['exc_pool'].mean()*100:+.2f}% "
              f"+/- {df['exc_pool'].std(ddof=1)*100:.2f}%   IC mean={df['ic'].mean():.4f}")
    print(f"TOTAL {time.time()-t0:.0f}s")
    print(leaderboard.write_leaderboard(baseline_name="csi300_h10_ndrop1"))
