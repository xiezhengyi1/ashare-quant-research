"""Decisive diagnostics requested by the Lead.

(A) sign control: negate the score -> must perform far worse (rules out a flipped
    score in portfolio construction);
(B) label winsorisation (Lead hypothesis 1: heavy-tailed 1-day open->close label
    makes LightGBM chase high-volatility names);
(C) turnover / cost sensitivity at fixed everything else (n_drop = 5 / 2 / 1);
(D) label horizon matching (h=5 with the same portfolio).

Every run now also reports excess vs the POOL's own equal-weight return, because
the strategy trades inside the pool while CSI300 is a different opportunity set.

    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\run_cost_pool_diag.py
"""
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)

import json  # noqa: E402

from quantlab.alpha import core_runner, leaderboard, v2data  # noqa: E402
from run_baseline_v2 import BASE  # noqa: E402

BASE_N1 = v2data.deep_update(BASE, {"name": "c_ndrop5", "label": {"kind": "next", "horizon": 1}})

VARIANTS = [
    # (A) sign control
    {"name": "ctl_negate_next1", "score": {"post": "none", "scale": -1.0}},
    # (B) label winsorisation
    {"name": "next1_w5", "label": {"kind": "next", "horizon": 1, "winsor_mad": 5.0}},
    {"name": "oc1_w5", "label": {"kind": "oc", "horizon": 1, "winsor_mad": 5.0}},
    # (C) turnover / cost sensitivity
    {"name": "c_ndrop2", "portfolio": {"n_drop": 2}},
    {"name": "c_ndrop1", "portfolio": {"n_drop": 1}},
    # (D) horizon matching: 5-day label with the same portfolio
    {"name": "c_h5_ndrop5", "label": {"kind": "next", "horizon": 5}},
    {"name": "c_h5_ndrop2", "label": {"kind": "next", "horizon": 5}, "portfolio": {"n_drop": 2}},
]

if __name__ == "__main__":
    t0 = time.time()
    for v in [BASE_N1] + [v2data.deep_update(BASE_N1, x) for x in VARIANTS]:
        try:
            r = core_runner.run_experiment(v)
            p, e, ep = r["portfolio"], r["excess"], r["excess_vs_pool"]
            print(json.dumps({
                "name": r["name"], "IC": round(r["signal"]["ic"], 4), "RankIC": round(r["signal"]["rank_ic"], 4),
                "ann": round(p["ann_return"], 4), "vol": round(p["ann_vol"], 4), "sharpe": round(p["sharpe"], 3),
                "beta": round(e["beta"], 3), "mdd": round(p["max_drawdown"], 4),
                "turn": round(p["avg_daily_turnover"], 4), "cost_drag": round(p["ann_cost_drag"], 4),
                "exc_csi300": round(e["excess_ann_return"], 4), "IR_csi300": round(e["information_ratio"], 3),
                "exc_pool": round(ep["excess_ann_return"], 4), "IR_pool": round(ep["information_ratio"], 3),
                "cash_shortfall_days": p["cash_shortfall_days"],
            }, ensure_ascii=False))
        except Exception as exc:
            import traceback
            print(f"[FAIL] {v.get('name')}: {exc}")
            traceback.print_exc()
    print(f"\nTOTAL {time.time()-t0:.0f}s")
    print(leaderboard.write_leaderboard(baseline_name="c_ndrop5"))
