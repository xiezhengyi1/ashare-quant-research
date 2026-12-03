"""Label-engineering ablation (task-4 item 1) + no-skill placebo control.

Same folds, same model, same portfolio, same costs as the baseline -- only the
label changes.  Everything runs on quantlab/core.

    qlib\\.venv\\Scripts\\python.exe experiments\\alpha_lab\\_scripts\\run_label_ablation.py
"""
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, _ROOT)

from quantlab.alpha import core_runner, leaderboard, v2data  # noqa: E402
from run_baseline_v2 import BASE  # noqa: E402

# the true qlib-equivalent baseline label: close(t+2)/close(t+1) - 1
BASE_V2 = v2data.deep_update(BASE, {"name": "v2_base_next1", "label": {"kind": "next", "horizon": 1}})

VARIANTS = [
    {"name": "lab_next_h1", "label": {"kind": "next", "horizon": 1}},   # == qlib Alpha158 label
    {"name": "lab_next_h2", "label": {"kind": "next", "horizon": 2}},
    {"name": "lab_next_h5", "label": {"kind": "next", "horizon": 5}},
    {"name": "lab_next_h10", "label": {"kind": "next", "horizon": 10}},
    {"name": "lab_next_h20", "label": {"kind": "next", "horizon": 20}},
    {"name": "lab_cc_h5", "label": {"kind": "cc", "horizon": 5}},
    {"name": "lab_oc_h1", "label": {"kind": "oc", "horizon": 1}},
    {"name": "lab_oc_h5", "label": {"kind": "oc", "horizon": 5}},
    {"name": "lab_next5_voladj", "label": {"kind": "next", "horizon": 5, "vol_adj": True}},
    {"name": "lab_next5_rank", "label": {"kind": "next", "horizon": 5, "rank": True}},
    {"name": "lab_next5_winsor", "label": {"kind": "next", "horizon": 5, "winsor_mad": 3.0}},
]

if __name__ == "__main__":
    t0 = time.time()
    results = []
    for v in [BASE_V2] + [v2data.deep_update(BASE_V2, v) for v in VARIANTS]:
        try:
            results.append(core_runner.run_experiment(v))
        except Exception as exc:
            import traceback
            print(f"[FAIL] {v['name']}: {exc}")
            traceback.print_exc()
    print(f"\nTOTAL {time.time()-t0:.0f}s  ok={len(results)}")
    print(leaderboard.write_leaderboard(baseline_name="lab_next_h1"))
