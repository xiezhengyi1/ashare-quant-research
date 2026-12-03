"""Validation test 1: does the prototype reproduce the frozen baseline?

(a) my label builder vs the baseline's saved LABEL0
(b) my qlib-backtest wrapper vs the baseline's published numbers, using the
    baseline's own saved prediction signal
"""
import os
import sys
import time

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
import qlib  # noqa: E402
sys.path.append(_ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quantlab.alpha import expy  # noqa: E402

expy.bootstrap()
from quantlab.alpha import backtest as bt_mod  # noqa: E402
from quantlab.alpha import labels as lab_mod  # noqa: E402
from quantlab.alpha import metrics as met_mod  # noqa: E402
from quantlab.alpha import panel as panel_mod  # noqa: E402
from quantlab.alpha import qdata  # noqa: E402

URI = expy.DEFAULT_PROVIDER_URI
BASE = expy.WORKSPACE_ROOT / "experiments" / "csi300_alpha158_lightgbm" / "mlruns" / "1" / "37e3f6fe7cf24ba0b9de813b0b4727d8" / "artifacts"
expy.init_qlib(str(URI))

print("=" * 78)
print("(a) label reproduction")
print("=" * 78)
cal = qdata.get_calendar(URI, "2016-12-01", "2020-08-31")
insts = qdata.universe_instruments(URI, "csi300", "2016-12-01", "2020-08-31")
mask = qdata.membership_mask(URI, "csi300", cal)[insts]
stacked = mask.to_numpy().T
ii, ti = np.nonzero(stacked)
o = np.lexsort((ii, ti))
ti, ii = ti[o], ii[o]
index = pd.MultiIndex.from_arrays(
    [cal.to_numpy()[ti], np.asarray(insts, dtype=object)[ii]], names=["datetime", "instrument"]
)
panel = panel_mod.Panel(cal, insts, index)
raw = qdata.load_raw(URI, insts, "2016-12-01", "2020-08-31").reindex(index)
print("panel", index.shape, "insts", len(insts))

mine = lab_mod.make_label(raw, panel, horizon=1, delay=1, kind="raw")
ref = pd.read_pickle(BASE / "label.pkl")["LABEL0"]
j = pd.concat([mine.rename("mine"), ref.rename("ref")], axis=1, join="inner")
j = j[j["mine"].notna() & j["ref"].notna()]
print(f"overlapping rows: {len(j)}")
d = (j["mine"] - j["ref"]).abs()
print(f"max abs diff = {d.max():.3e}   mean abs diff = {d.mean():.3e}   corr = {j['mine'].corr(j['ref']):.10f}")
print("LABEL REPRO:", "PASS" if d.max() < 1e-9 else "FAIL")

print()
print("=" * 78)
print("(b) backtest reproduction from the baseline's saved prediction")
print("=" * 78)
pred = pd.read_pickle(BASE / "pred.pkl")["score"]
print("pred", pred.shape, pred.index.get_level_values(0).min().date(), pred.index.get_level_values(0).max().date())
expy.init_qlib(str(URI))
t0 = time.time()
report, port, positions = bt_mod.run_backtest(
    pred,
    {"class": "TopkDropoutStrategy", "module_path": "qlib.contrib.strategy",
     "kwargs": {"signal": "<PRED>", "topk": 50, "n_drop": 5}},
    benchmark="SH000300", start_time="2017-01-01", end_time="2020-08-01",
    account=100_000_000.0, costs=bt_mod.CostConfig(),
)
print(f"backtest wall time {time.time()-t0:.0f}s  report rows={len(report)}")
ref_rep = pd.read_pickle(BASE / "portfolio_analysis" / "report_normal_1day.pkl")
print("\nreturn series max abs diff vs qlib's own report:",
      float((report["return"] - ref_rep["return"]).abs().max()))

expected = {
    "ann_return_with_cost": 0.219721, "ir_with_cost": 0.9996, "max_drawdown_with_cost": -0.275582,
    "excess_ann_return_with_cost": 0.106159, "excess_ir_with_cost": 1.1867,
    "excess_max_drawdown_with_cost": -0.100053, "daily_turnover": 0.194875, "daily_cost": 0.00019445,
}
print(f"\n{'metric':38s} {'mine':>12s} {'published':>12s} {'diff':>12s}")
ok = True
for k, v in expected.items():
    m = port[k]
    diff = m - v
    flag = "" if abs(diff) < max(1e-3, abs(v) * 0.01) else "   <-- MISMATCH"
    if flag:
        ok = False
    print(f"{k:38s} {m:12.6f} {v:12.6f} {diff:12.2e}{flag}")
print("\nBACKTEST REPRO:", "PASS" if ok else "FAIL (check numbers above)")
