"""Pre-2026, matched cost comparison of lagged ETF-share exposure overlays."""

import json

import numpy as np
import pandas as pd

from .multifactor import stats
from .stability import CASES, simulate
from .stability_train_flows import CODES, OUT
from .stability_v2 import TRAIN_SPLITS, load
from .stability_v3 import (OUT as RANK, PHASES, RANK_FOLDS, Policy, indicators,
                           risk_matrices, scores, signature, stagger)


def main():
    frozen = json.loads((RANK/"lock.json").read_text(encoding="utf-8"))
    assert frozen["source_sha256"] == signature()
    policy = Policy(**frozen["active_policy"])
    bars,actions = load("train",TRAIN_SPLITS)
    fields,eligible,ret,_ = indicators(bars,actions)
    raw = pd.read_csv(OUT/"shares_daily_2024_2025.csv",dtype={"date":str})
    raw.date = pd.to_datetime(raw.date,format="%Y%m%d")
    assert raw.date.max() <= pd.Timestamp("2025-12-31")
    counts = raw.pivot(index="date",columns="code",values="shares").loc[bars.index,list(CODES)]
    conversion = counts*0+1
    for e in actions["splits"]:
        if e["code"] in CODES:
            conversion.loc[e["date"],e["code"]] = e["ratio"]
    flow = np.log(counts/conversion.cumprod()).diff(20)
    regime = {}
    for lag in (2,5):
        lagged = flow.shift(lag)
        center = lagged.shift().rolling(63,min_periods=45).median()
        scale = lagged.shift().rolling(63,min_periods=45).std()
        measured = ((lagged-center)/scale).dropna(how="any").median(axis=1)
        regime[f"reduce_high_creations_lag{lag}"] = 1-.35*measured.gt(0)
        regime[f"reduce_low_creations_lag{lag}"] = 1-.35*measured.lt(0)
    rows = []
    for fold,span in RANK_FOLDS.items():
        dates = bars.loc[slice(*span)].index
        risk = risk_matrices(ret,dates)
        score = scores(fields,eligible,frozen["rolling_fits"][fold])[policy.signal]
        for phase in PHASES:
            original = stagger(score,dates,policy,phase,risk)
            plans = {"price_only":original}
            for name,scaler in regime.items():
                local = scaler.reindex(dates)
                assert local.notna().all()
                plans[name] = original.mul(local,axis=0)
            for name,targets in plans.items():
                for case in CASES:
                    result,_,_ = simulate(bars,actions,targets,case)
                    rows.append(dict(overlay=name,fold=fold,phase=phase,case=case,**stats(result)))
    runs = pd.DataFrame(rows)
    keys = ["fold","phase","case"]
    benchmark = runs[runs.overlay.eq("price_only")].set_index(keys)
    paired = runs.join(benchmark[["net_return","max_drawdown"]],on=keys,rsuffix="_price")
    paired["net_edge"] = paired.net_return-paired.net_return_price
    paired["dd_edge"] = paired.max_drawdown-paired.max_drawdown_price
    paired.to_csv(OUT/"paired_overlay_runs.csv",index=False)
    table = paired.groupby(["overlay","fold"]).agg(
        median_edge=("net_edge","median"),worst_net=("net_return","min"),worst_dd=("max_drawdown","min"),
        median_drawdown_change=("dd_edge","median"))
    table.to_csv(OUT/"paired_overlay_summary.csv")
    print(table.round(5).to_string())


if __name__=="__main__":
    main()
