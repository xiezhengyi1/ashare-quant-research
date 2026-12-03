"""Diagnose whether lagged ETF share creation predicts future gross returns."""

import numpy as np
import pandas as pd

from .stability import FOLDS
from .stability_train_flows import CODES, OUT
from .stability_v2 import TRAIN_SPLITS, load
from .stability_v3 import indicators


def main():
    bars,actions = load("train",TRAIN_SPLITS)
    _,_,_,adj_open = indicators(bars,actions)
    rows = pd.read_csv(OUT/"shares_daily_2024_2025.csv",dtype={"date":str})
    rows.date = pd.to_datetime(rows.date,format="%Y%m%d")
    shares = rows.pivot(index="date",columns="code",values="shares").loc[bars.index,list(CODES)]
    assert shares.notna().all().all() and shares.index.max() <= pd.Timestamp("2025-12-31")
    splits = shares*0+1
    for s in actions["splits"]:
        if s["code"] in CODES:
            splits.loc[s["date"],s["code"]] = s["ratio"]
    flow = np.log(shares/splits.cumprod()).diff(20)
    daily, risk_panel = [], []
    for fold,span in FOLDS.items():
        evaluation = adj_open.loc[slice(*span)]
        for horizon in (5,10,20):
            future = evaluation.shift(-horizon-1)/evaluation.shift(-1)-1
            for delay in (2,5):
                signal = flow.shift(delay)
                z = (signal-signal.rolling(63,min_periods=45).median()).div(
                    signal.rolling(63,min_periods=45).std())
                for phase in (0,horizon//2):
                    for day in evaluation.index[phase:-horizon-1:horizon]:
                        by_asset = pd.DataFrame({"flow":signal.loc[day],"future":future.loc[day,list(CODES)]}).dropna()
                        if len(by_asset)!=len(CODES):
                            continue
                        ranked = by_asset.sort_values("flow",ascending=False)
                        daily.append(dict(fold=fold,horizon=horizon,delay=delay,phase=phase,date=day,
                                          rank_ic=ranked.flow.rank().corr(ranked.future.rank()),
                                          high_low_spread=ranked.future.iloc[:2].mean()-ranked.future.iloc[-2:].mean()))
                        if z.loc[day].notna().all():
                            risk_panel.append(dict(fold=fold,horizon=horizon,delay=delay,phase=phase,date=day,
                                                   median_impulse=z.loc[day].median(),
                                                   fund_mean_return=ranked.future.mean()))
    window = pd.DataFrame(daily)
    full = window.groupby(["horizon","delay","fold","phase"]).agg(
        windows=("date","size"),rank_ic=("rank_ic","mean"),spread=("high_low_spread","mean"))
    table = full.groupby(["horizon","delay"]).agg(
        median_ic=("rank_ic","median"),median_spread=("spread","median"),
        worst_spread=("spread","min"),positive_fraction=("spread",lambda x:x.gt(0).mean()))
    panel = pd.DataFrame(risk_panel)
    state = panel.assign(state=panel.median_impulse.gt(0)).groupby(["horizon","delay","state"]).agg(
        windows=("date","size"),gross_mean=("fund_mean_return","mean"))
    window.to_csv(OUT/"rank_windows.csv",index=False)
    full.to_csv(OUT/"rank_by_fold.csv")
    table.to_csv(OUT/"rank_summary.csv")
    state.to_csv(OUT/"risk_state_summary.csv")
    print(table.round(5).to_string())
    print(state.round(5).to_string())


if __name__=="__main__":
    main()
