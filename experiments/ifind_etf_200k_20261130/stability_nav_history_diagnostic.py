"""Compare dated ETF discounts to neutral peers using training data alone."""

import json

import numpy as np
import pandas as pd

from .stability import FOLDS
from .stability_broad_v7 import signals
from .stability_nav_history_data import OUT
from .stability_new_listings_v12 import inputs
from .stability_v3 import indicators


def compare_ifind(data):
    probe = json.loads((OUT/"train_ifind_check.json").read_text(encoding="utf-8"))
    observed = []
    for line in probe["data"]["answer"].splitlines():
        fields = line.strip("|").split("|")
        if len(fields)==7 and fields[2].isdigit():
            code,_,stamp,number,*_ = fields
            date = pd.to_datetime(stamp,format="%Y%m%d")
            observed.append((code,date,float(number)))
    baseline = pd.DataFrame(observed,columns=["code","date","ifind_unit_nav"])
    joined = data.merge(baseline,on=["code","date"],validate="one_to_one")
    assert len(joined)==len(baseline)==5
    joined["difference"] = joined.unit_nav-joined.ifind_unit_nav
    assert joined.difference.abs().le(.00005).all()
    joined.to_csv(OUT/"train_nav_sample_reconciliation.csv",index=False)


def main():
    bars,events,_ = inputs("train")
    observed = pd.read_csv(OUT/"training_unit_nav.csv",parse_dates=["date"])
    assert observed.date.between("2024-01-01","2025-12-31").all()
    compare_ifind(observed)
    nav = observed.pivot(index="date",columns="code",values="unit_nav").reindex_like(bars["close"])
    basis = np.log(bars["close"]/nav)
    reference = basis.shift().rolling(63,min_periods=45).median()
    unusual = basis-reference
    trend,_,corr = signals(bars,events)
    _,_,_,opening = indicators(bars,events)
    codes = bars["close"].columns
    rows = []
    for lag in (2,4):
        score = unusual.shift(lag).where(trend["momentum"].notna())
        for fold,span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for horizon in (8,20):
                opens = opening.loc[dates]
                realization = opens.shift(-horizon-1)/opens.shift(-1)-1
                change = basis.loc[dates].shift(-horizon-1)-basis.loc[dates].shift(-1)
                for day in dates[:-horizon-1:horizon+1]:
                    signal = score.loc[day]
                    rank = signal.rank(pct=True)
                    valid = realization.loc[day].notna()
                    extremes = rank.le(.25)&signal.lt(0)&valid
                    neutral = rank.between(.35,.65)&valid
                    outcomes = realization.loc[day].to_numpy()
                    basis_outcome = change.loc[day].to_numpy()
                    map_i = bars.index.get_loc(day)
                    used = []
                    for i in codes.get_indexer(signal.loc[extremes].sort_values().index):
                        if used and np.any(corr[map_i-1,i,used]>=.90):
                            continue
                        controls = neutral.to_numpy() & (corr[map_i-1,i]>=.75)
                        if not controls.any():
                            continue
                        j = int(np.argmax(np.where(controls,corr[map_i-1,i],-1.)))
                        used.append(i)
                        rows.append(dict(fold=fold,delay=lag,horizon=horizon,date=day,discounted=codes[i],
                                         neutral=codes[j],return_advantage=outcomes[i]-outcomes[j],
                                         basis_advantage=basis_outcome[i]-basis_outcome[j]))
    panel = pd.DataFrame(rows)
    panel.to_csv(OUT/"train_discount_events.csv",index=False)
    daily = panel.groupby(["fold","delay","horizon","date"]).agg(
        pairs=("discounted","size"),return_advantage=("return_advantage","median"),
        basis_advantage=("basis_advantage","median"))
    results = daily.groupby(["fold","delay","horizon"]).agg(
        dates=("pairs","size"),pairs=("pairs","sum"),return_advantage=("return_advantage","median"),
        basis_advantage=("basis_advantage","median"))
    results.to_csv(OUT/"train_discount_summary.csv")
    print("Five iFinD unit NAV samples matched")
    print(results.round(4).to_string())


if __name__=="__main__":
    main()
