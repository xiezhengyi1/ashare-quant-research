"""Compare ETF shock events to same-session peers in training only."""

import numpy as np
import pandas as pd

from .stability import FOLDS
from .stability_shock_reversal_v14 import FAMILIES, OUT, inputs, predictors, triggers


def main():
    OUT.mkdir(exist_ok=True)
    bars,events,_ = inputs("train")
    data = predictors(bars,events)
    columns = bars["close"].columns
    rows = []
    for name in FAMILIES:
        candidate = triggers(data,name,1.45)
        base = data["measure"]["raw_shock" if name=="raw_shock" else "relative_shock"]
        for fold,span in FOLDS.items():
            opens = data["opening"].loc[slice(*span)]
            for days in (4,8):
                advance = opens.shift(-days-1)/opens.shift(-1)-1
                # Samples from the same trading session share a market shock.
                most_recent = {}
                for t,date in enumerate(opens.index[:-days-1]):
                    shock = candidate.loc[date].to_numpy()
                    drift = data["drift"].loc[date].to_numpy()
                    vol = data["volatility"].loc[date].to_numpy()
                    label = advance.loc[date].to_numpy()
                    day = bars.index.get_loc(date)
                    eligible = data["rising"].loc[date].to_numpy()
                    calm = base.loc[date].between(-.90,.90).to_numpy()
                    pairable = eligible&calm&np.isfinite(label)&np.isfinite(vol)
                    for i in np.flatnonzero(np.isfinite(shock)&np.isfinite(label)):
                        if t-most_recent.get(i,-days-1)<=days:
                            continue
                        distance = np.abs(drift-drift[i])
                        similar = data["corr"][day-1,i]>=.75
                        vol_ratio = vol/vol[i]
                        controls = np.flatnonzero(pairable&similar&(distance<=.10)&
                                                  (vol_ratio>=.65)&(vol_ratio<=1.55))
                        if controls.size==0:
                            continue
                        closest = controls[np.argmin(distance[controls]/.10+np.abs(np.log(vol_ratio[controls])))]
                        rows.append(dict(family=name,fold=fold,hold=days,signal_date=date,code=columns[i],
                                         control=columns[closest],trade_return=label[i],peer_return=label[closest],
                                         advantage=label[i]-label[closest]))
                        most_recent[i] = t
    sampled = pd.DataFrame(rows)
    sampled.to_csv(OUT/"training_events.csv",index=False)
    grouped = sampled.groupby(["family","fold","hold","signal_date"]).agg(
        events=("code","size"),advantage=("advantage","median"),trade_return=("trade_return","median"))
    group_summary = grouped.groupby(level=[0,1,2]).agg(
        observations=("events","sum"),dates=("events","size"),
        median_advantage=("advantage","median"),median_gross=("trade_return","median"))
    group_summary.to_csv(OUT/"training_event_summary.csv")
    print(group_summary.round(4).to_string())


if __name__=="__main__":
    main()
