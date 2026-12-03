"""Cross-check exchange share data and assess flow factors on 2024–2025 alone."""

import numpy as np
import pandas as pd

from .stability import FOLDS
from .stability_creation_v8 import inputs, predictors, share_record_date
from .stability_sse_share_data import OUT
from .stability_train_flows import CODES, OUT as IFIND
from .stability_v3 import indicators


def audit_training_shares(bars,events,shares):
    price_point = shares[list(CODES)].rename_axis(index="date",columns="code").stack().dropna()
    exchange = price_point.rename("exchange_shares").reset_index()
    vendor = pd.read_csv(IFIND/"shares_daily_2024_2025.csv",parse_dates=["date"])
    joined = exchange.merge(vendor,on=["code","date"],how="left",validate="one_to_one")
    assert len(joined)==len(bars.index)*len(CODES)
    joined["difference"] = joined.exchange_shares-joined.shares
    assert joined.difference.abs().le(5_000.0001).all()
    joined.to_csv(OUT/"train_ifind_share_check.csv",index=False)
    split_log = []
    for event in events["splits"]:
        code,day = event["code"],event["date"]
        record = share_record_date(shares.index,event)
        i = shares.index.get_loc(record)
        old,new = shares[code].iloc[i-1:i+1]
        assert abs(new/(old*event["ratio"])-1)<.10
        split_log.append(dict(code=code,first_split_open=day,settlement_date=record,ratio=event["ratio"],prior=old,post=new,
                              uncontrolled_change=new/old-1,
                              split_adjusted_change=new/(old*event["ratio"])-1))
    pd.DataFrame(split_log).to_csv(OUT/"train_share_split_checks.csv",index=False)
    print(f"{len(joined)} iFinD share comparisons within rounding tolerance; {len(split_log)} split checks")


def forecast_windows(bars,events,shares):
    scores,_,correlation = predictors(bars,events,shares)
    _,_,_,open_total = indicators(bars,events)
    traded_value = (bars["close"]*bars["volume"]).rolling(20,min_periods=18).median()
    candidates = list(scores)
    rows = []
    for fold,period in FOLDS.items():
        section = open_total.loc[slice(*period)]
        for horizon in (10,20):
            forward = section.shift(-horizon-1)/section.shift(-1)-1
            for day in section.index[:-horizon-1:horizon+1]:
                original = scores["price"].loc[day].dropna()
                liquid = traded_value.loc[day,original.index].sort_values(ascending=False,kind="stable")
                i = bars.index.get_loc(day)
                kept = []
                for j in bars["close"].columns.get_indexer(liquid.index):
                    if not kept or np.all(correlation[i,j,kept]<.95):
                        kept.append(j)
                codes = bars["close"].columns[kept]
                for name in candidates:
                    prediction = scores[name].loc[day,codes]
                    sample = pd.DataFrame({"score":prediction,"price":original.loc[codes],
                                           "forward":forward.loc[day,codes]}).dropna()
                    if len(sample)<8:
                        continue
                    n = len(sample)//4
                    spread = sample.nlargest(n,"score").forward.mean() - sample.nlargest(n,"price").forward.mean()
                    rows.append(dict(factor=name,fold=fold,horizon=horizon,date=day,pool=len(sample),edge=spread))
    tests = pd.DataFrame(rows)
    tests.to_csv(OUT/"training_forward_windows.csv",index=False)
    totals = tests.groupby(["factor","horizon","fold"]).edge.agg(
        windows="size",median="median",positive=lambda x:x.gt(0).mean())
    totals.to_csv(OUT/"training_forward_summary.csv")
    print(totals.xs(20,level="horizon").round(4).to_string())


if __name__=="__main__":
    bars,events,shares = inputs("train")
    audit_training_shares(bars,events,shares)
    forecast_windows(bars,events,shares)
