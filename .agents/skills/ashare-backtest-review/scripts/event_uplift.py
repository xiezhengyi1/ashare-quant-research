"""Date-block uncertainty for a frozen score screen on out-of-time candidate events."""
import argparse
import json

import numpy as np
import pandas as pd


def diagnose(events, calendar, threshold=.5, block=10, draws=2000, seed=1402):
    assert calendar.is_unique and calendar.is_monotonic_increasing and len(calendar) >= block
    assert events.date.isin(calendar).all() and events[["score","net"]].notna().all().all()
    selected = events.score.ge(threshold)
    totals = events.assign(n=1, k=selected.astype(int), kept=events.net.where(selected, 0))
    daily = totals.groupby("date")[["n","k","net","kept"]].sum().reindex(calendar, fill_value=0)
    n,k,total,kept = daily.sum()
    result = dict(events=int(n), accepted=int(k), session_count=len(calendar), block_size=block,
                  bootstrap_draws=draws, seed=seed)
    if not 0 < k < n:
        return dict(result, difference=None, interval95=None, valid_draws=0)
    rng = np.random.default_rng(seed)
    blocks = (len(calendar)+block-1)//block
    starts = rng.integers(0,len(calendar),size=(draws,blocks,1))
    indices = ((starts+np.arange(block))%len(calendar)).reshape(draws,-1)[:,:len(calendar)]
    n_b,k_b,sum_b,kept_b = daily.to_numpy()[indices].sum(axis=1).T
    valid = k_b > 0
    diff = kept_b[valid]/k_b[valid] - sum_b[valid]/n_b[valid]
    return dict(result, difference=kept/k-total/n, valid_draws=int(valid.sum()),
                all_accepted_draws=int(((k_b == n_b) & valid).sum()),
                interval95=np.quantile(diff,[.025,.975]).tolist() if len(diff) else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("events")
    p.add_argument("calendar", help="CSV with a date column covering every evaluated trading day")
    p.add_argument("--score", required=True)
    p.add_argument("--net", required=True)
    p.add_argument("--eligible", help="Boolean column indicating a valid event label")
    p.add_argument("--year", required=True, type=int)
    args = p.parse_args()
    events = pd.read_csv(args.events, parse_dates=["date"]).rename(columns={args.score:"score",args.net:"net"})
    if args.eligible:
        events = events.loc[events[args.eligible].eq(True)]
    dates = pd.read_csv(args.calendar, usecols=["date"], parse_dates=["date"]).date
    result = diagnose(events.loc[events.date.dt.year.eq(args.year)], pd.DatetimeIndex(dates[dates.dt.year.eq(args.year)]))
    print(json.dumps(result, indent=2))
