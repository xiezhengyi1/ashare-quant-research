"""Daily range breakouts whose scheduled entries require price events."""

import argparse
import itertools
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest, simulate
from .stability_range_data import OUT
from .stability_v2 import TRAIN_SPLITS, load
from .stability_v2_data import ASSETS, ROOT
from .stability_v3 import indicators, signature as inherited_signature


DELAYS = (0,1,2,3)


@dataclass(frozen=True)
class Rule:
    entry: str
    lookback: int
    exit_type: str
    slots: int
    gross: float


def signature():
    path = Path(__file__).resolve()
    files = [path,path.with_name("stability_range_data.py"),OUT/"train_range.csv"]
    return {**inherited_signature(),**{p.name:digest(p) for p in files}}


def ranges(partition):
    source = pd.read_csv(OUT/f"{partition}_range.csv",index_col=0,header=[0,1],parse_dates=True)
    if partition=="train":
        assert source.index.max()<=pd.Timestamp(TRAIN_END)
    return source


def features(bars,events,high_low):
    assert bars.index.equals(high_low.index)
    _,_,returns,_ = indicators(bars,events)
    close = np.exp(returns.fillna(0).cumsum()).where(bars["close"].ffill().notna())
    payout = bars["close"].ffill()*0
    for e in events["dividends"]:
        payout.loc[e["ex_date"],e["code"]] += e["per_share"]
    multiplier = close/(bars["close"]+payout)
    high = ((high_low["high"]+payout)*multiplier).reindex_like(close)
    low = ((high_low["low"]+payout)*multiplier).reindex_like(close)
    daily_range = high-low
    true_range = pd.DataFrame(np.maximum.reduce([daily_range.to_numpy(),
        high.sub(close.shift()).abs().to_numpy(),low.sub(close.shift()).abs().to_numpy()]),
        columns=close.columns,index=close.index)
    atr = true_range.rolling(21,min_periods=19).mean()
    volume_amount = bars["volume"]*bars["close"]
    liquid = volume_amount.shift().rolling(20,min_periods=18).median().ge(5_000_000)
    can_enter = (close>close.rolling(63).mean()) & high.notna() & liquid
    contraction = (true_range.div(close.shift()).rolling(7,min_periods=7).median()
                   .div(true_range.div(close.shift()).rolling(42,min_periods=35).median()))
    squeezed = contraction.shift().rolling(12,min_periods=12).min().lt(.80)
    finish_near_high = (close-low).div(daily_range.where(daily_range.gt(0))).gt(.70)
    active_day = volume_amount.ge(volume_amount.shift().rolling(20,min_periods=18).median())
    quality = {
        "channel":can_enter,
        "contraction":can_enter & squeezed,
        "confirmed_close":can_enter & finish_near_high & active_day,
    }
    distance = {n:(close-high.shift().rolling(n,min_periods=int(n*.9)).max())/atr.where(atr.gt(0))
                for n in (20,55)}
    priority = returns.rolling(63).sum().rank(axis=1,pct=True)
    exit_line = low.shift().rolling(20,min_periods=18).min()
    return dict(close=close,quality=quality,distance=distance,priority=priority,atr=atr,
                exit_line=exit_line,can_enter=can_enter)


def target_matrix(info,dates,rule,delay):
    close = info["close"].loc[dates]
    atr = info["atr"].loc[dates]
    exit_line = info["exit_line"].loc[dates]
    breakout = info["distance"][rule.lookback]
    entry = (breakout.gt(0)&info["quality"][rule.entry]).shift(delay,fill_value=False)
    entry &= info["can_enter"]
    order = (breakout.clip(lower=0).shift(delay).rank(axis=1,pct=True)
             +info["priority"]).loc[dates].where(entry.loc[dates])
    codes = list(close.columns)
    groups = [ASSETS[code] for code in codes]
    values = close.to_numpy()
    recent_vol = atr.to_numpy()
    floor = exit_line.to_numpy()
    score = order.to_numpy()
    weights = np.full_like(values,np.nan)
    held = {}
    for i,price in enumerate(values):
        previous = set(held)
        for index,peak in list(held.items()):
            peak = max(peak,price[index])
            stop = floor[i,index] if rule.exit_type=="channel20" else peak-3.5*recent_vol[i,index]
            if price[index]<stop:
                del held[index]
            else:
                held[index] = peak
        by_group = {groups[idx] for idx in held}
        for index in np.argsort(-score[i],kind="stable"):
            if len(held)==rule.slots or np.isnan(score[i,index]):
                break
            if index not in held and index not in previous and groups[index] not in by_group:
                held[index] = price[index]
                by_group.add(groups[index])
        if set(held)!=previous:
            weights[i] = 0.
            weights[i,list(held)] = rule.gross/rule.slots
    return pd.DataFrame(weights,index=dates,columns=codes)


def train():
    bars,events = load("train",TRAIN_SPLITS)
    info = features(bars,events,ranges("train"))
    grid = [Rule(*spec) for spec in itertools.product(
        info["quality"],(20,55),("channel20","atr"),(3,4),(.80,.95))]
    rows,rank = [],[]
    for rule in grid:
        matched = []
        for fold,period in FOLDS.items():
            dates = bars.loc[slice(*period)].index
            for delay in DELAYS:
                plan = target_matrix(info,dates,rule,delay)
                for case in CASES:
                    result,_,_ = simulate(bars,events,plan,case)
                    matched.append(dict(**asdict(rule),fold=fold,signal_delay=delay,case=case,**stats(result)))
        rows.extend(matched)
        results = pd.DataFrame(matched)
        worst = results.net_return.min()
        dd = results.max_drawdown.min()
        rank.append(dict(**asdict(rule),worst_return=worst,worst_dd=dd,
                         lower_quartile=results.net_return.quantile(.25),
                         median=results.net_return.median(),median_orders=results.orders.median(),
                         qualified=worst>=-.05 and dd>=-.15))
    ranked = pd.DataFrame(rank).sort_values(
        ["qualified","lower_quartile","worst_return","worst_dd"],ascending=False,kind="stable")
    pd.DataFrame(rows).to_csv(OUT/"training_runs.csv",index=False)
    ranked.to_csv(OUT/"training_ranking.csv",index=False)
    print(ranked.head(12).to_string(index=False))
    acceptable = ranked[ranked.qualified]
    if acceptable.empty:
        return
    selected = acceptable.iloc[0]
    rule = {key:selected[key].item() if isinstance(selected[key],np.generic) else selected[key]
            for key in Rule.__annotations__}
    info = dict(created_at=datetime.now(timezone.utc).isoformat(),rule=rule,fit_end=TRAIN_END,
                validation_span=VALIDATION,target_net=.60,max_drawdown=.15,main_signal_delay=0,sha256=signature())
    with (OUT/"lock.json").open("x",encoding="utf-8") as f:
        json.dump(info,f,indent=2)
    print(json.dumps(rule,indent=2))


def validate():
    locked = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert locked["sha256"]==signature() and locked["fit_end"]==TRAIN_END
    old,oe = load("train",TRAIN_SPLITS)
    extra = json.loads((ROOT/"validation_verified_new_splits.json").read_text(encoding="utf-8"))
    new,ne = load("validation",extra)
    combined = pd.concat([old,new])
    events = {key:oe[key]+ne[key] for key in oe}
    high_low = pd.concat([ranges("train"),ranges("validation")])
    info = features(combined,events,high_low)
    cutoff = str(combined.index[-16].date())
    past_events = {key:[event for event in events[key] if event[name]<=cutoff]
                   for key,name in (("dividends","ex_date"),("splits","date"))}
    truncated = features(combined.iloc[:-15],past_events,high_low.iloc[:-15])
    rule = Rule(**locked["rule"])
    rows,checks = [],{}
    for delay in DELAYS:
        plan = target_matrix(info,new.index,rule,delay)
        pd.testing.assert_frame_equal(plan.iloc[:-15],target_matrix(truncated,new.index[:-15],rule,delay))
        for case in CASES:
            fitted,dividends,splits = simulate(new,ne,plan,case)
            rows.append(dict(signal_delay=delay,case=case,**stats(fitted)))
            checks[f"{delay}:{case}"] = audit(fitted,new["open"],new["close"],dividends,splits,CASES[case][0])
            if case=="base":
                for field in ("positions","daily","trades"):
                    fitted[field].to_csv(OUT/f"delay{delay}_{field}.csv")
                plan.to_csv(OUT/f"delay{delay}_targets.csv")
    result = pd.DataFrame(rows)
    base = result[result.case.eq("base")]
    primary = base[base.signal_delay.eq(locked["main_signal_delay"])].iloc[0]
    gate = dict(net=float(primary.net_return),reaches_60=bool(primary.net_return>=locked["target_net"]),
                worst_drawdown=float(result.max_drawdown.min()),
                stable=bool(result.max_drawdown.min()>=-locked["max_drawdown"] and base.net_return.ge(0).all()))
    (OUT/"validation_gate.json").write_text(json.dumps(gate,indent=2),encoding="utf-8")
    (OUT/"audit.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    result.to_csv(OUT/"validation_2026.csv",index=False)
    print(result.to_string(index=False))
    print(json.dumps(gate,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[parser.parse_args().stage]()
