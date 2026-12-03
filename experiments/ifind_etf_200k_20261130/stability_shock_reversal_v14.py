"""Study short-horizon ETF dislocations and freeze a long-only trading rule."""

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
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_broad_data import MIN_NOTIONAL
from .stability_broad_v7 import OUT as MARKET, signals
from .stability_new_listings_v12 import OUT as ARCHIVE
from .stability_new_listings_v12 import inputs, replay, sources as data_sources
from .stability_v2_data import ROOT
from .stability_v3 import indicators


OUT = ARCHIVE.parent/"shock_reversal_v14"
FAMILIES = ("raw_shock","relative_shock","relative_recovery")
DELAYS = (0,1,2,3)


@dataclass(frozen=True)
class Rule:
    family: str
    threshold: float
    hold: int
    slots: int
    gross: float


def hashes():
    current = Path(__file__).resolve()
    return {**data_sources(),current.relative_to(current.parents[2]).as_posix():digest(current)}


def predictors(bars,events):
    _,_,returns,opening = indicators(bars,events)
    _,_,corr = signals(bars,events)
    market = bars["close"]
    liquid = (market*bars["volume"]).rolling(20,min_periods=18).median().ge(MIN_NOTIONAL)
    live = market.notna()&liquid
    drift = returns.rolling(63).sum().shift(3)
    rising = drift.gt(0)&live
    residual = np.full(returns.shape,np.nan)
    observed = (returns.notna()&live).to_numpy()
    daily = returns.to_numpy()
    for i in range(1,len(returns)):
        similar = (corr[i-1]>=.75)&observed[i][None,:]
        np.fill_diagonal(similar,False)
        count = similar.sum(axis=1)
        valid = observed[i]&(count>=2)
        reference = np.where(observed[i],daily[i],0.)
        residual[i,valid] = daily[i,valid] - (similar[valid] @ reference)/count[valid]
    relative = pd.DataFrame(residual,index=returns.index,columns=returns.columns)
    measure = {
        "raw_shock":returns.rolling(3).sum()/(returns.rolling(63,min_periods=48).std().shift()*np.sqrt(3)),
        "relative_shock":relative.rolling(3).sum()/(relative.rolling(42,min_periods=31).std().shift()*np.sqrt(3)),
    }
    measure["relative_recovery"] = measure["relative_shock"].where(market.gt(bars["open"]))
    volatility = returns.rolling(63,min_periods=50).std().shift()
    return dict(measure=measure,rising=rising,drift=drift,volatility=volatility,
                corr=corr,opening=opening)


def triggers(info,family,threshold):
    z = info["measure"][family]
    event = z.le(-threshold) & info["rising"]
    return (-z).where(event&~event.shift(fill_value=False))


def allocations(info,dates,rule,delay):
    active = {}
    trigger = triggers(info,rule.family,rule.threshold).shift(delay)
    trigger = trigger.where(info["rising"])
    corr = info["corr"]
    targets = np.full((len(dates),len(trigger.columns)),np.nan)
    calendar_loc = trigger.index.get_indexer(dates)
    for k,loc in enumerate(calendar_loc):
        previous = tuple(active)
        healthy = info["rising"].iloc[loc].to_numpy()
        active = {code:t for code,t in active.items() if t>k and healthy[code]}
        sampled = trigger.iloc[loc].to_numpy()
        if len(active)<rule.slots:
            for code in np.argsort(-sampled,kind="stable"):
                if not np.isfinite(sampled[code]):
                    break
                if code in active or (active and not (corr[loc,code,list(active)]<.82).all()):
                    continue
                active[code] = k+rule.hold
                if len(active)==rule.slots:
                    break
        if tuple(active)!=previous:
            targets[k] = 0.
            targets[k,list(active)] = rule.gross/rule.slots
    return pd.DataFrame(targets,index=dates,columns=trigger.columns)


def inspect_prefix(bars,events,info,removed):
    day = str(bars.index[-removed-1].date())
    allowed = {"splits":[e for e in events["splits"] if e["date"]<=day],
               "dividends":[e for e in events["dividends"] if e["ex_date"]<=day]}
    earlier = predictors(bars.iloc[:-removed],allowed)
    for family,values in info["measure"].items():
        pd.testing.assert_frame_equal(values.iloc[:-removed],earlier["measure"][family])
    pd.testing.assert_frame_equal(info["rising"].iloc[:-removed],earlier["rising"])
    np.testing.assert_array_equal(info["corr"][:-removed],earlier["corr"])
    return earlier


def train():
    OUT.mkdir(exist_ok=True)
    bars,events,new = inputs("train")
    info = predictors(bars,events)
    inspect_prefix(bars,events,info,27)
    runs,summary = [],[]
    for spec in itertools.product(FAMILIES,(1.45,1.95),(4,8),(2,3),(.70,.95)):
        rule = Rule(*spec)
        rows = []
        for fold,span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for delay in DELAYS:
                weights = allocations(info,dates,rule,delay)
                for case in CASES:
                    book,*_ = replay(bars,events,weights,case)
                    rows.append(dict(**asdict(rule),fold=fold,delay=delay,case=case,**stats(book)))
        runs.extend(rows)
        scored = pd.DataFrame(rows)
        worst,dd,med = scored.net_return.min(),scored.max_drawdown.min(),scored.net_return.median()
        summary.append(dict(**asdict(rule),q25_return=scored.net_return.quantile(.25),median_return=med,
                            worst_return=worst,worst_drawdown=dd,median_exposure=scored.exposure.median(),
                            training_gate=worst>=-.05 and dd>=-.15 and med>=.05))
    rank = pd.DataFrame(summary).sort_values(
        ["training_gate","q25_return","worst_drawdown","median_return"],ascending=False,kind="stable")
    rank.to_csv(OUT/"training_ranking.csv",index=False)
    pd.DataFrame(runs).to_csv(OUT/"training_runs.csv",index=False)
    print(rank.head(12).to_string(index=False),flush=True)
    top = rank.iloc[0]
    if top.training_gate:
        rule = Rule(**{k:top[k].item() if isinstance(top[k],np.generic) else top[k] for k in Rule.__annotations__})
        with (OUT/"lock.json").open("x",encoding="utf-8") as stream:
            json.dump(dict(rule=asdict(rule),new_codes=new,sha256=hashes(),training_end=TRAIN_END,
                           locked_at=datetime.now(timezone.utc).isoformat(),delays=DELAYS,cases=list(CASES)),
                      stream,indent=2)


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["training_end"]==TRAIN_END and lock["sha256"]==hashes()
    assert lock["cases"]==list(CASES) and tuple(lock["delays"])==DELAYS
    return lock


def validation_inputs():
    locked = read_lock()
    old,old_events,_ = inputs("train")
    new,new_events,new_codes = inputs("validation")
    assert new.index[-1]==pd.Timestamp(VALIDATION[1]) and locked["new_codes"]==new_codes
    bars = pd.concat([old,new])
    events = {key:old_events[key]+new_events[key] for key in old_events}
    return Rule(**locked["rule"]), new.index,bars,events


def validate():
    rule,dates,bars,events = validation_inputs()
    info = predictors(bars,events)
    earlier = inspect_prefix(bars,events,info,27)
    rows,checks = [],{}
    for delay in DELAYS:
        weights = allocations(info,dates,rule,delay)
        pd.testing.assert_frame_equal(weights.iloc[:-27],allocations(earlier,dates[:-27],rule,delay))
        weights.to_csv(OUT/f"delay{delay}_targets.csv")
        for case in CASES:
            fitted,opened,marks,cash,splits = replay(bars,events,weights,case)
            rows.append(dict(delay=delay,case=case,**stats(fitted)))
            checks[f"{delay}:{case}"] = audit(fitted,opened,marks,cash,splits,CASES[case][0])
            for report in ("daily","positions","dividends","trades"):
                fitted[report].to_csv(OUT/f"delay{delay}_{case}_{report}.csv")
    table = pd.DataFrame(rows)
    primary = table.loc[table.delay.eq(0)&table.case.eq("base")].iloc[0]
    inputs_ = (ARCHIVE/"validation_bars.csv",ARCHIVE/"validation_extra_events.json",MARKET/"validation_bars.csv",
               MARKET/"validation_corporate_candidates.json",MARKET/"validation_new_splits.json",
               MARKET/"validation_official_dividends.json",ROOT/"validation_events_candidates.json",
               ROOT/"validation_verified_new_splits.json")
    gate = dict(reaches_60=bool(primary.net_return>=.60),
                stable=bool(table.net_return.min()>=0 and table.max_drawdown.min()>=-.15),
                validation_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in inputs_})
    table.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"audit.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(gate,indent=2),encoding="utf-8")
    print(table.to_string(index=False))
    print(json.dumps(gate,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[parser.parse_args().stage]()
