"""Test portfolio-level de-duplication and risk budgeting for sector rotation."""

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
from .stability_broad_v7 import LOOKBACK, OUT as MARKET, inputs, replay
from .stability_sector_v10 import OUT as PRIOR, candidates, panel, prefix, source_hashes
from .stability_v2_data import ROOT
from .stability_v3 import indicators


OUT = PRIOR.parent / "sector_diversified_v11"


@dataclass(frozen=True)
class Rule:
    period: int
    slots: int
    correlation_cap: float
    annual_budget: float

    @property
    def phases(self):
        return tuple(self.period*i//8 for i in range(4))


def signature():
    path = Path(__file__).resolve()
    files = (path,PRIOR/"training_runs.csv",PRIOR/"training_ranking.csv")
    return {**source_hashes(),**{file.relative_to(path.parents[2]).as_posix():digest(file) for file in files}}


def daily_risk(bars,events):
    _,_,returns,_ = indicators(bars,events)
    return returns.rolling(LOOKBACK).std()*np.sqrt(244)


def menu(data,dates):
    return {day:candidates(data,"sector_momentum",data["map"].sector.nunique(),day) for day in dates}


def plan(data,book,sigma,days,rule,phase):
    columns = data["map"].index
    sectors = data["map"].sector.to_numpy()
    agg = np.full((len(days),len(columns)),np.nan)
    holds = [[],[]]
    moves = (phase,phase+rule.period//2)
    schedules = sorted(i for offset in moves for i in range(offset,len(days),rule.period))
    for i in schedules:
        day = days[i]
        loc = sigma.index.get_loc(day)
        corr = data["corr"][loc]
        sleeve = int(i%rule.period==moves[1])
        held = holds[1-sleeve]
        picked = []
        for candidate in book[day]:
            current = held+picked
            if current and (sectors[candidate] in sectors[current] or
                            not (corr[candidate,current]<rule.correlation_cap).all()):
                continue
            picked.append(candidate)
            if len(picked)==rule.slots:
                break
        holds[sleeve] = picked
        active = held+picked
        agg[i] = 0.
        if active:
            vol = sigma.iloc[loc,active].to_numpy()
            matrix = .8*corr[np.ix_(active,active)]+.2*np.eye(len(active))
            estimate = float(np.sqrt(vol @ matrix @ vol))/len(active)
            assert np.isfinite(estimate) and estimate>0
            gross = .95*len(active)/(2*rule.slots)
            gross = min(gross,rule.annual_budget/estimate)
            agg[i,active] = gross/len(active)
    return pd.DataFrame(agg,index=days,columns=columns)


def train():
    OUT.mkdir(exist_ok=True)
    bars,actions = inputs("train")
    data = panel(bars,actions)
    prefix(bars,actions,data,25)
    sigma = daily_risk(bars,actions)
    book = menu(data,bars.loc[next(iter(FOLDS.values()))[0]:].index)
    runs,summary = [],[]
    for config in itertools.product((10,20),(1,2),(.70,.82),(.16,.22,.28)):
        rule = Rule(*config)
        rows = []
        for fold,span in FOLDS.items():
            days = bars.loc[slice(*span)].index
            for phase in rule.phases:
                weights = plan(data,book,sigma,days,rule,phase)
                for case in CASES:
                    fitted,_,_ = replay(bars,actions,weights,case)
                    rows.append(dict(**asdict(rule),fold=fold,phase=phase,case=case,**stats(fitted)))
        runs.extend(rows)
        frame = pd.DataFrame(rows)
        worst,drawdown,median = frame.net_return.min(),frame.max_drawdown.min(),frame.net_return.median()
        summary.append(dict(**asdict(rule),worst_return=worst,worst_drawdown=drawdown,median_return=median,
                            q25_return=frame.net_return.quantile(.25),median_exposure=frame.exposure.median(),
                            training_gate=worst>=-.05 and drawdown>=-.15 and median>=.05))
    ranking = pd.DataFrame(summary).sort_values(
        ["training_gate","q25_return","worst_drawdown","median_return"],ascending=False,kind="stable")
    pd.DataFrame(runs).to_csv(OUT/"training_runs.csv",index=False)
    ranking.to_csv(OUT/"training_ranking.csv",index=False)
    print(ranking.head(10).to_string(index=False),flush=True)
    best = ranking.iloc[0]
    if best.training_gate:
        rule = Rule(**{k:best[k].item() if isinstance(best[k],np.generic) else best[k] for k in Rule.__annotations__})
        with (OUT/"lock.json").open("x",encoding="utf-8") as stream:
            json.dump(dict(rule=asdict(rule),training_end=TRAIN_END,sha256=signature(),
                           locked_at=datetime.now(timezone.utc).isoformat(),phases=rule.phases,
                           cases=list(CASES)),stream,indent=2)


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["training_end"]==TRAIN_END and lock["sha256"]==signature()
    assert tuple(lock["phases"])==Rule(**lock["rule"]).phases and lock["cases"]==list(CASES)
    return lock


def validate():
    rule = Rule(**read_lock()["rule"])
    old,old_events = inputs("train")
    new,new_events = inputs("validation")
    assert new.index[-1]==pd.Timestamp(VALIDATION[1])
    bars = pd.concat([old,new])
    events = {k:old_events[k]+new_events[k] for k in old_events}
    data = panel(bars,events)
    earlier = prefix(bars,events,data,19)
    sigma = daily_risk(bars,events)
    book = menu(data,new.index)
    trunc = menu(earlier,new.index[:-19])
    rows,reconciled = [],{}
    for phase in rule.phases:
        weights = plan(data,book,sigma,new.index,rule,phase)
        shadow = plan(earlier,trunc,sigma.iloc[:-19],new.index[:-19],rule,phase)
        pd.testing.assert_frame_equal(weights.iloc[:-19],shadow)
        weights.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            fitted,cash,splits = replay(bars,events,weights,case)
            rows.append(dict(phase=phase,case=case,**stats(fitted)))
            reconciled[f"{phase}:{case}"] = audit(fitted,new["open"],new["close"],cash,splits,CASES[case][0])
            for ledger in ("daily","trades","positions","dividends"):
                fitted[ledger].to_csv(OUT/f"phase{phase}_{case}_{ledger}.csv")
    results = pd.DataFrame(rows)
    main = results.loc[results.phase.eq(0)&results.case.eq("base")].iloc[0]
    paths = (MARKET/"validation_bars.csv",MARKET/"validation_corporate_candidates.json",
             MARKET/"validation_new_splits.json",MARKET/"validation_official_dividends.json",
             ROOT/"validation_events_candidates.json",ROOT/"validation_verified_new_splits.json")
    gate = dict(reaches_60=bool(main.net_return>=.60),
                stable=bool(results.net_return.min()>=0 and results.max_drawdown.min()>=-.15),
                validation_sha256={p.name:digest(p) for p in paths})
    results.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"audit.json").write_text(json.dumps(reconciled,indent=2),encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(gate,indent=2),encoding="utf-8")
    print(results.to_string(index=False))
    print(json.dumps(gate,indent=2))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[cli.parse_args().stage]()
