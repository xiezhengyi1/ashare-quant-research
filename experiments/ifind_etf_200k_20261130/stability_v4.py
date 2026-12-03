"""Pre-2026 selection of open/close factors with persistent ETF holdings."""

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
from .stability_v2 import TRAIN_SPLITS, load
from .stability_v2_data import ASSETS, ROOT as DATA
from .stability_v3 import indicators, signature as dependency_signature


OUT = DATA/"open_close_v4"
PHASES = (0,1,2,3)


@dataclass(frozen=True)
class Rule:
    signal: str
    slots: int
    gross: float
    interval: int
    retain: bool


def signature():
    module = Path(__file__).resolve()
    return {**dependency_signature(),module.name:digest(module)}


def signals(bars,events):
    inputs,_,returns,_ = indicators(bars,events)
    total = np.exp(returns.fillna(0).cumsum()).where(bars["close"].ffill().notna())
    intraday = np.log(bars["close"]/bars["open"])
    overnight = returns-intraday
    scale = returns.abs().rolling(21,min_periods=19).sum()
    absorption = intraday.where(overnight.lt(0)&intraday.gt(0),0.) + intraday.where(overnight.gt(0)&intraday.lt(0),0.)
    confirmation = np.sign(intraday) * np.minimum(intraday.abs(),overnight.abs())
    confirmation = confirmation.where(intraday*overnight>0,0.)
    drift = intraday.rolling(21,min_periods=19).sum()/scale
    exposure = bars["close"]*bars["volume"]
    liquid = exposure.rolling(20,min_periods=18).median().ge(5_000_000)
    tradable = bars["close"].notna() & bars["open"].notna()
    eligible = liquid & tradable & (total>total.rolling(84).mean()) & returns.rolling(63).sum().gt(0)
    risk_exit = (total<total.rolling(42).mean()) | (total<.92*total.rolling(21).max())
    trend = .45*inputs["return_63"]+.55*inputs["return_126"]
    result = {
        "trend_breakout":.60*trend+.20*inputs["direction_efficiency_63"]+.20*inputs["distance_to_high_84"],
        "intraday_drift":.55*trend+.45*(drift.rank(axis=1,pct=True)-.5),
        "gap_absorption":.55*trend+.45*((absorption.rolling(21).sum()/scale).rank(axis=1,pct=True)-.5),
        "gap_confirmation":.55*trend+.45*((confirmation.rolling(21).sum()/scale).rank(axis=1,pct=True)-.5),
    }
    return {name:field.where(eligible) for name,field in result.items()}, risk_exit


def schedule(score,risk_exit,dates,rule,phase):
    weights = pd.DataFrame(np.nan,index=dates,columns=score.columns)
    rebalances = set(dates[phase::rule.interval])
    held = []
    for day in dates:
        previous = held
        held = [code for code in previous if not risk_exit.at[day,code]]
        if day in rebalances:
            ranked = score.loc[day].dropna().sort_values(ascending=False,kind="stable").index
            allowed = [code for code in ranked if not risk_exit.at[day,code]]
            retained = [code for code in held if code in allowed[:rule.slots*2]] if rule.retain else []
            groups = {ASSETS[code]:code for code in retained}
            for code in allowed:
                if len(groups)==rule.slots:
                    break
                groups.setdefault(ASSETS[code],code)
            held = list(groups.values())
        if set(held)!=set(previous):
            weights.loc[day] = 0.
            weights.loc[day,held] = rule.gross/rule.slots
    return weights


def train():
    OUT.mkdir(exist_ok=True)
    bars,events = load("train",TRAIN_SPLITS)
    factors,exits = signals(bars,events)
    candidates = [Rule(*spec) for spec in itertools.product(factors,(3,4),(.80,.95),(5,10),(False,True))]
    ranking, runs = [], []
    for rule in candidates:
        sample = []
        for fold,span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in PHASES:
                plan = schedule(factors[rule.signal],exits,dates,rule,phase)
                for case in CASES:
                    fitted,_,_ = simulate(bars,events,plan,case)
                    sample.append(dict(**asdict(rule),fold=fold,phase=phase,case=case,**stats(fitted)))
        runs.extend(sample)
        df = pd.DataFrame(sample)
        worst_net,worst_dd = df.net_return.min(),df.max_drawdown.min()
        ranking.append(dict(**asdict(rule),worst_train_net=worst_net,worst_train_dd=worst_dd,
                            lower_quartile=df.net_return.quantile(.25),median=df.net_return.median(),
                            median_orders=df.orders.median(),qualified=worst_net>=-.05 and worst_dd>=-.15))
    ranks = pd.DataFrame(ranking).sort_values(["qualified","lower_quartile","worst_train_net","median"],
                                            ascending=False,kind="stable")
    ranks.to_csv(OUT/"training_ranking.csv",index=False)
    pd.DataFrame(runs).to_csv(OUT/"training_runs.csv",index=False)
    print(ranks.head(10).to_string(index=False))
    eligible = ranks[ranks.qualified]
    if eligible.empty:
        return
    winner = eligible.iloc[0]
    params = {key:winner[key].item() if isinstance(winner[key],np.generic) else winner[key]
              for key in Rule.__annotations__}
    lock = dict(created_at=datetime.now(timezone.utc).isoformat(),last_train_date=TRAIN_END,
                validation=VALIDATION,rule=params,main_phase=0,net_threshold=.60,drawdown_threshold=.15,
                source_sha256=signature())
    with (OUT/"lock.json").open("x",encoding="utf-8") as stream:
        json.dump(lock,stream,indent=2)
    print(json.dumps(params,indent=2))


def validate():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["source_sha256"]==signature() and lock["last_train_date"]==TRAIN_END
    old,oe = load("train",TRAIN_SPLITS)
    splits = json.loads((DATA/"validation_verified_new_splits.json").read_text(encoding="utf-8"))
    new,ne = load("validation",splits)
    bars = pd.concat([old,new])
    events = {key:oe[key]+ne[key] for key in oe}
    rule = Rule(**lock["rule"])
    factors,exits = signals(bars,events)
    boundary = str(bars.index[-16].date())
    past_events = {key:[event for event in events[key] if event[field]<=boundary]
                   for key,field in (("dividends","ex_date"),("splits","date"))}
    old_factors,old_exits = signals(bars.iloc[:-15],past_events)
    marks,checks = [],{}
    for phase in PHASES:
        plan = schedule(factors[rule.signal],exits,new.index,rule,phase)
        prefix = schedule(old_factors[rule.signal],old_exits,new.index[:-15],rule,phase)
        pd.testing.assert_frame_equal(plan.iloc[:-15],prefix)
        for case in CASES:
            fitted,payouts,conversions = simulate(new,ne,plan,case)
            marks.append(dict(phase=phase,case=case,**stats(fitted)))
            checks[f"{phase}:{case}"] = audit(fitted,new["open"],new["close"],payouts,conversions,CASES[case][0])
            if case=="base":
                for kind in ("daily","positions","trades"):
                    fitted[kind].to_csv(OUT/f"phase{phase}_{kind}.csv")
                plan.to_csv(OUT/f"phase{phase}_targets.csv")
    frame = pd.DataFrame(marks)
    base = frame[frame.case.eq("base")]
    main = base[base.phase.eq(lock["main_phase"])].iloc[0]
    status = dict(net=float(main.net_return),worst_drawdown=float(frame.max_drawdown.min()),
                  reaches_60=bool(main.net_return>=lock["net_threshold"]),
                  stable=bool(frame.max_drawdown.min()>=-lock["drawdown_threshold"] and base.net_return.ge(0).all()))
    frame.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"audit.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    print(frame.to_string(index=False))
    print(json.dumps(status,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[parser.parse_args().stage]()
