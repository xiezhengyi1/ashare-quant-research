"""Test a causal broad-market risk switch on the expanded ETF archive."""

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
from .stability_broad_v7 import signals
from .stability_new_listings_actions import assemble, verify_partition
from .stability_new_listings_v12 import OUT as ARCHIVE
from .stability_new_listings_v12 import Rule as Allocator
from .stability_new_listings_v12 import inputs, model, prefix, replay, schedule, sources


OUT = ARCHIVE.parent/"expanded_risk_regime_v13"


@dataclass(frozen=True)
class Rule:
    signal: str
    period: int
    slots: int
    breadth_cutoff: float

    @property
    def allocator(self):
        return Allocator(self.signal,self.period,self.slots,.30)


def fingerprints():
    p = Path(__file__).resolve()
    files = (p,ARCHIVE/"training_ranking.csv",ARCHIVE/"training_market_regime.csv")
    return {**sources(),**{a.relative_to(p.parents[2]).as_posix():digest(a) for a in files}}


def participation(bars,events):
    names = [c for c in bars["close"] if not c.startswith(("511","551","518","15998"))]
    equities = bars.loc[:,bars.columns.get_level_values(1).isin(names)]
    actions = {key:[e for e in v if e["code"] in names] for key,v in events.items()}
    _,breadth,_ = signals(equities,actions)
    return breadth.rolling(5).median()


def targets(features,corr,sigma,breadth,dates,rule,phase):
    weights = schedule(features[rule.signal],corr,sigma,dates,rule.allocator,phase)
    is_risky = ~weights.columns.str.startswith(("511","551","518"))
    bond = weights.columns[weights.columns.str.startswith(("511","551"))]
    gold = weights.columns[weights.columns.str.startswith("518")]
    planned = weights.notna().any(axis=1) & breadth.loc[dates].lt(rule.breadth_cutoff)
    for day in dates[planned]:
        row = weights.loc[day].copy()
        released = .60*row.loc[is_risky].sum()
        row.loc[is_risky] *= .40
        for group in (bond,gold):
            positive = features["momentum"].loc[day,group].dropna()
            if not positive.empty:
                row.at[positive.idxmax()] += released*.5
        weights.loc[day] = row
    return weights


def train():
    OUT.mkdir(exist_ok=True)
    bars,events,new = inputs("train")
    features,corr,sigma = model(bars,events)
    prefix(bars,events,features,corr,sigma,37)
    breadth = participation(bars,events)
    records,summary = [],[]
    configs = itertools.product(("persistent_extension","acceleration"),(10,20),(1,2),(.50,.60))
    for spec in configs:
        rule = Rule(*spec)
        rows = []
        for fold,span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in rule.allocator.phases:
                weights = targets(features,corr,sigma,breadth,dates,rule,phase)
                for case in CASES:
                    ledger,*_ = replay(bars,events,weights,case)
                    rows.append(dict(**asdict(rule),fold=fold,phase=phase,case=case,**stats(ledger)))
        records.extend(rows)
        pnl = pd.DataFrame(rows)
        worst,dd,med = pnl.net_return.min(),pnl.max_drawdown.min(),pnl.net_return.median()
        summary.append(dict(**asdict(rule),worst_return=worst,worst_drawdown=dd,median_return=med,
                            q25_return=pnl.net_return.quantile(.25),median_exposure=pnl.exposure.median(),
                            training_gate=worst>=-.05 and dd>=-.15 and med>=.05))
    rank = pd.DataFrame(summary).sort_values(
        ["training_gate","q25_return","worst_drawdown","median_return"],ascending=False,kind="stable")
    rank.to_csv(OUT/"training_ranking.csv",index=False)
    pd.DataFrame(records).to_csv(OUT/"training_runs.csv",index=False)
    print(rank.head(10).to_string(index=False),flush=True)
    best = rank.iloc[0]
    if best.training_gate:
        rule = Rule(**{k:best[k].item() if isinstance(best[k],np.generic) else best[k] for k in Rule.__annotations__})
        with (OUT/"lock.json").open("x",encoding="utf-8") as file:
            json.dump(dict(rule=asdict(rule),training_end=TRAIN_END,new_codes=new,sha256=fingerprints(),
                           locked_at=datetime.now(timezone.utc).isoformat(),phases=rule.allocator.phases,
                           cases=list(CASES)),file,indent=2)


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["training_end"]==TRAIN_END and lock["sha256"]==fingerprints()
    assert lock["cases"]==list(CASES) and tuple(lock["phases"])==Rule(**lock["rule"]).allocator.phases
    return lock


def collect_validation():
    lock = read_lock()
    assemble("validation",lock["new_codes"])
    verify_partition("validation")


def validate():
    lock = read_lock()
    rule = Rule(**lock["rule"])
    old,old_events,_ = inputs("train")
    new,new_events,codes = inputs("validation")
    assert new.index[-1]==pd.Timestamp(VALIDATION[1]) and lock["new_codes"]==codes
    bars = pd.concat([old,new])
    events = {k:old_events[k]+new_events[k] for k in old_events}
    features,corr,sigma = model(bars,events)
    trimmed = prefix(bars,events,features,corr,sigma,19)
    breadth = participation(bars,events)
    stop = str(bars.index[-20].date())
    earlier = {k:[e for e in v if e["ex_date" if k=="dividends" else "date"]<=stop] for k,v in events.items()}
    previous_breadth = participation(bars.iloc[:-19],earlier)
    pd.testing.assert_series_equal(breadth.iloc[:-19],previous_breadth)
    outcomes,audits = [],{}
    for phase in rule.allocator.phases:
        orders = targets(features,corr,sigma,breadth,new.index,rule,phase)
        pd.testing.assert_frame_equal(orders.iloc[:-19],
            targets(*trimmed,previous_breadth,new.index[:-19],rule,phase))
        orders.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            ledger,opened,marks,cash,splits = replay(bars,events,orders,case)
            outcomes.append(dict(phase=phase,case=case,**stats(ledger)))
            audits[f"{phase}:{case}"] = audit(ledger,opened,marks,cash,splits,CASES[case][0])
            for key in ("daily","trades","positions","dividends"):
                ledger[key].to_csv(OUT/f"phase{phase}_{case}_{key}.csv")
    chart = pd.DataFrame(outcomes)
    first = chart.loc[chart.phase.eq(0)&chart.case.eq("base")].iloc[0]
    gate = dict(reaches_60=bool(first.net_return>=.60),
                stable=bool(chart.net_return.min()>=0 and chart.max_drawdown.min()>=-.15),
                validation_sha256={n:digest(ARCHIVE/n) for n in ("validation_bars.csv","validation_extra_events.json")})
    chart.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"audit.json").write_text(json.dumps(audits,indent=2),encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(gate,indent=2),encoding="utf-8")
    print(chart.to_string(index=False))
    print(json.dumps(gate,indent=2))


if __name__=="__main__":
    actions = {"train":train,"collect_validation":collect_validation,"validate":validate}
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=tuple(actions))
    actions[parser.parse_args().stage]()
