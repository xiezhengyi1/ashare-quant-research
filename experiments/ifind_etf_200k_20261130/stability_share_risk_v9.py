"""Select an ex-ante risk budget on 2024–2025 data, then replay the frozen rule."""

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
from .stability_broad_v7 import LOOKBACK, OUT as MARKET, Rule, allocations, replay
from .stability_creation_v8 import check_prefix, fingerprints, inputs, predictors
from .stability_sse_share_data import OUT as SHARES, archive
from .stability_v2_data import ROOT
from .stability_v3 import indicators


OUT = SHARES.parent / "volatility_budget_v9"
ALPHAS = ("price","flow_residual")


@dataclass(frozen=True)
class Policy:
    signal: str
    interval: int
    slots: int
    annual_volatility: float

    @property
    def selection(self):
        return Rule(self.signal,self.interval,self.slots,1.,False)


def sig():
    path = Path(__file__).resolve()
    local = (path,path.with_name("stability_v3.py"),SHARES/"training_ranking.csv")
    return {**fingerprints(),**{p.relative_to(path.parents[2]).as_posix():digest(p) for p in local}}


def volatility(bars,events):
    _,_,returns,_ = indicators(bars,events)
    return returns.rolling(LOOKBACK).std()*np.sqrt(244)


def targets(scores,breadth,corr,sigma,dates,policy,phase):
    seeds = allocations(scores,breadth,corr,dates,policy.selection,phase)
    schedule = seeds.notna().any(axis=1)
    for date in dates[schedule & seeds.sum(axis=1).gt(0)]:
        loc = scores.index.get_loc(date)
        row = seeds.loc[date].to_numpy(copy=True)
        chosen = np.flatnonzero(row>0)
        vol = sigma.iloc[loc,chosen].to_numpy()
        assert np.isfinite(vol).all() and (vol>0).all()
        normalized = row[chosen]/np.sqrt(vol)
        normalized /= normalized.sum()
        matrix = corr[loc][np.ix_(chosen,chosen)]
        model_corr = .8*matrix+.2*np.eye(len(chosen))
        risk = vol*normalized
        portfolio_vol = np.sqrt(risk @ model_corr @ risk)
        exposure = row.sum()*min(1.,policy.annual_volatility/portfolio_vol)
        row[chosen] = exposure*normalized
        seeds.loc[date] = row
    return seeds


def train():
    OUT.mkdir(exist_ok=True)
    bars,events,counts = inputs("train")
    scores,width,corr = predictors(bars,events,counts)
    check_prefix(bars,events,counts,scores,width,corr,29)
    sigma = volatility(bars,events)
    rows,rank = [],[]
    for spec in itertools.product(ALPHAS,(10,20),(2,3),(.12,.16,.20)):
        policy = Policy(*spec)
        records = []
        for fold,span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in policy.selection.phases:
                plan = targets(scores[policy.signal],width,corr,sigma,dates,policy,phase)
                for case in CASES:
                    fitted,_,_ = replay(bars,events,plan,case)
                    records.append(dict(**asdict(policy),fold=fold,phase=phase,case=case,**stats(fitted)))
        rows.extend(records)
        local = pd.DataFrame(records)
        worst,dd,median = local.net_return.min(),local.max_drawdown.min(),local.net_return.median()
        rank.append(dict(**asdict(policy),q25_return=local.net_return.quantile(.25),worst_return=worst,
                         worst_drawdown=dd,median_return=median,median_exposure=local.exposure.median(),
                         training_gate=worst>=-.05 and dd>=-.15 and median>=.05))
    summary = pd.DataFrame(rank).sort_values(
        ["training_gate","q25_return","worst_drawdown","median_return"],ascending=False,kind="stable")
    summary.to_csv(OUT/"training_ranking.csv",index=False)
    pd.DataFrame(rows).to_csv(OUT/"training_runs.csv",index=False)
    print(summary.head(10).to_string(index=False),flush=True)
    best = summary.iloc[0]
    if best.training_gate:
        policy = Policy(**{k:best[k].item() if isinstance(best[k],np.generic) else best[k]
                           for k in Policy.__annotations__})
        with (OUT/"lock.json").open("x",encoding="utf-8") as f:
            json.dump(dict(rule=asdict(policy),training_end=TRAIN_END,phases=policy.selection.phases,
                           locked_at=datetime.now(timezone.utc).isoformat(),cases=list(CASES),
                           training_sha256=sig()),f,indent=2)


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["training_end"]==TRAIN_END and lock["training_sha256"]==sig()
    assert lock["cases"]==list(CASES) and tuple(lock["phases"])==Policy(**lock["rule"]).selection.phases
    return lock


def collect_validation():
    read_lock()
    archive("validation")


def validate():
    lock = read_lock()
    policy = Policy(**lock["rule"])
    old,old_events,old_shares = inputs("train")
    new,new_events,new_shares = inputs("validation")
    assert new.index[-1]==pd.Timestamp(VALIDATION[1]) and new.columns.equals(old.columns)
    all_bars = pd.concat([old,new])
    shares = pd.concat([old_shares,new_shares])
    events = {k:old_events[k]+new_events[k] for k in old_events}
    scores,width,corr = predictors(all_bars,events,shares)
    check_prefix(all_bars,events,shares,scores,width,corr,25)
    sigma = volatility(all_bars,events)
    score = scores[policy.signal]
    results,checks = [],{}
    for phase in policy.selection.phases:
        weights = targets(score,width,corr,sigma,new.index,policy,phase)
        pd.testing.assert_frame_equal(weights.iloc[:-25],targets(score.iloc[:-25],width.iloc[:-25],
                                      corr[:-25],sigma.iloc[:-25],new.index[:-25],policy,phase))
        weights.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            fitted,cash,split = replay(all_bars,events,weights,case)
            results.append(dict(phase=phase,case=case,**stats(fitted)))
            checks[f"{phase}:{case}"] = audit(fitted,new["open"],new["close"],cash,split,CASES[case][0])
            for name in ("daily","positions","trades","dividends"):
                fitted[name].to_csv(OUT/f"phase{phase}_{case}_{name}.csv")
    data = pd.DataFrame(results)
    primary = data.loc[data.phase.eq(0)&data.case.eq("base")].iloc[0]
    source = (SHARES/"validation_shares.csv",SHARES/"validation_snapshots.csv",MARKET/"validation_bars.csv",
              MARKET/"validation_corporate_candidates.json",MARKET/"validation_new_splits.json",
              MARKET/"validation_official_dividends.json",ROOT/"validation_events_candidates.json",
              ROOT/"validation_verified_new_splits.json")
    gate = dict(reaches_60=bool(primary.net_return>=.60),
                stable=bool(data.net_return.min()>=0 and data.max_drawdown.min()>=-.15),
                validation_sha256={p.name:digest(p) for p in source})
    data.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"audit.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(gate,indent=2),encoding="utf-8")
    print(data.to_string(index=False))
    print(json.dumps(gate,indent=2))


if __name__=="__main__":
    tasks = {"train":train,"collect_validation":collect_validation,"validate":validate}
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=tuple(tasks))
    tasks[cli.parse_args().stage]()
