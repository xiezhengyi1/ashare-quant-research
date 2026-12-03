"""Replay close-confirmed exits with the same 10-day ETF entry selections."""

import argparse
import itertools
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_path_labels_v28 import ARCHIVE, HORIZON, MARKET, ROOT, Entry
from .stability_path_labels_v28 import OUT as PRIOR
from .stability_path_labels_v28 import features, fit, inputs, path_samples, paths, prefix, rank_scores
from .stability_path_labels_v28 import hashes as read_hashes
from .stability_separate_sleeves_v27 import aggregate_sleeves, books_to_run, verify


OUT = ARCHIVE.parent/"confirmed_exits_v29"
FAMILIES = ("price","mixed_path")
EXITS = ("fixed","stop","two_sided")


@dataclass(frozen=True)
class Rule:
    family: str
    slots: int
    budget: float
    exit: str

    @property
    def entry(self):
        return Entry(self.family,HORIZON,self.slots,self.budget)


def hashes():
    p=Path(__file__).resolve()
    inherited=read_hashes()
    manifest=PRIOR/"training_manifest.json"
    checked=json.loads(manifest.read_text(encoding="utf-8"))
    assert checked["inputs"]==inherited
    recorded=[PRIOR/"training_fits.json",*sorted(PRIOR.glob("training_*_path.model"))]
    assert len(recorded)==4 and all(digest(f)==checked["outputs"][f.name] for f in recorded)
    files=(p,p.with_name("stability_path_labels_v28.py"),p.with_name("stability_separate_sleeves_v27.py"),
           manifest,*recorded)
    return {**inherited,**{f.relative_to(p.parents[2]).as_posix():digest(f) for f in files}}


def adjusted_values(bars, events):
    closing=bars["close"]
    scale=pd.DataFrame(1.,index=bars.index,columns=closing.columns)
    cash=scale*0.
    for e in events["splits"]:
        scale.at[pd.Timestamp(e["date"]),e["code"]]=e["ratio"]
    scale=scale.cumprod()
    for e in events["dividends"]:
        cash.at[pd.Timestamp(e["ex_date"]),e["code"]]+=e["per_share"]
    return (bars["open"]*scale, (closing*scale).ffill(), (cash*scale).cumsum())


def override(targets, market, info, rule, lag):
    if rule.exit=="fixed":
        return targets,[]
    result=targets.copy()
    stdev=info[4]
    corr=info[3]
    initial, mark, dividends=(q.loc[targets.index].to_numpy() for q in market)
    dated=targets.notna().any(axis=1).to_numpy()
    times=np.flatnonzero(dated)
    entry_targets=targets.to_numpy()
    audit=[]
    for k, (signal, end) in enumerate(zip(times, [*times[1:],len(targets)])):
        entry=signal+lag
        names=np.flatnonzero(entry_targets[signal]>0)
        if entry>=end or not len(names) or not np.isfinite(initial[entry,names]).all():
            continue
        end=min(end,len(targets)-lag)
        at=stdev.index.get_loc(targets.index[signal])
        risk=stdev.iloc[at,names].to_numpy()
        covariance=.8*corr[at][np.ix_(names,names)]+.2*np.eye(len(names))
        projected=np.sqrt(risk@covariance@risk*HORIZON/244)/len(names)
        basis=initial[entry,names]
        outcome=((mark[entry:end,names]+dividends[entry:end,names]-dividends[entry,names])/basis-1).mean(axis=1)
        loss=outcome<=(-.85*projected)
        profit=(outcome>=1.25*projected) if rule.exit=="two_sided" else np.zeros(len(outcome),dtype=bool)
        hit=np.flatnonzero(loss|profit)
        if len(hit):
            j=hit[0]
            result.iloc[entry+j]=0.
            audit.append(dict(bucket=k,entry_signal=str(targets.index[signal].date()),
                              entry_open=str(targets.index[entry].date()),decision=str(targets.index[entry+j].date()),
                              scheduled_exit=str(targets.index[entry+j+lag].date()),
                              threshold_volatility=projected,observed_return=outcome[j],
                              reason="loss" if loss[j] else "profit"))
    return result,audit


def rules_for_fold(info):
    dates=json.loads((PRIOR/"training_fits.json").read_text(encoding="utf-8"))
    for fold,span in FOLDS.items():
        evidence=next(e for e in dates if e["fold"]==fold)
        assert evidence["last_label"]<span[0]
        booster=lgb.Booster(model_str=(PRIOR/evidence["model"]).read_text(encoding="utf-8"))
        yield fold,span,rank_scores(info,booster)


def train():
    OUT.mkdir(exist_ok=True)
    proof=hashes()
    bars,events,_=inputs("train")
    scores=features(bars,events)
    prefix(bars,events,scores)
    market=adjusted_values(bars,events)
    last=str(bars.index[-28].date())
    known={"splits":[x for x in events["splits"] if x["date"]<=last],
           "dividends":[x for x in events["dividends"] if x["ex_date"]<=last]}
    for value,earlier in zip(market,adjusted_values(bars.iloc[:-27],known)):
        pd.testing.assert_frame_equal(value.iloc[:-27],earlier)
    rows,signals=[],[]
    for fold,span,rank in rules_for_fold(scores):
        dates=bars.loc[slice(*span)].index
        for family,slots,budget in itertools.product(FAMILIES,(1,2),(.22,.35)):
            fixed=Rule(family,slots,budget,"fixed")
            for phase in fixed.entry.phases:
                master,entry=books_to_run(rank[family],*scores[3:],dates,fixed,phase)
                for case,(_,lag) in CASES.items():
                    for exit_policy in EXITS:
                        rule=Rule(family,slots,budget,exit_policy)
                        plans,trace=zip(*(override(part,market,scores,rule,lag) for part in entry))
                        book,accounts=aggregate_sleeves(bars,events,plans,case)
                        summary=dict(**asdict(rule),fold=fold,phase=phase,case=case)
                        rows.append(dict(**summary,exit_signals=sum(map(len,trace)),**stats(book)))
                        for sleeve, items in enumerate(trace,1):
                            signals.extend(dict(**summary,sleeve=sleeve,**x) for x in items)
                        if case=="base":
                            verify(bars,events,master,plans,book,accounts,case)
    data=pd.DataFrame(rows)
    fields=list(Rule.__annotations__)
    metadata=["fold","phase","case"]
    matched=data
    for tag,match,reference in (
            ("fixed", ["family","slots","budget",*metadata], data.exit.eq("fixed")),
            ("price", ["exit","slots","budget",*metadata], data.family.eq("price"))):
        values=data.loc[reference,[*match,"net_return","max_drawdown","orders","costs"]]
        matched=matched.merge(values,on=match,validate="many_to_one",suffixes=("",f"_{tag}"))
        matched[f"net_vs_{tag}"]=matched.net_return-matched[f"net_return_{tag}"]
        matched[f"quality_{tag}"]=matched[f"net_vs_{tag}"]+matched.max_drawdown-matched[f"max_drawdown_{tag}"]
    spreads=matched.groupby([*fields,"fold"]).quality_fixed.median()
    score=matched.groupby(fields).agg(worst_return=("net_return","min"),worst_drawdown=("max_drawdown","min"),
        median_return=("net_return","median"),q25_return=("net_return",lambda x:x.quantile(.25)),
        net_vs_fixed=("net_vs_fixed","median"),quality_fixed=("quality_fixed","median"),
        quality_price=("quality_price","median"),typical_early_exits=("exit_signals","median"))
    score["positive_folds"]=spreads.gt(0).groupby(level=fields).sum()
    rank=score.reset_index()
    rank["training_gate"]=(rank.exit.ne("fixed") & rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15) &
        rank.median_return.ge(.05) & rank.quality_fixed.gt(0) & rank.positive_folds.ge(2) &
        (rank.family.eq("price")|rank.quality_price.gt(0)))
    rank=rank.sort_values(["training_gate","q25_return","worst_drawdown","median_return"],
                          ascending=False,kind="stable")
    rank.to_csv(OUT/"training_ranking.csv",index=False)
    matched.to_csv(OUT/"training_runs.csv",index=False)
    spreads.to_csv(OUT/"training_quality_by_fold.csv")
    pd.DataFrame(signals).to_csv(OUT/"training_exit_signals.csv",index=False)
    print(rank.head(12).to_string(index=False),flush=True)
    best=rank.iloc[0]
    if best.training_gate:
        rule=Rule(best.family,int(best.slots),float(best.budget),best.exit)
        state=dict(rule=asdict(rule),inputs=proof,train_end=TRAIN_END,codes=list(bars["close"]),
                   phases=rule.entry.phases,cases=list(CASES),timestamp=datetime.now(timezone.utc).isoformat())
        if rule.family=="mixed_path":
            states,_,labels=paths(bars,events,scores[4])
            final=path_samples(scores,states,labels,pd.Timestamp(VALIDATION[0]))
            file=OUT/"frozen.model"
            file.write_text(fit(final,2).model_to_string(),encoding="utf-8")
            state.update(model_sha256=digest(file),fit=final[-1],library=lgb.__version__)
        with (OUT/"lock.json").open("x",encoding="utf-8") as f:
            json.dump(state,f,indent=2)
    manifest=dict(rules=len(rank),replays=len(data),passes=int(rank.training_gate.sum()),inputs=proof,
                  outputs={f.name:digest(f) for f in sorted(OUT.glob("training_*.csv"))})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


def read_lock():
    state=json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    rule=Rule(**state["rule"])
    assert state["train_end"]==TRAIN_END and state["inputs"]==hashes()
    assert tuple(state["phases"])==rule.entry.phases and state["cases"]==list(CASES)
    if rule.family=="mixed_path":
        assert state["library"]==lgb.__version__ and state["fit"]["last_label"]<=TRAIN_END
        assert state["model_sha256"]==digest(OUT/"frozen.model")
    return state


def validation_inputs():
    lock=read_lock()
    old,a,_=inputs("train")
    new,b,_=inputs("validation")
    assert list(new["close"])==lock["codes"] and new.index[-1]==pd.Timestamp(VALIDATION[1])
    bars=pd.concat([old,new])
    events={k:a[k]+b[k] for k in a}
    return Rule(**lock["rule"]),new.index,bars,events


def validate():
    rule,dates,bars,events=validation_inputs()
    info=features(bars,events)
    smaller=prefix(bars,events,info)
    market=adjusted_values(bars,events)
    if rule.family=="price":
        score,prior=info[2],smaller[2]
    else:
        estimator=lgb.Booster(model_str=(OUT/"frozen.model").read_text(encoding="utf-8"))
        score,prior=(rank_scores(x,estimator)[rule.family] for x in (info,smaller))
    rows,checks,signals=[],{},[]
    for phase in rule.entry.phases:
        master,entry=books_to_run(score,*info[3:],dates,rule,phase)
        _,earlier=books_to_run(prior,*smaller[3:],dates[:-27],rule,phase)
        for case,(_,lag) in CASES.items():
            planned,trace=zip(*(override(x,market,info,rule,lag) for x in entry))
            for s,(targets,early) in enumerate(zip(planned,earlier),1):
                prefix_plan=override(early,tuple(x.iloc[:-27] for x in market),smaller,rule,lag)[0]
                # The final lag of the truncated path has no execution session in that prefix.
                pd.testing.assert_frame_equal(targets.iloc[:-27-lag],prefix_plan.iloc[:-lag])
                targets.to_csv(OUT/f"phase{phase}_{case}_sleeve{s}_targets.csv")
            book,pieces=aggregate_sleeves(bars,events,planned,case)
            checks[f"{phase}:{case}"]=verify(bars,events,master,planned,book,pieces,case)
            rows.append(dict(phase=phase,case=case,exit_signals=sum(map(len,trace)),**stats(book)))
            for s, group in enumerate(trace,1):
                signals.extend(dict(phase=phase,case=case,sleeve=s,**x) for x in group)
            for name in ("daily","positions","trades","dividends"):
                book[name].to_csv(OUT/f"phase{phase}_{case}_{name}.csv")
            for s, part in enumerate(pieces,1):
                part["daily"].to_csv(OUT/f"phase{phase}_{case}_sleeve{s}_daily.csv")
    table=pd.DataFrame(rows)
    main=table.loc[table.phase.eq(0)&table.case.eq("base")].iloc[0]
    files=(ARCHIVE/"validation_bars.csv",ARCHIVE/"validation_extra_events.json",MARKET/"validation_bars.csv",
           MARKET/"validation_corporate_candidates.json",MARKET/"validation_new_splits.json",
           MARKET/"validation_official_dividends.json",ROOT/"validation_events_candidates.json",
           ROOT/"validation_verified_new_splits.json")
    verdict=dict(reaches_60=bool(main.net_return>=.60),
                 stable=bool(table.net_return.min()>=0 and table.max_drawdown.min()>=-.15),
                 validation_sha256={f.relative_to(ROOT).as_posix():digest(f) for f in files})
    table.to_csv(OUT/"validation_2026.csv",index=False)
    pd.DataFrame(signals).to_csv(OUT/"validation_exit_signals.csv",index=False)
    (OUT/"validation_gate.json").write_text(json.dumps(verdict,indent=2),encoding="utf-8")
    (OUT/"audit.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    print(table.to_string(index=False))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[cli.parse_args().stage]()
