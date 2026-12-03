"""Compare upside-first ETF labels with fixed-horizon return ranking."""

import argparse
import itertools
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_interactions_v26 import ARCHIVE, MARKET, ROOT, Entry
from .stability_interactions_v26 import OUT as PREVIOUS
from .stability_interactions_v26 import features, fit, forecast, holding_returns, inputs, prefix, replay, schedule
from .stability_interactions_v26 import hashes as feature_hashes


OUT = ARCHIVE.parent / "path_labels_v28"
HORIZON = 10
FAMILIES = ("price", "terminal", "path", "mixed_path", "selective_path")


@dataclass(frozen=True)
class Rule:
    family: str
    slots: int
    budget: float

    @property
    def entry(self):
        return Entry(self.family, HORIZON, self.slots, self.budget)


def hashes():
    p = Path(__file__).resolve()
    proofs = feature_hashes()
    record = PREVIOUS / "training_manifest.json"
    m = json.loads(record.read_text(encoding="utf-8"))
    assert m["inputs"] == proofs
    dependencies = (PREVIOUS/"training_fits.json", *sorted(PREVIOUS.glob("training_10_*_depth2.model")))
    assert len(dependencies) == 4 and all(digest(f)==m["outputs"][f.name] for f in dependencies)
    return {**proofs, **{f.relative_to(p.parents[2]).as_posix(): digest(f) for f in (p, record, *dependencies)}}


def first_hit(path, expected):
    up = path >= (1.25*expected)
    down = path <= (-.85*expected)
    by = len(path)
    time_up = np.where(up.any(axis=0), up.argmax(axis=0), by)
    time_down = np.where(down.any(axis=0), down.argmax(axis=0), by)
    label = .5 + .5*(time_up < time_down) - .5*(time_down < time_up)
    return np.where(np.isfinite(path).all(axis=0) & np.isfinite(expected) & (expected > 0), label, np.nan)


def paths(bars, events, volatility):
    returns = [holding_returns(bars, events, length) for length in range(1, HORIZON+1)]
    traces = np.stack([r[0].to_numpy() for r in returns])
    expected = volatility.to_numpy() * np.sqrt(HORIZON/244)
    data = first_hit(traces, expected)
    return pd.DataFrame(data, index=volatility.index, columns=volatility.columns), *returns[-1]


def path_samples(info, states, ends, cutoff):
    names, values, price, corr, _ = info
    eligible = (price.notna() & states.notna()).to_numpy()
    numbers = states.to_numpy()
    rows, labels, weights, days, distribution = [], [], [], [], []
    for i in np.flatnonzero(ends.lt(cutoff)):
        select = np.flatnonzero(eligible[i])
        if len(select) < 8:
            continue
        prior = 1/(corr[i][np.ix_(select, select)]>=.85).sum(axis=1)
        relative = prior/prior.sum()
        days.append(i)
        rows.append(values[i, select])
        labels.append(numbers[i, select])
        weights.append(relative)
        distribution.append([relative[numbers[i, select]==point].sum() for point in (0.,.5,1.)])
    x, y, w = np.concatenate(rows), np.concatenate(labels), np.concatenate(weights)
    assert len(days)>=30 and np.isfinite(x).all() and np.isfinite(y).all()
    summary = dict(cutoff=cutoff.strftime("%Y-%m-%d"), last_label=ends.iloc[days[-1]].strftime("%Y-%m-%d"),
                   last_signal=price.index[days[-1]].strftime("%Y-%m-%d"), dates=len(days),
                   labels=len(y), class_share=np.mean(distribution,axis=0).tolist(), feature_names=list(names))
    return x, y, w/w.mean(), summary


def rank_scores(info, path_model, terminal_model=None):
    price = info[2]
    probability_score = forecast(info, path_model).clip(0, 1)
    p = price.rank(axis=1, pct=True)
    joint = .5*p + .5*probability_score.rank(axis=1, pct=True)
    answer = {"price":price, "path":probability_score, "mixed_path":joint,
              "selective_path":joint.where(probability_score.gt(.50))}
    if terminal_model is not None:
        predicted = forecast(info, terminal_model)
        answer["terminal"] = .5*p + .5*predicted.rank(axis=1,pct=True)
    return answer


def train():
    OUT.mkdir(exist_ok=True)
    proof = hashes()
    bars, events, _ = inputs("train")
    info = features(bars, events)
    prefix(bars, events, info)
    outcomes, endpoint_profit, label_end = paths(bars, events, info[4])
    prior = json.loads((PREVIOUS/"training_fits.json").read_text(encoding="utf-8"))
    runs, diagnostics, metadata = [], [], []
    for fold, span in FOLDS.items():
        dataset = path_samples(info,outcomes,label_end,pd.Timestamp(span[0]))
        model = fit(dataset,2)
        file=OUT/f"training_{fold}_path.model"
        file.write_text(model.model_to_string(),encoding="utf-8")
        metadata.append(dict(fold=fold,model=file.name,**dataset[-1]))
        existing = next(m for m in prior if m["horizon"]==HORIZON and m["fold"]==fold and m["depth"]==2)
        assert existing["last_exit"] < span[0]
        terminal = lgb.Booster(model_str=(PREVIOUS/existing["file"]).read_text(encoding="utf-8"))
        scores = rank_scores(info, model, terminal)
        dates=bars.loc[slice(*span)].index
        for family in FAMILIES:
            score=scores[family]
            for day in dates[:-HORIZON-1:HORIZON+1]:
                order=score.loc[day].dropna().sort_values(ascending=False,kind="stable")
                if not order.empty:
                    names=order.index[:2]
                    state=outcomes.loc[day,names]
                    payoff=endpoint_profit.loc[day,names]
                    diagnostics.append(dict(fold=fold,family=family,date=day,selected=len(names),labeled=state.count(),
                                            upper=state.eq(1).sum(),lower=state.eq(0).sum(),payoff=payoff.mean()))
            for slots,budget in itertools.product((1,2),(.22,.35)):
                rule=Rule(family,slots,budget)
                for phase in rule.entry.phases:
                    target=schedule(score,*info[3:],dates,rule.entry,phase)
                    for case in CASES:
                        book,*_=replay(bars,events,target,case)
                        runs.append(dict(**asdict(rule),fold=fold,phase=phase,case=case,**stats(book)))
    data=pd.DataFrame(runs)
    fields=list(Rule.__annotations__)
    keys=[*fields[1:],"fold","phase","case"]
    paired=data
    for flag in ("price","terminal"):
        reference=data.loc[data.family.eq(flag),[*keys,"net_return","max_drawdown"]]
        paired=paired.merge(reference,on=keys,validate="many_to_one",suffixes=("",f"_{flag}"))
        paired[f"net_vs_{flag}"]=paired.net_return-paired[f"net_return_{flag}"]
        paired[f"quality_{flag}"]=paired[f"net_vs_{flag}"]+paired.max_drawdown-paired[f"max_drawdown_{flag}"]
    folds=paired.groupby([*fields,"fold"]).quality_price.median()
    rank=paired.groupby(fields).agg(worst_return=("net_return","min"),worst_drawdown=("max_drawdown","min"),
        median_return=("net_return","median"),q25_return=("net_return",lambda a:a.quantile(.25)),
        net_vs_price=("net_vs_price","median"),quality_price=("quality_price","median"),
        quality_terminal=("quality_terminal","median"))
    rank["positive_folds"]=folds.gt(0).groupby(level=fields).sum()
    rank=rank.reset_index()
    rank["training_gate"]=(~rank.family.isin(("price","terminal")) & rank.worst_return.ge(-.05) &
        rank.worst_drawdown.ge(-.15) & rank.median_return.ge(.05) & rank.positive_folds.ge(2) &
        rank.quality_price.gt(0) & rank.quality_terminal.gt(0))
    rank=rank.sort_values(["training_gate","q25_return","worst_drawdown","median_return"],ascending=False,kind="stable")
    rank.to_csv(OUT/"training_ranking.csv",index=False)
    paired.to_csv(OUT/"training_runs.csv",index=False)
    folds.to_csv(OUT/"training_quality_by_fold.csv")
    pd.DataFrame(diagnostics).to_csv(OUT/"training_top_path_outcomes.csv",index=False)
    (OUT/"training_fits.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
    best=rank.iloc[0]
    print(rank.head(12).to_string(index=False),flush=True)
    if best.training_gate:
        rule=Rule(best.family,int(best.slots),float(best.budget))
        ready=path_samples(info,outcomes,label_end,pd.Timestamp(VALIDATION[0]))
        file=OUT/"frozen.model"
        file.write_text(fit(ready,2).model_to_string(),encoding="utf-8")
        with (OUT/"lock.json").open("x",encoding="utf-8") as f:
            json.dump(dict(rule=asdict(rule),train_end=TRAIN_END,inputs=proof,horizon=HORIZON,
                           fold_model=ready[-1],frozen_sha256=digest(file),library=lgb.__version__,
                           phases=rule.entry.phases,cases=list(CASES),codes=list(info[2]),
                           timestamp=datetime.now(timezone.utc).isoformat()),f,indent=2)
    manifest=dict(rules=len(rank),replays=len(runs),passes=int(rank.training_gate.sum()),inputs=proof,
                  outputs={f.name:digest(f) for f in sorted(OUT.glob("training_*"))})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


def read_lock():
    lock=json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    rule=Rule(**lock["rule"])
    assert lock["train_end"]==TRAIN_END and lock["inputs"]==hashes() and lock["horizon"]==HORIZON
    assert lock["fold_model"]["last_label"]<=TRAIN_END and lock["library"]==lgb.__version__
    assert lock["frozen_sha256"]==digest(OUT/"frozen.model")
    assert tuple(lock["phases"])==rule.entry.phases and lock["cases"]==list(CASES)
    return lock


def validation_inputs():
    lock=read_lock()
    old,a,_=inputs("train")
    new,b,_=inputs("validation")
    assert list(new["close"])==lock["codes"] and new.index[-1]==pd.Timestamp(VALIDATION[1])
    return Rule(**lock["rule"]),new.index,pd.concat([old,new]),{k:a[k]+b[k] for k in a}


def validate():
    rule,dates,bars,actions=validation_inputs()
    info=features(bars,actions)
    short=prefix(bars,actions,info)
    booster=lgb.Booster(model_str=(OUT/"frozen.model").read_text(encoding="utf-8"))
    predictions=rank_scores(info,booster)[rule.family]
    early=rank_scores(short,booster)[rule.family]
    pd.testing.assert_frame_equal(predictions.iloc[:-27],early)
    evidence,checks=[],{}
    for phase in rule.entry.phases:
        target=schedule(predictions,*info[3:],dates,rule.entry,phase)
        before=schedule(early,*short[3:],dates[:-27],rule.entry,phase)
        pd.testing.assert_frame_equal(target.iloc[:-27],before)
        target.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            book,opened,close,events,splits=replay(bars,actions,target,case)
            evidence.append(dict(phase=phase,case=case,**stats(book)))
            checks[f"{phase}:{case}"]=audit(book,opened,close,events,splits,CASES[case][0])
            for table in ("daily","trades","positions","dividends"):
                book[table].to_csv(OUT/f"phase{phase}_{case}_{table}.csv")
    data=pd.DataFrame(evidence)
    main=data.loc[data.phase.eq(0)&data.case.eq("base")].iloc[0]
    files=(ARCHIVE/"validation_bars.csv",ARCHIVE/"validation_extra_events.json",MARKET/"validation_bars.csv",
           MARKET/"validation_corporate_candidates.json",MARKET/"validation_new_splits.json",
           MARKET/"validation_official_dividends.json",ROOT/"validation_events_candidates.json",
           ROOT/"validation_verified_new_splits.json")
    verdict=dict(reaches_60=bool(main.net_return>=.60),
                 stable=bool(data.net_return.min()>=0 and data.max_drawdown.min()>=-.15),
                 validation_sha256={f.relative_to(ROOT).as_posix():digest(f) for f in files})
    data.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"validation_gate.json").write_text(json.dumps(verdict,indent=2),encoding="utf-8")
    (OUT/"audit.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    print(data.to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[p.parse_args().stage]()
