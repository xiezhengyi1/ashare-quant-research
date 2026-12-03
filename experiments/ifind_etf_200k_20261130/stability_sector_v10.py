"""Select a sector-diffusion rotation on 2024–2025 and validate one frozen rule."""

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
from .stability_broad_v7 import OUT as MARKET
from .stability_broad_data import MIN_NOTIONAL
from .stability_broad_v7 import PORTFOLIO_CORR, inputs, replay, signals, training_sha
from .stability_sector_map import BENCHMARKS
from .stability_v2_data import ROOT
from .stability_v3 import indicators


OUT = MARKET.parent/"sector_diffusion_v10"
SIGNALS = ("sector_momentum","breadth_expansion","expansion_pullback")


@dataclass(frozen=True)
class Rule:
    signal: str
    period: int
    slots: int
    gross: float
    fast_exit: bool

    @property
    def phases(self):
        return tuple(self.period*i//8 for i in range(4))


def source_hashes():
    file = Path(__file__).resolve()
    files = (file,file.with_name("stability_sector_map.py"),file.with_name("stability_v3.py"))
    return {**training_sha(),**{p.relative_to(file.parents[2]).as_posix():digest(p) for p in files}}


def build_map(codes):
    sector_map = {}
    by_symbol = {c.split(".")[0]:c for c in codes}
    for theme,benchmarks in BENCHMARKS.items():
        for bench,tickers in benchmarks.items():
            for ticker in tickers.split():
                code = by_symbol[ticker]
                assert code not in sector_map
                sector_map[code] = (theme,bench)
    assert set(sector_map)==set(codes)
    return pd.DataFrame.from_dict(sector_map,orient="index",columns=["sector","benchmark"]).reindex(codes)


def panel(bars,events):
    codes = bars["close"].columns
    mapping = build_map(codes)
    _,_,returns,corrected_open = indicators(bars,events)
    _,_,corr = signals(bars,events)
    value = (bars["close"]*bars["volume"]).rolling(20,min_periods=18).median()
    eligible = bars["close"].notna() & value.ge(MIN_NOTIONAL)
    moves = {n:returns.rolling(n).sum().where(eligible) for n in (7,21,63)}
    leaves = {n:frame.T.groupby(mapping.benchmark).median().T for n,frame in moves.items()}
    theme = mapping.drop_duplicates("benchmark").set_index("benchmark").sector
    group_med = {n:frame.T.groupby(theme).median().T for n,frame in leaves.items()}
    breadth = {n:frame.gt(0).where(frame.notna()).T.groupby(theme).mean().T for n,frame in leaves.items()}
    trend = (.45*group_med[21]+.55*group_med[63]).rank(axis=1,pct=True)
    diffusion = breadth[21].sub(breadth[21].shift(10)).rank(axis=1,pct=True)
    recent_support = breadth[7].rank(axis=1,pct=True)
    expansion = .45*trend+.35*diffusion+.20*recent_support
    positive = group_med[21].gt(0)&group_med[63].gt(0)
    open_expansion = positive&breadth[7].ge(.50)&breadth[21].ge(.50)
    exit_early = group_med[21].le(0) | (breadth[7].le(1/3)&group_med[7].lt(0))
    score = {"sector_momentum":trend.where(positive),"breadth_expansion":expansion.where(open_expansion),
             "expansion_pullback":expansion.where(open_expansion)}
    return dict(map=mapping,score=score,leaves=leaves,exit=exit_early,trade=eligible,value=value,corr=corr,
                breadth=breadth,corrected_open=corrected_open)


def candidates(data,signal,slots,day):
    ranking = data["score"][signal].loc[day].dropna().sort_values(ascending=False,kind="stable")
    mapping = data["map"]
    table = data["leaves"]
    representatives = data["value"].loc[day].where(data["trade"].loc[day])
    options = representatives.dropna().sort_values(ascending=False,kind="stable")
    liquid = mapping.loc[options.index].assign(code=options.index).drop_duplicates("benchmark")
    selected = []
    i = data["value"].index.get_loc(day)
    columns = data["value"].columns
    for theme in ranking.index:
        member = liquid.loc[liquid.sector.eq(theme)].set_index("benchmark")["code"]
        candidates_ = member.index
        long = table[63].loc[day,candidates_]
        medium = table[21].loc[day,candidates_]
        active = long.gt(0)&medium.gt(0)
        medium = medium.loc[active]
        if signal=="expansion_pullback":
            order = (.6*medium.rank(pct=True)+.4*(-table[7].loc[day,medium.index]).rank(pct=True)).sort_values(
                ascending=False,kind="stable").index
        else:
            order = medium.sort_values(ascending=False,kind="stable").index
        for j in columns.get_indexer(member.loc[order]):
            if not selected or (data["corr"][i,j,selected]<PORTFOLIO_CORR).all():
                selected.append(j)
                break
        if len(selected)==slots:
            break
    return selected


def schedule(data,dates,rule,phase,book):
    mapping = data["map"]
    targets = np.full((len(dates),len(mapping)),np.nan)
    sleeves = [[],[]]
    offsets = (phase,phase+rule.period//2)
    selections = {j:book[dates[j]]
                  for offset in offsets for j in range(offset,len(dates),rule.period)}
    sector = mapping.sector.tolist()
    for i,day in enumerate(dates):
        due = i in selections
        if due:
            bucket = int(i%rule.period==offsets[1])
            sleeves[bucket] = selections[i]
        removed = False
        if rule.fast_exit:
            for bucket,sleeve in enumerate(sleeves):
                filtered = [j for j in sleeve if not data["exit"].at[day,sector[j]]]
                removed |= filtered!=sleeve
                sleeves[bucket] = filtered
        if due or removed:
            targets[i] = 0.
            for sleeve in sleeves:
                targets[i,sleeve] += .5*rule.gross/rule.slots
    return pd.DataFrame(targets,index=dates,columns=mapping.index)


def prefix(bars,events,data,remove):
    cutoff = str(bars.index[-remove-1].date())
    trimmed_events = {"dividends":[e for e in events["dividends"] if e["ex_date"]<=cutoff],
                      "splits":[e for e in events["splits"] if e["date"]<=cutoff]}
    trimmed = panel(bars.iloc[:-remove],trimmed_events)
    for metric in ("score","breadth","leaves"):
        for name,value in data[metric].items():
            pd.testing.assert_frame_equal(value.iloc[:-remove],trimmed[metric][name])
    np.testing.assert_array_equal(data["corr"][:-remove],trimmed["corr"])
    return trimmed


def train():
    OUT.mkdir(exist_ok=True)
    bars,events = inputs("train")
    data = panel(bars,events)
    prefix(bars,events,data,31)
    data["map"].rename_axis("code").to_csv(OUT/"sector_map.csv")
    days = bars.loc[next(iter(FOLDS.values()))[0]:].index
    books = {(signal,slots):{day:candidates(data,signal,slots,day) for day in days}
             for signal,slots in itertools.product(SIGNALS,(1,2))}
    rows,ranking = [],[]
    for args in itertools.product(SIGNALS,(10,20),(1,2),(.75,.95),(False,True)):
        rule = Rule(*args)
        assert len({(p,p+rule.period//2) for p in rule.phases})==4
        records = []
        for fold,span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in rule.phases:
                weights = schedule(data,dates,rule,phase,books[rule.signal,rule.slots])
                for case in CASES:
                    result,_,_ = replay(bars,events,weights,case)
                    records.append(dict(**asdict(rule),fold=fold,phase=phase,case=case,**stats(result)))
        rows.extend(records)
        outcomes = pd.DataFrame(records)
        low,dd,med = outcomes.net_return.min(),outcomes.max_drawdown.min(),outcomes.net_return.median()
        ranking.append(dict(**asdict(rule),worst_return=low,worst_drawdown=dd,median_return=med,
                            q25_return=outcomes.net_return.quantile(.25),
                            training_gate=low>=-.05 and dd>=-.15 and med>=.05))
    results = pd.DataFrame(ranking).sort_values(
        ["training_gate","q25_return","worst_drawdown","median_return"],ascending=False,kind="stable")
    pd.DataFrame(rows).to_csv(OUT/"training_runs.csv",index=False)
    results.to_csv(OUT/"training_ranking.csv",index=False)
    print(results.head(10).to_string(index=False),flush=True)
    top = results.iloc[0]
    if top.training_gate:
        selected = Rule(**{k:top[k].item() if isinstance(top[k],np.generic) else top[k] for k in Rule.__annotations__})
        with (OUT/"lock.json").open("x",encoding="utf-8") as file:
            json.dump(dict(rule=asdict(selected),training_end=TRAIN_END,phases=selected.phases,
                           cases=list(CASES),locked_at=datetime.now(timezone.utc).isoformat(),
                           sha256=source_hashes()),file,indent=2)


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["training_end"]==TRAIN_END and lock["sha256"]==source_hashes()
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
    earlier = prefix(bars,events,data,17)
    book = {date:candidates(data,rule.signal,rule.slots,date) for date in new.index}
    earlier_book = {date:candidates(earlier,rule.signal,rule.slots,date) for date in new.index[:-17]}
    rows,checks = [],{}
    for phase in rule.phases:
        plan = schedule(data,new.index,rule,phase,book)
        pd.testing.assert_frame_equal(plan.iloc[:-17],schedule(earlier,new.index[:-17],rule,phase,earlier_book))
        plan.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            fitted,cash,split = replay(bars,events,plan,case)
            rows.append(dict(phase=phase,case=case,**stats(fitted)))
            checks[f"{phase}:{case}"] = audit(fitted,new["open"],new["close"],cash,split,CASES[case][0])
            for ledger in ("daily","trades","positions","dividends"):
                fitted[ledger].to_csv(OUT/f"phase{phase}_{case}_{ledger}.csv")
    result = pd.DataFrame(rows)
    primary = result.loc[result.phase.eq(0)&result.case.eq("base")].iloc[0]
    files = (MARKET/"validation_bars.csv",MARKET/"validation_corporate_candidates.json",
             MARKET/"validation_new_splits.json",MARKET/"validation_official_dividends.json",
             ROOT/"validation_events_candidates.json",ROOT/"validation_verified_new_splits.json")
    gate = dict(reaches_60=bool(primary.net_return>=.60),
                stable=bool(result.net_return.min()>=0 and result.max_drawdown.min()>=-.15),
                validation_sha256={p.name:digest(p) for p in files})
    result.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"audit.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(gate,indent=2),encoding="utf-8")
    print(result.to_string(index=False))
    print(json.dumps(gate,indent=2))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[parser.parse_args().stage]()
