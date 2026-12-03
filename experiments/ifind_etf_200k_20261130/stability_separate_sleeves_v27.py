"""Test the prior 10-day ETF rankings with independent cash sleeves."""

import argparse
import itertools
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from quantlab.core.fund_backtest import FundConfig, FundSplit, run_funds
from quantlab.core.fund_dividends import CashDistribution

from .backtest import CAPITAL
from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_interactions_v26 import ARCHIVE, DEPTH, FAMILIES, MARKET, ROOT, Entry
from .stability_interactions_v26 import OUT as PRIOR
from .stability_interactions_v26 import features, fit, holding_returns, inputs, labeled, prefix, ranking, replay, schedule
from .stability_interactions_v26 import hashes as prior_hashes


OUT = ARCHIVE.parent/"separate_cash_sleeves_v27"
PERIOD = 10


@dataclass(frozen=True)
class Rule:
    accounting: str
    family: str
    slots: int
    budget: float

    @property
    def entry(self):
        return Entry(self.family, PERIOD, self.slots, self.budget)


def hashes():
    p = Path(__file__).resolve()
    meta = PRIOR/"training_manifest.json"
    declared = json.loads(meta.read_text(encoding="utf-8"))
    evidence = prior_hashes()
    assert declared["inputs"] == evidence
    files = (PRIOR/"training_fits.json", *sorted(PRIOR.glob("training_10_*.model")))
    assert len(files) == 7 and all(digest(f) == declared["outputs"][f.name] for f in files)
    return {**evidence, **{f.relative_to(p.parents[2]).as_posix(): digest(f) for f in (p, meta, *files)}}


def books_to_run(scores, corr, vol, dates, rule, phase):
    master = schedule(scores, corr, vol, dates, rule.entry, phase)
    sub = [pd.DataFrame(np.nan, index=dates, columns=scores.columns) for _ in range(2)]
    selections = [[], []]
    for day, stamp in enumerate(master.index[master.notna().any(axis=1)]):
        active = day % 2
        keep = selections[1-active]
        i = scores.index.get_loc(stamp)
        table = scores.loc[stamp].dropna().sort_values(ascending=False, kind="stable")
        next_picks = []
        for candidate in scores.columns.get_indexer(table.index):
            occupied = keep + next_picks
            if candidate not in occupied and (not occupied or (corr[i, candidate, occupied] < .82).all()):
                next_picks.append(candidate)
                if len(next_picks) == rule.slots:
                    break
        selections[active] = next_picks
        assert set(np.flatnonzero(master.loc[stamp].gt(0))) == set(keep + next_picks)
        sub[active].loc[stamp] = 0.
        sub[active].loc[stamp, scores.columns[next_picks]] = 2 * master.loc[stamp, scores.columns[next_picks]]
    return master, sub


def ledger_inputs(bars, actions, target):
    days = target.index
    first, last = days[[0, -1]].strftime("%Y-%m-%d")
    i = bars.index.get_loc(days[0])
    index = days.insert(0, bars.index[i-1])
    codes = target.columns[target.gt(0).any()]
    close = bars["close"].loc[index, codes].copy()
    listed = bars["close"].loc[:, codes].notna().cummax().loc[index]
    close = close.where(listed, 0.)
    close.iloc[0] = bars["close"].loc[:, codes].iloc[:i].ffill().iloc[-1].fillna(0)
    opened, volume = (bars[k].loc[index, codes] for k in ("open", "volume"))
    limits = pd.DataFrame(.1, index=index, columns=codes)
    limits[[c for c in codes if c.startswith(("588","589")) or c=="159915.SZ"]] = .2
    funds = [CashDistribution(**x) for x in actions["dividends"]
             if x["code"] in codes and first<=x["record_date"]<=last]
    splits = [FundSplit(x["code"], x["date"], x["ratio"]) for x in actions["splits"]
              if x["code"] in codes and first<=x["date"]<=last]
    return opened, close, volume, limits, funds, splits, target.loc[:, codes].reindex(index)


def simulate_half(bars, actions, plan, case):
    opened, close, volume, limits, funds, splits, aligned = ledger_inputs(bars, actions, plan)
    cost, lag = CASES[case]
    cfg = FundConfig(cost, initial_cash=CAPITAL/2, lag=lag, max_weight=1., gross_limit=1.,
                     half_drawdown=2., exit_drawdown=2.)
    ledger = run_funds(opened, close, volume, aligned, limits, funds, cfg, splits)
    for key in ("daily", "positions"):
        ledger[key] = ledger[key].iloc[1:]
    return ledger


def aggregate_sleeves(bars, actions, targets, case):
    first, second = [simulate_half(bars, actions, x, case) for x in targets]
    joined = {}
    for key in ("trades", "dividends"):
        joined[key] = pd.concat([x[key].assign(sleeve=i+1) for i, x in enumerate((first, second))], ignore_index=True)
    joined["trades"] = joined["trades"].sort_values("date", kind="stable").reset_index(drop=True)
    a, b = first["positions"].align(second["positions"], axis=1, fill_value=0)
    joined["positions"] = a+b
    daily_a, daily_b = first["daily"], second["daily"]
    daily = daily_a[["nav","cash","receivable","dividend_cash"]] + daily_b[["nav","cash","receivable","dividend_cash"]]
    daily["risk"] = np.maximum(daily_a.risk, daily_b.risk)
    daily["exposure"] = (daily_a.nav*daily_a.exposure + daily_b.nav*daily_b.exposure) / daily.nav
    joined["daily"] = daily
    return joined, (first, second)


def verify(bars, actions, master, targets, combined, separate, case):
    opened, marks, _, _, cash, splits, _ = ledger_inputs(bars, actions, master)
    ratio = pd.DataFrame(1, index=marks.index, columns=marks.columns)
    for e in splits:
        ratio.at[pd.Timestamp(e.effective_date), e.code] = e.ratio
    scale = ratio.cumprod()
    close = (marks*scale).ffill()/scale
    # The aggregate keeps the same column order as the verifier's quote input.
    combined["positions"] = combined["positions"].reindex(columns=marks.columns, fill_value=0)
    verified = audit(combined, opened.iloc[1:], close.iloc[1:], cash, splits, CASES[case][0])
    lag = CASES[case][1]
    for plan, ledger in zip(targets, separate):
        assert ledger["daily"].cash.ge(0).all() and ledger["positions"].ge(0).all().all()
        fresh = plan.notna().any(axis=1).shift(lag, fill_value=False)
        assert fresh.loc[pd.to_datetime(ledger["trades"].date)].all()
    return verified


def by_fold(info):
    provenance = json.loads((PRIOR/"training_fits.json").read_text(encoding="utf-8"))
    for fold, span in FOLDS.items():
        boosters = {}
        for record in provenance:
            if record["horizon"] == PERIOD and record["fold"] == fold:
                assert record["last_exit"] < span[0]
                boosters[record["depth"]] = lgb.Booster(model_str=(PRIOR/record["file"]).read_text(encoding="utf-8"))
        assert set(boosters)=={1,2}
        yield fold, span, {name: ranking(info, name, boosters) for name in FAMILIES}


def train():
    OUT.mkdir(exist_ok=True)
    proof = hashes()
    bars, actions, _ = inputs("train")
    info = features(bars, actions)
    prefix(bars, actions, info)
    corr, vol = info[3:]
    rows = []
    for fold, span, scores in by_fold(info):
        dates = bars.loc[slice(*span)].index
        for family, slots, budget in itertools.product(FAMILIES, (1,2), (.22,.35)):
            rule = Rule("separate",family,slots,budget)
            for phase in rule.entry.phases:
                master, targets = books_to_run(scores[family], corr, vol, dates, rule, phase)
                for case in CASES:
                    base, *_ = replay(bars, actions, master, case)
                    amended, pieces = aggregate_sleeves(bars, actions, targets, case)
                    for style, book in (("shared",base), ("separate",amended)):
                        rows.append(dict(accounting=style, family=family, slots=slots, budget=budget, fold=fold,
                                         phase=phase, case=case, **stats(book)))
                    if case == "base":
                        verify(bars, actions, master, targets, amended, pieces, case)
    data = pd.DataFrame(rows)
    cash_keys = ["family","slots","budget","fold","phase","case"]
    price_keys = ["accounting","slots","budget","fold","phase","case"]
    summary = data
    for name, keys, select in (("shared", cash_keys, data.accounting.eq("shared")),
                               ("price", price_keys, data.family.eq("price"))):
        ref = data.loc[select, [*keys,"net_return","max_drawdown","orders","costs"]]
        summary = summary.merge(ref, on=keys, validate="many_to_one", suffixes=("",f"_{name}"))
        summary[f"net_edge_{name}"] = summary.net_return-summary[f"net_return_{name}"]
        summary[f"edge_{name}"] = summary[f"net_edge_{name}"]+summary.max_drawdown-summary[f"max_drawdown_{name}"]
    masks = ["accounting","family","slots","budget"]
    folds = summary.groupby([*masks,"fold"]).edge_shared.median()
    rank = summary.groupby(masks).agg(worst_return=("net_return","min"),worst_drawdown=("max_drawdown","min"),
        median_return=("net_return","median"),q25_return=("net_return",lambda x:x.quantile(.25)),
        net_vs_shared=("net_edge_shared","median"),quality_shared=("edge_shared","median"),
        quality_price=("edge_price","median"))
    rank["positive_folds"] = folds.gt(0).groupby(level=masks).sum()
    rank = rank.reset_index()
    rank["training_gate"] = (rank.accounting.eq("separate") & rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15) &
                             rank.median_return.ge(.05) & rank.quality_shared.gt(0) & rank.positive_folds.ge(2) &
                             (rank.family.eq("price") | rank.quality_price.gt(0)))
    rank = rank.sort_values(["training_gate","q25_return","worst_drawdown","median_return"],ascending=False,kind="stable")
    rank.to_csv(OUT/"training_ranking.csv",index=False)
    summary.to_csv(OUT/"training_runs.csv",index=False)
    folds.to_csv(OUT/"training_edge_by_fold.csv")
    print(rank.head(12).to_string(index=False),flush=True)
    top = rank.iloc[0]
    if top.training_gate:
        rule = Rule(top.accounting, top.family, int(top.slots), float(top.budget))
        witness = dict(rule=asdict(rule), inputs=proof, train_end=TRAIN_END, codes=list(bars["close"]),
                       phases=rule.entry.phases, cases=list(CASES), timestamp=datetime.now(timezone.utc).isoformat())
        if rule.family != "price":
            ready = labeled(info, *holding_returns(bars,actions,PERIOD), pd.Timestamp(VALIDATION[0]))
            final = OUT/"frozen.model"
            final.write_text(fit(ready,DEPTH[rule.family]).model_to_string(),encoding="utf-8")
            witness.update(model_sha256=digest(final), fit=ready[-1], library=lgb.__version__)
        with (OUT/"lock.json").open("x",encoding="utf-8") as f:
            json.dump(witness,f,indent=2)
    manifest = dict(rules=len(rank), replays=len(summary), passes=int(rank.training_gate.sum()), inputs=proof,
                    outputs={p.name:digest(p) for p in sorted(OUT.glob("training_*.csv"))})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["train_end"]==TRAIN_END and lock["inputs"]==hashes()
    rule = Rule(**lock["rule"])
    assert rule.accounting=="separate" and tuple(lock["phases"])==rule.entry.phases
    assert lock["cases"]==list(CASES)
    if rule.family != "price":
        assert lock["model_sha256"] == digest(OUT/"frozen.model") and lock["fit"]["last_exit"]<=TRAIN_END
        assert lock["library"]==lgb.__version__
    return lock


def validation_inputs():
    lock = read_lock()
    old, a, _ = inputs("train")
    new, b, _ = inputs("validation")
    assert new.index[-1]==pd.Timestamp(VALIDATION[1]) and list(new["close"])==lock["codes"]
    rule = Rule(**lock["rule"])
    booster = {}
    if rule.family != "price":
        booster[DEPTH[rule.family]] = lgb.Booster(model_str=(OUT/"frozen.model").read_text(encoding="utf-8"))
    return rule,new.index,pd.concat([old,new]),{k:a[k]+b[k] for k in a},booster


def validate():
    rule, dates, bars, actions, booster = validation_inputs()
    info = features(bars,actions)
    early = prefix(bars,actions,info)
    score, earlier = (ranking(x,rule.family,booster) for x in (info,early))
    rows, checks = [], {}
    for phase in rule.entry.phases:
        master, pieces = books_to_run(score,*info[3:],dates,rule,phase)
        _, cuts = books_to_run(earlier,*early[3:],dates[:-27],rule,phase)
        for i, (targets, earlier_target) in enumerate(zip(pieces,cuts)):
            pd.testing.assert_frame_equal(targets.iloc[:-27], earlier_target)
            targets.to_csv(OUT/f"phase{phase}_sleeve{i+1}_targets.csv")
        for case in CASES:
            book, ledgers = aggregate_sleeves(bars,actions,pieces,case)
            checks[f"{phase}:{case}"] = verify(bars,actions,master,pieces,book,ledgers,case)
            rows.append(dict(phase=phase,case=case,**stats(book)))
            for key in ("daily","trades","dividends","positions"):
                book[key].to_csv(OUT/f"phase{phase}_{case}_{key}.csv")
            for i, ledger in enumerate(ledgers):
                ledger["daily"].to_csv(OUT/f"phase{phase}_{case}_sleeve{i+1}_daily.csv")
    data = pd.DataFrame(rows)
    main = data.loc[data.phase.eq(0)&data.case.eq("base")].iloc[0]
    files = (ARCHIVE/"validation_bars.csv",ARCHIVE/"validation_extra_events.json",MARKET/"validation_bars.csv",
             MARKET/"validation_corporate_candidates.json",MARKET/"validation_new_splits.json",
             MARKET/"validation_official_dividends.json",ROOT/"validation_events_candidates.json",
             ROOT/"validation_verified_new_splits.json")
    status = dict(reaches_60=bool(main.net_return>=.60),
                  stable=bool(data.net_return.min()>=0 and data.max_drawdown.min()>=-.15),
                  validation_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files})
    data.to_csv(OUT/"validation_2026.csv",index=False)
    (OUT/"audit.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    print(data.to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","validate"))
    {"train":train,"validate":validate}[parser.parse_args().stage]()
