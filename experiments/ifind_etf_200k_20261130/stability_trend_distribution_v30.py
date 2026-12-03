"""Compare ETF trends spread across days or across nonoverlapping months."""

import argparse
import itertools
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import CAPITAL
from .goal_replay import audit
from .multifactor import stats
from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_new_listings_v12 import MARKET, OUT as ARCHIVE, ROOT, Rule
from .stability_new_listings_v12 import inputs, model, replay, schedule, sources
from .stability_v3 import indicators


OUT = ARCHIVE.parent / "trend_distribution_v30"
FIELDS = list(Rule.__annotations__)
TRIM = 27
BASELINE = "persistent_extension"


def hashes():
    script = Path(__file__).resolve()
    return {**sources(), script.relative_to(script.parents[2]).as_posix(): digest(script)}


def distributed_scores(returns):
    momentum = returns.rolling(63).sum()
    # Arrange one trailing window per close, then remove only positive shock days.
    windows = np.lib.stride_tricks.sliding_window_view(returns.to_numpy(), 63, axis=0)
    best_days = np.partition(windows, -3, axis=-1)[..., -3:].clip(min=0)
    excess = pd.DataFrame(best_days.sum(axis=-1), index=returns.index[62:], columns=returns.columns)
    monthly = returns.rolling(21).sum()
    widespread = np.median(np.stack([monthly, monthly.shift(21), monthly.shift(42)]), axis=0)
    return {"drop_best_days": momentum - excess,
            "median_month": pd.DataFrame(widespread, index=returns.index, columns=returns.columns)}


def factors(bars, events):
    baseline, corr, volatility = model(bars, events)
    price = baseline[BASELINE]
    ranks = price.rank(axis=1, pct=True)
    _, _, returns, _ = indicators(bars, events)
    scores = {BASELINE: price}
    for name, component in distributed_scores(returns).items():
        scores[name] = .5*ranks + .5*component.where(price.notna()).rank(axis=1, pct=True)
    return scores, corr, volatility


def check_prefix(bars, events, full):
    cutoff = bars.index[-TRIM-1].strftime("%Y-%m-%d")
    known = {"splits": [e for e in events["splits"] if e["date"] <= cutoff],
             "dividends": [e for e in events["dividends"] if e["ex_date"] <= cutoff]}
    smaller = factors(bars.iloc[:-TRIM], known)
    for signal, frame in full[0].items():
        pd.testing.assert_frame_equal(frame.iloc[:-TRIM], smaller[0][signal])
    np.testing.assert_array_equal(full[1][:-TRIM], smaller[1])
    pd.testing.assert_frame_equal(full[2].iloc[:-TRIM], smaller[2])
    return smaller


def targets(info, dates, rule, phase):
    scores, corr, vol = info
    return schedule(scores[rule.signal], corr, vol, dates, rule, phase)


def summarize(ledger):
    fills = ledger["trades"]
    return dict(**stats(ledger), turnover=(fills.shares.abs()*fills.price).sum()/CAPITAL)


def verify(ledger, market, plan, case):
    cost, lag = CASES[case]
    fills = pd.to_datetime(ledger["trades"].date)
    assert plan.notna().any(axis=1).shift(lag, fill_value=False).loc[fills].all()
    assert ledger["daily"].cash.ge(-1e-8).all() and ledger["positions"].ge(0).all().all()
    return audit(ledger, *market, cost)


def compare(runs):
    join_keys = [*FIELDS[1:], "fold", "phase", "case"]
    compare_fields = ["net_return", "max_drawdown", "orders", "costs", "turnover"]
    reference = runs.loc[runs.signal.eq(BASELINE), [*join_keys, *compare_fields]]
    paired = runs.merge(reference, on=join_keys, validate="many_to_one", suffixes=("", "_control"))
    paired["net_edge"] = paired.net_return - paired.net_return_control
    paired["quality_edge"] = paired.net_edge + paired.max_drawdown - paired.max_drawdown_control
    paired["turnover_edge"] = paired.turnover - paired.turnover_control
    folds = paired.groupby([*FIELDS, "fold"]).quality_edge.median()
    rank = paired.groupby(FIELDS).agg(
        worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda a: a.quantile(.25)),
        net_edge=("net_edge", "median"), quality_edge=("quality_edge", "median"),
        turnover_edge=("turnover_edge", "median"))
    rank["positive_folds"] = folds.gt(0).groupby(level=FIELDS).sum()
    rank = rank.reset_index()
    rank["training_gate"] = (rank.signal.ne(BASELINE) & rank.worst_return.ge(-.05)
        & rank.worst_drawdown.ge(-.15) & rank.median_return.ge(.05)
        & rank.quality_edge.gt(0) & rank.positive_folds.ge(2))
    rank = rank.sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"],
                            ascending=False, kind="stable")
    return paired, folds, rank


def train():
    OUT.mkdir(exist_ok=True)
    proof = hashes()
    bars, actions, _ = inputs("train")
    assert bars.index[-1] == pd.Timestamp(TRAIN_END)
    info = factors(bars, actions)
    earlier = check_prefix(bars, actions, info)
    checks, rows = {}, []
    for setup in itertools.product(info[0], (10, 20), (1, 2), (.18, .26, .35)):
        rule = Rule(*setup)
        for fold, span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in rule.phases:
                plan = targets(info, dates, rule, phase)
                if fold == "2025H2":
                    pd.testing.assert_frame_equal(plan.iloc[:-TRIM], targets(earlier, dates[:-TRIM], rule, phase))
                for case in CASES:
                    ledger, *market = replay(bars, actions, plan, case)
                    rows.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, **summarize(ledger)))
                    if case == "base" and phase == 0:
                        checks[f"{setup}:{fold}"] = verify(ledger, market, plan, case)
    paired, folds, rank = compare(pd.DataFrame(rows))
    rank.to_csv(OUT/"training_ranking.csv", index=False)
    paired.to_csv(OUT/"training_runs.csv", index=False)
    folds.to_csv(OUT/"training_quality_by_fold.csv")
    (OUT/"training_audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    manifest = dict(inputs=proof, rules=len(rank), replays=len(rows), passed=int(rank.training_gate.sum()),
                    outputs={p.name: digest(p) for p in sorted(OUT.glob("training_*"))
                             if p.name != "training_manifest.json"})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    selected = rank.iloc[0]
    if selected.training_gate:
        frozen = Rule(str(selected.signal), int(selected.period), int(selected.slots), float(selected.risk_budget))
        with (OUT/"lock.json").open("x", encoding="utf-8") as handle:
            json.dump(dict(rule=asdict(frozen), inputs=proof, codes=list(bars["close"]),
                           train_end=TRAIN_END, manifest=digest(OUT/"training_manifest.json"),
                           phases=frozen.phases, cases=list(CASES),
                           locked_at=datetime.now(timezone.utc).isoformat()), handle, indent=2)
    print(rank.head(10).to_string(index=False), flush=True)


def validation_inputs():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    rule = Rule(**lock["rule"])
    assert lock["train_end"] == TRAIN_END and lock["inputs"] == hashes()
    assert lock["manifest"] == digest(OUT/"training_manifest.json")
    assert tuple(lock["phases"]) == rule.phases and lock["cases"] == list(CASES)
    old, train_events, _ = inputs("train")
    new, test_events, _ = inputs("validation")
    assert list(new["close"]) == lock["codes"] and new.index[-1] == pd.Timestamp(VALIDATION[1])
    return rule, new.index, pd.concat([old, new]), {k: train_events[k]+test_events[k] for k in train_events}


def validate():
    rule, dates, bars, actions = validation_inputs()
    info = factors(bars, actions)
    smaller = check_prefix(bars, actions, info)
    checks, rows = {}, []
    for phase in rule.phases:
        plan = targets(info, dates, rule, phase)
        pd.testing.assert_frame_equal(plan.iloc[:-TRIM], targets(smaller, dates[:-TRIM], rule, phase))
        plan.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            ledger, *market = replay(bars, actions, plan, case)
            rows.append(dict(phase=phase, case=case, **summarize(ledger)))
            checks[f"{phase}:{case}"] = verify(ledger, market, plan, case)
            for key, table in ledger.items():
                table.to_csv(OUT/f"phase{phase}_{case}_{key}.csv")
    table = pd.DataFrame(rows)
    main = table.loc[table.phase.eq(0) & table.case.eq("base")].iloc[0]
    archives = (ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json", MARKET/"validation_bars.csv",
                MARKET/"validation_corporate_candidates.json", MARKET/"validation_new_splits.json",
                MARKET/"validation_official_dividends.json", ROOT/"validation_events_candidates.json",
                ROOT/"validation_verified_new_splits.json")
    gate = dict(reaches_60=bool(main.net_return >= .60),
                stable=bool(table.net_return.min() >= 0 and table.max_drawdown.min() >= -.15),
                validation_sha256={f.relative_to(ROOT).as_posix(): digest(f) for f in archives})
    table.to_csv(OUT/"validation_2026.csv", index=False)
    (OUT/"validation_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    (OUT/"audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[parser.parse_args().stage]()
