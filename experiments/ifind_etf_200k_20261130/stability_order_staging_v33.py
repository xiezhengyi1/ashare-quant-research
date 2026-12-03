"""Separate order timing from a fixed set of staggered ETF decisions."""

import argparse
import itertools
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_new_listings_v12 import MARKET, OUT as ARCHIVE, ROOT, Rule
from .stability_new_listings_v12 import inputs, model, replay, schedule, sources
from .stability_trend_distribution_v30 import BASELINE, FIELDS, compare, summarize, verify
from .stability_v3 import indicators


OUT = ARCHIVE.parent / "order_staging_v33"
TRIM = 27
IMPULSE = 1.25
ARMS = (BASELINE, "split", "surge_split", "surge_wait")


def hashes():
    here = Path(__file__).resolve()
    files = (here, here.with_name("stability_trend_distribution_v30.py"))
    return {**sources(), **{f.relative_to(here.parents[2]).as_posix(): digest(f) for f in files}}


def features(bars, actions):
    signals, corr, vol = model(bars, actions)
    _, _, log_returns, _ = indicators(bars, actions)
    prior_scale = log_returns.rolling(63).std().shift(3)*np.sqrt(3.)
    surge = log_returns.rolling(3).sum()/prior_scale.where(prior_scale.gt(0))
    return signals[BASELINE], corr, vol, surge


def prefix(bars, actions, info):
    cutoff = bars.index[-TRIM-1].strftime("%Y-%m-%d")
    known = {"splits": [e for e in actions["splits"] if e["date"] <= cutoff],
             "dividends": [e for e in actions["dividends"] if e["ex_date"] <= cutoff]}
    trimmed = features(bars.iloc[:-TRIM], known)
    for field in (0, 2, 3):
        pd.testing.assert_frame_equal(info[field].iloc[:-TRIM], trimmed[field])
    np.testing.assert_array_equal(info[1][:-TRIM], trimmed[1])
    return trimmed


def stage(reference, impulse, signal):
    if signal == BASELINE:
        return reference, []
    raw = reference.to_numpy()
    pressure = impulse.loc[reference.index].to_numpy()
    steps = np.flatnonzero(reference.notna().any(axis=1).to_numpy())
    assert (np.diff(steps) >= 2).all()
    output = np.full(reference.shape, np.nan)
    previous = np.zeros(raw.shape[1])
    events = []
    for i in steps:
        requested = raw[i]
        delta = requested-previous
        buys = delta > 0
        stamp = reference.index[i]
        z = float(np.average(pressure[i, buys], weights=delta[buys])) if buys.any() else np.nan
        trade = np.any(np.abs(delta) > 1e-12)
        postpone = trade and (signal == "split" or z >= IMPULSE)
        if postpone:
            if signal != "surge_wait":
                output[i] = .5*(previous+requested)
            if i+1 < len(output):
                output[i+1] = requested
            events.append(dict(decision=stamp, followup=reference.index[i+1] if i+1 < len(output) else pd.NaT,
                               impulse=z, gross_before=previous.sum(), gross_after=requested.sum()))
        else:
            output[i] = requested
        previous = requested
    return pd.DataFrame(output, index=reference.index, columns=reference.columns), events


def rank_timing(runs):
    paired, folds, rank = compare(runs)
    group = [*FIELDS, "fold", "case"]
    shift = paired.groupby(group).agg(
        phase_range=("net_return", lambda r:r.max()-r.min()),
        control_range=("net_return_control", lambda r:r.max()-r.min()))
    shift["range_change"] = shift.phase_range - shift.control_range
    by_fold = shift.groupby([*FIELDS, "fold"]).range_change.median()
    reduced = by_fold.lt(0).groupby(level=FIELDS).sum().rename("reduced_phase_folds")
    rank = rank.merge(reduced, on=FIELDS, validate="one_to_one")
    rank["training_gate"] &= rank.reduced_phase_folds.ge(2)
    rank = rank.sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"],
                            ascending=False, kind="stable")
    return paired, folds, rank, shift


def train():
    OUT.mkdir(exist_ok=True)
    stamp = hashes()
    bars, actions, _ = inputs("train")
    info = features(bars, actions)
    past = prefix(bars, actions, info)
    runs, audit_checks, timing = [], {}, []
    for period, slots, budget in itertools.product((10, 20), (1, 2), (.22, .35)):
        for fold, span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in Rule(BASELINE, period, slots, budget).phases:
                raw = schedule(*info[:3], dates, Rule(BASELINE, period, slots, budget), phase)
                for signal in ARMS:
                    rule = Rule(signal, period, slots, budget)
                    plan, trace = stage(raw, info[3], signal)
                    if fold == "2025H2":
                        pd.testing.assert_frame_equal(plan.iloc[:-TRIM], stage(raw.iloc[:-TRIM], past[3], signal)[0])
                    assert plan.sum(axis=1).le(.95+1e-12).all()
                    setup = dict(**asdict(rule), fold=fold, phase=phase)
                    timing.extend(dict(**setup, **row) for row in trace)
                    for case in CASES:
                        ledger, *market = replay(bars, actions, plan, case)
                        runs.append(dict(**setup, case=case, staged=len(trace), **summarize(ledger)))
                        if phase == 0 and case == "base":
                            audit_checks[f"{rule}:{fold}"] = verify(ledger, market, plan, case)
    paired, folds, rank, ranges = rank_timing(pd.DataFrame(runs))
    paired.to_csv(OUT/"training_runs.csv", index=False)
    rank.to_csv(OUT/"training_ranking.csv", index=False)
    folds.to_csv(OUT/"training_by_fold.csv")
    ranges.to_csv(OUT/"training_phase_ranges.csv")
    pd.DataFrame(timing).to_csv(OUT/"training_staging.csv", index=False)
    (OUT/"training_audit.json").write_text(json.dumps(audit_checks, indent=2), encoding="utf-8")
    manifest = dict(inputs=stamp, rules=len(rank), replays=len(runs), passed=int(rank.training_gate.sum()),
                    outputs={f.name: digest(f) for f in sorted(OUT.glob("training_*"))
                             if f.name != "training_manifest.json"})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    first = rank.iloc[0]
    if first.training_gate:
        rule = Rule(first.signal, int(first.period), int(first.slots), float(first.risk_budget))
        with (OUT/"lock.json").open("x", encoding="utf-8") as file:
            json.dump(dict(rule=asdict(rule), codes=list(bars["close"]), train_end=TRAIN_END, phases=rule.phases,
                           cases=list(CASES), manifest=digest(OUT/"training_manifest.json"),
                           locked_at=datetime.now(timezone.utc).isoformat()), file, indent=2)
    print(rank.head(12).to_string(index=False), flush=True)


def validation_inputs():
    record = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    rule = Rule(**record["rule"])
    manifest = OUT/"training_manifest.json"
    assert record["manifest"] == digest(manifest)
    assert json.loads(manifest.read_text(encoding="utf-8"))["inputs"] == hashes()
    assert record["train_end"] == TRAIN_END and tuple(record["phases"]) == rule.phases
    assert record["cases"] == list(CASES)
    old, a, _ = inputs("train")
    new, b, _ = inputs("validation")
    assert new.index[-1] == pd.Timestamp(VALIDATION[1]) and list(new["close"]) == record["codes"]
    return rule, new.index, pd.concat([old, new]), {k:a[k]+b[k] for k in a}


def validate():
    rule, dates, bars, actions = validation_inputs()
    info = features(bars, actions)
    past = prefix(bars, actions, info)
    rows, checks, timing = [], {}, []
    for phase in rule.phases:
        raw = schedule(*info[:3], dates, rule, phase)
        plan, trace = stage(raw, info[3], rule.signal)
        older = schedule(*past[:3], dates[:-TRIM], rule, phase)
        pd.testing.assert_frame_equal(plan.iloc[:-TRIM], stage(older, past[3], rule.signal)[0])
        plan.to_csv(OUT/f"phase{phase}_targets.csv")
        timing.extend(dict(phase=phase, **row) for row in trace)
        for case in CASES:
            book, *market = replay(bars, actions, plan, case)
            rows.append(dict(phase=phase, case=case, staged=len(trace), **summarize(book)))
            checks[f"{phase}:{case}"] = verify(book, market, plan, case)
            for key, frame in book.items():
                frame.to_csv(OUT/f"phase{phase}_{case}_{key}.csv")
    result = pd.DataFrame(rows)
    main = result.loc[result.phase.eq(0) & result.case.eq("base")].iloc[0]
    files = (ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json", MARKET/"validation_bars.csv",
             MARKET/"validation_corporate_candidates.json", MARKET/"validation_new_splits.json",
             MARKET/"validation_official_dividends.json", ROOT/"validation_events_candidates.json",
             ROOT/"validation_verified_new_splits.json")
    gate = dict(reaches_60=bool(main.net_return >= .60),
                stable=bool(result.net_return.min() >= 0 and result.max_drawdown.min() >= -.15),
                validation_sha256={f.relative_to(ROOT).as_posix(): digest(f) for f in files})
    result.to_csv(OUT/"validation_2026.csv", index=False)
    pd.DataFrame(timing).to_csv(OUT/"validation_staging.csv", index=False)
    (OUT/"validation_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    (OUT/"audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[parser.parse_args().stage]()
