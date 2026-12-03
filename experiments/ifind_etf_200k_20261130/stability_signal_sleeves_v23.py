"""Combine independent ETF selection clocks under one fund ledger."""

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
from .stability_new_listings_v12 import OUT as ARCHIVE
from .stability_new_listings_v12 import Rule as Entry
from .stability_new_listings_v12 import inputs, model, prefix, replay, schedule, sources
from .stability_shock_reversal_v14 import OUT as SHOCK_ARCHIVE
from .stability_shock_reversal_v14 import Rule as Shock, allocations, predictors
from .stability_v2_data import ROOT


OUT = ARCHIVE.parent / "signal_sleeves_v23"
PHASES = (0, 2, 4, 6)
ANCHORS = ("momentum", "persistent_extension")
SATELLITES = ("acceleration", "relative_recovery")
RECOVERY = Shock("relative_recovery", 1.95, 8, 2, .95)


@dataclass(frozen=True)
class Rule:
    anchor: str
    satellite: str
    share: float
    budget: float


def hashes():
    p = Path(__file__).resolve()
    files = (p, p.with_name("stability_shock_reversal_v14.py"), SHOCK_ARCHIVE/"training_ranking.csv")
    return {**sources(), **{f.relative_to(p.parents[2]).as_posix(): digest(f) for f in files}}


def inputs_for_plans(bars, events):
    price, corr, sigma = model(bars, events)
    recovery = predictors(bars, events)
    return price, corr, sigma, recovery


def component_plans(info, dates, phase, anchor, satellite):
    price, corr, sigma, recovery = info
    left = schedule(price[anchor], corr, sigma, dates, Entry(anchor, 16, 2, 1.0), phase)
    if satellite == "acceleration":
        short = dates[phase+2:]
        right = schedule(price[satellite], corr, sigma, short, Entry(satellite, 8, 2, 1.0), 0).reindex(dates)
    else:
        right = allocations(recovery, dates[phase:], RECOVERY, 0).reindex(dates)
    return left, right


def risk_cap(raw, correlation, sigma, budget):
    output = raw.copy()
    for stamp, row in raw.dropna(how="all").iterrows():
        present = np.flatnonzero(row.to_numpy() > 0)
        if not len(present):
            continue
        vol = sigma.loc[stamp].iloc[present].to_numpy()
        at = sigma.index.get_loc(stamp)
        matrix = .8*correlation[at][np.ix_(present, present)] + .2*np.eye(len(present))
        exposure = row.iloc[present].to_numpy() * vol
        expected = np.sqrt(exposure @ matrix @ exposure)
        assert np.isfinite(expected) and expected > 0
        output.loc[stamp] *= min(1., budget/expected)
    return output


def merge(component, info, rule):
    left, right = component
    _, corr, sigma, _ = info
    l, r = left.ffill().fillna(0.), right.ffill().fillna(0.)
    active = left.notna().any(axis=1) | right.notna().any(axis=1)
    raw = ((1.-rule.share)*l + rule.share*r).where(active, axis=0)
    policy = risk_cap(raw, corr, sigma, rule.budget)
    control = risk_cap(left, corr, sigma, rule.budget)
    # Preserve the anchor's relative weights and use the same order days.
    gross = policy.sum(axis=1)
    ratio = gross.div(l.sum(axis=1).replace(0, np.nan)).fillna(0.)
    matched = risk_cap(l.mul(ratio, axis=0).where(active, axis=0), corr, sigma, rule.budget)
    return policy, control, matched


def prefix_test(bars, events, info, remove):
    old = prefix(bars, events, *info[:3], remove)
    cut = str(bars.index[-remove-1].date())
    known = {"splits": [e for e in events["splits"] if e["date"] <= cut],
             "dividends": [e for e in events["dividends"] if e["ex_date"] <= cut]}
    rest = predictors(bars.iloc[:-remove], known)
    for key in ("drift", "rising", "volatility", "opening"):
        pd.testing.assert_frame_equal(info[3][key].iloc[:-remove], rest[key])
    for key, table in info[3]["measure"].items():
        pd.testing.assert_frame_equal(table.iloc[:-remove], rest["measure"][key])
    np.testing.assert_array_equal(info[3]["corr"][:-remove], rest["corr"])
    return *old, rest


def compare(component):
    left, right = (frame.ffill().fillna(0.).gt(0) for frame in component)
    a, b = left.any(axis=1), right.any(axis=1)
    return dict(anchor_days=int(a.sum()), satellite_days=int(b.sum()),
                both_days=int((a&b).sum()), same_position_days=int((left&right).any(axis=1).sum()))


def train():
    OUT.mkdir(exist_ok=True)
    bars, events, _ = inputs("train")
    data = inputs_for_plans(bars, events)
    prefix_test(bars, events, data, 29)
    rows, overlap = [], []
    for anchor, satellite, (fold, span), phase in itertools.product(ANCHORS, SATELLITES, FOLDS.items(), PHASES):
        dates = bars.loc[slice(*span)].index
        plans = component_plans(data, dates, phase, anchor, satellite)
        overlap.append(dict(anchor=anchor, satellite=satellite, fold=fold, phase=phase, **compare(plans)))
        for share, budget in itertools.product((.25, .40), (.25, .35)):
            rule = Rule(anchor, satellite, share, budget)
            actual, original, same_gross = merge(plans, data, rule)
            for case in CASES:
                report = {}
                for key, orders in (("mixed", actual), ("anchor", original), ("matched", same_gross)):
                    book, *_ = replay(bars, events, orders, case)
                    values = stats(book)
                    report.update({f"{key}_{k}": v for k, v in values.items()})
                rows.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, **report))
    table = pd.DataFrame(rows)
    keys = list(Rule.__annotations__)
    for base in ("anchor", "matched"):
        table[f"net_vs_{base}"] = table.mixed_net_return - table[f"{base}_net_return"]
        table[f"quality_vs_{base}"] = table[f"net_vs_{base}"] + table.mixed_max_drawdown - table[f"{base}_max_drawdown"]
    metric = table.groupby(keys).agg(
        worst_return=("mixed_net_return", "min"), worst_drawdown=("mixed_max_drawdown", "min"),
        median_return=("mixed_net_return", "median"), q25_return=("mixed_net_return", lambda x: x.quantile(.25)),
        net_vs_anchor=("net_vs_anchor", "median"), net_vs_matched=("net_vs_matched", "median"),
        quality_anchor=("quality_vs_anchor", "median"), quality_matched=("quality_vs_matched", "median"))
    by_fold = table.groupby([*keys, "fold"])[["quality_vs_anchor", "quality_vs_matched"]].median()
    metric["positive_folds"] = by_fold.gt(0).all(axis=1).groupby(level=keys).sum()
    metric["training_gate"] = (metric.worst_return.ge(-.05) & metric.worst_drawdown.ge(-.15) &
        metric.median_return.ge(.05) & metric.quality_anchor.gt(0) & metric.quality_matched.gt(0) &
        metric.positive_folds.ge(2))
    rank = metric.reset_index().sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"],
                                            ascending=False, kind="stable")
    table.to_csv(OUT/"training_triplets.csv", index=False)
    rank.to_csv(OUT/"training_ranking.csv", index=False)
    by_fold.to_csv(OUT/"training_edges_by_fold.csv")
    pd.DataFrame(overlap).to_csv(OUT/"training_signal_overlap.csv", index=False)
    proof = hashes()
    best = rank.iloc[0]
    print(rank.head(16).to_string(index=False), flush=True)
    if best.training_gate:
        rule = Rule(best.anchor, best.satellite, float(best.share), float(best.budget))
        with (OUT/"lock.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(rule=asdict(rule), data=proof, codes=list(bars["close"]), train_end=TRAIN_END,
                           phases=PHASES, cases=list(CASES), locked_at=datetime.now(timezone.utc).isoformat()),
                      stream, indent=2)
    manifest = dict(inputs=proof, rules=len(rank), replays=3*len(table), passes=int(rank.training_gate.sum()),
                    outputs={f.name: digest(f) for f in sorted(OUT.glob("training_*.csv"))})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    assert lock["train_end"] == TRAIN_END and lock["data"] == hashes()
    assert tuple(lock["phases"]) == PHASES and lock["cases"] == list(CASES)
    return lock


def validation_inputs():
    lock = read_lock()
    a, first, _ = inputs("train")
    b, second, _ = inputs("validation")
    assert b.index[-1] == pd.Timestamp(VALIDATION[1]) and list(b["close"]) == lock["codes"]
    return Rule(**lock["rule"]), b.index, pd.concat([a, b]), {k: first[k] + second[k] for k in first}


def validate():
    rule, dates, bars, events = validation_inputs()
    info = inputs_for_plans(bars, events)
    shorter = prefix_test(bars, events, info, 29)
    rows, audit_table = [], {}
    for phase in PHASES:
        parts = component_plans(info, dates, phase, rule.anchor, rule.satellite)
        weights = merge(parts, info, rule)[0]
        earlier = component_plans(shorter, dates[:-29], phase, rule.anchor, rule.satellite)
        pd.testing.assert_frame_equal(weights.iloc[:-29], merge(earlier, shorter, rule)[0])
        weights.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            book, opened, marked, distributions, splits = replay(bars, events, weights, case)
            rows.append(dict(phase=phase, case=case, **stats(book)))
            audit_table[f"{phase}:{case}"] = audit(book, opened, marked, distributions, splits, CASES[case][0])
            for name in ("daily", "trades", "positions", "dividends"):
                book[name].to_csv(OUT/f"phase{phase}_{case}_{name}.csv")
    table = pd.DataFrame(rows)
    main = table.loc[table.phase.eq(0) & table.case.eq("base")].iloc[0]
    files = (ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json", MARKET/"validation_bars.csv",
             MARKET/"validation_corporate_candidates.json", MARKET/"validation_new_splits.json",
             MARKET/"validation_official_dividends.json", ROOT/"validation_events_candidates.json",
             ROOT/"validation_verified_new_splits.json")
    status = dict(reaches_60=bool(main.net_return >= .60),
                  stable=bool(table.net_return.min() >= 0 and table.max_drawdown.min() >= -.15),
                  validation_sha256={f.relative_to(ROOT).as_posix(): digest(f) for f in files})
    table.to_csv(OUT/"validation_2026.csv", index=False)
    (OUT/"audit.json").write_text(json.dumps(audit_table, indent=2), encoding="utf-8")
    (OUT/"validation_gate.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[parser.parse_args().stage]()
