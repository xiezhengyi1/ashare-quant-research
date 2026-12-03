"""Compare staggered calendars with daily rank-band rebalancing."""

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
from .stability_new_listings_v12 import Rule as PreviousRule
from .stability_new_listings_v12 import inputs, model, prefix, replay, schedule, sources
from .stability_v2_data import ROOT


OUT = ARCHIVE.parent / "rebalance_turnover_v21"
STARTS = (0, 1, 3, 5)
SIGNALS = ("momentum", "persistent_extension")
CONFIGS = (("two", 12, 0.), ("two", 20, 0.), ("four", 12, 0.), ("four", 20, 0.),
           ("daily", 12, .75), ("daily", 12, .90))
SEATS = 4


@dataclass(frozen=True)
class Rule:
    signal: str
    method: str
    period: int
    keep_rank: float
    budget: float


def hashes():
    p = Path(__file__).resolve()
    return {**sources(), p.relative_to(p.parents[2]).as_posix(): digest(p)}


def extend_selection(selected, ordered, corr, limit):
    picked = list(selected)
    for asset in ordered:
        if len(picked) == limit:
            break
        if asset not in picked and (not picked or (corr[asset, picked] < .82).all()):
            picked.append(asset)
    return picked


def allocation(active, sigma, corr, budget, size):
    weights = np.zeros(size)
    if active:
        risk = sigma[active]
        matrix = .8*corr[np.ix_(active, active)] + .2*np.eye(len(active))
        expected = np.sqrt(risk @ matrix @ risk) / len(active)
        assert np.isfinite(expected) and expected > 0
        target = min(.95 * len(active) / SEATS, budget / expected)
        weights[active] = target / len(active)
    return weights


def planned(scores, correlations, sigmas, dates, rule, start):
    ordered = scores.loc[dates].to_numpy()
    positions = scores.index.get_indexer(dates)
    stds = sigmas.loc[dates].to_numpy()
    ranks = scores.loc[dates].rank(axis=1, pct=True).to_numpy()
    targets = np.full_like(ordered, np.nan)
    if rule.method == "daily":
        active = []
        current = np.zeros(ordered.shape[1])
        for t in range(start, len(dates)):
            corr = correlations[positions[t]]
            order = np.argsort(-ordered[t], kind="stable")
            order = order[np.isfinite(ordered[t, order])]
            retained = [asset for asset in order if asset in active and ranks[t, asset] >= rule.keep_rank]
            live = extend_selection([], retained, corr, SEATS)
            following = extend_selection(live, order, corr, SEATS)
            candidate = allocation(following, stds[t], corr, rule.budget, ordered.shape[1])
            if set(following) != set(active) or abs(candidate.sum() - current.sum()) >= .05:
                targets[t] = candidate
                active, current = following, candidate
    else:
        sleeves = 2 if rule.method == "two" else 4
        interval = rule.period // sleeves
        groups = [[] for _ in range(sleeves)]
        for step, t in enumerate(range(start, len(dates), interval)):
            slot = step % sleeves
            corr = correlations[positions[t]]
            order = np.argsort(-ordered[t], kind="stable")
            order = order[np.isfinite(ordered[t, order])]
            rest = [asset for j, group in enumerate(groups) if j != slot for asset in group]
            picks = extend_selection(rest, order, corr, len(rest) + SEATS//sleeves)
            groups[slot] = picks[len(rest):]
            active = [asset for group in groups for asset in group]
            targets[t] = allocation(active, stds[t], corr, rule.budget, ordered.shape[1])
    return pd.DataFrame(targets, index=dates, columns=scores.columns)


def check_legacy(bars, scores, corr, vol):
    dates = bars.loc[slice(*next(iter(FOLDS.values())))].index
    reference = PreviousRule("momentum", 12, 2, .22)
    local = Rule("momentum", "two", 12, 0., .22)
    for day in STARTS:
        expected = schedule(scores[local.signal], corr, vol, dates, reference, day)
        actual = planned(scores[local.signal], corr, vol, dates, local, day)
        pd.testing.assert_frame_equal(expected, actual, check_exact=False, rtol=1e-12, atol=1e-12)


def train():
    OUT.mkdir(exist_ok=True)
    bars, events, _ = inputs("train")
    features, corr, sigma = model(bars, events)
    prefix(bars, events, features, corr, sigma, 31)
    check_legacy(bars, features, corr, sigma)
    all_runs = []
    for signal, settings, budget in itertools.product(SIGNALS, CONFIGS, (.22, .32)):
        rule = Rule(signal, *settings, budget)
        for fold, span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in STARTS:
                weights = planned(features[signal], corr, sigma, dates, rule, phase)
                for case in CASES:
                    book, *_ = replay(bars, events, weights, case)
                    all_runs.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, **stats(book)))
    data = pd.DataFrame(all_runs)
    fields = list(Rule.__annotations__)
    match = ["signal", "period", "budget", "fold", "phase", "case"]
    original = data.loc[data.method.eq("two"), [*match, "net_return", "max_drawdown", "orders"]]
    compared = data.merge(original, on=match, validate="many_to_one", suffixes=("", "_control"))
    compared["net_edge"] = compared.net_return - compared.net_return_control
    compared["quality_edge"] = compared.net_edge + compared.max_drawdown - compared.max_drawdown_control
    compared["extra_orders"] = compared.orders - compared.orders_control
    group = compared.groupby([*fields, "fold", "case"])
    dispersion = group[["net_return", "net_return_control"]].max() - group[["net_return", "net_return_control"]].min()
    dispersion["spread_edge"] = dispersion.net_return_control - dispersion.net_return
    spread_by_fold = dispersion.groupby(level=[*fields, "fold"]).spread_edge.median()
    quality_by_fold = compared.groupby([*fields, "fold"]).quality_edge.median()
    metrics = compared.groupby(fields).agg(
        worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda x: x.quantile(.25)),
        net_edge=("net_edge", "median"), quality_edge=("quality_edge", "median"), extra_orders=("extra_orders", "median"))
    metrics["spread"] = dispersion.groupby(level=fields).net_return.median()
    metrics["spread_control"] = dispersion.groupby(level=fields).net_return_control.median()
    metrics["spread_folds"] = spread_by_fold.gt(0).groupby(level=fields).sum()
    metrics["quality_folds"] = quality_by_fold.gt(0).groupby(level=fields).sum()
    metrics["training_gate"] = (metrics.worst_return.ge(-.05) & metrics.worst_drawdown.ge(-.15) &
        metrics.median_return.ge(.05) & metrics.quality_edge.gt(0) &
        metrics.spread_folds.ge(2) & metrics.quality_folds.ge(2))
    rank = metrics.reset_index().sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"],
                                             ascending=False, kind="stable")
    compared.to_csv(OUT / "training_runs.csv", index=False)
    rank.to_csv(OUT / "training_ranking.csv", index=False)
    dispersion.to_csv(OUT / "training_start_spread.csv")
    pd.concat([spread_by_fold, quality_by_fold], axis=1).to_csv(OUT / "training_pairs_by_fold.csv")
    top, proof = rank.iloc[0], hashes()
    print(rank.head(12).to_string(index=False), flush=True)
    if top.training_gate:
        rule = Rule(top.signal, top.method, int(top.period), float(top.keep_rank), float(top.budget))
        with (OUT / "lock.json").open("x", encoding="utf-8") as stream:
            json.dump(dict(rule=asdict(rule), codes=list(bars["close"]), train_end=TRAIN_END, hashes=proof,
                           cases=list(CASES), starts=STARTS, locked_at=datetime.now(timezone.utc).isoformat()),
                      stream, indent=2)
    manifest = dict(inputs=proof, rules=len(rank), replays=len(compared), passes=int(rank.training_gate.sum()),
                    outputs={p.name: digest(p) for p in sorted(OUT.glob("training_*.csv"))})
    (OUT / "training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def read_lock():
    state = json.loads((OUT / "lock.json").read_text(encoding="utf-8"))
    assert state["train_end"] == TRAIN_END and state["hashes"] == hashes()
    assert tuple(state["starts"]) == STARTS and state["cases"] == list(CASES)
    return state


def validation_inputs():
    lock = read_lock()
    old, old_actions, _ = inputs("train")
    new, new_actions, _ = inputs("validation")
    assert new.index[-1] == pd.Timestamp(VALIDATION[1]) and list(new["close"]) == lock["codes"]
    bars = pd.concat([old, new])
    actions = {k: old_actions[k] + new_actions[k] for k in old_actions}
    return Rule(**lock["rule"]), new.index, bars, actions


def validate():
    rule, dates, bars, actions = validation_inputs()
    features, corr, sigma = model(bars, actions)
    shorter = prefix(bars, actions, features, corr, sigma, 33)
    rows, audited = [], {}
    for phase in STARTS:
        weights = planned(features[rule.signal], corr, sigma, dates, rule, phase)
        earlier = planned(shorter[0][rule.signal], shorter[1], shorter[2], dates[:-33], rule, phase)
        pd.testing.assert_frame_equal(weights.iloc[:-33], earlier)
        weights.to_csv(OUT / f"phase{phase}_targets.csv")
        for case in CASES:
            book, opened, marked, distributions, splits = replay(bars, actions, weights, case)
            rows.append(dict(phase=phase, case=case, **stats(book)))
            audited[f"{phase}:{case}"] = audit(book, opened, marked, distributions, splits, CASES[case][0])
            for name in ("daily", "trades", "positions", "dividends"):
                book[name].to_csv(OUT / f"phase{phase}_{case}_{name}.csv")
    table = pd.DataFrame(rows)
    main = table.loc[table.phase.eq(0) & table.case.eq("base")].iloc[0]
    files = (ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json",
             MARKET/"validation_bars.csv", MARKET/"validation_corporate_candidates.json",
             MARKET/"validation_new_splits.json", MARKET/"validation_official_dividends.json",
             ROOT/"validation_events_candidates.json", ROOT/"validation_verified_new_splits.json")
    status = dict(reaches_60=bool(main.net_return >= .60),
                  stable=bool(table.net_return.min() >= 0 and table.max_drawdown.min() >= -.15),
                  validation_sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in files})
    table.to_csv(OUT / "validation_2026.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps(audited, indent=2), encoding="utf-8")
    (OUT / "validation_gate.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(table.to_string(index=False))
    print({k: status[k] for k in ("reaches_60", "stable")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[cli.parse_args().stage]()
