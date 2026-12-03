"""Test joint downside screening and a separate expected-shortfall budget."""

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


OUT = ARCHIVE.parent / "joint_losses_v32"
LOOKBACK = 63
TAIL_DAYS = 10
MAX_CORRELATION = .82
TRIM = 27
ARMS = (BASELINE, "joint_loss", "shortfall", "both")


def hashes():
    here = Path(__file__).resolve()
    files = (here, here.with_name("stability_trend_distribution_v30.py"))
    return {**sources(), **{f.relative_to(here.parents[2]).as_posix(): digest(f) for f in files}}


def downside_similarity(window):
    # Zero energy means no observed loss in the estimation window.
    losses = np.maximum(-np.nan_to_num(window, nan=0.), 0.)
    norm = np.linalg.norm(losses, axis=0)
    unit = losses/np.where(norm > 0, norm, 1.)
    return unit.T @ unit


def shortfall_risk(window):
    portfolio = window.mean(axis=1)
    worst = np.partition(portfolio, TAIL_DAYS-1)[:TAIL_DAYS]
    return -worst.mean()*np.sqrt(244)/1.5


def features(bars, actions):
    scores, corr, vol = model(bars, actions)
    _, _, log_returns, _ = indicators(bars, actions)
    returns = np.expm1(log_returns.to_numpy())
    downside = np.full_like(corr, np.nan)
    for i in range(LOOKBACK-1, len(returns)):
        downside[i] = downside_similarity(returns[i-LOOKBACK+1:i+1])
    return scores[BASELINE], corr, vol, returns, downside


def prefix(bars, actions, current):
    cutoff = bars.index[-TRIM-1].strftime("%Y-%m-%d")
    known = {"splits": [e for e in actions["splits"] if e["date"] <= cutoff],
             "dividends": [e for e in actions["dividends"] if e["ex_date"] <= cutoff]}
    prior = features(bars.iloc[:-TRIM], known)
    for j in (0, 2):
        pd.testing.assert_frame_equal(current[j].iloc[:-TRIM], prior[j])
    for j in (1, 3, 4):
        np.testing.assert_array_equal(current[j][:-TRIM], prior[j])
    return prior


def allocation(info, dates, rule, phase):
    scores, corr, sigma, returns, downside = info
    gate = rule.signal in ("joint_loss", "both")
    sizing = rule.signal in ("shortfall", "both")
    offsets = (phase, phase+rule.period//2)
    positions = [[], []]
    output = np.full((len(dates), len(scores.columns)), np.nan)
    for i in sorted(j for offset in offsets for j in range(offset, len(dates), rule.period)):
        at = scores.index.get_loc(dates[i])
        group = int(i % rule.period == offsets[1])
        other = positions[1-group]
        ranked = scores.iloc[at].dropna().sort_values(ascending=False, kind="stable")
        chosen = []
        for candidate in scores.columns.get_indexer(ranked.index):
            occupied = other+chosen
            if candidate in occupied or not (corr[at, candidate, occupied] < MAX_CORRELATION).all():
                continue
            if gate and (downside[at, candidate, occupied] >= MAX_CORRELATION).any():
                continue
            chosen.append(candidate)
            if len(chosen) == rule.slots:
                break
        positions[group] = chosen
        active = other+chosen
        output[i] = 0.
        if active:
            vols = sigma.iloc[at, active].to_numpy()
            covariance = .8*corr[at][np.ix_(active, active)]+.2*np.eye(len(active))
            expected = np.sqrt(vols @ covariance @ vols)/len(active)
            if sizing:
                expected = max(expected, shortfall_risk(returns[at-LOOKBACK+1:at+1, active]))
            target = min(.95*len(active)/(2*rule.slots), rule.risk_budget/expected)
            output[i, active] = target/len(active)
    return pd.DataFrame(output, index=dates, columns=scores.columns)


def train():
    OUT.mkdir(exist_ok=True)
    manifest = hashes()
    bars, actions, _ = inputs("train")
    info = features(bars, actions)
    earlier = prefix(bars, actions, info)
    rows, checks = [], {}
    for period, slots, budget in itertools.product((10, 20), (1, 2), (.22, .35)):
        baseline = Rule(BASELINE, period, slots, budget)
        for fold, span in FOLDS.items():
            dates = bars.loc[slice(*span)].index
            for phase in baseline.phases:
                reference = schedule(*info[:3], dates, baseline, phase)
                for arm in ARMS:
                    rule = Rule(arm, period, slots, budget)
                    plan = allocation(info, dates, rule, phase)
                    if arm == BASELINE:
                        pd.testing.assert_frame_equal(plan, reference, check_exact=True)
                    if fold == "2025H2":
                        pd.testing.assert_frame_equal(plan.iloc[:-TRIM], allocation(earlier, dates[:-TRIM], rule, phase))
                    refresh = reference.notna().any(axis=1)
                    changed = int((plan.gt(0) != reference.gt(0)).any(axis=1).sum())
                    if arm == "shortfall":
                        assert changed == 0 and (plan.sum(axis=1) <= reference.sum(axis=1)+1e-12).all()
                    gross = plan.loc[refresh].sum(axis=1).mean()
                    for case in CASES:
                        book, *market = replay(bars, actions, plan, case)
                        rows.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, changed=changed,
                                         target_gross=gross, **summarize(book)))
                        if phase == 0 and case == "base":
                            checks[f"{rule}:{fold}"] = verify(book, market, plan, case)
    paired, folds, ranking = compare(pd.DataFrame(rows))
    ranking.to_csv(OUT/"training_ranking.csv", index=False)
    paired.to_csv(OUT/"training_runs.csv", index=False)
    folds.to_csv(OUT/"training_by_fold.csv")
    (OUT/"training_audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    proof = dict(inputs=manifest, rules=len(ranking), replays=len(rows), passed=int(ranking.training_gate.sum()),
                 outputs={f.name: digest(f) for f in sorted(OUT.glob("training_*"))
                          if f.name != "training_manifest.json"})
    (OUT/"training_manifest.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    first = ranking.iloc[0]
    if first.training_gate:
        rule = Rule(first.signal, int(first.period), int(first.slots), float(first.risk_budget))
        with (OUT/"lock.json").open("x", encoding="utf-8") as file:
            json.dump(dict(rule=asdict(rule), codes=list(bars["close"]), train_end=TRAIN_END, phases=rule.phases,
                           cases=list(CASES), manifest=digest(OUT/"training_manifest.json"),
                           locked_at=datetime.now(timezone.utc).isoformat()), file, indent=2)
    print(ranking.head(12).to_string(index=False), flush=True)


def load_validation():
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
    return rule, new.index, pd.concat([old, new]), {k: a[k]+b[k] for k in a}


def validate():
    rule, dates, bars, actions = load_validation()
    info = features(bars, actions)
    prior = prefix(bars, actions, info)
    rows, checks = [], {}
    for phase in rule.phases:
        plan = allocation(info, dates, rule, phase)
        pd.testing.assert_frame_equal(plan.iloc[:-TRIM], allocation(prior, dates[:-TRIM], rule, phase))
        plan.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            book, *market = replay(bars, actions, plan, case)
            rows.append(dict(phase=phase, case=case, **summarize(book)))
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
    (OUT/"validation_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    (OUT/"audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validate"))
    {"train": train, "validate": validate}[parser.parse_args().stage]()
