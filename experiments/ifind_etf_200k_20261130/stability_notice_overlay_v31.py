"""Compare fund-manager premium warnings with a numeric premium screen."""

import argparse
import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .stability import CASES, FOLDS, TRAIN_END, VALIDATION, digest
from .stability_basis_data import CODES, OUT as BASIS
from .stability_basis_v6 import basis_panel, signature
from .stability_new_listings_v12 import MARKET, OUT as ARCHIVE, ROOT, Rule
from .stability_new_listings_v12 import inputs, model, replay, schedule, sources
from .stability_notice_train import OUT as NOTICES, dated_notices
from .stability_trend_distribution_v30 import BASELINE, FIELDS, compare, summarize, verify


OUT = ARCHIVE.parent / "premium_warnings_v31"
TRAIN_NOTICES = NOTICES / "sse_notices_2024_2025.csv"
TEST_NOTICES = OUT / "validation_notices.csv"
TRIM = 27
ARMS = (BASELINE, "premium", "warning", "both")


def records(file, cutoff):
    raw = pd.read_csv(file, parse_dates=["published"])
    assert set(raw.code) == set(CODES) and raw.link.is_unique
    assert raw.published.max() <= pd.Timestamp(cutoff)
    flagged = raw.title.str.contains("溢价", regex=False) & raw.title.str.contains("风险", regex=False)
    return raw.loc[flagged, ["published", "code"]]


def warning_sessions(dates, records):
    published = dates.searchsorted(records.published, side="right")
    usable = published < len(dates)
    marks = pd.DataFrame(False, index=dates, columns=CODES)
    rows = published[usable]
    cols = marks.columns.get_indexer(records.code[usable])
    values = marks.to_numpy(copy=True)
    values[rows, cols] = True
    return pd.DataFrame(values, index=marks.index, columns=marks.columns)


def overlays(prices, panel, notices):
    warnings = warning_sessions(prices.index, notices)
    active = warnings.rolling(5).sum().ge(2)
    premium = panel.reindex(prices.index).shift().gt(.05)
    narrow = {"premium": premium, "warning": active, "both": premium & active}
    blocked = {name: flags.reindex(columns=prices.columns, fill_value=False) for name, flags in narrow.items()}
    scores = {BASELINE: prices, **{name: prices.mask(flags) for name, flags in blocked.items()}}
    return scores, blocked, warnings


def features(bars, actions, panel, notices):
    scores, corr, vol = model(bars, actions)
    ranks, blocked, warnings = overlays(scores[BASELINE], panel, notices)
    return ranks, corr, vol, blocked, warnings


def prefix(bars, actions, panel, notices, full):
    cutoff = bars.index[-TRIM-1].strftime("%Y-%m-%d")
    known = {"splits": [e for e in actions["splits"] if e["date"] <= cutoff],
             "dividends": [e for e in actions["dividends"] if e["ex_date"] <= cutoff]}
    prior = features(bars.iloc[:-TRIM], known, panel.loc[:cutoff], notices.loc[notices.published.le(cutoff)])
    for current, smaller in zip((full[0], full[3]), (prior[0], prior[3])):
        for key in current:
            pd.testing.assert_frame_equal(current[key].iloc[:-TRIM], smaller[key])
    np.testing.assert_array_equal(full[1][:-TRIM], prior[1])
    pd.testing.assert_frame_equal(full[2].iloc[:-TRIM], prior[2])
    pd.testing.assert_frame_equal(full[4].iloc[:-TRIM], prior[4])
    return prior


def hashes():
    this = Path(__file__).resolve()
    archive = sorted((NOTICES/"raw").glob("*.json"))
    files = [this, this.with_name("stability_notice_train.py"), this.with_name("stability_trend_distribution_v30.py"),
             TRAIN_NOTICES, *archive]
    return {**sources(), **signature(), **{f.relative_to(this.parents[2]).as_posix(): digest(f) for f in files}}


def allocation(info, dates, rule, phase):
    ranks, corr, vol, _, _ = info
    return schedule(ranks[rule.signal], corr, vol, dates, rule, phase)


def rank_warnings(rows):
    paired, folds, rank = compare(rows)
    join_keys = [*FIELDS[1:], "fold", "phase", "case"]
    numeric = rows.loc[rows.signal.eq("premium"), [*join_keys, "net_return", "max_drawdown"]]
    paired = paired.merge(numeric, on=join_keys, validate="many_to_one", suffixes=("", "_premium"))
    paired["edge_premium"] = paired.net_return-paired.net_return_premium + paired.max_drawdown-paired.max_drawdown_premium
    extra = paired.groupby(FIELDS).edge_premium.median().rename("quality_premium")
    rank = rank.merge(extra, on=FIELDS, validate="one_to_one")
    rank["training_gate"] &= rank.signal.isin(("warning", "both")) & (
        rank.signal.ne("both") | rank.quality_premium.gt(0))
    rank = rank.sort_values(["training_gate", "q25_return", "worst_drawdown", "median_return"],
                            ascending=False, kind="stable")
    return paired, folds, rank


def train():
    OUT.mkdir(exist_ok=True)
    hashes_before = hashes()
    bars, actions, _ = inputs("train")
    panel, notices = basis_panel("train"), records(TRAIN_NOTICES, TRAIN_END)
    info = features(bars, actions, panel, notices)
    short = prefix(bars, actions, panel, notices, info)
    rows, coverage, audit_checks = [], [], {}
    for fold, span in FOLDS.items():
        dates = bars.loc[slice(*span)].index
        for gate, blocked in info[3].items():
            eligible = info[0][BASELINE].loc[dates].notna()
            count = blocked.loc[dates] & eligible
            coverage.append(dict(fold=fold, gate=gate, days=int(count.any(axis=1).sum()), fund_days=int(count.sum().sum())))
        for period, slots, budget in itertools.product((10, 20), (1, 2), (.22, .35)):
            for phase in Rule(BASELINE, period, slots, budget).phases:
                reference = allocation(info, dates, Rule(BASELINE, period, slots, budget), phase)
                for arm in ARMS:
                    rule = Rule(arm, period, slots, budget)
                    plan = reference if arm == BASELINE else allocation(info, dates, rule, phase)
                    if fold == "2025H2":
                        pd.testing.assert_frame_equal(plan.iloc[:-TRIM], allocation(short, dates[:-TRIM], rule, phase))
                    changed = int((reference.gt(0) != plan.gt(0)).any(axis=1).sum())
                    changed_weight = int((reference.fillna(0) != plan.fillna(0)).any(axis=1).sum())
                    for case in CASES:
                        ledger, *market = replay(bars, actions, plan, case)
                        rows.append(dict(**asdict(rule), fold=fold, phase=phase, case=case, changed=changed,
                                         changed_weight=changed_weight, **summarize(ledger)))
                        if phase == 0 and case == "base":
                            audit_checks[f"{rule}:{fold}"] = verify(ledger, market, plan, case)
    paired, folds, rank = rank_warnings(pd.DataFrame(rows))
    paired.to_csv(OUT/"training_runs.csv", index=False)
    rank.to_csv(OUT/"training_ranking.csv", index=False)
    folds.to_csv(OUT/"training_by_fold.csv")
    pd.DataFrame(coverage).to_csv(OUT/"training_coverage.csv", index=False)
    (OUT/"training_audit.json").write_text(json.dumps(audit_checks, indent=2), encoding="utf-8")
    manifest = dict(inputs=hashes_before, rules=len(rank), replays=len(rows), passed=int(rank.training_gate.sum()),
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


def read_lock():
    lock = json.loads((OUT/"lock.json").read_text(encoding="utf-8"))
    manifest = OUT/"training_manifest.json"
    assert lock["manifest"] == digest(manifest)
    assert json.loads(manifest.read_text(encoding="utf-8"))["inputs"] == hashes()
    rule = Rule(**lock["rule"])
    assert lock["train_end"] == TRAIN_END and tuple(lock["phases"]) == rule.phases and lock["cases"] == list(CASES)
    return lock, rule


def collect_validation():
    read_lock()
    archive = OUT/"raw_validation"
    archive.mkdir(exist_ok=True)
    bulletin_types = ",".join(f"reits0{i},fund0{i}" for i in range(1, 7))
    with ThreadPoolExecutor(max_workers=4) as pool:
        calls = [pool.submit(dated_notices, code, *VALIDATION, archive=archive, bulletin_types=bulletin_types)
                 for code in CODES]
    rows = [(code, e["SSEDATE"], e["TITLE"], e["URL"]) for code, call in zip(CODES, calls) for e in call.result()]
    pd.DataFrame(rows, columns=["code", "published", "title", "link"]).sort_values(
        ["published", "code", "link"]).to_csv(TEST_NOTICES, index=False)


def validate():
    lock, rule = read_lock()
    old, a, _ = inputs("train")
    new, b, _ = inputs("validation")
    assert new.index[-1] == pd.Timestamp(VALIDATION[1]) and list(new["close"]) == lock["codes"]
    bars, actions = pd.concat([old, new]), {k: a[k]+b[k] for k in a}
    dates = new.index
    panel = pd.concat([basis_panel("train"), basis_panel("validation")])
    notices = pd.concat([records(TRAIN_NOTICES, TRAIN_END), records(TEST_NOTICES, VALIDATION[1])])
    info = features(bars, actions, panel, notices)
    prior = prefix(bars, actions, panel, notices, info)
    rows, checks = [], {}
    for phase in rule.phases:
        plan = allocation(info, dates, rule, phase)
        pd.testing.assert_frame_equal(plan.iloc[:-TRIM], allocation(prior, dates[:-TRIM], rule, phase))
        plan.to_csv(OUT/f"phase{phase}_targets.csv")
        for case in CASES:
            ledger, *market = replay(bars, actions, plan, case)
            rows.append(dict(phase=phase, case=case, **summarize(ledger)))
            checks[f"{phase}:{case}"] = verify(ledger, market, plan, case)
            for key, frame in ledger.items():
                frame.to_csv(OUT/f"phase{phase}_{case}_{key}.csv")
    results = pd.DataFrame(rows)
    main = results.loc[results.phase.eq(0) & results.case.eq("base")].iloc[0]
    archives = (ARCHIVE/"validation_bars.csv", ARCHIVE/"validation_extra_events.json", MARKET/"validation_bars.csv",
                MARKET/"validation_corporate_candidates.json", MARKET/"validation_new_splits.json",
                MARKET/"validation_official_dividends.json", ROOT/"validation_events_candidates.json",
                ROOT/"validation_verified_new_splits.json", BASIS/"validation_basis.csv", TEST_NOTICES,
                *sorted((OUT/"raw_validation").glob("*.json")))
    gate = dict(reaches_60=bool(main.net_return >= .60),
                stable=bool(results.net_return.min() >= 0 and results.max_drawdown.min() >= -.15),
                validation_sha256={f.relative_to(ROOT).as_posix(): digest(f) for f in archives})
    results.to_csv(OUT/"validation_2026.csv", index=False)
    (OUT/"validation_gate.json").write_text(json.dumps(gate, indent=2), encoding="utf-8")
    (OUT/"audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(results.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "collect-validation", "validate"))
    {"train": train, "collect-validation": collect_validation, "validate": validate}[parser.parse_args().stage]()
