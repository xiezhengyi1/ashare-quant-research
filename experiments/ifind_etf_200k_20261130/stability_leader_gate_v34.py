"""Training-only comparison of fixed, chronology-aware replacement rules."""

import io
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .stability import CASES, FOLDS, TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE, Rule, inputs, replay, schedule
from .stability_order_staging_v33 import BASELINE, OUT as V33, features, hashes, prefix, stage
from .stability_trend_distribution_v30 import summarize, verify


OUT = ARCHIVE.parent / "leader_gate_v34"
RULE = Rule(BASELINE, 20, 2, .22)
TRIM = 27
ARMS = ("A", "B", "C", "D", "C_L2_003", "C_L3_005")


def guarded_schedule(score, selection_score, corr, sigma, dates, phase, lookback, margin):
    offsets = (phase, phase + RULE.period // 2)
    picks = [[], []]
    output = np.full((len(dates), len(score.columns)), np.nan)
    scheduled = sorted(j for offset in offsets for j in range(offset, len(dates), RULE.period))
    for i in scheduled:
        at = score.index.get_loc(dates[i])
        slot = int(i % RULE.period == offsets[1])
        other, held = picks[1-slot], picks[slot]
        pool = selection_score.iloc[at].dropna().sort_values(ascending=False, kind="stable")
        selected = []
        for j in score.columns.get_indexer(pool.index):
            if j in other or (other+selected and not (corr[at, j, other+selected] < .82).all()):
                continue
            selected.append(j)
            if len(selected) == RULE.slots:
                break
        added = [j for j in selected if j not in held]
        removed = [j for j in held if j not in selected]
        today = score.iloc[at]
        added = list(today.iloc[added].sort_values(ascending=False, kind="stable").index)
        removed = list(today.iloc[removed].sort_values(ascending=True, kind="stable", na_position="first").index)
        for new_code, old_code in zip(added, removed):
            j = score.columns.get_loc(new_code)
            h = score.columns.get_loc(old_code)
            gap = score.iloc[max(0, at-lookback+1):at+1, j] - score.iloc[max(0, at-lookback+1):at+1, h]
            proven = len(gap) == lookback and gap.ge(margin).all()
            existing = other + [k for k in selected if k != j]
            if (not proven and pd.notna(today.iloc[h]) and h not in existing
                    and (corr[at, h, existing] < .82).all()):
                selected[selected.index(j)] = h
        picks[slot] = selected
        active = other + selected
        output[i] = 0.
        if active:
            vol = sigma.iloc[at, active].to_numpy()
            covariance = .8*corr[at][np.ix_(active, active)] + .2*np.eye(len(active))
            expected = np.sqrt(vol @ covariance @ vol)/len(active)
            assert np.isfinite(expected) and expected > 0
            target = min(.95*len(active)/(2*RULE.slots), RULE.risk_budget/expected)
            output[i, active] = target/len(active)
    return pd.DataFrame(output, index=dates, columns=score.columns)


def phase_plans(info, dates, phase):
    score, corr, sigma, impulse = info
    robust = score.rolling(3, min_periods=3).min()
    original = schedule(score, corr, sigma, dates, RULE, phase)
    robust_plan = schedule(robust, corr, sigma, dates, RULE, phase)
    result = {"A": original, "B": robust_plan}
    for arm, selection, length, margin in (
            ("C", score, 3, .03), ("D", robust, 3, .03),
            ("C_L2_003", score, 2, .03), ("C_L3_005", score, 3, .05)):
        result[arm] = guarded_schedule(score, selection, corr, sigma, dates, phase, length, margin)
    return {arm: stage(raw, impulse, "split") for arm, raw in result.items()}


def evaluate(runs):
    keys = ["fold", "phase", "case"]
    reference = runs.loc[runs.arm.eq("A"), [*keys, "net_return", "max_drawdown"]]
    paired = runs.merge(reference, on=keys, validate="many_to_one", suffixes=("", "_A"))
    paired["net_edge"] = paired.net_return-paired.net_return_A
    paired["quality_edge"] = paired.net_edge+paired.max_drawdown-paired.max_drawdown_A
    folds = paired.groupby(["arm", "fold"]).agg(
        median_quality_edge=("quality_edge", "median"), median_return=("net_return", "median"))
    rank = paired.groupby("arm").agg(
        worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda s: s.quantile(.25)),
        quality_edge=("quality_edge", "median"))
    rank["positive_quality_folds"] = folds.median_quality_edge.gt(0).groupby(level="arm").sum()
    rank["h2_median_return"] = folds.xs("2025H2", level="fold").median_return
    rank["absolute_gate"] = (rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15)
                             & rank.median_return.ge(.05))
    rank["paired_gate"] = rank.quality_edge.gt(0) & rank.positive_quality_folds.ge(2)
    rank["worst_better_than_A"] = rank.worst_return.gt(rank.loc["A", "worst_return"])
    rank["h2_at_least_85pct_A"] = rank.h2_median_return.ge(.85*rank.loc["A", "h2_median_return"])
    rank["training_gate"] = ((rank.index == "C") & rank.absolute_gate & rank.paired_gate
                             & rank.worst_better_than_A & rank.h2_at_least_85pct_A)
    return paired, folds, rank


def check_A(runs):
    runs = pd.read_csv(io.StringIO(runs.to_csv(index=False)))
    prior = pd.read_csv(V33/"training_runs.csv")
    prior = prior.loc[prior.signal.eq("split") & prior.period.eq(20) & prior.slots.eq(2)
                      & prior.risk_budget.eq(.22)]
    keys = ["fold", "phase", "case"]
    fields = ["staged", "nav", "net_return", "max_drawdown", "exposure", "orders", "costs", "turnover"]
    result = runs.loc[runs.arm.eq("A"), [*keys, *fields]].merge(
        prior[[*keys, *fields]], on=keys, validate="one_to_one", suffixes=("", "_v33"))
    assert len(result) == len(prior) == 36
    for field in fields:
        pd.testing.assert_series_equal(result[field], result[field+"_v33"], check_names=False)


def train():
    OUT.mkdir(parents=True, exist_ok=True)
    prior_manifest = json.loads((V33/"training_manifest.json").read_text(encoding="utf-8"))
    assert prior_manifest["inputs"] == hashes()
    assert prior_manifest["outputs"]["training_runs.csv"] == digest(V33/"training_runs.csv")
    root = Path(__file__).resolve().parents[2]
    source = dict(prior_manifest["inputs"])
    for file in (Path(__file__).resolve(), V33/"training_manifest.json"):
        source[file.relative_to(root).as_posix()] = digest(file)
    bars, actions, _ = inputs("train")
    assert bars.index[-1] == pd.Timestamp(TRAIN_END)
    info = features(bars, actions)
    past = prefix(bars, actions, info)
    rows, checks, targets, traces = [], {}, [], []
    daily, positions, trades, dividends = [], [], [], []
    for fold, span in FOLDS.items():
        dates = bars.loc[slice(*span)].index
        for phase in RULE.phases:
            batch = phase_plans(info, dates, phase)
            if fold == "2025H2":
                shorter = phase_plans(past, dates[:-TRIM], phase)
                for arm in ARMS:
                    pd.testing.assert_frame_equal(batch[arm][0].iloc[:-TRIM], shorter[arm][0])
            for arm, (plan, trace) in batch.items():
                setup = dict(arm=arm, fold=fold, phase=phase)
                assert plan.sum(axis=1).le(.95+1e-12).all()
                frame = plan.rename_axis(index="date", columns="code").stack().rename("weight").reset_index()
                targets.append(frame.assign(**setup))
                traces.extend(dict(**setup, **item) for item in trace)
                for case in CASES:
                    ledger, *market = replay(bars, actions, plan, case)
                    metadata = dict(**setup, case=case)
                    rows.append(dict(**metadata, staged=len(trace), **summarize(ledger)))
                    checks[f"{arm}:{fold}:{phase}:{case}"] = verify(ledger, market, plan, case)
                    daily.append(ledger["daily"].reset_index().assign(**metadata))
                    position = ledger["positions"].rename_axis(index="date", columns="code").stack().rename("shares").reset_index()
                    positions.append(position.loc[position.shares.ne(0)].assign(**metadata))
                    trades.append(ledger["trades"].assign(**metadata))
                    if not ledger["dividends"].empty:
                        dividends.append(ledger["dividends"].assign(**metadata))
        print(f"completed {fold}", flush=True)
    runs = pd.DataFrame(rows)
    assert len(runs) == len(ARMS)*len(FOLDS)*len(RULE.phases)*len(CASES) == 216
    check_A(runs)
    paired, folds, rank = evaluate(runs)
    paired.to_csv(OUT/"training_runs.csv", index=False)
    folds.to_csv(OUT/"training_by_fold.csv")
    rank.to_csv(OUT/"training_ranking.csv")
    pd.concat(targets, ignore_index=True).to_csv(OUT/"training_targets.csv", index=False)
    pd.DataFrame(traces).to_csv(OUT/"training_staging.csv", index=False)
    for name, records in (("daily", daily), ("positions", positions), ("trades", trades), ("dividends", dividends)):
        pd.concat(records, ignore_index=True).to_csv(OUT/f"training_ledger_{name}.csv", index=False)
    (OUT/"training_audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    manifest = dict(inputs=source, rules=len(rank), replays=len(runs), passed=int(rank.training_gate.sum()),
                    outputs={f.name: digest(f) for f in sorted(OUT.glob("training_*"))
                             if f.name != "training_manifest.json"})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if rank.loc["C", "training_gate"]:
        with (OUT/"lock.json").open("x", encoding="utf-8") as handle:
            json.dump(dict(arm="C", base_rule=asdict(RULE), split=True, lookback=3, margin=.03,
                           phases=RULE.phases, cases=list(CASES), train_end=TRAIN_END,
                           manifest=digest(OUT/"training_manifest.json")), handle, indent=2)
    print(rank.to_string(), flush=True)


if __name__ == "__main__":
    train()
