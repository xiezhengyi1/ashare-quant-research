"""Training-only ledger comparison of fixed relative win-rate scores."""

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


OUT = ARCHIVE.parent / "relative_win_rate_v35"
RULE = Rule(BASELINE, 20, 2, .22)
TRIM = 27
ARMS = ("baseline", "relative", "absolute", "sign_only", "relative21", "relative63")


def evaluate(runs):
    keys = ["fold", "phase", "case"]
    fields = ["net_return", "max_drawdown"]
    reference = runs.loc[runs.arm.eq("baseline"), [*keys, *fields]]
    paired = runs.merge(reference, on=keys, validate="many_to_one", suffixes=("", "_baseline"))
    paired["net_edge"] = paired.net_return-paired.net_return_baseline
    paired["quality_edge"] = paired.net_edge+paired.max_drawdown-paired.max_drawdown_baseline
    absolute = paired.loc[paired.arm.eq("absolute"), [*keys, "quality_edge"]]
    paired = paired.merge(absolute, on=keys, validate="many_to_one", suffixes=("", "_absolute"))
    paired["quality_vs_absolute"] = paired.quality_edge-paired.quality_edge_absolute
    folds = paired.groupby(["arm", "fold"]).agg(
        median_quality_edge=("quality_edge", "median"), median_return=("net_return", "median"))
    rank = paired.groupby("arm").agg(
        worst_return=("net_return", "min"), worst_drawdown=("max_drawdown", "min"),
        median_return=("net_return", "median"), q25_return=("net_return", lambda s: s.quantile(.25)),
        quality_edge=("quality_edge", "median"),
        quality_vs_absolute=("quality_vs_absolute", "median"))
    rank["positive_quality_folds"] = folds.median_quality_edge.gt(0).groupby(level="arm").sum()
    rank["h2_median_return"] = folds.xs("2025H2", level="fold").median_return
    for case in ("higher_cost", "higher_cost_late_open"):
        rank[f"{case}_net_edge_q25"] = paired.loc[paired.case.eq(case)].groupby("arm").net_edge.quantile(.25)
    rank["absolute_gate"] = (rank.worst_return.ge(-.05) & rank.worst_drawdown.ge(-.15)
                             & rank.median_return.ge(.05))
    rank["paired_gate"] = rank.quality_edge.gt(0) & rank.positive_quality_folds.ge(2)
    rank["worst_at_least_baseline"] = rank.worst_return.ge(rank.loc["baseline", "worst_return"])
    rank["q25_better_than_baseline"] = rank.q25_return.gt(rank.loc["baseline", "q25_return"])
    rank["h2_at_least_85pct_baseline"] = rank.h2_median_return.ge(.85*rank.loc["baseline", "h2_median_return"])
    rank["beats_absolute"] = (rank.quality_vs_absolute.gt(0)
                              | rank.positive_quality_folds.gt(rank.loc["absolute", "positive_quality_folds"]))
    rank["high_cost_gate"] = (rank.higher_cost_net_edge_q25.ge(0)
                              & rank.higher_cost_late_open_net_edge_q25.ge(0))
    rank["training_gate"] = ((rank.index == "relative") & rank.absolute_gate & rank.paired_gate
                             & rank.worst_at_least_baseline & rank.q25_better_than_baseline
                             & rank.h2_at_least_85pct_baseline & rank.beats_absolute & rank.high_cost_gate)
    return paired, folds, rank


def check_baseline(runs):
    runs = pd.read_csv(io.StringIO(runs.to_csv(index=False)))
    prior = pd.read_csv(V33/"training_runs.csv")
    prior = prior.loc[prior.signal.eq("split") & prior.period.eq(20) & prior.slots.eq(2)
                      & prior.risk_budget.eq(.22)]
    keys = ["fold", "phase", "case"]
    fields = ["staged", "nav", "net_return", "max_drawdown", "exposure", "orders", "costs", "turnover"]
    result = runs.loc[runs.arm.eq("baseline"), [*keys, *fields]].merge(
        prior[[*keys, *fields]], on=keys, validate="one_to_one", suffixes=("", "_v33"))
    assert len(result) == len(prior) == 36
    for field in fields:
        pd.testing.assert_series_equal(result[field], result[field+"_v33"], check_names=False)


def train():
    from .stability_relative_win_rate_v35 import win_rate_scores

    OUT.mkdir(parents=True, exist_ok=True)
    prior_manifest = json.loads((V33/"training_manifest.json").read_text(encoding="utf-8"))
    assert prior_manifest["inputs"] == hashes()
    assert prior_manifest["outputs"]["training_runs.csv"] == digest(V33/"training_runs.csv")
    root = Path(__file__).resolve().parents[2]
    source = dict(prior_manifest["inputs"])
    for file in (Path(__file__).resolve(), Path(__file__).with_name("stability_relative_win_rate_v35.py"),
                 V33/"training_manifest.json"):
        source[file.relative_to(root).as_posix()] = digest(file)
    bars, actions, _ = inputs("train")
    assert bars.index[-1] == pd.Timestamp(TRAIN_END)
    info = features(bars, actions)
    past = prefix(bars, actions, info)
    scores = win_rate_scores(bars, actions, info[0])
    assert tuple(scores) == ARMS
    pd.testing.assert_frame_equal(scores["baseline"], info[0])
    for score in scores.values():
        assert score.index.equals(info[0].index) and score.columns.equals(info[0].columns)
        assert not (score.notna() & info[0].isna()).any().any()
    cutoff = bars.index[-TRIM-1].strftime("%Y-%m-%d")
    known = {"splits": [e for e in actions["splits"] if e["date"] <= cutoff],
             "dividends": [e for e in actions["dividends"] if e["ex_date"] <= cutoff]}
    past_scores = win_rate_scores(bars.iloc[:-TRIM], known, past[0])
    for arm in ARMS:
        pd.testing.assert_frame_equal(scores[arm].iloc[:-TRIM], past_scores[arm])
    rows, checks, plan_events, targets, traces = [], {}, [], [], []
    daily, positions, trades, dividends = [], [], [], []
    for fold, span in FOLDS.items():
        dates = bars.loc[slice(*span)].index
        for phase in RULE.phases:
            for arm in ARMS:
                setup = dict(arm=arm, fold=fold, phase=phase)
                raw = schedule(scores[arm], info[1], info[2], dates, RULE, phase)
                plan, trace = stage(raw, info[3], "split")
                if fold == "2025H2":
                    older = schedule(past_scores[arm], past[1], past[2], dates[:-TRIM], RULE, phase)
                    pd.testing.assert_frame_equal(plan.iloc[:-TRIM], stage(older, past[3], "split")[0])
                assert plan.sum(axis=1).le(.95+1e-12).all()
                event_dates = plan.index[plan.notna().any(axis=1)]
                plan_events.extend(dict(**setup, date=date) for date in event_dates)
                positive = plan.where(plan.gt(0)).rename_axis(index="date", columns="code")
                targets.append(positive.stack().dropna().rename("weight").reset_index().assign(**setup))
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
    check_baseline(runs)
    paired, folds, rank = evaluate(runs)
    paired.to_csv(OUT/"training_runs.csv", index=False)
    folds.to_csv(OUT/"training_by_fold.csv")
    rank.to_csv(OUT/"training_ranking.csv")
    pd.DataFrame(plan_events).to_csv(OUT/"training_plan_events.csv", index=False)
    pd.concat(targets, ignore_index=True).to_csv(OUT/"training_positive_targets.csv", index=False)
    pd.DataFrame(traces).to_csv(OUT/"training_staging.csv", index=False)
    for name, records in (("daily", daily), ("positions", positions), ("trades", trades), ("dividends", dividends)):
        pd.concat(records, ignore_index=True).to_csv(OUT/f"training_ledger_{name}.csv", index=False)
    (OUT/"training_audit.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    manifest = dict(inputs=source, rules=len(rank), replays=len(runs), passed=int(rank.training_gate.sum()),
                    plan_encoding="Plan events give complete target dates; omitted weights are zero on those dates.",
                    position_encoding="Omitted position rows represent zero shares.",
                    outputs={f.name: digest(f) for f in sorted(OUT.glob("training_*"))
                             if f.name != "training_manifest.json"})
    (OUT/"training_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if rank.loc["relative", "training_gate"]:
        with (OUT/"lock.json").open("x", encoding="utf-8") as handle:
            json.dump(dict(arm="relative", base_rule=asdict(RULE), split=True,
                           phases=RULE.phases, cases=list(CASES), train_end=TRAIN_END,
                           manifest=digest(OUT/"training_manifest.json")), handle, indent=2)
    print(rank.to_string(), flush=True)


if __name__ == "__main__":
    train()
