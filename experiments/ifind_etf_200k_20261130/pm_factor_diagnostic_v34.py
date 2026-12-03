"""Training-only, paired prediction diagnostic for persistent score confirmation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stability import CASES, FOLDS, TRAIN_END, digest
from .stability_interactions_v26 import holding_returns
from .stability_new_listings_v12 import OUT as ARCHIVE
from .stability_new_listings_v12 import Rule, inputs, model, replay, schedule, sources
from .stability_order_staging_v33 import stage


OUT = ARCHIVE.parent / "pm_factor_diagnostic_v34"
BASELINE = "persistent_extension"
RULE = Rule(BASELINE, 20, 2, .22)
HORIZON = 10
THRESHOLD = .03
NOTIONAL = 47_500.
TRIM = 27
TESTS = (("base", 1), ("higher_cost", 1), ("higher_cost_late_open", 2))


def reconstruct(scores, corr, sigma, dates, phase):
    """Reconstruct the two sleeve selections and their original target weights."""
    offsets = (phase, phase + RULE.period // 2)
    picks = [[], []]
    output = np.full((len(dates), len(scores.columns)), np.nan)
    events = []
    for i in sorted(j for offset in offsets for j in range(offset, len(dates), RULE.period)):
        at = scores.index.get_loc(dates[i])
        slot = int(i % RULE.period == offsets[1])
        other, old = picks[1-slot], picks[slot]
        pool = scores.iloc[at].dropna().sort_values(ascending=False, kind="stable")
        chosen = []
        for j in scores.columns.get_indexer(pool.index):
            if j in other or (other + chosen and not (corr[at, j, other + chosen] < .82).all()):
                continue
            chosen.append(j)
            if len(chosen) == RULE.slots:
                break
        picks[slot] = chosen
        active = other + chosen
        output[i] = 0.
        if active:
            vol = sigma.iloc[at, active].to_numpy()
            covariance = .8 * corr[at][np.ix_(active, active)] + .2 * np.eye(len(active))
            expected = np.sqrt(vol @ covariance @ vol) / len(active)
            target = min(.95 * len(active) / (2 * RULE.slots), RULE.risk_budget / expected)
            output[i, active] = target / len(active)
        entered = [j for j in chosen if j not in old]
        exited = [j for j in old if j not in chosen]
        entered = scores.iloc[at, entered].sort_values(ascending=False, kind="stable").index.tolist()
        exited = scores.iloc[at, exited].sort_values(ascending=True, kind="stable", na_position="first").index.tolist()
        events.append(dict(date=dates[i], phase=phase, sleeve=slot,
                           old=[scores.columns[j] for j in old],
                           chosen=[scores.columns[j] for j in chosen],
                           entered=entered, exited=exited))
    return pd.DataFrame(output, index=dates, columns=scores.columns), events


def fold_prices(bars, actions, dates):
    """Calculate labels from a single fold, including only its corporate actions."""
    first, last = dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")
    local = {
        "splits": [e for e in actions["splits"] if first <= e["date"] <= last],
        "dividends": [e for e in actions["dividends"] if first < e["ex_date"] <= last],
    }
    frame = bars.loc[dates]
    gross, _ = holding_returns(frame, local, HORIZON)
    multiplier = frame["open"].fillna(0) * 0 + 1
    for event in local["splits"]:
        multiplier.at[pd.Timestamp(event["date"]), event["code"]] = event["ratio"]
    return gross, multiplier.cumprod()


def net_leg(frame, gross, multiplier, day, code, lag, case):
    i = frame.index.get_loc(day)
    entry, exit_ = i + lag, i + lag + HORIZON
    if exit_ >= len(frame):
        return {"status": "crosses_fold"}
    if pd.isna(gross.iloc[i + lag - 1][code]):
        return {"status": "missing_open"}
    start_price = frame["open"].iloc[entry][code]
    end_price = frame["open"].iloc[exit_][code]
    sale = NOTIONAL * end_price * multiplier.iloc[exit_][code] / (start_price * multiplier.iloc[entry][code])
    cost = CASES[case][0]
    buy_fee = max(cost.min_cost, NOTIONAL * cost.buy_cost) + NOTIONAL * cost.slippage_bps / 10000
    sell_fee = max(cost.min_cost, sale * cost.sell_cost) + sale * cost.slippage_bps / 10000
    gain = gross.iloc[i + lag - 1][code]
    return dict(status="ok", entry_date=frame.index[entry].strftime("%Y-%m-%d"),
                exit_date=frame.index[exit_].strftime("%Y-%m-%d"),
                entry_open=float(start_price), exit_open=float(end_price),
                split_multiple=float(multiplier.iloc[exit_][code] / multiplier.iloc[entry][code]),
                gross_return=float(gain), buy_fee=float(buy_fee), sell_fee=float(sell_fee),
                net_return=float(gain - (buy_fee + sell_fee) / NOTIONAL))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bars, actions, _ = inputs("train")
    score_sets, corr, sigma = model(bars, actions)
    scores = score_sets[BASELINE]
    cutoff = bars.index[-TRIM-1].strftime("%Y-%m-%d")
    known = {"splits": [e for e in actions["splits"] if e["date"] <= cutoff],
             "dividends": [e for e in actions["dividends"] if e["ex_date"] <= cutoff]}
    earlier = model(bars.iloc[:-TRIM], known)
    pd.testing.assert_frame_equal(scores.iloc[:-TRIM], earlier[0][BASELINE], check_exact=True)
    np.testing.assert_array_equal(corr[:-TRIM], earlier[1])
    pd.testing.assert_frame_equal(sigma.iloc[:-TRIM], earlier[2], check_exact=True)

    events, pairs, outcomes = [], [], []
    execution_audit = None
    zeros = pd.DataFrame(0., index=scores.index, columns=scores.columns)
    for fold, span in FOLDS.items():
        dates = bars.loc[slice(*span)].index
        frame = bars.loc[dates]
        gross, multiplier = fold_prices(bars, actions, dates)
        for phase in RULE.phases:
            reference = schedule(scores, corr, sigma, dates, RULE, phase)
            reconstructed, batches = reconstruct(scores, corr, sigma, dates, phase)
            pd.testing.assert_frame_equal(reference, reconstructed, check_exact=True)
            staged, _ = stage(reference, zeros, "split")
            rebuilt, _ = stage(reconstructed, zeros, "split")
            pd.testing.assert_frame_equal(staged, rebuilt, check_exact=True)
            if fold == "2024H2" and phase == 0:
                book, *_ = replay(bars, actions, staged, "base")
                trades = book["trades"]
                expected_fee = 5 + trades.shares.abs() * trades.price * .0005
                np.testing.assert_allclose(trades.fee, expected_fee, rtol=0, atol=1e-10)
                first_signal = reference.dropna(how="all").index[0]
                first_trade = trades.date.iloc[0]
                assert first_trade == dates[dates.get_loc(first_signal) + 1].strftime("%Y-%m-%d")
                execution_audit = dict(fold=fold, phase=phase, case="base", trades=len(trades),
                                       max_absolute_fee_error=float((trades.fee - expected_fee).abs().max()),
                                       first_signal=str(first_signal.date()), first_trade=first_trade,
                                       first_trade_record=trades.iloc[0].to_dict())
            if fold == "2025H2":
                prior_dates = dates[dates <= cutoff]
                prior = schedule(earlier[0][BASELINE], earlier[1], earlier[2], prior_dates, RULE, phase)
                pd.testing.assert_frame_equal(reference.loc[prior_dates], prior, check_exact=True)
                prior_stage, _ = stage(prior, zeros, "split")
                pd.testing.assert_frame_equal(staged.loc[prior_dates], prior_stage, check_exact=True)
            for batch in batches:
                day, new, old = batch["date"], batch["entered"], batch["exited"]
                signal_date = day.strftime("%Y-%m-%d")
                index = dates.get_loc(day)
                events.append(dict(fold=fold, date=signal_date, phase=phase, sleeve=batch["sleeve"],
                                   first_execution_date=str(dates[index+1].date()) if index+1 < len(dates) else None,
                                   second_execution_date=str(dates[index+2].date()) if index+2 < len(dates) else None,
                                   requested_target_gross=reference.loc[day].sum(),
                                   previous="|".join(batch["old"]), chosen="|".join(batch["chosen"]),
                                   entered="|".join(new), exited="|".join(old),
                                   paired=min(len(new), len(old)), unmatched_new=max(len(new)-len(old), 0),
                                   unmatched_old=max(len(old)-len(new), 0)))
                at = scores.index.get_loc(day)
                for sequence, (j, h) in enumerate(zip(new, old), 1):
                    history = scores.iloc[at-2:at+1][[j, h]]
                    eligible_old = pd.notna(scores.at[day, h])
                    complete = len(history) == 3 and history.notna().all().all()
                    diff = (history[j] - history[h]) if complete else pd.Series(dtype=float)
                    c = float(diff.min()) if complete else np.nan
                    row = dict(fold=fold, signal_date=signal_date, phase=phase, sleeve=batch["sleeve"],
                               sequence=sequence, new_code=j, old_code=h, old_eligible=eligible_old,
                               score_date_t=signal_date,
                               score_date_t1=history.index[-2].strftime("%Y-%m-%d"),
                               score_date_t2=history.index[-3].strftime("%Y-%m-%d"),
                               new_score_t=float(history[j].iloc[-1]), old_score_t=history[h].iloc[-1],
                               new_score_t1=history[j].iloc[-2], old_score_t1=history[h].iloc[-2],
                               new_score_t2=history[j].iloc[-3], old_score_t2=history[h].iloc[-3],
                               min_score_gap=c, complete_3day=complete,
                               classification=("confirmed" if c >= THRESHOLD else "unconfirmed") if complete else "excluded",
                               exclusion=("old_ineligible" if not eligible_old else "incomplete_3day" if not complete else ""))
                    pair_id = f"{fold}:{phase}:{signal_date}:{batch['sleeve']}:{sequence}:{j}:{h}"
                    row["pair_id"] = pair_id
                    pairs.append(row)
                    if row["exclusion"]:
                        continue
                    for case, lag in TESTS:
                        newcomer = net_leg(frame, gross, multiplier, day, j, lag, case)
                        incumbent = net_leg(frame, gross, multiplier, day, h, lag, case)
                        result = dict(pair_id=pair_id, fold=fold, signal_date=signal_date, phase=phase,
                                      new_code=j, old_code=h, classification=row["classification"],
                                      case=case, lag=lag,
                                      status="ok" if newcomer["status"] == incumbent["status"] == "ok"
                                             else newcomer["status"] if newcomer["status"] != "ok"
                                             else incumbent["status"])
                        for prefix, leg in (("new", newcomer), ("old", incumbent)):
                            result.update({f"{prefix}_{k}": v for k, v in leg.items()})
                        if result["status"] == "ok":
                            result["net_new_minus_old"] = newcomer["net_return"] - incumbent["net_return"]
                            result["gross_new_minus_old"] = newcomer["gross_return"] - incumbent["gross_return"]
                        outcomes.append(result)

    event_data, pair_data, data = map(pd.DataFrame, (events, pairs, outcomes))
    good = data.loc[data.status.eq("ok")]
    daily = good.groupby(["fold", "signal_date", "case", "classification"], as_index=False).agg(
        pairs=("pair_id", "size"), daily_median_net_difference=("net_new_minus_old", "median"),
        daily_median_gross_difference=("gross_new_minus_old", "median"),
        daily_positive_share=("net_new_minus_old", lambda x: x.gt(0).mean()))
    summary = daily.groupby(["fold", "case", "classification"], as_index=False).agg(
        days=("signal_date", "size"), pairs=("pairs", "sum"),
        median_daily_net_difference=("daily_median_net_difference", "median"),
        positive_day_share=("daily_median_net_difference", lambda x: x.gt(0).mean()))
    same_day = daily.pivot(index=["fold", "signal_date", "case"], columns="classification",
                           values="daily_median_net_difference").dropna().reset_index()
    same_day["confirmed_minus_unconfirmed"] = same_day.confirmed - same_day.unconfirmed
    same_day_summary = same_day.groupby(["fold", "case"], as_index=False).agg(
        days=("signal_date", "size"),
        median_confirmed_minus_unconfirmed=("confirmed_minus_unconfirmed", "median"),
        positive_day_share=("confirmed_minus_unconfirmed", lambda x: x.gt(0).mean()))
    coverage = []
    for fold in FOLDS:
        e, p, d = (x.loc[x.fold.eq(fold)] for x in (event_data, pair_data, data))
        row = dict(fold=fold, refreshes=len(e), refreshes_with_replacement=int(e.paired.gt(0).sum()),
                   entrants=int(e.entered.str.split("|").map(lambda x: sum(bool(v) for v in x)).sum()),
                   exits=int(e.exited.str.split("|").map(lambda x: sum(bool(v) for v in x)).sum()),
                   matched_pairs=len(p), unmatched_new=int(e.unmatched_new.sum()), unmatched_old=int(e.unmatched_old.sum()),
                   old_ineligible=int(p.exclusion.eq("old_ineligible").sum()),
                   incomplete_3day=int(p.exclusion.eq("incomplete_3day").sum()),
                   confirmed=int(p.classification.eq("confirmed").sum()),
                   unconfirmed=int(p.classification.eq("unconfirmed").sum()))
        for case, _ in TESTS:
            sub = d.loc[d.case.eq(case)]
            row[f"{case}_labeled"] = int(sub.status.eq("ok").sum())
            row[f"{case}_crosses_fold"] = int(sub.status.eq("crosses_fold").sum())
            row[f"{case}_missing_open"] = int(sub.status.eq("missing_open").sum())
        coverage.append(row)

    for name, table in (("refreshes.csv", event_data), ("pairs.csv", pair_data),
                        ("hypothetical_legs.csv", data), ("daily_diagnostic.csv", daily),
                        ("by_fold.csv", summary), ("coverage.csv", pd.DataFrame(coverage)),
                        ("same_day_spread.csv", same_day), ("same_day_by_fold.csv", same_day_summary)):
        table.to_csv(OUT/name, index=False)
    manifest = dict(train_dates=[str(bars.index[0].date()), str(bars.index[-1].date())],
                    train_end=TRAIN_END, assets=len(scores.columns), folds=FOLDS, phases=list(RULE.phases),
                    reference=dict(signal=BASELINE, period=20, slots=2, risk_budget=.22, staging="split"),
                    factor="min(S_new-S_old for t,t-1,t-2) >= 0.03", horizon=HORIZON,
                    assumed_notional=NOTIONAL, corp_actions={k: len(v) for k, v in actions.items()},
                    prefix_check=dict(cutoff=cutoff, removed_sessions=TRIM, scores=True,
                                      correlation=True, sigma=True, raw_plan=True, split_plan=True),
                    execution_fee_audit=execution_audit,
                    input_sha256=sources(), code_sha256=digest(Path(__file__).resolve()),
                    diagnostic_dependency_sha256={name: digest(Path(__file__).with_name(name)) for name in
                                                  ("stability_interactions_v26.py", "stability_order_staging_v33.py")},
                    output_sha256={p.name:digest(p) for p in sorted(OUT.glob("*.csv"))},
                    caveats=["Predictive labels use equal-notional hypothetical separate legs, not split execution or actual trades.",
                             "Each sleeve refresh pairs entrants in descending current score with exits in ascending score; ineligible exits sort first and are excluded.",
                             "The static historical ETF pool was selected from the training archive and is not a complete point-in-time market universe.",
                             "Costs exclude lot rounding and fills, limits, cash constraints and overlapping-position interactions."])
    (OUT/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(coverage).to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
