"""Training-only upper bound on month-end incremental ETF purchases."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .stability import FOLDS, TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE
from .stability_new_listings_v12 import Rule, inputs, model, schedule, sources
from .stability_order_staging_v33 import stage
from .stability_v3 import indicators


OUT = ARCHIVE.parent / "month_end_feasibility_v36"
RULE = Rule("persistent_extension", 20, 2, .22)
TRIM = 27


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bars, actions, _ = inputs("train")
    features, corr, sigma = model(bars, actions)
    price = features[RULE.signal]
    _, _, log_return, _ = indicators(bars, actions)
    month_ends = pd.Series(bars.index, index=bars.index.to_period("M")).groupby(level=0).max()
    is_month_end = bars.index.isin(month_ends.to_numpy())
    market_month_ends = bars.index[is_month_end]

    cutoff = bars.index[-TRIM-1].strftime("%Y-%m-%d")
    known = {"splits": [e for e in actions["splits"] if e["date"] <= cutoff],
             "dividends": [e for e in actions["dividends"] if e["ex_date"] <= cutoff]}
    early_features, early_corr, early_sigma = model(bars.iloc[:-TRIM], known)
    pd.testing.assert_frame_equal(price.iloc[:-TRIM], early_features[RULE.signal], check_exact=True)
    _, _, early_returns, _ = indicators(bars.iloc[:-TRIM], known)
    pd.testing.assert_frame_equal(log_return.iloc[:-TRIM], early_returns, check_exact=True)

    all_buys, refreshes, prefix_plan_checks = [], [], 0
    zeros = price * 0
    for fold, bounds in FOLDS.items():
        dates = bars.loc[slice(*bounds)].index
        for phase in RULE.phases:
            plan = schedule(price, corr, sigma, dates, RULE, phase)
            staged, trace = stage(plan, zeros, "split")
            stage_dates = {event["decision"] for event in trace}
            if fold == "2025H2":
                early_dates = dates[dates <= cutoff]
                early_plan = schedule(early_features[RULE.signal], early_corr, early_sigma, early_dates, RULE, phase)
                pd.testing.assert_frame_equal(plan.loc[early_dates], early_plan, check_exact=True)
                early_staged, _ = stage(early_plan, zeros, "split")
                pd.testing.assert_frame_equal(staged.loc[early_dates], early_staged, check_exact=True)
                prefix_plan_checks += 1
            before = pd.Series(0., index=price.columns)
            for day, target in plan.dropna(how="all").iterrows():
                delta = target - before
                month_end = day in market_month_ends
                if month_end:
                    position = bars.index.get_loc(day)
                    next_day = bars.index[position+1] if position+1 < len(bars) else pd.NaT
                    third_day = bars.index[position+3] if position+3 < len(bars) else pd.NaT
                    in_fold = pd.notna(next_day) and next_day in dates
                    third_in_fold = pd.notna(third_day) and third_day in dates
                    refreshes.append(dict(fold=fold, phase=phase, signal_date=str(day.date()),
                                          next_open_date=str(next_day.date()) if pd.notna(next_day) else None,
                                          next_open_in_fold=in_fold,
                                          third_open_date=str(third_day.date()) if pd.notna(third_day) else None,
                                          third_open_in_fold=third_in_fold, split_staged=day in stage_dates,
                                          gross_before=float(before.sum()), gross_target=float(target.sum()),
                                          positive_weight_changes=int(delta.gt(0).sum()),
                                          positive_returns=int((delta.gt(0) & log_return.loc[day].gt(0)).sum())))
                    for code in delta.index[delta.gt(0)]:
                        r = log_return.at[day, code]
                        all_buys.append(dict(fold=fold, phase=phase, signal_date=str(day.date()), code=code,
                                             next_open_date=str(next_day.date()) if pd.notna(next_day) else None,
                                             next_open_in_fold=in_fold,
                                             third_open_date=str(third_day.date()) if pd.notna(third_day) else None,
                                             third_open_in_fold=third_in_fold, split_staged=day in stage_dates,
                                             previous_target=float(before[code]), new_target=float(target[code]),
                                             positive_weight_delta=float(delta[code]),
                                             adjusted_log_return=float(r), return_positive=bool(r > 0)))
                before = target

    refreshes, buys = pd.DataFrame(refreshes), pd.DataFrame(all_buys)
    positive = buys.loc[buys.return_positive]
    within = positive.loc[positive.third_open_in_fold]
    by_fold = []
    for fold in FOLDS:
        month = refreshes.loc[refreshes.fold.eq(fold)]
        wide = buys.loc[buys.fold.eq(fold)]
        wide_next = wide.loc[wide.next_open_in_fold].drop_duplicates(["signal_date", "code"])
        wide_third = wide.loc[wide.third_open_in_fold].drop_duplicates(["signal_date", "code"])
        a = positive.loc[positive.fold.eq(fold)]
        eligible = within.loc[within.fold.eq(fold)]
        unique = eligible.drop_duplicates(["signal_date", "code"])
        by_fold.append(dict(fold=fold, month_end_refreshes=len(month),
                            eligible_month_end_refreshes=int(month.third_open_in_fold.sum()),
                            wide_all_phase_rows=len(wide),
                            wide_next_open_unique=len(wide_next), wide_third_open_unique=len(wide_third),
                            wide_next_open_codes=wide_next.code.nunique(), wide_third_open_codes=wide_third.code.nunique(),
                            positive_return_buys_all=int(len(a)),
                            positive_return_buys_crossing_fold=int((~a.third_open_in_fold).sum()),
                            eligible_phase_rows=len(eligible), unique_date_code=len(unique),
                            duplicate_phase_rows=len(eligible)-len(unique), unique_dates=unique.signal_date.nunique(),
                            unique_codes=unique.code.nunique(), passes_8_events=bool(len(unique)>=8)))
    summary = pd.DataFrame(by_fold)
    total = len(within.drop_duplicates(["signal_date", "code"]))
    wide_next_total = len(buys.loc[buys.next_open_in_fold].drop_duplicates(["signal_date", "code"]))
    wide_third_total = len(buys.loc[buys.third_open_in_fold].drop_duplicates(["signal_date", "code"]))
    unique_codes_total = int(within.code.nunique())
    feasible = bool(total >= 30 and summary.passes_8_events.all() and unique_codes_total >= 10)
    for name, table in (("month_ends.csv", pd.DataFrame({"date":market_month_ends})),
                        ("month_end_refreshes.csv", refreshes), ("month_end_nominal_buys.csv", buys),
                        ("upper_bound_eligible.csv", within), ("upper_bound_by_fold.csv", summary)):
        table.to_csv(OUT/name, index=False)
    manifest = dict(train_dates=[str(bars.index[0].date()), str(bars.index[-1].date())], train_end=TRAIN_END,
                    assets=len(price.columns), folds=FOLDS, phases=list(RULE.phases),
                    baseline=dict(signal=RULE.signal, period=RULE.period, slots=RULE.slots,
                                  risk_budget=RULE.risk_budget, staging="split"),
                    widest_bound="month-end signal, positive nominal target-weight change; no return, category or turnover filter",
                    wide_next_open_unique_total=wide_next_total, wide_third_open_unique_total=wide_third_total,
                    upper_bound="month-end signal, positive adjusted log return, positive nominal target-weight change, third open inside fold",
                    unique_date_code_total=total, required_total=30, required_per_fold=8,
                    unique_codes_total=unique_codes_total, required_codes_total=10, broad_upper_bound_pass=feasible,
                    prefix_check=dict(cutoff=cutoff, removed_sessions=TRIM, scores=True,
                                      adjusted_returns=True, raw_and_staged_plan_phases=prefix_plan_checks),
                    input_fields=list(bars.columns.levels[0]),
                    input_sha256=sources(), code_sha256=digest(Path(__file__).resolve()),
                    stage_sha256=digest(Path(__file__).with_name("stability_order_staging_v33.py")),
                    output_sha256={p.name:digest(p) for p in sorted(OUT.glob("*.csv"))},
                    limitations=["The upper bound ignores domestic-equity category, turnover condition, order fills, limits and lot sizes.",
                                 "Month ends are inferred from available training sessions; an official-calendar audit is needed if the upper bound passes.",
                                 "The replay panel contains close and volume but no actual daily turnover; close times volume is only a proxy."])
    (OUT/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(json.dumps({"widest_next_open":wide_next_total, "widest_third_open":wide_third_total,
                      "positive_return_third_open": total, "required": 30, "broad_upper_bound_pass": feasible}))


if __name__ == "__main__":
    main()
