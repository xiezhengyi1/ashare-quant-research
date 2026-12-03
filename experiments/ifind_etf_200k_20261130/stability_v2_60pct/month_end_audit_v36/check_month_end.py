"""Count fixed last-session-of-month v33 nominal buy-weight events."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ifind_etf_200k_20261130.stability import FOLDS, TRAIN_END, digest
from experiments.ifind_etf_200k_20261130.stability_new_listings_v12 import Rule, inputs, schedule
from experiments.ifind_etf_200k_20261130.stability_order_staging_v33 import BASELINE, features, hashes, stage


OUT = Path(__file__).resolve().parent
RULE = Rule(BASELINE, 20, 2, .22)


def main():
    bars, actions, _ = inputs("train")
    assert bars.index[-1] == pd.Timestamp(TRAIN_END)
    score, corr, vol, impulse = features(bars, actions)
    rows, calendars = [], {}
    for fold, span in FOLDS.items():
        dates = bars.loc[slice(*span)].index
        ends = dates.to_series().groupby(dates.to_period("M")).max()
        for day in ends:
            location = bars.index.get_loc(day)
            if location+1 < len(bars):
                assert bars.index[location+1].month != day.month
        calendars[fold] = ends.dt.strftime("%Y-%m-%d").tolist()
        for phase in RULE.phases:
            raw = schedule(score, corr, vol, dates, RULE, phase)
            staged, _ = stage(raw, impulse, "split")
            previous = np.zeros(len(raw.columns))
            for i in np.flatnonzero(raw.notna().any(axis=1).to_numpy()):
                requested = raw.iloc[i].to_numpy()
                delta = requested-previous
                if dates[i] in ends.values:
                    buyers = np.flatnonzero(delta > 1e-12)
                    if len(buyers):
                        np.testing.assert_allclose(staged.iloc[i], .5*(previous+requested))
                        if i+1 < len(dates):
                            np.testing.assert_allclose(staged.iloc[i+1], requested)
                    for j in buyers:
                        rows.append(dict(fold=fold, phase=phase, date=dates[i], code=raw.columns[j],
                                         old_weight=previous[j], new_weight=requested[j], delta_weight=delta[j],
                                         t_plus_3=dates[i+3] if i+3 < len(dates) else pd.NaT))
                previous = requested
    events = pd.DataFrame(rows)
    events.to_csv(OUT/"training_month_end_nominal_buys.csv", index=False)
    summary = {}
    for label, local in (("wide", events), ("within_fold_t_plus_3", events[events.t_plus_3.notna()])):
        distinct = local.drop_duplicates(["date", "code"])
        per_fold = {fold: int(distinct.fold.eq(fold).sum()) for fold in FOLDS}
        summary[label] = dict(raw_phase_events=len(local), distinct_date_code=len(distinct),
                              per_fold=per_fold, distinct_etfs=distinct.code.nunique(),
                              event_dates=distinct.date.nunique(),
                              meets_gate=(len(distinct) >= 30 and min(per_fold.values()) >= 8
                                          and distinct.code.nunique() >= 10))
    source = hashes()
    source[Path(__file__).resolve().relative_to(Path(__file__).resolve().parents[4]).as_posix()] = digest(Path(__file__))
    result = dict(rule=dict(signal=BASELINE, period=20, slots=2, risk_budget=.22,
                            phases=RULE.phases, staging="split"),
                  window="last exchange session of each calendar month", summary=summary,
                  month_ends=calendars, inputs=source,
                  event_file_sha256=digest(OUT/"training_month_end_nominal_buys.csv"))
    (OUT/"training_month_end_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    print("month_ends", json.dumps(calendars), flush=True)


if __name__ == "__main__":
    main()
