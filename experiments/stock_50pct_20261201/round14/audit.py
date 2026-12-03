"""Check the selection decision, temporal split, and per-stock influence independently."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent


def main():
    lock = json.loads((ROOT/"train/lock.json").read_bytes())
    candidates = pd.read_csv(ROOT/"train/candidates.csv", dtype={"code":str}, parse_dates=["date","exit_date"])
    labels = candidates.loc[candidates.labeled].copy()
    assert labels.date.dt.year.eq(labels.exit_date.dt.year).all()
    before, after = labels[labels.year == 2024], labels[labels.year == 2025]
    assert before.exit_date.max() < after.date.min()
    params = lock["validation_model_fitted_on_2024"]
    matrix = before[lock["features"]].to_numpy()
    assert np.allclose(params["mean"], matrix.mean(axis=0))
    assert np.allclose(params["scale"], matrix.std(axis=0))
    matrix = (after[lock["features"]].to_numpy()-params["mean"])/params["scale"]
    score = 1/(1+np.exp(-(matrix@params["coefficients"]+params["intercept"])))
    assert np.allclose(score, after.score, rtol=0, atol=1e-12)
    buy = after.shares*after.fill*1.00051 + 5
    sell = after.shares*after.exit_fill*.99899 - 5
    assert np.allclose(sell/buy-1, after.net_return, rtol=0, atol=1e-12)
    picked = after[after.score >= .5]
    select = len(picked) >= 10 and len(picked) < len(after) and picked.net_return.mean() > after.net_return.mean()
    assert (lock["selected_gate"] == "logistic") == select
    groups = []
    for code in sorted(after.code.unique()):
        sample = after[after.code != code]
        chosen = sample[sample.score >= .5]
        groups.append(dict(omitted=code, total=len(sample), kept=len(chosen),
                           change=chosen.net_return.mean()-sample.net_return.mean()))
    pd.DataFrame(groups).to_csv(ROOT/"leave_one_stock_out.csv", index=False)
    # Descriptive ranking check prompted by the all-pass validation result.
    sys.path.insert(0, str(ROOT.parents[2]/"skills/ashare-backtest-review/scripts"))
    from event_uplift import diagnose
    calendar = pd.read_csv(ROOT.parent/"round13/train/daily_300308.csv", parse_dates=["date"]).date
    cut = float(before.score.median())
    events = after.rename(columns={"net_return":"net"})
    stats = events.assign(group=events.score.ge(cut)).groupby("group").net.agg(["count","mean"])
    block = diagnose(events, pd.DatetimeIndex(calendar[calendar.dt.year.eq(2025)]), threshold=cut)
    diag = dict(threshold=cut, source="median of 2024 labeled-event scores; diagnostic only",
                groups=stats.to_dict("index"), block=block)
    (ROOT/"rank_diagnostic.json").write_text(json.dumps(diag,indent=2),encoding="utf8")
    print("Verified train-only scaling, date splits, scores, five-day net returns and selection.")


if __name__ == "__main__":
    main()
