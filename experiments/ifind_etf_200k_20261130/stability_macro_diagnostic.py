"""Test sensible macro overlays on 2024–25 only, with paired pre-2026 controls."""

import json

import numpy as np
import pandas as pd

from .multifactor import stats
from .stability import CASES, simulate
from .stability_macro_data import OUT
from .stability_v3 import (OUT as RANK, PHASES, RANK_FOLDS, TRAIN_SPLITS, Policy, indicators,
                           load, risk_matrices, scores, signature, stagger)


def previous_observations(source, dates):
    aligned = {}
    for name, rows in source.groupby("series"):
        x = rows.sort_values("observation_date").copy()
        x["available_date"] = x["observation_date"]
        if name == "us_treasury10y":
            # After the next U.S. session, wait until the next calendar date in China.
            x["available_date"] = x["observation_date"].shift(-1)
            x = x.dropna(subset=["available_date"])
        result = pd.merge_asof(pd.DataFrame({"signal_date":dates}),x,
                               left_on="signal_date",right_on="available_date",allow_exact_matches=False)
        has_value = result.observation_date.notna()
        assert (result.loc[has_value,"available_date"] < result.loc[has_value,"signal_date"]).all()
        aligned[name] = result.set_index("signal_date").value
    return pd.DataFrame(aligned)


def macro_score(returns, changes):
    # Estimate one-variable sensitivity in the recent past, then add its direction to ranking.
    terms = []
    for key in changes:
        shock = changes[key].diff()
        covariance = returns.rolling(84,min_periods=70).cov(shock)
        beta = covariance.div(shock.rolling(84,min_periods=70).var().replace(0,np.nan),axis=0)
        terms.append(beta.mul(changes[key].diff(21),axis=0))
    return sum(terms).rank(axis=1,pct=True)


def main():
    locked = json.loads((RANK/"lock.json").read_text(encoding="utf-8"))
    assert locked["source_sha256"] == signature()
    policy = Policy(**locked["active_policy"])
    bars,events = load("train",TRAIN_SPLITS)
    names,eligible,returns,_ = indicators(bars,events)
    raw = pd.read_csv(OUT/"series_2024_2025.csv",parse_dates=["observation_date"])
    assert raw.observation_date.max() <= pd.Timestamp("2025-12-31")
    macro = previous_observations(raw,bars.index)
    macro["usdcny_mid"] = np.log(macro["usdcny_mid"])
    strength = macro_score(returns,macro)
    shocks = macro.diff(21)
    rates = shocks.us_treasury10y.gt(.25) | shocks.cn_govt10y.gt(.20)
    currency = shocks.usdcny_mid.gt(.01)
    shrink = {
        "rates_overlay":1-.35*rates,
        "currency_overlay":1-.35*currency,
        "joint_overlay":1-.35*(rates & currency),
    }
    rows = []
    for fold, span in RANK_FOLDS.items():
        dates = bars.loc[slice(*span)].index
        risk = risk_matrices(returns,dates)
        raw_score = scores(names,eligible,locked["rolling_fits"][fold])[policy.signal]
        macro_rank = (.75*raw_score.rank(axis=1,pct=True)+.25*strength).where(raw_score.notna())
        for phase in PHASES:
            original = stagger(raw_score,dates,policy,phase,risk)
            plans = {"price_only":original, "macro_sensitivity_rank":stagger(macro_rank,dates,policy,phase,risk)}
            plans.update({name:original.mul(risk_scale.reindex(dates),axis=0) for name,risk_scale in shrink.items()})
            for name,targets in plans.items():
                for case in CASES:
                    fitted,_,_ = simulate(bars,events,targets,case)
                    rows.append(dict(overlay=name,fold=fold,phase=phase,case=case,**stats(fitted)))
    runs = pd.DataFrame(rows)
    base = runs[runs.overlay.eq("price_only")].set_index(["fold","phase","case"])
    by_fold = []
    for overlay, group in runs.groupby("overlay"):
        aligned = group.set_index(["fold","phase","case"]).join(
            base[["net_return","max_drawdown"]],rsuffix="_base")
        for fold, sample in aligned.groupby(level=0):
            by_fold.append(dict(overlay=overlay,fold=fold,
                                median_return=float(sample.net_return.median()),
                                worst_dd=float(sample.max_drawdown.min()),
                                paired_return_edge=float((sample.net_return-sample.net_return_base).median()),
                                paired_dd_edge=float((sample.max_drawdown-sample.max_drawdown_base).median())))
    runs.to_csv(OUT/"paired_training_runs.csv",index=False)
    result = pd.DataFrame(by_fold)
    result.to_csv(OUT/"paired_training_by_fold.csv",index=False)
    print(result.to_string(index=False))


if __name__=="__main__":
    main()
