"""Audit the archived training dates and cross-sectional forecast rankings."""

import itertools
import json

import pandas as pd

from .stability import digest
from .stability_overseas_v19 import FOLDS, HORIZONS, OUT, WINDOWS
from .stability_overseas_v19 import aligned_inputs, hashes, indicators, inputs, load, model, ranking


def check():
    manifest = json.loads((OUT / "training_manifest.json").read_text(encoding="utf-8"))
    assert manifest["inputs"] == hashes()
    assert all(digest(OUT / k) == v for k, v in manifest["outputs"].items())
    confirmed = pd.read_csv(OUT / "training_close_reconciliation.csv")
    assert len(confirmed) == 12 and confirmed.difference.abs().max() < .001
    for window in WINDOWS:
        trace = pd.read_csv(OUT / f"training_signal_availability_{window}.csv", index_col=0)
        known = trace.dropna(subset=["known_after"])
        assert pd.to_datetime(known.known_after, utc=True).lt(pd.to_datetime(known.signal_close, utc=True)).all()
        age = (pd.to_datetime(known.index) - pd.DatetimeIndex(known.observation_date)).days
        assert age.min() >= 1
        print(f"{window} U.S. sessions: {len(known)} domestic dates, source {age.min()} to {age.max()} calendar days old")
    fits = json.loads((OUT / "training_fold_models.json").read_text(encoding="utf-8"))
    assert len(fits) == len(WINDOWS) * len(HORIZONS) * len(FOLDS)
    for name, estimate in fits.items():
        assert estimate["last_label_date"] < FOLDS[name.split(":")[2]][0]
        assert min(estimate["counts"].values()) >= 63
        print(name, len(estimate["coefficients"]), estimate["last_label_date"])
    return fits


def compare():
    fits = check()
    bars, actions, _ = inputs("train")
    us = load("train")
    price = model(bars, actions)[0]["momentum"]
    _, _, _, opening = indicators(bars, actions)
    matrices = {w: aligned_inputs(us, bars.index, w)[0] for w in WINDOWS}
    rows = []
    for window, days, (fold, span) in itertools.product(WINDOWS, HORIZONS, FOLDS.items()):
        score = ranking(price, matrices[window], fits[f"{window}:{days}:{fold}"])
        control = score["price_control"]
        overseas = ((score["overseas_tilt"] - .60*control)/.40).round(12)
        opened = opening.loc[slice(*span)]
        realization = opened.shift(-days-1)/opened.shift(-1) - 1
        for stamp in opened.index[:-days-1:days+1]:
            sample = pd.DataFrame({"overseas": overseas.loc[stamp], "price": control.loc[stamp],
                                   "return": realization.loc[stamp]}).dropna()
            if len(sample) < 10 or sample["return"].nunique() < 2:
                continue
            ranked = sample.rank()
            rows.append(dict(fold=fold, us_window=window, label_days=days, date=stamp, paired_etfs=len(sample),
                             us_rank_ic=ranked.overseas.corr(ranked["return"]),
                             price_rank_ic=ranked.price.corr(ranked["return"])))
    events = pd.DataFrame(rows)
    events.to_csv(OUT / "train_nonoverlap_ic_by_date.csv", index=False)
    summary = events.groupby(["us_window", "label_days", "fold"]).agg(
        dates=("date", "size"), us_ic=("us_rank_ic", "median"), price_ic=("price_rank_ic", "median"))
    summary.to_csv(OUT / "train_nonoverlap_ic_summary.csv")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    compare()
