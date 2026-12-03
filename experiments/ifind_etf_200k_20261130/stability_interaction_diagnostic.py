"""Audit trained tree interactions and compare non-overlapping rank forecasts."""

import itertools
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from .stability_interactions_v26 import FAMILIES, FOLDS, HORIZONS, OUT
from .stability_interactions_v26 import features, holding_returns, inputs, ranking


def inspect():
    fitted = json.loads((OUT/"training_fits.json").read_text(encoding="utf-8"))
    rows = []
    for item in fitted:
        assert item["last_exit"] < FOLDS[item["fold"]][0]
        booster = lgb.Booster(model_str=(OUT/item["file"]).read_text(encoding="utf-8"))
        names = booster.feature_name()
        for tree in booster.dump_model()["tree_info"]:
            root = tree["tree_structure"]
            if "split_feature" not in root:
                continue
            for side in ("left_child", "right_child"):
                child = root[side]
                if "split_feature" in child and child["split_feature"] != root["split_feature"]:
                    rows.append(dict(horizon=item["horizon"], fold=item["fold"], depth=item["depth"],
                                    tree=tree["tree_index"], first=names[root["split_feature"]],
                                    second=names[child["split_feature"]], gain=child["split_gain"]))
    details = pd.DataFrame(rows)
    details.to_csv(OUT/"train_tree_interactions.csv", index=False)
    print(details.groupby(["horizon","fold"]).tree.nunique().to_string())
    predictions = pd.read_csv(OUT/"training_prediction_windows.csv")
    paired = predictions.pivot(index=["horizon","fold","date"], columns="family", values="ic").dropna()
    advantage = paired.subtract(paired.price, axis=0).drop(columns="price")
    risks = paired.groupby(level=["horizon","fold"]).agg(["size","median"])
    edges = advantage.groupby(level=["horizon","fold"]).median()
    risks.to_csv(OUT/"train_ic_summary.csv")
    edges.to_csv(OUT/"train_ic_difference.csv")
    print("Median paired forecast advantage:")
    print(edges.round(4).to_string())


def compare_top():
    bars, events, _ = inputs("train")
    info = features(bars, events)
    corr = info[3]
    rows = []
    for horizon, (fold, span) in itertools.product(HORIZONS, FOLDS.items()):
        scored = {depth: lgb.Booster(model_str=(OUT/f"training_{horizon}_{fold}_depth{depth}.model")
                                    .read_text(encoding="utf-8")) for depth in (1, 2)}
        labels, _ = holding_returns(bars, events, horizon)
        dates = bars.loc[slice(*span)].index
        for family in FAMILIES:
            model = ranking(info, family, scored)
            for stamp in dates[:-horizon-1:horizon+1]:
                ordered = model.loc[stamp].dropna().sort_values(ascending=False, kind="stable").index
                if len(ordered) < 2:
                    continue
                ids = model.columns.get_indexer(ordered)
                neighbor = corr[model.index.get_loc(stamp), ids[0], ids[1:]] < .82
                if not neighbor.any():
                    continue
                selected = [ids[0], ids[1:][np.flatnonzero(neighbor)[0]]]
                observed = labels.loc[stamp].iloc[selected]
                rows.append(dict(fold=fold, horizon=horizon, date=stamp, family=family,
                                 available=observed.count(), top_two=observed.mean()))
    complete = pd.DataFrame(rows)
    complete.to_csv(OUT/"train_top_two_returns.csv", index=False)
    paired = complete.loc[complete.available.eq(2)].pivot(
        index=["horizon", "fold", "date"], columns="family", values="top_two").dropna()
    diff = paired.subtract(paired.price, axis=0).drop(columns="price")
    summary = diff.groupby(level=["horizon", "fold"]).agg(["size", "median"])
    summary.to_csv(OUT/"train_top_two_summary.csv")
    print("Median paired next-open top-two return advantage before costs:")
    print(summary.round(4).to_string())


if __name__ == "__main__":
    inspect()
    compare_top()
