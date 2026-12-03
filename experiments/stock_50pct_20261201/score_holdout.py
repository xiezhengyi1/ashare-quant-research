"""Generate scores for the one strategy recorded in freeze.json."""
import argparse
import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import qlib
from qlib.data import D

from train import FACTORS, OUT, ROOT, load_features


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", type=Path)
    parser.add_argument("end", type=pd.Timestamp)
    args = parser.parse_args()
    lock = json.loads((OUT / "freeze.json").read_text(encoding="utf-8"))
    for filename, expected in lock["files"].items():
        assert digest(ROOT / filename) == expected, filename
    model = lock["selected"]
    qlib.init(provider_uri=str(args.provider.resolve()), region="cn", kernels=1, logging_level=30)
    cal = pd.DatetimeIndex(D.calendar())
    assert pd.Timestamp("2026-01-05") <= args.end <= min(cal.max(), pd.Timestamp("2026-11-30"))
    features, momentum, _ = load_features(args.provider, "2025-01-02", str(args.end.date()))
    x = features.loc["2026-01-01":]
    if model == "lgb":
        predictor = lgb.Booster(model_str=(OUT / "lgb.txt").read_text(encoding="utf-8"))
        scores = predictor.predict(x[FACTORS].values)
    elif model == "ridge":
        with np.load(OUT / "ridge.npz") as predictor:
            assert list(predictor["features"]) == FACTORS
            scores = x[FACTORS].values @ predictor["coef"] + predictor["intercept"]
    elif model == "momentum":
        scores = momentum.reindex(x.index)
    else:
        raise ValueError(model)
    pd.DataFrame({model:scores,"fold":"TEST"},index=x.index).to_pickle(
        OUT / f"holdout_{args.end.date()}.pkl")


if __name__ == "__main__":
    main()
