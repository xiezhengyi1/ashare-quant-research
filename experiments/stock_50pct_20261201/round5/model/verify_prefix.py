"""Verify the saved models and first-day predictions using truncated provider reads."""
import json

import pandas as pd

from .replay import BASELINE, FEATURES, HERE, MODEL, TRAIN, bin_features, fit, inputs, predict, prepare


def main():
    saved = pd.read_pickle(HERE / "predictions.pkl")
    audit = pd.read_csv(HERE / "fit_cutoffs.csv")
    checks = []
    for rec in audit.itertuples(index=False):
        first = pd.Timestamp(rec.prediction_first)
        market, _ = prepare(TRAIN, rec.prediction_first)
        assert market["eligible"].index[-1] == first
        rows, _ = inputs(market, rec.prediction_first)
        dates = rows.index.get_level_values("datetime")
        assert dates.max() == first
        train = rows.loc[(rows.label_end < first) & rows.label.notna()]
        assert len(train) == rec.train_rows
        assert train.label_end.max() == pd.Timestamp(rec.train_label_end_last)
        rebuilt = fit(bin_features(train), train.label.to_numpy())
        model = json.loads((HERE / f"model_{rec.fold}.json").read_text(encoding="utf-8"))
        comparison = {key: model[key] for key in rebuilt}
        assert rebuilt == comparison
        sample = rows.loc[dates == first, FEATURES].copy()
        sample["predicted_relative_rank"] = predict(rebuilt, bin_features(sample))
        sample[MODEL] = model["shock_rank_weight"] * sample.shock_rank + sample.predicted_relative_rank
        sample[BASELINE] = -sample.shock_rank
        expected = saved.loc[(saved.fold == rec.fold) & (saved.index.get_level_values("datetime") == first)]
        pd.testing.assert_frame_equal(sample, expected[sample.columns], check_exact=True)
        checks.append({"fold": rec.fold, "input_last": first.date().isoformat(),
                       "train_label_end_last": rec.train_label_end_last, "train_rows": len(train),
                       "first_day_rows": len(sample), "model_exact": True,
                       "first_day_features_and_predictions_exact": True})
        print(checks[-1], flush=True)
    pd.DataFrame(checks).to_csv(HERE / "prefix_checks.csv", index=False)


if __name__ == "__main__":
    main()

