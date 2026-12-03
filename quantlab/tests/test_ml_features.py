import numpy as np
import pandas as pd

from experiments.research_restart.ml_features import factor_frames, ranked_design, forward_open_return
from quantlab.core.cv import make_folds, assert_no_leakage


def test_ml_features_do_not_change_when_future_quotes_change():
    dates = pd.bdate_range("2015-01-01", periods=330)
    close = pd.DataFrame(np.random.default_rng(42).lognormal(2., .1, (330, 3)), index=dates)
    eligible = pd.DataFrame(True, index=dates, columns=close.columns)
    def features(prices):
        return ranked_design(factor_frames(prices, prices, prices * 1.01, prices * .99,
                                           prices, prices * 10000), eligible)
    names, X, t_idx, _ = features(close)
    changed = close.copy()
    changed.iloc[300:] *= 4
    names2, X2, _, _ = features(changed)
    assert names == names2
    np.testing.assert_allclose(X[t_idx < 300], X2[t_idx < 300], equal_nan=True)


def test_twenty_day_open_target_touches_exactly_t_plus_twenty_one():
    dates = pd.bdate_range("2015-01-01", periods=30)
    op = pd.DataFrame(np.arange(30) + 10., index=dates, columns=["A"])
    eligible = pd.DataFrame(True, index=dates, columns=op.columns)
    target = forward_open_return(op, eligible)
    assert target.iloc[0, 0] == 31. / 11. - 1
    assert target.iloc[-21:].isna().all().all()


def test_walk_forward_fit_labels_are_observed_before_prediction_window():
    dates = pd.bdate_range("2010-01-01", periods=3500)
    folds = make_folds(dates, test_start="2019-01-01", test_end="2023-12-31",
                       train_span=1000, valid_span=125, test_span=252,
                       label_horizon=21, embargo_days=5, mode="rolling")
    for fold in folds:
        assert_no_leakage(fold, label_horizon=21, embargo_days=5)
        assert fold.train.stop - 1 + 21 < fold.valid.start
        assert fold.valid.stop - 1 + 21 < fold.test.start
