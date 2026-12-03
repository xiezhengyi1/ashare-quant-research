import numpy as np
import pandas as pd

from experiments.research_restart.strategy_signals import make_signals, portfolio_weights


def test_signals_are_unchanged_by_future_prices():
    dates = pd.bdate_range("2017-01-01", periods=320)
    close = pd.DataFrame(np.random.default_rng(41).lognormal(2., .1, (320, 3)),
                         index=dates, columns=["A", "B", "C"])
    eligible = pd.DataFrame(True, index=dates, columns=close.columns)
    original = make_signals(close, eligible)
    changed = close.copy()
    changed.iloc[280:] *= 5
    altered = make_signals(changed, eligible)
    for name in original:
        pd.testing.assert_frame_equal(original[name].iloc[:280], altered[name].iloc[:280])


def test_rank_buffer_keeps_eligible_holdings_inside_band_and_replaces_outside():
    scores = np.array([10., 9., 8., 7., 6.])
    weights = portfolio_weights(scores, np.ones(5, dtype=bool), {1, 4}, top_k=2, buffer_rank=3)
    assert weights == {1: .475, 0: .475}
    eligible = np.array([True, False, True, True, True])
    assert portfolio_weights(scores, eligible, {1, 4}, top_k=2, buffer_rank=3) == {0: .475, 2: .475}


def test_trend_pullback_ranks_only_current_members():
    dates = pd.bdate_range("2017-01-01", periods=100)
    close = pd.DataFrame({"A": np.arange(100) + 10., "B": np.arange(100) * 2 + 10.,
                          "OUT": np.arange(100) * 5 + 10.}, index=dates)
    eligible = pd.DataFrame(True, index=dates, columns=close.columns)
    eligible["OUT"] = False
    original = make_signals(close, eligible)["trend_pullback"]
    close["OUT"] = np.arange(100)[::-1] + 1000.
    altered = make_signals(close, eligible)["trend_pullback"]
    pd.testing.assert_frame_equal(original, altered)
    assert original["OUT"].isna().all()
