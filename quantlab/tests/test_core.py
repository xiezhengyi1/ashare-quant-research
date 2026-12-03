"""Unit tests for the frozen core.

Run with::

    qlib\\.venv\\Scripts\\python.exe -m pytest quantlab\\tests -q

These tests exist to make leakage and accounting bugs *fail loudly*.  They are
intentionally written against synthetic data with known answers rather than
against the real panel, so they stay fast and deterministic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantlab.config import CostModel, PortfolioSpec, UniverseSpec
from quantlab.core import cv, metrics
from quantlab.core.backtest import BacktestConfig, topk_dropout_weights, run_backtest
from quantlab.core.universe import build_universe_mask, listed_days


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

def make_calendar(n: int = 800, start: str = "2018-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n)


def make_panel(calendar, codes, seed=0, drift=0.0004):
    rng = np.random.default_rng(seed)
    n, m = len(calendar), len(codes)
    ret = rng.normal(drift, 0.02, size=(n, m))
    close = 10.0 * np.exp(np.cumsum(ret, axis=0))
    df = lambda a: pd.DataFrame(a, index=calendar, columns=codes)  # noqa: E731
    return dict(
        close_adj=df(close),
        open_adj=df(close * (1 + rng.normal(0, 0.001, (n, m)))),
        change=df(np.vstack([np.full((1, m), np.nan), close[1:] / close[:-1] - 1])),
        factor=df(np.ones((n, m))),
        volume=df(np.full((n, m), 1e7)),
    )


# --------------------------------------------------------------------------
# cv: no leakage
# --------------------------------------------------------------------------

def test_folds_are_purged_and_embargoed():
    cal = make_calendar(1200)
    folds = cv.make_folds(
        cal, test_start="2020-01-01", test_end="2022-01-01",
        train_span=600, valid_span=120, test_span=120,
        embargo_days=5, label_horizon=5, mode="rolling",
    )
    assert folds, "expected at least one fold"
    for f in folds:
        cv.assert_no_leakage(f, label_horizon=5, embargo_days=5)
        # explicit purge check: the gap must cover the label horizon
        assert f.valid.start - f.train.stop >= 10
        assert f.test.start - f.valid.stop >= 10


def test_expanding_folds_grow():
    cal = make_calendar(1200)
    folds = cv.make_folds(
        cal, test_start="2020-06-01", test_end="2022-01-01",
        valid_span=100, test_span=100, embargo_days=3, label_horizon=2, mode="expanding",
    )
    assert len(folds) >= 2
    sizes = [f.train.stop - f.train.start for f in folds]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1], "expanding window must grow"
    assert all(f.train.start == 0 for f in folds)


def test_leakage_detector_rejects_bad_fold():
    cal = make_calendar(300)
    bad = cv.Fold(index=0, train=slice(0, 100), valid=slice(100, 150), test=slice(150, 200),
                  mode="rolling", purge=0)
    with pytest.raises(AssertionError):
        cv.assert_no_leakage(bad, label_horizon=5, embargo_days=5)


# --------------------------------------------------------------------------
# universe: point-in-time
# --------------------------------------------------------------------------

def test_listed_days_counts_from_first_observation():
    cal = make_calendar(50)
    c = pd.DataFrame(np.nan, index=cal, columns=["A", "B"])
    c.iloc[10:30, 0] = 10.0
    c.iloc[5:30, 1] = 10.0
    age = listed_days(c)
    assert age["A"].iloc[10] == 0
    assert age["A"].iloc[11] == 1
    assert age["B"].iloc[5] == 0
    assert np.isnan(age["A"].iloc[9])


def test_universe_ignores_future_data():
    """Truncating the panel must not change earlier universe membership."""
    cal = make_calendar(400)
    codes = [f"S{i:03d}" for i in range(40)]
    p = make_panel(cal, codes, seed=7)
    amount = p["close_adj"] * p["volume"]
    spec = UniverseSpec(min_listed_days=50, liquidity_window=20, top_n=10, cooldown_days=0)

    full = build_universe_mask(p["close_adj"], p["close_adj"], amount, spec=spec)
    cut = 250
    part = build_universe_mask(
        p["close_adj"].iloc[:cut], p["close_adj"].iloc[:cut], amount.iloc[:cut], spec=spec
    )
    pd.testing.assert_frame_equal(full.iloc[:cut], part)


# --------------------------------------------------------------------------
# backtest: cost / friction accounting
# --------------------------------------------------------------------------

def test_zero_turnover_costs_nothing():
    cal = make_calendar(200)
    codes = [f"S{i}" for i in range(5)]
    p = make_panel(cal, codes)
    # constant signal => never rotate once invested; rebalance disabled after entry
    sig = pd.DataFrame(1.0, index=cal, columns=codes)
    cfg = BacktestConfig(
        spec=PortfolioSpec(top_k=5, n_drop=0, signal_lag=1, deal_price="open"),
        cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0, slippage_bps=0.0),
        enforce_capacity=False,
    )
    res = run_backtest(sig, eligible=pd.DataFrame(True, index=cal, columns=codes),
                       change=None, factor=p["factor"], amount=p["close_adj"] * p["volume"],
                       open_adj=p["open_adj"], close_adj=p["close_adj"], config=cfg)
    post = res.cost.iloc[5:]
    assert post.sum() < 1e-9, f"steady state should be costless, got {post.sum()}"


def test_full_turnover_matches_analytic_cost():
    """Alternating between two disjoint baskets: cost per switch is predictable."""
    cal = make_calendar(60)
    codes = ["A", "B"]
    n = len(cal)
    p = make_panel(cal, codes)
    # A scores high on even decision days, B on odd -> full turnover every time
    sig = pd.DataFrame(0.0, index=cal, columns=codes)
    sig.iloc[::2, 0] = 1.0
    sig.iloc[1::2, 1] = 1.0
    cfg = BacktestConfig(
        spec=PortfolioSpec(top_k=1, n_drop=1, max_weight=None, signal_lag=1, deal_price="open"),
        cost=CostModel(buy_cost=0.001, sell_cost=0.002, min_cost=0.0, slippage_bps=0.0),
        enforce_capacity=False,
    )
    res = run_backtest(sig, eligible=pd.DataFrame(True, index=cal, columns=codes),
                       change=None, factor=p["factor"], amount=p["close_adj"] * p["volume"],
                       open_adj=p["open_adj"], close_adj=p["close_adj"], config=cfg)
    traded = res.cost[res.cost > 0]
    assert len(traded) > 0
    # each switch sells ~100% and buys ~100% => ~0.002 + 0.001 = 0.3% of nav
    assert np.allclose(traded.to_numpy(), 0.003, atol=3e-3), traded.to_numpy()[:10]


def test_limit_up_blocks_buying():
    """A name that is limit-up at execution must not be acquired."""
    cal = make_calendar(30)
    codes = ["A", "B"]
    p = make_panel(cal, codes)
    op = p["open_adj"].copy()
    op.iloc[10:, 0] = p["close_adj"].shift(1).iloc[10:, 0] * 1.10
    sig = pd.DataFrame(0.0, index=cal, columns=codes)
    sig["A"] = 0.0
    sig.loc[sig.index[10:], "A"] = 5.0  # A only becomes attractive once it is limit-up
    sig["B"] = 1.0
    cfg = BacktestConfig(
        spec=PortfolioSpec(top_k=1, n_drop=1, max_weight=None, signal_lag=1, deal_price="open"),
        cost=CostModel(buy_cost=0.0, sell_cost=0.0, min_cost=0.0, slippage_bps=0.0),
        enforce_capacity=False,
    )
    res = run_backtest(sig, eligible=pd.DataFrame(True, index=cal, columns=codes),
                       change=None, factor=p["factor"], amount=p["close_adj"] * p["volume"],
                       open_adj=op, close_adj=p["close_adj"], config=cfg)
    assert res.blocked_buys.sum() > 0, "limit-up buys must be blocked"
    assert res.weights["A"].iloc[10:].sum() == 0, "A must never be acquired while limit-up"


def test_capacity_limit_binds():
    cal = make_calendar(30)
    codes = ["A", "B"]
    p = make_panel(cal, codes)
    tiny = (p["close_adj"] * p["volume"]) * 0.0 + 1.0  # 1 CNY of turnover per day
    sig = pd.DataFrame(0.0, index=cal, columns=codes)
    sig["A"] = 5.0
    cfg = BacktestConfig(
        spec=PortfolioSpec(top_k=1, n_drop=1, max_weight=None, signal_lag=1, deal_price="open",
                           participation_limit=0.1),
        cost=CostModel(buy_cost=0.0, sell_cost=0.0, min_cost=0.0, slippage_bps=0.0),
        enforce_capacity=True,
    )
    res = run_backtest(sig, eligible=pd.DataFrame(True, index=cal, columns=codes),
                       change=None, factor=p["factor"], amount=tiny,
                       open_adj=p["open_adj"], close_adj=p["close_adj"], config=cfg)
    assert res.weights.to_numpy().sum() < 1e-6, "capacity cap must prevent any real position"


def test_suspension_blocks_trading():
    """A suspended name must not be bought even when it is top-ranked."""
    cal = make_calendar(40)
    codes = ["A", "B"]
    p = make_panel(cal, codes)
    close = p["close_adj"].copy()
    op = p["open_adj"].copy()
    close.iloc[10:20, 0] = np.nan  # A suspended for 10 days
    op.iloc[10:20, 0] = np.nan
    sig = pd.DataFrame(0.0, index=cal, columns=codes)
    sig["A"] = 0.0
    sig.loc[sig.index[10:], "A"] = 5.0  # A only becomes attractive once suspended
    sig["B"] = 1.0
    cfg = BacktestConfig(
        spec=PortfolioSpec(top_k=1, n_drop=1, max_weight=None, signal_lag=1, deal_price="open"),
        cost=CostModel(buy_cost=0.0, sell_cost=0.0, min_cost=0.0, slippage_bps=0.0),
        enforce_capacity=False,
    )
    res = run_backtest(sig, eligible=close.notna(), change=None, factor=p["factor"],
                       amount=p["close_adj"] * p["volume"], open_adj=op, close_adj=close, config=cfg)
    # no position may be opened during the suspension window ...
    assert np.nan_to_num(res.weights["A"].iloc[10:20].to_numpy()).sum() == 0
    # ... but the name becomes buyable again once trading resumes
    assert res.weights["A"].iloc[21:].sum() > 0


def test_long_suspension_is_held_not_written_off():
    """A holding that stops printing must survive an ordinary suspension.

    This is the realistic A-share behaviour: 37.8% of stocks have a mid-life
    suspension longer than 20 trading days (26.8% > 60d), so a short write-off
    horizon would turn ordinary suspensions into spurious forced sales.
    """
    cal = make_calendar(80)
    codes = ["A"]
    p = make_panel(cal, codes)
    close = p["close_adj"].copy()
    op = p["open_adj"].copy()
    # A trades, then is suspended for 40 days, then resumes at half the price
    close.iloc[20:60, 0] = np.nan
    op.iloc[20:60, 0] = np.nan
    close.iloc[60:70, 0] = close.iloc[19, 0] * 0.5
    op.iloc[60:70, 0] = close.iloc[19, 0] * 0.5
    sig = pd.DataFrame(5.0, index=cal, columns=codes)
    cfg = BacktestConfig(
        spec=PortfolioSpec(top_k=1, n_drop=0, max_weight=None, signal_lag=1, deal_price="open"),
        cost=CostModel(buy_cost=0.0, sell_cost=0.0, min_cost=0.0, slippage_bps=0.0),
        enforce_capacity=False,
        delist_confirm_days=250,   # 40-day suspension must NOT trigger a write-down
    )
    res = run_backtest(sig, eligible=close.notna(), change=None, factor=p["factor"],
                       amount=p["close_adj"] * p["volume"], open_adj=op, close_adj=close, config=cfg)

    held_during = np.nan_to_num(res.weights["A"].iloc[25:55].to_numpy()).sum()
    assert held_during > 0.9 * 30, f"position must be retained through the suspension, got {held_during:.2f}"
    # the resumption gap must be borne by the portfolio (no escape at the old price)
    nav_before = float(res.nav.iloc[59])
    nav_after = float(res.nav.iloc[61])
    assert nav_after < nav_before * 0.75, (
        f"resumption loss must hit NAV: {nav_before:,.0f} -> {nav_after:,.0f}"
    )


def test_delisting_writes_down_the_position():
    """A holding with no data at all for the confirm window must be written down.

    Also guards the regression that made this branch dead code: the staleness
    clock must run off the *raw* close, not the forward-filled valuation price.
    """
    cal = make_calendar(400)
    codes = ["A", "B"]
    p = make_panel(cal, codes)
    close = p["close_adj"].copy()
    op = p["open_adj"].copy()
    close.iloc[30:, 0] = np.nan     # A dies on day 30 and never returns
    op.iloc[30:, 0] = np.nan
    sig = pd.DataFrame(0.0, index=cal, columns=codes)
    sig["A"] = 5.0
    sig["B"] = 1.0
    cfg = BacktestConfig(
        spec=PortfolioSpec(top_k=1, n_drop=1, max_weight=None, signal_lag=1, deal_price="open"),
        cost=CostModel(buy_cost=0.0, sell_cost=0.0, min_cost=0.0, slippage_bps=0.0),
        enforce_capacity=False,
        delist_confirm_days=100,
        delist_recovery_rate=0.0,
    )
    res = run_backtest(sig, eligible=close.notna(), change=None, factor=p["factor"],
                       amount=p["close_adj"] * p["volume"], open_adj=op, close_adj=close, config=cfg)
    # after the confirm window the name must be gone
    assert res.n_holdings.iloc[140:].sum() >= 0
    w = res.weights["A"].to_numpy()
    assert np.nan_to_num(w[145:]).sum() == 0, "delisted name must leave the portfolio"
    # and the write-down must actually hit the P&L, not silently vanish
    assert res.writeoff_loss.iloc[125:145].sum() > 0
    assert res.cost.sum() == 0, "asset losses are not transaction fees"


def test_signal_lag_cannot_be_zero():
    cal = make_calendar(20)
    p = make_panel(cal, ["A"])
    cfg = BacktestConfig(spec=PortfolioSpec(signal_lag=0), enforce_capacity=False)
    with pytest.raises(ValueError, match="signal_lag must be at least 1"):
        run_backtest(pd.DataFrame(1.0, index=cal, columns=["A"]),
                     factor=p["factor"], amount=p["close_adj"] * p["volume"],
                     open_adj=p["open_adj"], close_adj=p["close_adj"], config=cfg)


def test_signal_lag_is_honoured():
    """A decision made on day t must execute on t+lag, not on t+1.

    Regression: decisions used to live in a single slot that was overwritten and
    consumed every day, so any `signal_lag > 1` silently behaved as lag 1.
    """
    cal = make_calendar(60)
    codes = ["A"]
    p = make_panel(cal, codes)
    sig = pd.DataFrame(5.0, index=cal, columns=codes)

    def first_position_day(lag: int) -> int:
        cfg = BacktestConfig(
            spec=PortfolioSpec(top_k=1, n_drop=0, max_weight=None, signal_lag=lag, deal_price="close"),
            cost=CostModel(0.0, 0.0, 0.0, 0.0), enforce_capacity=False,
        )
        r = run_backtest(sig, eligible=pd.DataFrame(True, index=cal, columns=codes),
                         change=None, factor=p["factor"],
                         amount=p["close_adj"] * p["volume"],
                         open_adj=p["open_adj"], close_adj=p["close_adj"], config=cfg)
        w = np.nan_to_num(r.weights["A"].to_numpy())
        return int(np.flatnonzero(w > 0)[0])

    d1, d3 = first_position_day(1), first_position_day(3)
    assert d3 - d1 == 2, f"lag=3 must enter 2 days after lag=1, got {d1} vs {d3}"


def test_no_negative_cash_from_blocked_sells():
    """Buys must never be funded by sell proceeds that did not actually arrive."""
    cal = make_calendar(60)
    codes = ["A", "B"]
    p = make_panel(cal, codes)
    change = p["change"].copy()
    # B is limit-down exactly when the strategy wants to rotate out of it
    change.iloc[30:40, 1] = -0.10
    sig = pd.DataFrame(0.0, index=cal, columns=codes)
    sig.loc[sig.index[:30], "B"] = 5.0
    sig.loc[sig.index[:30], "A"] = 1.0
    sig.loc[sig.index[30:], "A"] = 5.0
    sig.loc[sig.index[30:], "B"] = 1.0
    cfg = BacktestConfig(
        spec=PortfolioSpec(top_k=1, n_drop=1, max_weight=None, signal_lag=1, deal_price="close"),
        cost=CostModel(0.0, 0.0, 0.0, 0.0), enforce_capacity=False,
    )
    res = run_backtest(sig, eligible=pd.DataFrame(True, index=cal, columns=codes),
                       change=change, factor=p["factor"],
                       amount=p["close_adj"] * p["volume"],
                       open_adj=p["open_adj"], close_adj=p["close_adj"], config=cfg)
    assert res.blocked_sells.sum() > 0, "the fixture must actually block a sell"
    assert (res.nav > 0).all(), "NAV must stay positive (no implicit leverage)"
    assert res.meta["cash_shortfall_days"] == 0, (
        f"buys must fit inside realised cash; {res.meta['cash_shortfall_days']} shortfall days"
    )
    assert res.meta["min_cash"] >= -1e-6, f"cash went negative: {res.meta['min_cash']}"


def test_no_leverage_when_every_sell_is_blocked():
    """Adversarial: if *every* sell is blocked, buys must be funded by cash only.

    This is the auditor's adversarial scenario.  A budget that ignores fees, or
    that trusts sell proceeds which never arrive, shows up here as negative cash
    on nearly every day.
    """
    cal = make_calendar(120)
    codes = ["A", "B", "C"]
    p = make_panel(cal, codes)
    change = p["change"].copy()
    # A and B crash to the limit-down level right when the strategy rotates out
    change.iloc[40:, 0] = -0.10
    change.iloc[40:, 1] = -0.10
    sig = pd.DataFrame(0.0, index=cal, columns=codes)
    for c in ("A", "B"):
        sig.loc[sig.index[:40], c] = 5.0
    sig.loc[sig.index[:40], "C"] = 1.0
    sig.loc[sig.index[40:], "C"] = 5.0
    for c in ("A", "B"):
        sig.loc[sig.index[40:], c] = 1.0
    cfg = BacktestConfig(
        spec=PortfolioSpec(top_k=2, n_drop=2, max_weight=None, signal_lag=1, deal_price="close"),
        cost=CostModel(buy_cost=0.0005, sell_cost=0.0015, min_cost=5.0, slippage_bps=5.0),
        enforce_capacity=False,
    )
    res = run_backtest(sig, eligible=pd.DataFrame(True, index=cal, columns=codes),
                       change=change, factor=p["factor"],
                       amount=p["close_adj"] * p["volume"],
                       open_adj=p["open_adj"], close_adj=p["close_adj"], config=cfg)
    assert res.blocked_sells.sum() > 0, "the fixture must actually block sells"
    assert res.meta["min_cash"] >= -1e-6, f"cash went negative: {res.meta['min_cash']}"
    assert res.meta["cash_shortfall_days"] == 0, (
        f"cash shortfall on {res.meta['cash_shortfall_days']} days"
    )


# --------------------------------------------------------------------------
# metrics: known answers
# --------------------------------------------------------------------------

def test_newey_west_matches_ols_for_white_noise():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 5000)
    t_nw = metrics.newey_west_tstat(x, lags=0)
    t_plain = x.mean() / (x.std(ddof=0) / np.sqrt(len(x)))
    assert abs(t_nw - t_plain) < 0.05


def test_max_drawdown_known():
    nav = pd.Series([1.0, 1.2, 0.9, 1.1, 1.5])
    assert abs(metrics.max_drawdown(nav) - (0.9 / 1.2 - 1)) < 1e-12


def test_sharpe_of_constant_returns_is_infinite_guard():
    r = pd.Series([0.001] * 100, index=pd.bdate_range("2020-01-01", periods=100))
    assert metrics.sharpe(r, 252) == 0.0  # zero std -> guarded


def test_psr_increases_with_sample_length():
    rng = np.random.default_rng(3)
    short = pd.Series(rng.normal(0.001, 0.01, 100), index=pd.bdate_range("2020-01-01", periods=100))
    long = pd.Series(rng.normal(0.001, 0.01, 1000), index=pd.bdate_range("2010-01-01", periods=1000))
    assert metrics.probabilistic_sharpe_ratio(long, 0.0, 252) > metrics.probabilistic_sharpe_ratio(
        short, 0.0, 252
    )


def test_deflated_sharpe_penalises_more_trials():
    rng = np.random.default_rng(5)
    r = pd.Series(rng.normal(0.0012, 0.01, 1200), index=pd.bdate_range("2015-01-01", periods=1200))
    few = metrics.deflated_sharpe_ratio(r, n_trials=1, ppy=252)["dsr"]
    many = metrics.deflated_sharpe_ratio(r, n_trials=500, ppy=252)["dsr"]
    assert many < few


def test_stationary_bootstrap_ci_brackets_statistic():
    rng = np.random.default_rng(11)
    r = pd.Series(rng.normal(0.0005, 0.01, 1500), index=pd.bdate_range("2015-01-01", periods=1500))
    ci = metrics.stationary_bootstrap_ci(
        r, lambda a: float(a.mean() / a.std(ddof=1) * np.sqrt(252)), n_boot=400, seed=1
    )
    assert ci["lo"] <= ci["stat"] <= ci["hi"]


def test_topk_dropout_replaces_only_n_drop():
    scores = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    eligible = np.ones(5, dtype=bool)
    held = {2, 3, 4}  # ranks 3,4,5 -> worst
    w = topk_dropout_weights(scores, eligible, held, top_k=3, n_drop=1)
    assert len(w) == 3
    assert 0 in w, "best name must be bought"
    assert 4 not in w, "worst holding must be dropped"


# --------------------------------------------------------------------------
# integration: the engine must not read beyond t
# --------------------------------------------------------------------------

def test_backtest_is_causal_under_future_perturbation():
    """Rewriting prices strictly *after* the test end must not change NAV."""
    cal = make_calendar(300)
    codes = [f"S{i}" for i in range(8)]
    p = make_panel(cal, codes, seed=42)
    sig = pd.DataFrame(np.random.default_rng(1).normal(size=(len(cal), len(codes))),
                       index=cal, columns=codes)
    cfg = BacktestConfig(spec=PortfolioSpec(top_k=3, n_drop=1, signal_lag=1),
                         enforce_capacity=False)

    def run(frames):
        return run_backtest(sig, eligible=pd.DataFrame(True, index=cal, columns=codes),
                            change=None, factor=frames["factor"],
                            amount=frames["close_adj"] * frames["volume"],
                            open_adj=frames["open_adj"], close_adj=frames["close_adj"], config=cfg)

    base = run(p)
    cut = 200
    q = {k: v.copy() for k, v in p.items()}
    for k in q:
        q[k].iloc[cut + 2 :] *= 3.0
    pert = run(q)
    pd.testing.assert_series_equal(base.nav.iloc[: cut + 2], pert.nav.iloc[: cut + 2])


@pytest.mark.parametrize("field", ["close", "eligible", "amount"])
def test_open_orders_ignore_information_after_the_open(field):
    dates = make_calendar(5)
    frame = lambda value: pd.DataFrame(value, index=dates, columns=["SH600000"])
    close, op, factor, amount, eligible = frame(10.0), frame(10.0), frame(1.0), frame(100000.0), frame(True)
    signal = frame(1.0)
    config = BacktestConfig(
        spec=PortfolioSpec(top_k=1, n_drop=0, max_weight=1.0, participation_limit=0.1),
        cost=CostModel(0.0, 0.0, 0.0, 0.0), initial_cash=10000,
    )
    seen = []

    def weights(i, scores, mask, held, nav):
        seen.append((i, nav))
        return {0: 1.0} if mask[0] else {}

    def run():
        return run_backtest(signal, close_adj=close, open_adj=op, factor=factor,
                            amount=amount, eligible=eligible, config=config, weight_fn=weights)

    original = run()
    original_seen = seen.copy()
    seen.clear()
    {"close": close, "eligible": eligible, "amount": amount}[field].iloc[1, 0] = {
        "close": 11.0, "eligible": False, "amount": 0.0,
    }[field]
    changed = run()
    assert original.n_holdings.iloc[1] == changed.n_holdings.iloc[1] == 1
    assert original.turnover.iloc[1] == changed.turnover.iloc[1]
    assert original.blocked_buys.iloc[1] == changed.blocked_buys.iloc[1] == 0
    assert original_seen[0] == seen[0] == (0, 10000.0)


def test_open_execution_rejects_daily_close_return():
    dates = make_calendar(3)
    frame = pd.DataFrame(10.0, index=dates, columns=["SH600000"])
    with pytest.raises(ValueError, match="daily close returns are future information"):
        run_backtest(frame, close_adj=frame, open_adj=frame, factor=frame / 10,
                     amount=frame * 10000, change=frame * 0)


def test_open_limit_uses_opening_gap():
    dates = make_calendar(3)
    close = pd.DataFrame(10.0, index=dates, columns=["SH600000"])
    op = close.copy()
    op.iloc[1, 0] = 11.0
    result = run_backtest(close, close_adj=close, open_adj=op, factor=close / 10,
                          amount=close * 10000,
                          config=BacktestConfig(spec=PortfolioSpec(top_k=1, max_weight=1.0)))
    assert result.blocked_buys.iloc[1] == 1
    assert result.n_holdings.iloc[1] == 0


def test_weight_callback_does_not_see_current_close_valuation():
    dates = make_calendar(4)
    close = pd.DataFrame(10.0, index=dates, columns=["SH600000"])
    op = close.copy()
    close.iloc[2, 0] = 100.0
    seen = []

    def weights(i, scores, mask, held, nav):
        seen.append((i, nav))
        return {0: 1.0}

    run_backtest(op, close_adj=close, open_adj=op, factor=op / 10, amount=op * 10000,
                 config=BacktestConfig(spec=PortfolioSpec(top_k=1, max_weight=1.0),
                                       cost=CostModel(0.0, 0.0, 0.0, 0.0), initial_cash=10000),
                 weight_fn=weights)
    assert seen[1] == (1, 10000.0)


def test_minimum_commission_is_charged_per_stock_order():
    dates = make_calendar(3)
    frame = pd.DataFrame(10.0, index=dates, columns=["A", "B", "C", "D"])
    result = run_backtest(frame, close_adj=frame, open_adj=frame, factor=frame / 10,
                          amount=frame * 10000,
                          config=BacktestConfig(
                              spec=PortfolioSpec(top_k=4, n_drop=0, max_weight=None),
                              initial_cash=10000, cost=CostModel(0.0005, 0.0015, 5.0, 0.0)))
    assert result.n_holdings.iloc[1] == 4
    assert result.cost.iloc[1] == 20 / 10000
    assert result.nav.iloc[1] == 9980
    assert result.trades.fee_cny.sum() == 20
    assert result.cash.iloc[-1] == 10000 + result.trades.cash_change_cny.sum()


def test_writeoff_on_last_day_is_in_nav_not_fees():
    dates = make_calendar(5)
    close = pd.DataFrame(10.0, index=dates, columns=["A"])
    op = close.copy()
    close.iloc[2:] = np.nan
    op.iloc[2:] = np.nan
    result = run_backtest(pd.DataFrame(1.0, index=dates, columns=["A"]),
                          close_adj=close, open_adj=op, factor=pd.DataFrame(1., index=dates, columns=["A"]),
                          amount=pd.DataFrame(100000., index=dates, columns=["A"]),
                          config=BacktestConfig(
                              spec=PortfolioSpec(top_k=1, n_drop=0, max_weight=1., risk_degree=1.),
                              initial_cash=10000, cost=CostModel(0., 0., 0., 0.),
                              delist_confirm_days=2, enforce_capacity=False))
    assert result.nav.iloc[-1] == 0
    assert result.n_holdings.iloc[-1] == 0
    assert result.weights.iloc[-1].sum() == 0
    assert result.writeoff_loss.iloc[-1] == 10000
    assert result.cost.sum() == 0


def test_capacity_trimming_preserves_hundred_share_lots():
    dates = make_calendar(3)
    frame = pd.DataFrame(10.0, index=dates, columns=["A"])
    # Cap is 1500 CNY, but the exchange permits 100 shares (1000 CNY), not 150.
    result = run_backtest(frame, close_adj=frame, open_adj=frame, factor=frame / 10,
                          amount=frame * 1500,
                          config=BacktestConfig(
                              spec=PortfolioSpec(top_k=1, n_drop=0, max_weight=1., participation_limit=0.1),
                              initial_cash=10000, cost=CostModel(0., 0., 0., 0.)))
    assert result.turnover.iloc[1] == 0.1
    assert result.trades.raw_shares.iloc[0] == 100


def test_cash_sizing_preserves_lots_and_pays_each_fee():
    dates = make_calendar(3)
    frame = pd.DataFrame(10.0, index=dates, columns=["A", "B"])
    result = run_backtest(frame, close_adj=frame, open_adj=frame, factor=frame / 10,
                          amount=frame * 10000,
                          config=BacktestConfig(
                              spec=PortfolioSpec(top_k=2, n_drop=0, max_weight=1., risk_degree=1.),
                              initial_cash=10000, cost=CostModel(0., 0., 5., 0.)))
    assert result.turnover.iloc[1] == 0.8
    assert result.cost.iloc[1] == 10 / 10000
    assert result.meta["min_cash"] == 1990
    np.testing.assert_allclose(result.trades.raw_shares / 100, np.round(result.trades.raw_shares / 100))


@pytest.mark.parametrize("mode", ["target_weights", "set_change"])
def test_daily_weight_limit_sells_whole_lots_between_rebalances(mode):
    dates = make_calendar(4)
    price = pd.DataFrame([10., 10., 10.9, 10.9], index=dates, columns=["SH600000"])
    result = run_backtest(price * 0 + 1, close_adj=price, open_adj=price,
                         factor=price * 0 + 1, amount=price * 0 + 1e7,
                         config=BacktestConfig(
                             spec=PortfolioSpec(top_k=1, max_weight=.15, risk_degree=1.,
                                                rebalance_mode=mode),
                             initial_cash=100000, cost=CostModel(0., 0., 0., 0.),
                             rebalance_every=5, enforce_weight_limit=True))
    assert list(result.trades.raw_shares) == [1500., -200.]
    assert result.trades.date.iloc[-1] == dates[2]
    assert result.cash.iloc[-1] == pytest.approx(87180.)
    assert result.weights.iloc[2, 0] <= .15
    assert result.meta["weight_limit_unresolved_at_execution_days"] == 0


def test_suspended_overweight_position_is_reported_and_sold_on_resumption():
    dates = make_calendar(4)
    close = pd.DataFrame([10., 10.9, np.nan, 10.9], index=dates, columns=["SH600000"])
    op = pd.DataFrame([10., 10., np.nan, 10.9], index=dates, columns=close.columns)
    result = run_backtest(op * 0 + 1, close_adj=close, open_adj=op,
                         factor=pd.DataFrame(1., index=dates, columns=close.columns),
                         amount=pd.DataFrame(1e7, index=dates, columns=close.columns),
                         config=BacktestConfig(
                             spec=PortfolioSpec(top_k=1, max_weight=.15, risk_degree=1.),
                             initial_cash=100000, cost=CostModel(0., 0., 0., 0.),
                             rebalance_every=5, enforce_weight_limit=True))
    assert result.meta["weight_limit_unresolved_at_execution_days"] == 1
    assert list(result.trades.raw_shares) == [1500., -200.]
    assert result.trades.date.iloc[-1] == dates[3]
    assert result.weights.iloc[2, 0] > .15
    assert result.weights.iloc[3, 0] <= .15


def test_capacity_can_leave_weight_limit_unresolved():
    dates = make_calendar(4)
    price = pd.DataFrame([10., 10., 10.9, 10.9], index=dates, columns=["SH600000"])
    amount = price * 0 + 1e7
    amount.iloc[1:] = 12000.  # only one 100-share sale permitted each day
    result = run_backtest(price * 0 + 1, close_adj=price, open_adj=price,
                         factor=price * 0 + 1, amount=amount,
                         config=BacktestConfig(
                             spec=PortfolioSpec(top_k=1, max_weight=.15, risk_degree=1., participation_limit=.1),
                             initial_cash=100000, cost=CostModel(0., 0., 0., 0.),
                             rebalance_every=5, enforce_weight_limit=True))
    assert list(result.trades.raw_shares) == [1500., -100., -100.]
    assert result.weights.iloc[2, 0] > .15
    assert result.weights.iloc[3, 0] <= .15
    assert result.meta["weight_limit_unresolved_at_execution_days"] == 1
    assert result.meta["weight_limit_blocked_position_days"]["capacity_trimmed"] == 1


def test_limit_down_risk_sale_waits_until_next_tradable_session():
    dates = make_calendar(4)
    codes = ["SH600000"] + [f"SH68800{i}" for i in range(5)]
    prices = pd.DataFrame(10., index=dates, columns=codes)
    prices.iloc[2:, 0] = 9.
    prices.iloc[2:, 1:] = 6.4
    result = run_backtest(prices * 0 + 1, close_adj=prices, open_adj=prices,
                         factor=prices * 0 + 1, amount=prices * 0 + 1e7,
                         config=BacktestConfig(
                             spec=PortfolioSpec(top_k=6, max_weight=.15, risk_degree=1., n_drop=0),
                             initial_cash=100000, cost=CostModel(0., 0., 0., 0.),
                             rebalance_every=5, enforce_weight_limit=True))
    assert not (result.trades.date == dates[2]).any()
    assert result.weights.iloc[2, 0] > .15
    assert result.weights.iloc[3, 0] <= .15
    assert result.trades.raw_shares.iloc[-1] == -400.
    assert result.meta["weight_limit_blocked_position_days"]["limit_down"] == 1
    assert result.meta["weight_limit_unresolved_at_execution_days"] == 1


def test_risk_sale_cannot_use_close_after_execution():
    dates = make_calendar(4)
    prices = pd.DataFrame([10., 10., 10.9, 10.9], index=dates, columns=["SH600000"])
    def run(close):
        return run_backtest(prices * 0 + 1, close_adj=close, open_adj=prices,
                            factor=prices * 0 + 1, amount=prices * 0 + 1e7,
                            config=BacktestConfig(
                                spec=PortfolioSpec(top_k=1, max_weight=.15, risk_degree=1.),
                                initial_cash=100000, cost=CostModel(0., 0., 0., 0.),
                                rebalance_every=5, enforce_weight_limit=True))
    base = run(prices)
    changed = prices.copy()
    changed.iloc[2, 0] = 100.
    altered = run(changed)
    pd.testing.assert_frame_equal(base.trades[base.trades.date <= dates[2]],
                                  altered.trades[altered.trades.date <= dates[2]])


def drawdown_budget_replay(prices, *, close=None, mode="target_weights"):
    return run_backtest(prices * 0 + 1, close_adj=prices if close is None else close,
                        open_adj=prices, factor=prices * 0 + 1, amount=prices * 0 + 1e7,
                        weight_fn=lambda i, scores, mask, held, nav: {0: .95},
                        config=BacktestConfig(
                            spec=PortfolioSpec(top_k=1, max_weight=1., risk_degree=.95,
                                               rebalance_mode=mode),
                            initial_cash=100000, cost=CostModel(0., 0., 0., 0.),
                            rebalance_every=5, drawdown_limits=(.08, .10), enforce_capacity=False))


@pytest.mark.parametrize("mode", ["target_weights", "set_change"])
def test_drawdown_budget_halves_then_exits_and_stays_paused(mode):
    dates = make_calendar(7)
    prices = pd.DataFrame([10., 10., 9.1, 8.8, 8.8, 12., 12.], index=dates, columns=["SH600000"])
    result = drawdown_budget_replay(prices, mode=mode)
    assert list(result.drawdown_state) == [0, 0, 0, 1, 2, 2, 2]
    assert list(result.trades.raw_shares) == [9500., -4800., -4700.]
    assert result.decision_drawdown.iloc[2] == 0.
    assert result.decision_drawdown.iloc[3] == pytest.approx(.0855)
    assert result.weights.iloc[3, 0] <= .475
    assert (result.n_holdings.iloc[4:] == 0).all()
    np.testing.assert_allclose(result.nav.iloc[4:], 88600., atol=.005, rtol=0)


def test_drawdown_half_budget_does_not_repeatedly_halve_existing_holdings():
    dates = make_calendar(8)
    prices = pd.DataFrame([10., 10.] + [9.1] * 6, index=dates, columns=["SH600000"])
    result = drawdown_budget_replay(prices)
    assert list(result.trades.raw_shares) == [9500., -4800.]
    assert (result.drawdown_state.iloc[3:] == 1).all()
    np.testing.assert_allclose(result.weights.iloc[3:, 0], result.weights.iloc[3, 0])


@pytest.mark.parametrize("restriction", ["limit_down", "suspended"])
def test_drawdown_exit_retries_blocked_sales_and_never_reopens(restriction):
    dates = make_calendar(6)
    close = pd.DataFrame([10., 10., 8.8, 7.92, 7.92, 12.], index=dates, columns=["SH600000"])
    op = close.copy()
    if restriction == "suspended":
        op.iloc[3, 0] = np.nan
        close.iloc[3, 0] = np.nan
        op.iloc[4, 0] = close.iloc[4, 0] = 8.8
    result = drawdown_budget_replay(op, close=close)
    assert list(result.drawdown_state) == [0, 0, 0, 2, 2, 2]
    assert result.n_holdings.iloc[3] == 1
    assert result.n_holdings.iloc[4] == result.n_holdings.iloc[5] == 0
    assert result.trades.date.iloc[-1] == dates[4]
    assert result.meta["drawdown_unresolved_at_execution_days"] == 1


def test_drawdown_orders_ignore_same_day_close():
    dates = make_calendar(6)
    prices = pd.DataFrame([10., 10., 9.1, 8.8, 8.8, 8.8], index=dates, columns=["SH600000"])
    base = drawdown_budget_replay(prices)
    close = prices.copy()
    close.iloc[3, 0] = 100.
    altered = drawdown_budget_replay(prices, close=close)
    pd.testing.assert_frame_equal(base.trades[base.trades.date <= dates[3]],
                                  altered.trades[altered.trades.date <= dates[3]])
    pd.testing.assert_series_equal(base.drawdown_state.iloc[:4], altered.drawdown_state.iloc[:4])


def test_half_budget_cannot_buy_replacements_when_blocked_sales_leave_excess_exposure():
    dates = make_calendar(4)
    close = pd.DataFrame({"SH600000": [10., 9.1, 8.2, 8.2], "SH600001": [10.] * 4}, index=dates)
    op = close.copy()
    op.iloc[1, 0] = 10.
    weights = lambda i, scores, mask, held, nav: {0 if i == 0 else 1: .95}
    result = run_backtest(close * 0 + 1, close_adj=close, open_adj=op,
                         factor=close * 0 + 1, amount=close * 0 + 1e7,
                         weight_fn=weights, config=BacktestConfig(
                             spec=PortfolioSpec(top_k=1, max_weight=1., risk_degree=.95),
                             initial_cash=100000, cost=CostModel(0., 0., 0., 0.),
                             drawdown_limits=(.08, .10), enforce_capacity=False))
    assert result.drawdown_state.iloc[2] == 1
    assert result.blocked_sells.iloc[2] == 1
    assert not ((result.trades.date == dates[2]) & (result.trades.adjusted_shares > 0)).any()
    assert result.trades.instrument.tolist() == ["SH600000", "SH600000"]


@pytest.mark.parametrize("capacity_restricts_sale", [True, False])
def test_half_budget_replacement_orders_respect_actual_sales_and_nonzero_fees(capacity_restricts_sale):
    dates = make_calendar(3)
    close = pd.DataFrame({"SH600000": [10., 9.1, 9.1], "SH600001": [10.] * 3}, index=dates)
    op = close.copy()
    op.iloc[1, 0] = 10.
    amount = close * 0 + 1e7
    if capacity_restricts_sale:
        amount.iloc[1, 0] = 10000.
    result = run_backtest(close * 0 + 1, close_adj=close, open_adj=op,
                         factor=close * 0 + 1, amount=amount,
                         weight_fn=lambda i, scores, mask, held, nav: {0 if i == 0 else 1: .95},
                         config=BacktestConfig(
                             spec=PortfolioSpec(top_k=1, max_weight=1., risk_degree=.95, participation_limit=.1),
                             initial_cash=100000, cost=CostModel(.0005, .0015, 5., 5.),
                             drawdown_limits=(.08, .10)))
    final_orders = result.trades[result.trades.date == dates[2]]
    assert result.drawdown_state.iloc[-1] == 1
    assert abs(result.cash.iloc[-1] - 100000 - result.trades.cash_change_cny.sum()) < .01
    if capacity_restricts_sale:
        assert final_orders.raw_shares.tolist() == [-100.]
        assert result.meta["drawdown_unresolved_at_execution_days"] == 1
    else:
        assert final_orders.raw_shares.tolist() == [-9500., 4300.]
        assert result.weights.iloc[-1].sum() <= .475
        assert result.meta["drawdown_unresolved_at_execution_days"] == 0
