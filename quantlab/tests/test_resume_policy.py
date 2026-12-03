import numpy as np
import pandas as pd
import pytest
from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.backtest import BacktestConfig, run_backtest


def replay(cooldown, suspended=False, repeated_exit=False, rebalance_every=1):
    dates = pd.bdate_range('2020-01-01', periods=65)
    close = pd.DataFrame([10., 10.] + [8.8] * 63, index=dates, columns=['SH600000'])
    if repeated_exit:
        close.iloc[27:] = 6.
    op = close.copy()
    if suspended:
        op.iloc[3:6] = np.nan
        close.iloc[3:6] = np.nan
    return run_backtest(close * 0 + 1, close_adj=close, open_adj=op,
        factor=close * 0 + 1, amount=close * 0 + 1e7,
        weight_fn=lambda i, scores, mask, held, nav: {0: .95},
        config=BacktestConfig(spec=PortfolioSpec(top_k=1, max_weight=1., risk_degree=.95,
            rebalance_mode='target_weights'), initial_cash=100000,
            cost=CostModel(0., 0., 0., 0.), enforce_capacity=False,
            drawdown_limits=(.08, .10), resume_after_flat_sessions=cooldown, rebalance_every=rebalance_every))


@pytest.mark.parametrize('suspended,flat_index', [(False, 3), (True, 6)])
def test_resume_waits_twenty_complete_sessions_after_actual_liquidation(suspended, flat_index):
    result = replay(20, suspended)
    resume_index = flat_index + 21
    assert result.n_holdings.iloc[flat_index:resume_index].eq(0).all()
    assert result.drawdown_state.iloc[flat_index:resume_index].eq(2).all()
    assert result.n_holdings.iloc[resume_index] == 1
    assert result.drawdown_state.iloc[resume_index:].eq(1).all()
    assert result.decision_drawdown.iloc[resume_index] == 0.
    assert result.weights.iloc[resume_index, 0] <= .475
    assert result.nav.iloc[resume_index] < 90000  # account losses are never reset
    assert result.meta['resume_events'] == [dict(flat_date=str(result.nav.index[flat_index].date()),
        resume_date=str(result.nav.index[resume_index].date()), cycle_initial_nav=pytest.approx(88600., abs=.01))]
    buys = result.trades[result.trades.adjusted_shares > 0]
    assert list(buys.date) == [result.nav.index[1], result.nav.index[resume_index]]


def test_legacy_pause_has_no_automatic_resume():
    result = replay(None)
    assert result.n_holdings.iloc[3:].eq(0).all()
    assert result.drawdown_state.iloc[3:].eq(2).all()
    assert result.meta['resume_events'] == []


def test_each_later_exit_requires_its_own_complete_cooldown():
    result = replay(20, repeated_exit=True)
    events = result.meta['resume_events']
    assert [(e['flat_date'], e['resume_date']) for e in events] == [
        (str(result.nav.index[3].date()), str(result.nav.index[24].date())),
        (str(result.nav.index[28].date()), str(result.nav.index[49].date()))]
    assert result.n_holdings.iloc[28:49].eq(0).all()
    assert result.n_holdings.iloc[49] == 1
    assert result.nav.iloc[49] < result.nav.iloc[24]


def test_resume_attempts_half_position_even_outside_regular_twenty_day_rebalance():
    result = replay(20, rebalance_every=20)
    assert (24 - 1) % 20 != 0
    assert result.n_holdings.iloc[3:24].eq(0).all()
    assert result.n_holdings.iloc[24] == 1
    assert result.weights.iloc[24, 0] <= .475
    assert list(result.trades[result.trades.adjusted_shares > 0].date) == [result.nav.index[1], result.nav.index[24]]
