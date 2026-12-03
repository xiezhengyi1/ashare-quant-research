"""Independently reconcile a second-round detailed ledger.

Checks arithmetic, dated share movements and trading conventions. Market marks,
corporate-action completeness, tax journal correctness, and execution prices
are not independently sourced or verified by this script.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def verify(directory, provider=None, actions_path=None):
    daily = pd.read_csv(directory / 'main_daily.csv', parse_dates=['date']).set_index('date')
    positions = pd.read_csv(directory / 'main_positions.csv', index_col=0, parse_dates=True)
    trades = pd.read_csv(directory / 'main_trades.csv', parse_dates=['date', 'signal_date'])
    shares = pd.read_csv(directory / 'main_share_journal.csv', parse_dates=['date'])
    assert daily.index.equals(positions.index) and daily.index.is_unique and daily.index.is_monotonic_increasing
    assert trades.date.is_monotonic_increasing
    assert set(trades.side).issubset({'buy', 'sell'})
    assert (trades.shares > 0).all() and (trades.shares == np.floor(trades.shares)).all()
    assert (trades.price > 0).all()
    np.testing.assert_allclose(trades.notional, trades.shares * trades.price, atol=1e-7, rtol=1e-12)
    np.testing.assert_allclose(trades.commission, 5, atol=1e-8)
    np.testing.assert_allclose(trades.stamp_duty, np.where(trades.side == 'sell', trades.notional * .0005, 0), atol=1e-8)
    np.testing.assert_allclose(trades.transfer_fee, trades.notional * .00001, atol=1e-8)
    np.testing.assert_allclose(trades.slippage, trades.notional * .0005, atol=1e-8)
    components = trades[['commission', 'stamp_duty', 'transfer_fee', 'slippage']].sum(axis=1)
    np.testing.assert_allclose(trades.fee, components, atol=1e-8)
    np.testing.assert_allclose(trades.cash_change, np.where(trades.side == 'sell', trades.notional, -trades.notional) - components, atol=1e-8)
    np.testing.assert_allclose(daily.nav, daily.cash + daily.market_value + daily.receivable - daily.tax_liability, atol=1e-6)
    np.testing.assert_allclose(daily.cash, 200000 + trades.groupby('date').cash_change.sum().reindex(daily.index, fill_value=0).cumsum() + (daily.dividend_cash - daily.tax_paid).cumsum(), atol=1e-6)
    holdings = pd.Series(0, index=positions.columns, dtype='int64')
    locked = holdings.copy()
    locked_history = []
    dates = daily.index
    for date in dates:
        accrued = shares[(shares.date == date) & (shares.kind == 'accrue')]
        for event in accrued.itertuples():
            locked[event.code] += int(event.shares)
        listed = shares[(shares.date == date) & (shares.kind == 'list')]
        for event in listed.itertuples():
            holdings[event.code] += int(event.shares)
            locked[event.code] -= int(event.shares)
            assert locked[event.code] >= 0
        available = holdings.copy()
        today = trades[trades.date == date]
        for trade in today.itertuples():
            assert trade.signal_date == dates[dates.get_loc(date) - 1] and dates.get_loc(date) > 0
            code, amount = trade.code, int(trade.shares)
            star = code.startswith(('SH688', 'SH689'))
            if trade.side == 'sell':
                assert available[code] >= amount
                if star:
                    assert amount >= 200 or amount == holdings[code]
                else:
                    assert amount % 100 == 0 or amount == holdings[code]
                holdings[code] -= amount
                available[code] -= amount
            else:
                assert amount >= 200 if star else amount % 100 == 0
                holdings[code] += amount
        np.testing.assert_array_equal(holdings.to_numpy(), positions.loc[date].to_numpy())
        assert (holdings >= 0).all()
        assert int(((holdings + locked) > 0).sum()) == daily.loc[date, 'holdings']
        locked_history.append(locked.copy())
    errors = {'nav': float((daily.nav - (daily.cash + daily.market_value + daily.receivable - daily.tax_liability)).abs().max()),
              'cash': float((daily.cash - (200000 + trades.groupby('date').cash_change.sum().reindex(daily.index, fill_value=0).cumsum() + (daily.dividend_cash - daily.tax_paid).cumsum())).abs().max()),
              'fee': float((trades.fee - components).abs().max())}
    if provider is not None:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
        from quantlab.core.io import Panel
        panel = Panel(provider)
        codes = positions.columns.tolist()
        close = panel.load('close', codes=codes).loc[dates].astype(float)
        factor = panel.load('factor', codes=codes).loc[dates].astype(float)
        volume = panel.load('volume', codes=codes).loc[dates]
        raw = close.div(factor).round(2)
        actions = pd.read_csv(actions_path)
        actions['code'] = actions.SECUCODE.str[-2:] + actions.SECUCODE.str[:6]
        actions['date'] = pd.to_datetime(actions.EX_DIVIDEND_DATE)
        actions['record'] = pd.to_datetime(actions.EQUITY_RECORD_DATE)
        actions = actions[actions.code.isin(codes) & actions.record.between(dates[0], dates[-1])]
        actions['cash'] = pd.to_numeric(actions.PRETAX_BONUS_RMB) / 10
        actions['ratio'] = (pd.to_numeric(actions.BONUS_RATIO).fillna(0) + pd.to_numeric(actions.IT_RATIO).fillna(0)) / 10
        cash_events = actions.groupby(['date', 'code']).cash.sum().unstack().reindex(index=dates, columns=codes, fill_value=0).fillna(0)
        ratio_events = actions.groupby(['date', 'code']).ratio.sum().unstack().reindex(index=dates, columns=codes, fill_value=0).fillna(0)
        mark = pd.Series(0., index=codes)
        locked_frame = pd.DataFrame(locked_history, index=dates)
        errors['market_value'] = 0.0
        errors['stock_receivable'] = 0.0
        for date in dates:
            fallback = (mark - cash_events.loc[date]).clip(lower=0).div(1 + ratio_events.loc[date])
            mark = raw.loc[date].where(raw.loc[date].gt(0) & volume.loc[date].gt(0), fallback)
            stock_value = float((locked_frame.loc[date] * mark).sum())
            market_value = float(((positions.loc[date] + locked_frame.loc[date]) * mark).sum())
            errors['stock_receivable'] = max(errors['stock_receivable'], abs(stock_value - daily.loc[date, 'stock_receivable']))
            errors['market_value'] = max(errors['market_value'], abs(market_value - daily.loc[date, 'market_value']))
            np.testing.assert_allclose(stock_value, daily.loc[date, 'stock_receivable'], atol=1e-6)
            np.testing.assert_allclose(market_value, daily.loc[date, 'market_value'], atol=1e-6)
    dividends = pd.read_csv(directory / 'main_dividends.csv')
    nonzero = dividends[dividends.amount != 0]
    return {'max_abs_errors_cny': errors,
            'fee_totals_cny': {k: float(v) for k, v in trades[['commission', 'stamp_duty', 'transfer_fee', 'slippage', 'fee']].sum().items()},
            'dividend_nonzero_events': nonzero.groupby('kind').agg(count=('amount', 'size'), amount_cny=('amount', 'sum')).to_dict('index'),
            'share_events_by_kind': shares.kind.value_counts().to_dict(),
            'days': len(daily), 'trades': len(trades), 'share_events': len(shares),
            'checks': ['cash and NAV identity', 'trade fee components', 'trade dates and T+1',
                       'share movements and lot sizes', 'daily holdings count'],
            'valuation_checked': provider is not None,
            'scope_limit': 'Source data, dividend and tax journal completeness, and execution price validity are not independently verified.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--provider', type=Path, required=True)
    parser.add_argument('--actions', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.provider, args.actions), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
