"""Run independent share books on caller-supplied, point-in-time market data.

Predictions: unique MultiIndex (datetime, instrument), model columns and fold.
Market frames: aligned DatetimeIndex x instrument, raw prices and shares;
limits are actual or explicitly documented approximations. Events are
CashDistribution objects with verified dates; unknown payment dates must be
set after the simulation window. Benchmark is a dated level series.
"""
from pathlib import Path

import pandas as pd

from experiments.stock_50pct_20261201.execution_audit.stock_book import StockConfig
from .share_book import run_share_portfolio, ShareDistribution


CONFIG = StockConfig(initial_cash=200_000, lag=1, max_weight=.095, gross_limit=.95)


def run(predictions, model, market, events, share_events, benchmark, folds, output_dir, main_fold=None):
    """Write one model's fold/phase diagnostics and optionally one main ledger.

    market keys: open_raw, close_raw, volume, factor, eligible, upper_limit,
    lower_limit. All frames must share dates and columns; eligibility and score
    use signal-day information only. folds is an explicit ordered sequence.
    main_fold selects the fold for which phase 0 detailed records are retained.
    Caller owns candidate selection and freezes it before supplying test data.
    """
    assert predictions.index.names == ['datetime', 'instrument']
    assert predictions.index.is_unique and model in predictions.columns
    assert set(predictions.fold) == set(folds)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    summaries, unresolved, share_journals = [], [], []
    for fold in folds:
        sample = predictions.loc[predictions.fold == fold]
        dates = sample.index.get_level_values('datetime')
        first, last = dates.min(), dates.max()
        fold_events = [event for event in events if first <= pd.Timestamp(event.record_date) <= last]
        fold_share_events = [event for event in share_events if first <= pd.Timestamp(event.record_date) <= last]
        reference = benchmark.loc[first:last]
        assert reference.index[0] == first and reference.index[-1] == last
        base_return = float(reference.iloc[-1] / reference.iloc[0] - 1)
        for phase in range(5):
            result = run_share_portfolio(predictions, market['open_raw'], market['close_raw'],
                market['volume'], market['factor'], market['eligible'], market['upper_limit'],
                market['lower_limit'], fold_events, model, fold, phase=phase, config=CONFIG, share_distributions=fold_share_events)
            trades = result['trades']
            flagged = result['unresolved_actions'].copy()
            flagged['model'], flagged['fold'], flagged['phase'] = model, fold, phase
            unresolved.append(flagged)
            share_journal = result['share_journal'].copy()
            share_journal['model'], share_journal['fold'], share_journal['phase'] = model, fold, phase
            share_journals.append(share_journal)
            summaries.append(dict(model=model, fold=fold, phase=phase, benchmark_return=base_return,
                excess_return=result['metrics']['net_return'] - base_return,
                trades=len(trades), total_fee=float(trades.fee.sum()), **result['metrics']))
            if fold == main_fold and phase == 0:
                for name in ('daily', 'positions', 'trades', 'dividends', 'tax_journal', 'share_journal', 'unresolved_actions'):
                    result[name].to_csv(output / f'main_{name}.csv', index=name in ('daily', 'positions'))
                sensitivity = []
                for case, config in [('higher_cost', StockConfig(initial_cash=200_000, lag=1, max_weight=.095, gross_limit=.95, commission=10., slippage=.001)),
                                     ('delay_one_session', StockConfig(initial_cash=200_000, lag=2, max_weight=.095, gross_limit=.95))]:
                    scenario = run_share_portfolio(predictions, market['open_raw'], market['close_raw'],
                        market['volume'], market['factor'], market['eligible'], market['upper_limit'],
                        market['lower_limit'], fold_events, model, fold, phase=0, config=config,
                        share_distributions=fold_share_events)
                    sensitivity.append(dict(case=case, **scenario['metrics']))
                pd.DataFrame(sensitivity).to_csv(output / 'main_sensitivity.csv', index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / 'summary.csv', index=False)
    pd.concat(unresolved, ignore_index=True).to_csv(output / 'unresolved_actions.csv', index=False)
    pd.concat(share_journals, ignore_index=True).to_csv(output / 'share_journals.csv', index=False)
    return summary


def prepare(provider, end):
    import numpy as np
    from quantlab.core.io import Panel
    panel = Panel(provider)
    dates = panel.calendar[panel.calendar <= pd.Timestamp(end)]
    codes = panel.codes('csi800_pit')
    fields = panel.load_many(['open', 'close', 'volume', 'factor', 'amount'],
                             market='csi800_pit', codes=codes, end=end)
    active = fields['close'].gt(0) & fields['volume'].gt(0)
    eligible = panel.instruments('csi800_pit').mask(dates, codes) & active & active.cumsum().ge(120) & fields['amount'].rolling(20, min_periods=20).median().ge(50000)
    factor = fields['factor'].astype(float)
    opening = fields['open'].div(factor).round(2)
    closing = fields['close'].div(factor).round(2)
    reference = fields['close'].where(active).ffill().shift().div(factor).round(2)
    rate = pd.Series({code: .20 if code.startswith(('SH688', 'SH689', 'SZ30')) else .10 for code in codes})
    market = dict(open_raw=opening, close_raw=closing, volume=fields['volume'] * factor * 100,
                  factor=factor, eligible=eligible,
                  upper_limit=np.floor(reference.mul(1 + rate) * 100 + .5 + 1e-10) / 100,
                  lower_limit=np.floor(reference.mul(1 - rate) * 100 + .5 + 1e-10) / 100)
    marks = fields['close'].where(active).ffill()
    returns = marks.div(marks.shift()).sub(1).where(eligible.shift(1, fill_value=False))
    benchmark = (1 + returns.mean(axis=1).fillna(0)).cumprod() * 200000
    return market, benchmark


def read_events(path, codes):
    from quantlab.core.fund_dividends import CashDistribution
    actions = pd.read_csv(path)
    actions['code'] = actions.SECUCODE.str[-2:] + actions.SECUCODE.str[:6]
    actions['record_date'] = actions.EQUITY_RECORD_DATE.str[:10]
    actions['ex_date'] = actions.EX_DIVIDEND_DATE.str[:10]
    actions['cash_per_share'] = pd.to_numeric(actions.PRETAX_BONUS_RMB, errors='raise') / 10
    actions = actions.loc[actions.code.isin(codes) & actions.record_date.notna() & actions.ex_date.notna()]
    summed = actions.groupby(['code', 'record_date', 'ex_date'], as_index=False).cash_per_share.sum()
    cash = [CashDistribution(row.code, row.record_date, row.ex_date, '2099-12-31', row.cash_per_share)
            for row in summed.itertuples() if row.cash_per_share > 0]
    actions['bonus_ratio'] = pd.to_numeric(actions.BONUS_RATIO, errors='raise').fillna(0)
    actions['it_ratio'] = pd.to_numeric(actions.IT_RATIO, errors='raise').fillna(0)
    shares = actions.groupby(['code', 'record_date', 'ex_date'], as_index=False)[['bonus_ratio', 'it_ratio']].sum()
    share_events = [ShareDistribution(row.code, row.record_date, row.ex_date, row.bonus_ratio, row.it_ratio)
                    for row in shares.itertuples() if row.bonus_ratio + row.it_ratio > 0]
    return cash, share_events


def main():
    import argparse
    from .signals import NAMES
    parser = argparse.ArgumentParser()
    parser.add_argument('--provider', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--actions', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', choices=NAMES, nargs='+', required=True)
    parser.add_argument('--folds', nargs='+', required=True)
    parser.add_argument('--main-fold')
    args = parser.parse_args()
    predictions = pd.read_pickle(args.predictions)
    end = predictions.index.get_level_values('datetime').max()
    market, benchmark = prepare(args.provider, end)
    events, share_events = read_events(args.actions, market['close_raw'].columns)
    summaries = []
    for model in args.model:
        summaries.append(run(predictions, model, market, events, share_events, benchmark, args.folds,
                             args.output / model, args.main_fold))
        print(f'completed {model}', flush=True)
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(args.output / 'summary.csv', index=False)
    if args.folds == ['A', 'B', 'C']:
        fold_medians = summary.groupby(['model', 'fold'], as_index=False).agg(
            net_return=('net_return', 'median'), max_drawdown=('max_drawdown', 'median'))
        fold_medians.to_csv(args.output / 'fold_medians.csv', index=False)
        ranking = fold_medians.groupby('model', as_index=False).agg(
            worst_fold=('net_return', 'min'), median_return=('net_return', 'median'),
            median_drawdown=('max_drawdown', 'median'))
        ranking.sort_values(['worst_fold', 'median_return', 'median_drawdown', 'model'],
                            ascending=[False, False, False, True]).to_csv(args.output / 'provisional_ranking.csv', index=False)


if __name__ == '__main__':
    main()
