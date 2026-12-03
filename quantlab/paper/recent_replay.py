"""Registered recent replay using cached iFinD daily tables, never a broker API."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from quantlab.config import CostModel, PortfolioSpec
from quantlab.core.backtest import BacktestConfig, run_backtest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiments/recent_paper_20261010'


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def load_data():
    rows = []
    hashes = {}
    fields = {'开盘价':'open', '收盘价':'close', '成交额':'amount', '复权因子':'factor', '换手率':'turnover'}
    for path in sorted((OUT / 'raw').glob('*.json')):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        payload = json.loads(path.read_text(encoding='utf-8'))
        assert payload['code'] == 1
        table = payload['data']['answer']
        assert '截断' not in table and '省略' not in table
        lines = [line for line in table.splitlines() if line.startswith('|')]
        header = [cell.strip().split('（')[0] for cell in lines[0].strip('|').split('|')]
        for line in lines[2:]:
            cells = [c.strip() for c in line.strip('|').split('|')]
            assert len(cells) == len(header)
            raw = dict(zip(header, cells))
            if not raw['开盘价'] and not raw['成交额']:
                continue  # Source repeats previous close on exchange holidays.
            symbol = raw['证券代码']
            row = {'date':pd.to_datetime(raw['日期'], format='%Y%m%d'), 'symbol':symbol[-2:]+symbol[:6]}
            for label, field in fields.items():
                value = raw[label]
                multiplier = 1e8 if value.endswith('亿') else 1e4 if value.endswith('万') else 1
                row[field] = float(value.rstrip('亿万')) * multiplier
                assert np.isfinite(row[field]) and row[field] > 0
            rows.append(row)
    data = pd.DataFrame(rows).sort_values(['date', 'symbol'])
    assert not data.duplicated(['date','symbol']).any()
    calendar = pd.bdate_range('2026-06-01', '2026-10-09').difference(
        pd.to_datetime(['2026-06-19','2026-09-25', *pd.date_range('2026-10-01','2026-10-07').strftime('%Y-%m-%d')]))
    frames = {field:data.pivot(index='date',columns='symbol',values=field) for field in fields.values()}
    for frame in frames.values():
        assert frame.index.equals(calendar)
        assert frame.shape == (len(calendar), 4) and not frame.isna().any().any()
    data.to_csv(OUT / 'daily_input.csv', index=False)
    save('data_audit.json', {'raw_sha256':hashes, 'rows':len(data), 'sessions':len(calendar),
        'start':str(calendar[0].date()), 'end':str(calendar[-1].date()), 'missing_trading_rows':0,
        'calendar_source':'https://www.sse.com.cn/disclosure/dealinstruc/closed/c/c_20251222_10802510.shtml',
        'price_convention':'adjusted = unadjusted * iFinD factor; total-return approximation, not cash dividend bookkeeping',
        'amount_precision':'Source displays rounded amounts in 亿元; converted to yuan',
        'turnover_denominator':'Vendor turnover definition; denominator metadata not supplied'})
    return frames


def signals(close, turnover):
    above = close.gt(close.rolling(20, min_periods=20).mean())
    return {
        'trend20':above,
        'pullback5':above & close.pct_change(5, fill_method=None).lt(0),
        'turnover_down':close.pct_change(fill_method=None).lt(0) & turnover.gt(turnover.shift(1).rolling(20,min_periods=20).quantile(.9)),
        'control':pd.DataFrame(True, index=close.index, columns=close.columns),
    }


def targets(i, scores, eligible, held, nav):
    selected = np.flatnonzero(eligible & np.isfinite(scores) & (scores > 0))
    return {int(j):.15 for j in selected} if len(selected) else {0:0.0}


def verify(result, close, multiplier):
    trades = result.trades
    assert not trades.duplicated(['date','instrument']).any()
    assert result.cash.min() >= -1e-6
    assert result.meta['writeoff_recovery_cny'] == 0 and result.writeoff_loss.sum() == 0
    cash = 100000 + trades.groupby('date').cash_change_cny.sum().reindex(result.nav.index,fill_value=0).cumsum()
    held = trades.pivot(index='date',columns='instrument',values='adjusted_shares').reindex(
        index=result.nav.index,columns=close.columns).fillna(0).cumsum()
    nav = cash + (held * close.loc[result.nav.index]).sum(axis=1)
    assert (cash-result.cash).abs().max() < .01 and (nav-result.nav).abs().max() < .01
    assert held.min().min() >= -1e-6
    previous = held.shift(1).fillna(0)
    for trade in trades.itertuples():
        if trade.adjusted_shares < 0:
            assert -trade.adjusted_shares <= previous.loc[trade.date,trade.instrument]+1e-6
    rates = np.where(trades.adjusted_shares > 0,.0005,.0015)*multiplier
    fees = np.maximum(trades.notional_cny*rates,5*multiplier)+trades.notional_cny*.0005*multiplier
    assert np.allclose(fees,trades.fee_cny)
    return {'cash_max_error':float((cash-result.cash).abs().max()),'nav_max_error':float((nav-result.nav).abs().max()),'T1_verified':True,'fees_verified':True}


def main():
    reg = json.loads((OUT/'registration.json').read_text(encoding='utf-8'))
    runs = OUT/'runs'
    runs.mkdir()
    frames = load_data()
    close = frames['close']*frames['factor']
    opening = frames['open']*frames['factor']
    candidates = signals(close, frames['turnover'])
    # Causality audit: changing all future prices/turnover must not change earlier signals.
    cut = pd.Timestamp('2026-08-14')
    changed_close = close.copy(); changed_turnover = frames['turnover'].copy()
    changed_close.loc[changed_close.index > cut] *= 3
    changed_turnover.loc[changed_turnover.index > cut] *= 10
    changed = signals(changed_close, changed_turnover)
    for name in candidates:
        pd.testing.assert_frame_equal(candidates[name].loc[:cut], changed[name].loc[:cut])
    dates = close.loc[reg['start']:reg['end']].index
    eligible = pd.DataFrame(True,index=close.index,columns=close.columns)
    results = []
    audits = {}
    for name, candidate in candidates.items():
        for scenario in reg['scenarios']:
            cost, lag = scenario['cost'], scenario['lag']
            config = BacktestConfig(spec=PortfolioSpec(top_k=4,max_weight=.15,signal_lag=lag,
                deal_price='open',risk_degree=.6,rebalance_mode='target_weights',participation_limit=.001),
                cost=CostModel(buy_cost=.0005*cost,sell_cost=.0015*cost,min_cost=5*cost,slippage_bps=5*cost),
                initial_cash=100000,rebalance_every=5,enforce_weight_limit=True,
                drawdown_limits=(.08,.10),resume_after_flat_sessions=None)
            run_id = f'{name}_cost{cost}_lag{lag}'
            result = run_backtest(candidate.loc[dates].astype(float),close_adj=close,open_adj=opening,
                factor=frames['factor'],amount=frames['amount'],eligible=eligible,config=config,weight_fn=targets)
            audits[run_id] = verify(result,close,cost)
            folder = runs/run_id; folder.mkdir()
            result.trades.to_csv(folder/'trades.csv',index=False)
            pd.DataFrame({'nav':result.nav,'cash':result.cash,'returns':result.returns,
                'exposure':result.weights.sum(axis=1),'risk_state':result.drawdown_state}).to_csv(folder/'daily.csv')
            result.weights.to_csv(folder/'weights.csv')
            rows = {'run':run_id,'strategy':name,'cost_multiplier':cost,'lag':lag,
                'total_return':float(result.nav.iloc[-1]/100000-1),'final_nav':float(result.nav.iloc[-1]),
                'max_drawdown':float((result.nav/result.nav.cummax()-1).min()),'trades':len(result.trades),
                'fees':float(result.trades.fee_cny.sum()),'mean_exposure':float(result.weights.sum(axis=1).mean()),
                'paused_days':int(result.drawdown_state.eq(2).sum())}
            results.append(rows)
            print(json.dumps(rows),flush=True)
    pd.DataFrame(results).to_csv(OUT/'comparison.csv',index=False)
    save('verification.json',{'causality_verified':True,'runs':audits,'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    save('latest_signals.json',{'asof':str(dates[-1].date()),'not_orders':True,
        'signals':{name:list(frame.columns[frame.iloc[-1]]) for name,frame in candidates.items()}})


if __name__ == '__main__':
    main()
