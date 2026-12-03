"""Raw-price comparison; use only with verified cash-dividend-only input windows."""
import pandas as pd
from quantlab.config import CostModel
from quantlab.core.raw_stock_backtest import RawStockConfig,run_raw_stocks
from quantlab.paper.raw_stock_audit import audit_raw_stock
from quantlab.paper.prospective_quality import frozen_weights
from quantlab.paper.news_gate import gated_weights

def compare_raw(protocol,events,open_px,close_px,volume_shares,eligible,limit_rates,distributions):
    dates=close_px.index;codes=list(close_px.columns)
    assert codes==[s['symbol'] for s in protocol['selection']]
    for frame in [open_px,volume_shares,eligible,limit_rates]:
        assert frame.index.equals(dates) and list(frame.columns)==codes
    closes=dates.tz_localize('Asia/Shanghai')+pd.Timedelta(hours=15)
    if not (closes>pd.Timestamp(protocol['registered_at'])).any():
        return dict(status='awaiting_post_registration_sessions',accounts=[],results={})
    signal=dict(decision_at=protocol['registered_at'],available_at=protocol['registered_at'],selections=protocol['selection'])
    accounts=[];results={}
    for variant in ['control','news_gate']:
        args=dict(rebalance_every=protocol['rebalance_every'],holding_sessions=protocol['holding_sessions'])
        fn=frozen_weights(dates,codes,signal,**args) if variant=='control' else gated_weights(dates,codes,signal,events,**args)
        targets=pd.DataFrame(float('nan'),index=dates,columns=codes)
        for i in range(len(dates)):
            weights=fn(i,None,eligible.iloc[i].to_numpy(),set(),0.)
            if weights:
                targets.iloc[i]=0.
                for j,value in weights.items():targets.iloc[i,j]=value
        for multiplier,lag in [(1,1),(2,1),(1,2)]:
            p=protocol['costs'];risk=protocol['risk']
            cost=CostModel(buy_cost=p['buy']*multiplier,sell_cost=p['sell']*multiplier,
                min_cost=p['min_commission']*multiplier,slippage_bps=p['slippage_bps']*multiplier)
            config=RawStockConfig(cost,initial_cash=protocol['initial_cash_cny'],lag=lag,max_weight=risk['max_weight'],
                gross_limit=risk['gross_limit'],half_drawdown=risk['drawdown_half'],exit_drawdown=risk['drawdown_permanent_exit'])
            result=run_raw_stocks(open_px,close_px,volume_shares,targets,limit_rates,distributions,config)
            audit=audit_raw_stock(result,open_px,close_px,distributions,cost,protocol['initial_cash_cny'])
            key=f'{variant}_cost{multiplier}_lag{lag}';daily=result['daily'];nav=daily.nav
            peak=pd.concat([pd.Series([protocol['initial_cash_cny']]),nav.reset_index(drop=True)]).cummax().iloc[1:].to_numpy()
            accounts.append(dict(key=key,net_return=float(nav.iloc[-1]/protocol['initial_cash_cny']-1),
                gross_nav_return=float(daily.gross_nav.iloc[-1]/protocol['initial_cash_cny']-1),
                max_drawdown=float((nav.to_numpy()/peak-1).min()),trades=len(result['trades']),
                tax_paid=float(daily.tax_paid.sum()),ending_tax_liability=float(daily.tax_liability.iloc[-1]),audit=audit))
            results[key]=result
    return dict(status='replayed_available_sessions_not_qualified',accounts=accounts,results=results)
