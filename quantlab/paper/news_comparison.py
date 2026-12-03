"""Shared execution adapter for the registered prospective news comparison."""
import pandas as pd
from quantlab.config import CostModel,PortfolioSpec
from quantlab.core.backtest_actions import BacktestConfig,run_backtest
from quantlab.paper.prospective_quality import frozen_weights
from quantlab.paper.news_gate import gated_weights
from quantlab.paper.ledger_actions import audit_ledger_actions

def compare(protocol,events,close,open_price,factor,amount,eligible,share_conversions):
    dates=close.index
    codes=list(close.columns)
    assert codes==[row['symbol'] for row in protocol['selection']]
    for frame in [open_price,factor,amount,eligible]:
        assert frame.index.equals(dates) and list(frame.columns)==codes
    closes=pd.DatetimeIndex(dates).tz_localize('Asia/Shanghai')+pd.Timedelta(hours=15)
    registered=pd.Timestamp(protocol['registered_at'])
    if not (closes>registered).any():
        return dict(status='awaiting_post_registration_sessions',accounts=[],results={})
    signal=dict(decision_at=protocol['registered_at'],available_at=protocol['registered_at'],selections=protocol['selection'])
    accounts=[]
    results={}
    for variant in ['control','news_gate']:
        for multiplier,lag in [(1,1),(2,1),(1,2)]:
            p=protocol['costs'];risk=protocol['risk']
            cost=CostModel(buy_cost=p['buy']*multiplier,sell_cost=p['sell']*multiplier,
                           min_cost=p['min_commission']*multiplier,slippage_bps=p['slippage_bps']*multiplier)
            config=BacktestConfig(spec=PortfolioSpec(top_k=len(codes),max_weight=risk['max_weight'],
                signal_lag=lag,deal_price='open',risk_degree=risk['gross_limit'],rebalance_mode='target_weights',
                participation_limit=.001),cost=cost,initial_cash=protocol['initial_cash_cny'],
                rebalance_every=1,enforce_weight_limit=True,
                drawdown_limits=(risk['drawdown_half'],risk['drawdown_permanent_exit']),resume_after_flat_sessions=None)
            arguments=dict(rebalance_every=protocol['rebalance_every'],holding_sessions=protocol['holding_sessions'])
            weights=frozen_weights(dates,codes,signal,**arguments) if variant=='control' else gated_weights(dates,codes,signal,events,**arguments)
            def dated_weights(i,scores,eligible_now,held,nav):
                signal_index=i+1-lag
                return weights(signal_index,scores,eligible_now,held,nav) if signal_index>=0 else {0:0.}
            result=run_backtest(close*0+1,close_adj=close,open_adj=open_price,factor=factor,amount=amount,
                eligible=eligible,config=config,weight_fn=dated_weights,share_conversions=share_conversions)
            result.trades=result.trades.astype({name:'float64' for name in ['adjusted_shares','raw_shares','raw_price','notional_cny','fee_cny','cash_change_cny']})
            audit=audit_ledger_actions(result,close,factor,cost,share_conversions)
            key=f'{variant}_cost{multiplier}_lag{lag}'
            results[key]=result
            peak=pd.concat([pd.Series([protocol['initial_cash_cny']]),result.nav.reset_index(drop=True)]).cummax().iloc[1:].to_numpy()
            accounts.append(dict(key=key,variant=variant,cost_multiplier=multiplier,lag=lag,
                net_return=float(result.nav.iloc[-1]/protocol['initial_cash_cny']-1),
                max_drawdown=float((result.nav.to_numpy()/peak-1).min()),trades=len(result.trades),
                fee_cny=float(result.trades.fee_cny.sum()),mean_exposure=float(result.weights.sum(axis=1).mean()),audit=audit))
    return dict(status='replayed_available_sessions_not_qualified',accounts=accounts,results=results)
