"""Independent ledger reconstruction including dated share-swap entitlements."""
import numpy as np
import pandas as pd


def audit_ledger_actions(result,close,factor,cost,share_conversions,confirm_sessions=250):
    assert result.meta['writeoff_recovery_cny']==0
    trades=result.trades
    assert not trades.duplicated(['date','instrument']).any()
    quotes=close.reindex(result.nav.index).astype(np.float32).astype(float)
    marks=quotes.ffill()
    codes=quotes.columns;positions={code:j for j,code in enumerate(codes)}
    changes=trades.pivot(index='date',columns='instrument',values='adjusted_shares').reindex(index=quotes.index,columns=codes).fillna(0)
    flows=trades.groupby('date').cash_change_cny.sum().reindex(quotes.index,fill_value=0)
    cash=result.meta['initial_cash_cny']+flows.cumsum()
    inventory=np.zeros(len(codes));last_quote=np.full(len(codes),-10**9)
    nav=[];losses=[];events=[];deliveries=[]
    for i,day in enumerate(quotes.index):
        for event in share_conversions:
            if pd.Timestamp(event.listed_date)!=day:
                continue
            source=positions[event.source];target=positions[event.target]
            removed=float(inventory[source])
            source_factor=float(np.float32(factor.loc[pd.Timestamp(event.source_factor_date),event.source]))
            target_factor=float(np.float32(factor.loc[day,event.target]))
            received=removed*source_factor*event.ratio/target_factor
            inventory[source]=0
            inventory[target]+=received
            if removed!=0:
                deliveries.append({'date':str(day.date()),'source':event.source,'target':event.target,
                    'source_adjusted_removed':removed,'target_adjusted_added':received})
        delta=changes.loc[day].to_numpy()
        assert np.all(-np.minimum(delta,0)<=inventory+1e-6)
        inventory+=delta
        assert inventory.min()>=-1e-6
        last_quote[quotes.loc[day].notna().to_numpy()]=i
        stale=(inventory>1e-9)&((i-last_quote)>confirm_sessions)
        written=inventory[stale]*marks.loc[day].to_numpy()[stale]
        losses.append(float(written.sum()))
        for j,value in zip(np.flatnonzero(stale),written):
            events.append({'date':str(day.date()),'stock':str(codes[j]),'last_quote':str(quotes.index[last_quote[j]].date()),
                'loss_cny':float(value),'classification':'modelled prolonged quote-gap writeoff, not verified delisting'})
        inventory[stale]=0
        nav.append(float(cash.loc[day]+np.nansum(inventory*marks.loc[day].to_numpy())))
    cash_error=float((cash-result.cash).abs().max())
    nav_error=float(np.max(np.abs(np.array(nav)-result.nav.to_numpy())))
    loss_error=float(np.max(np.abs(np.array(losses)-result.writeoff_loss.to_numpy())))
    assert cash.min()>=-1e-6 and max(cash_error,nav_error,loss_error)<.01
    rates=np.where(trades.adjusted_shares>0,cost.buy_cost,cost.sell_cost)
    fees=np.maximum(trades.notional_cny*rates,cost.min_cost)+trades.notional_cny*cost.slippage_bps/10000
    assert np.allclose(fees,trades.fee_cny)
    recorded=result.meta['share_conversions']
    assert len(recorded)==len(deliveries)
    for expected,actual in zip(deliveries,recorded):
        assert (expected['date'],expected['source'],expected['target'])==(actual['date'],actual['source'],actual['target'])
        assert np.isclose(expected['source_adjusted_removed'],actual['source_adjusted_removed'])
        assert np.isclose(expected['target_adjusted_added'],actual['target_adjusted_added'])
        assert actual['cash_change_cny']==actual['fee_cny']==0
    return {'cash_error':cash_error,'nav_error':nav_error,'writeoff_error':loss_error,'writeoffs':events,
        'conversions':deliveries,'T1_and_conversion_sellability_verified':True,'fees_verified':True}
