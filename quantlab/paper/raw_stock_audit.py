"""Reconstruct raw-stock accounts from trade lots; never calls the engine tax book."""
import numpy as np
import pandas as pd

def audit_raw_stock(result,opens,closes,events,cost,initial_cash):
    dates=closes.index
    codes=list(closes.columns)
    daily=result['daily']
    trades=result['trades']
    changes=pd.DataFrame(0.,index=dates,columns=codes)
    flows=pd.Series(0.,index=dates)
    lots={code:[] for code in codes}
    pieces=[]
    previous=pd.Series(0.,index=codes)
    for date in dates:
        day=str(date.date())
        fills=trades[trades.date==day]
        sold=fills[fills.shares<0].groupby('code').shares.sum()
        assert all(-quantity<=previous[code] for code,quantity in sold.items()),'T+1 violation'
        for fill in fills.itertuples():
            assert fill.price==opens.loc[date,fill.code]
            notional=abs(fill.shares)*fill.price
            expected_fee=max(cost.min_cost,notional*(cost.buy_cost if fill.shares>0 else cost.sell_cost))+notional*cost.slippage_bps/10000
            assert abs(expected_fee-fill.fee)<1e-8
            assert abs(fill.cash_change+fill.shares*fill.price+fill.fee)<1e-8
            changes.loc[date,fill.code]+=fill.shares
            flows.loc[date]+=fill.cash_change
            if fill.shares>0:
                assert fill.shares%100==0
                lots[fill.code].append(dict(acquired=date,remaining=int(fill.shares)))
            else:
                quantity=-int(fill.shares)
                for lot in lots[fill.code]:
                    allocated=min(quantity,lot['remaining'])
                    if allocated:
                        pieces.append(dict(code=fill.code,acquired=lot['acquired'],sold=date,quantity=allocated))
                    lot['remaining']-=allocated;quantity-=allocated
                    if not quantity:break
                assert quantity==0
        previous+=changes.loc[date]
        assert (previous>=0).all()
    for code,items in lots.items():
        pieces.extend(dict(code=code,acquired=lot['acquired'],sold=None,quantity=lot['remaining']) for lot in items if lot['remaining'])
    positions=changes.cumsum()
    np.testing.assert_allclose(positions,result['positions'])
    dividends=pd.Series(0.,index=dates);tax_paid=dividends.copy();receivable=dividends.copy();liability=dividends.copy()
    def rate(acquired,day):
        return .2 if day<=acquired+pd.DateOffset(months=1) else .1 if day<=acquired+pd.DateOffset(years=1) else 0.
    for event in events:
        record,ex,pay=map(pd.Timestamp,[event.record_date,event.ex_date,event.payment_date])
        entitled=[p for p in pieces if p['code']==event.code and p['acquired']<=record and (p['sold'] is None or p['sold']>record)]
        gross=sum(p['quantity'] for p in entitled)*event.per_share
        receivable.loc[(dates>=ex)&(dates<pay)]+=gross
        if pay in dates:dividends.loc[pay]+=gross
        for piece in entitled:
            value=piece['quantity']*event.per_share
            sold=piece['sold']
            settlement=max(sold,pay) if sold is not None else None
            if settlement is not None and settlement<=dates[-1]:
                settle_date=dates[dates.searchsorted(settlement)]
                tax_paid.loc[settle_date]+=value*rate(piece['acquired'],sold)
            for day in dates[dates>=ex]:
                if settlement is not None and day>=settlement:continue
                tax_date=day if sold is None or day<sold else sold
                liability.loc[day]+=value*rate(piece['acquired'],tax_date)
    cash=initial_cash+flows.cumsum()+dividends.cumsum()-tax_paid.cumsum()
    gross_nav=cash+receivable+(positions*closes.ffill()).sum(axis=1)
    nav=gross_nav-liability
    errors={}
    for name,expected in [('cash',cash),('receivable',receivable),('dividend_cash',dividends),('tax_paid',tax_paid),('tax_liability',liability),('gross_nav',gross_nav),('nav',nav)]:
        error=float(np.max(np.abs(expected.to_numpy()-daily[name].to_numpy())))
        assert error<1e-6,(name,error)
        errors[name]=error
    return dict(trades=len(trades),lot_pieces=len(pieces),maximum_errors=errors)
