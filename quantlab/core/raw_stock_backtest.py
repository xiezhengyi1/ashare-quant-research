"""Prototype raw-price A-share simulation for verified cash-dividend-only windows.

No splits, rights issues, restricted shares, mergers or IPO limit exceptions.
Input volumes are raw shares; explicit per-day limit rates are required.
Tax liquidation reserves reduce NAV and buying power. Cash tax timing is modelled.
Transaction rates retain the research aggregate cost convention, not broker billing.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .fund_dividends import DividendBook
from .stock_dividend_tax import StockDividendTax

@dataclass(frozen=True)
class RawStockConfig:
    cost: object
    initial_cash: float=100000.
    lag: int=1
    max_weight: float=.15
    gross_limit: float=.95
    participation: float=.001
    half_drawdown: float=.08
    exit_drawdown: float=.10

def run_raw_stocks(open_px,close_px,volume_shares,targets,limit_rates,events,config):
    dates=close_px.index
    codes=list(close_px.columns)
    opens=open_px.to_numpy(float);closes=close_px.to_numpy(float)
    volumes=volume_shares.to_numpy(float);plans=targets.to_numpy(float)
    limits=limit_rates.to_numpy(float)
    marks=close_px.ffill().to_numpy(float)
    ex_cash=np.zeros_like(closes)
    for event in events:
        if event.ex_date in dates:
            ex_cash[dates.get_loc(event.ex_date),codes.index(event.code)]+=event.per_share
    book=DividendBook(events)
    tax_book=StockDividendTax()
    shares=np.zeros(len(codes),dtype=int)
    exit_requested=np.zeros(len(codes),dtype=bool)
    cash=config.initial_cash;peak=cash;previous_nav=cash;state=0
    daily=[];trades=[];holdings=[]
    cost=config.cost
    def fee(notional,buy):
        rate=cost.buy_cost if buy else cost.sell_cost
        return max(cost.min_cost,notional*rate)+notional*cost.slippage_bps/10000
    for i,date in enumerate(dates):
        day=str(date.date())
        opening_shares=shares.copy()
        credit=book.begin_session(day);cash+=credit
        tax_paid=tax_book.settle(day);cash-=tax_paid
        liability=tax_book.liquidation_liability(day)
        dd=previous_nav/peak-1
        if dd<=-config.exit_drawdown:state=2
        elif dd<=-config.half_drawdown:state=max(state,1)
        if i>0:
            valid=np.isfinite(opens[i])
            execution_mark=np.where(valid,opens[i],marks[i-1]-ex_cash[i])
            nav_open=cash+book.receivable+np.dot(shares,execution_mark)-liability
            values=shares*execution_mark
            t=i-config.lag
            scheduled=t>=0 and np.isfinite(plans[t]).all()
            if scheduled:
                assert (plans[t]>=0).all() and plans[t].sum()<=config.gross_limit+1e-10
                exit_requested=plans[t]==0
                desired=np.minimum(plans[t],config.max_weight)*nav_open*(.5 if state==1 else 1)
            else:
                desired=np.minimum(values,config.max_weight*nav_open)
            desired[exit_requested]=0
            if state==1 and desired.sum()>config.gross_limit*.5*nav_open:
                desired*=config.gross_limit*.5*nav_open/desired.sum()
            if state==2:desired[:]=0
            reference=marks[i-1]-ex_cash[i]
            upper=np.floor(reference*(1+limits[i])*100+.5+1e-10)/100
            lower=np.floor(reference*(1-limits[i])*100+.5+1e-10)/100
            capacity=np.floor(np.nan_to_num(volumes[i-1],nan=0.)*config.participation/100)*100
            # All sells use opening inventory; today's purchases cannot be resold.
            for buy in [False,True]:
                for j,code in enumerate(codes):
                    if not valid[j]:continue
                    price=opens[i,j]
                    difference=desired[j]/price-shares[j]
                    if (difference>0)!=buy or difference==0:continue
                    if buy and price>=upper[j]-.0000001:continue
                    if not buy and price<=lower[j]+.0000001:continue
                    if buy:
                        quantity=int(np.floor(difference/100)*100)
                    elif desired[j]==0:
                        quantity=int(shares[j])
                    elif state>0 or values[j]>config.max_weight*nav_open:
                        quantity=min(int(shares[j]),int(np.ceil(-difference/100)*100))
                    else:
                        quantity=int(np.floor(-difference/100)*100)
                    quantity=min(quantity,int(capacity[j]))
                    if buy:
                        current_value=np.dot(shares,execution_mark)
                        current_nav=cash+book.receivable+current_value-liability
                        gross_cap=config.gross_limit*(.5 if state==1 else 1)
                        while quantity>0:
                            charge=fee(quantity*price,True)
                            after_nav=current_nav-charge
                            affordable=quantity*price+charge<=cash-liability
                            within_single=(shares[j]+quantity)*price<=config.max_weight*after_nav+1e-9
                            within_gross=current_value+quantity*price<=gross_cap*after_nav+1e-9
                            if affordable and within_single and within_gross:break
                            quantity-=100
                    if quantity<=0:continue
                    notional=quantity*price;charge=fee(notional,buy)
                    signed=quantity if buy else -quantity
                    cash_change=-signed*price-charge
                    cash+=cash_change;shares[j]+=signed
                    trades.append(dict(date=day,code=code,shares=signed,price=price,fee=charge,cash_change=cash_change))
            assert cash>=-1e-8 and (shares>=0).all()
        for j,code in enumerate(codes):
            tax_book.change_at_close(day,code,int(shares[j]-opening_shares[j]))
        for number,event in enumerate(events):
            if event.record_date==day:
                tax_book.record_dividend(str(number),day,event.code,event.per_share,event.payment_date,event.ex_date)
        sale_tax=tax_book.settle(day);cash-=sale_tax;tax_paid+=sale_tax
        liability=tax_book.liquidation_liability(day)
        assert cash>=-1e-8
        book.record_close(day,dict(zip(codes,shares)))
        market_value=np.dot(shares,marks[i])
        gross_nav=cash+book.receivable+market_value
        nav=gross_nav-liability
        daily.append(dict(date=day,nav=nav,gross_nav=gross_nav,tax_liability=liability,tax_paid=tax_paid,cash=cash,receivable=book.receivable,dividend_cash=credit,risk=state,exposure=market_value/nav))
        holdings.append(shares.copy())
        previous_nav=nav;peak=max(peak,nav)
    return dict(daily=pd.DataFrame(daily).set_index('date'),positions=pd.DataFrame(holdings,index=dates,columns=codes),trades=pd.DataFrame(trades,columns=['date','code','shares','price','fee','cash_change']),dividends=pd.DataFrame(book.journal),tax_journal=pd.DataFrame(tax_book.journal))
