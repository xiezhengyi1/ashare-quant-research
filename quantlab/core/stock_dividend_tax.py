"""FIFO dividend-tax calculation for unrestricted exchange-bought A shares.

Input changes are end-of-day net share changes, not individual intraday fills.
No share splits, restricted shares, transfers or corporate reorganizations.
Tax cash timing is a simulation convention: later of disposal and dividend pay
date, settled at the next begin_session call. It is not broker settlement data.
"""
from dataclasses import dataclass,field
import pandas as pd

def tax_rate(acquired,sold):
    acquired=pd.Timestamp(acquired);sold=pd.Timestamp(sold)
    assert sold>=acquired
    if sold<=acquired+pd.DateOffset(months=1):return .20
    if sold<=acquired+pd.DateOffset(years=1):return .10
    return 0.

@dataclass
class Lot:
    code:str
    acquired:str
    quantity:int
    claims:list=field(default_factory=list)

class StockDividendTax:
    def __init__(self):
        self.lots=[]
        self.pending=[]
        self.journal=[]

    def change_at_close(self,date,code,net_shares):
        assert isinstance(net_shares,int)
        if net_shares>0:
            self.lots.append(Lot(code,date,net_shares))
            return
        quantity=-net_shares
        assert sum(l.quantity for l in self.lots if l.code==code)>=quantity
        for lot in self.lots:
            if lot.code!=code or quantity==0:continue
            sold=min(quantity,lot.quantity)
            for claim in lot.claims:
                taxable=min(sold,claim['remaining'])
                amount=taxable*claim['per_share']*tax_rate(lot.acquired,date)
                claim['remaining']-=taxable
                entry=dict(code=code,acquired=lot.acquired,sold=date,shares=taxable,
                    dividend_id=claim['id'],rate=tax_rate(lot.acquired,date),tax=amount,
                    ex_date=claim['ex_date'],
                    due_date=max(date,claim['payment_date']))
                self.pending.append(entry)
                self.journal.append(entry.copy())
            lot.quantity-=sold
            quantity-=sold

    def record_dividend(self,event_id,date,code,per_share,payment_date,ex_date):
        assert per_share>=0 and date<ex_date<=payment_date
        for lot in self.lots:
            if lot.code==code and lot.quantity:
                lot.claims.append(dict(id=event_id,remaining=lot.quantity,
                    per_share=per_share,payment_date=payment_date,ex_date=ex_date))

    def liquidation_liability(self,date):
        unrealized=sum(claim['remaining']*claim['per_share']*tax_rate(lot.acquired,date)
            for lot in self.lots for claim in lot.claims if claim['ex_date']<=date)
        realized=sum(row['tax'] for row in self.pending if row['ex_date']<=date)
        return unrealized+realized

    def settle(self,date):
        due=[r for r in self.pending if r['due_date']<=date]
        self.pending=[r for r in self.pending if r['due_date']>date]
        return sum(r['tax'] for r in due)
