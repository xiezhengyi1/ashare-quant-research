"""Cash distributions: record-date ownership, ex-date receivable, payment cash.

The account calls begin_session before trading and record_close after trading.
NAV includes receivable; buying power includes only settled cash. Supply events
whose record dates are included in the simulation. Each session is called once.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class CashDistribution:
    code: str
    record_date: str
    ex_date: str
    payment_date: str
    per_share: float

class DividendBook:
    def __init__(self, events):
        self.events=tuple(events)
        self.entitlements={}
        self.outstanding={}
        self.journal=[]

    @property
    def receivable(self):
        return sum(self.outstanding.values())

    def record_close(self, date, shares):
        for event in self.events:
            if event.record_date==date:
                amount=shares[event.code]*event.per_share
                self.entitlements[event]=amount
                self.journal.append(dict(date=date,code=event.code,kind='record',amount=amount))

    def begin_session(self, date):
        cash_credit=0.
        for event in self.events:
            if event.ex_date==date:
                amount=self.entitlements[event]
                self.outstanding[event]=amount
                self.journal.append(dict(date=date,code=event.code,kind='accrue',amount=amount))
        for event in self.events:
            if event.payment_date==date:
                amount=self.outstanding.pop(event)
                cash_credit+=amount
                self.journal.append(dict(date=date,code=event.code,kind='pay',amount=amount))
        return cash_credit
