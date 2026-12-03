from quantlab.core.fund_dividends import CashDistribution,DividendBook

def test_real_510300_cash_date_and_ex_dividend_wealth():
    event=CashDistribution('SH510300','2026-01-16','2026-01-19','2026-01-27',.123)
    book=DividendBook([event])
    shares={'SH510300':1000}
    cash=500.
    book.record_close('2026-01-16',shares)
    assert book.receivable==0
    cash+=book.begin_session('2026-01-19')
    assert cash==500 and book.receivable==123
    # A pure ex-dividend price drop does not create a123-yuan trading loss.
    assert abs((cash+1000*(5-.123)+book.receivable)-(500+1000*5))<1e-9
    # Issuer-to-clearing transfer date is not investor buying power.
    cash+=book.begin_session('2026-01-23')
    assert cash==500 and book.receivable==123
    cash+=book.begin_session('2026-01-27')
    assert cash==623 and book.receivable==0

def test_sale_after_record_keeps_right_and_late_buyer_gets_none():
    event=CashDistribution('F','2026-01-16','2026-01-19','2026-01-27',.1)
    seller=DividendBook([event]);buyer=DividendBook([event])
    seller_shares={'F':1000};buyer_shares={'F':0}
    seller.record_close('2026-01-16',seller_shares)
    buyer.record_close('2026-01-16',buyer_shares)
    seller_shares['F']=0;buyer_shares['F']=1000
    seller.begin_session('2026-01-19');buyer.begin_session('2026-01-19')
    assert seller.receivable==100 and buyer.receivable==0
    assert seller.begin_session('2026-01-27')==100
    assert buyer.begin_session('2026-01-27')==0

def test_multiple_entitlements_and_same_day_payment():
    a=CashDistribution('A','2026-01-16','2026-01-19','2026-01-20',.2)
    b=CashDistribution('B','2026-01-19','2026-01-20','2026-01-20',.3)
    book=DividendBook([a,b])
    book.record_close('2026-01-16',{'A':100,'B':200})
    assert book.begin_session('2026-01-19')==0 and book.receivable==20
    book.record_close('2026-01-19',{'A':0,'B':200})
    assert book.begin_session('2026-01-20')==80 and book.receivable==0

def test_cutoff_before_payment_retains_asset_without_cash():
    event=CashDistribution('F','2026-01-16','2026-01-19','2026-01-27',.1)
    book=DividendBook([event]);book.record_close('2026-01-16',{'F':100})
    assert book.begin_session('2026-01-19')==0
    assert book.begin_session('2026-01-20')==0
    assert book.receivable==10

def test_no_distribution_is_identity():
    book=DividendBook([])
    book.record_close('2026-01-16',{'F':100})
    assert book.begin_session('2026-01-19')==0 and book.receivable==0

def test_archived_510300_calendar_against_independent_closed_form():
    import json
    from pathlib import Path
    import pandas as pd
    folder=Path(__file__).resolve().parent
    notices=json.loads((folder/'verified_distribution_notices.json').read_text(encoding='utf-8'))
    records=[r for r in notices if r['code']=='SH510300']
    events=[CashDistribution(**{k:r[k] for k in ['code','record_date','ex_date','payment_date','per_share']}) for r in records]
    quotes=pd.read_csv(folder/'tencent_SH510300_raw.csv',index_col=0)
    book=DividendBook(events);cash=0
    for date,row in quotes.iterrows():
        cash+=book.begin_session(date)
        book.record_close(date,{'SH510300':1000})
        expected_cash=1000*sum(e.per_share for e in events if e.payment_date<=date)
        earned=1000*sum(e.per_share for e in events if e.ex_date<=date)
        assert abs(cash-expected_cash)<1e-9
        assert abs(cash+book.receivable-earned)<1e-9
        assert abs((1000*row['close']+cash+book.receivable)-(1000*row['close']+earned))<1e-9
    assert len(quotes)==668 and len(events)==3
    assert abs(cash-280)<1e-9 and book.receivable==0
