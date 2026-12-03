import pytest
from quantlab.core.stock_dividend_tax import StockDividendTax,tax_rate

def test_calendar_month_and_year_boundaries():
    assert tax_rate('2025-01-10','2025-02-10')==.2
    assert tax_rate('2025-01-10','2025-02-11')==.1
    assert tax_rate('2025-01-10','2026-01-10')==.1
    assert tax_rate('2025-01-10','2026-01-11')==0

def test_fifo_uses_old_lot_first_and_record_snapshot():
    book=StockDividendTax()
    book.change_at_close('2025-01-02','A',100)
    book.change_at_close('2026-01-02','A',200)
    book.record_dividend('d','2026-01-05','A',1.,'2026-01-09','2026-01-06')
    book.change_at_close('2026-01-06','A',100)  # Not entitled to prior record-date dividend.
    book.change_at_close('2026-01-12','A',-250)
    assert book.settle('2026-01-12')==pytest.approx(30.)
    book.change_at_close('2026-01-13','A',-150)
    assert book.settle('2026-01-13')==pytest.approx(10.)

def test_disposal_before_payment_waits_for_model_settlement_date():
    book=StockDividendTax()
    book.change_at_close('2026-01-02','A',100)
    book.record_dividend('d','2026-01-05','A',.5,'2026-01-20','2026-01-06')
    book.change_at_close('2026-01-06','A',-100)
    assert book.settle('2026-01-19')==0
    assert book.settle('2026-01-20')==10
    assert book.settle('2026-01-21')==0

def test_multiple_dividends_and_partial_sale():
    book=StockDividendTax()
    book.change_at_close('2026-01-02','A',100)
    book.record_dividend('d1','2026-01-05','A',.5,'2026-01-06','2026-01-06')
    book.change_at_close('2026-01-07','A',-20)
    assert book.settle('2026-01-07')==2
    book.record_dividend('d2','2026-01-08','A',1.,'2026-01-09','2026-01-09')
    book.change_at_close('2026-01-12','A',-80)
    assert book.settle('2026-01-12')==24
