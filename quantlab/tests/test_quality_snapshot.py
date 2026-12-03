import pandas as pd
from quantlab.paper.quality_snapshot import asof_snapshot, rank_quality


def test_report_date_does_not_make_unobserved_revision_available():
    rows = pd.DataFrame([
        dict(symbol='a', financial_period='20251231', market_date='20261009',
             available_at='2026-10-10T06:00:00Z', roe=10),
        dict(symbol='a', financial_period='20251231', market_date='20261009',
             available_at='2026-10-12T06:00:00Z', roe=25),
    ])
    assert asof_snapshot(rows, '2026-10-09T06:00:00Z').empty
    assert asof_snapshot(rows, '2026-10-11T06:00:00Z').roe.tolist() == [10]
    assert asof_snapshot(rows, '2026-10-13T06:00:00Z').roe.tolist() == [25]


def test_industry_and_stock_caps_with_negative_cashflow():
    rows = pd.DataFrame([
        dict(symbol=str(i), roe=30-i, cfo=100, net_profit=50, pb=2,
             industry='electronics' if i < 4 else str(i)) for i in range(10)
    ])
    rows.loc[9, 'cfo'] = -1
    ranked = rank_quality(rows)
    held = ranked[ranked.target_weight > 0]
    assert len(held) == 7
    assert held.groupby('industry').size().max() == 2
    assert held.target_weight.max() <= .15
    assert abs(held.target_weight.sum() - .95) < 1e-12
    assert ranked.set_index('symbol').loc['9', 'exclusion'] == 'nonpositive_or_missing_fundamental'
