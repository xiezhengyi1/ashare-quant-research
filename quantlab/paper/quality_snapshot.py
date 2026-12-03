"""Prospective quality/value research; availability is observation time, not report date."""
import numpy as np
import pandas as pd


def asof_snapshot(records: pd.DataFrame, when: str) -> pd.DataFrame:
    available = pd.to_datetime(records.available_at, utc=True)
    rows = records.loc[available <= pd.Timestamp(when)].copy()
    rows['available_at'] = available.loc[rows.index]
    return rows.sort_values(
        ['symbol', 'financial_period', 'market_date', 'available_at']
    ).drop_duplicates('symbol', keep='last').reset_index(drop=True)


def rank_quality(rows: pd.DataFrame) -> pd.DataFrame:
    rows = rows.copy()
    values = rows[['roe', 'cfo', 'net_profit', 'pb']]
    positive = (np.isfinite(values) & (values > 0)).all(axis=1)
    finance = rows.industry.isin(['银行', '非银金融'])
    rows['exclusion'] = np.where(finance, 'financial_sector',
                                 np.where(positive, '', 'nonpositive_or_missing_fundamental'))
    rows['score'] = np.nan
    valid = rows.exclusion.eq('')
    chosen = rows.loc[valid]
    rows.loc[valid, 'score'] = (
        .5 * chosen.roe.rank(pct=True)
        + .25 * (chosen.cfo / chosen.net_profit).clip(upper=2).rank(pct=True)
        + .25 * (1 / chosen.pb).rank(pct=True)
    )
    rows = rows.sort_values(['score', 'symbol'], ascending=[False, True], na_position='last')
    rows['target_weight'] = 0.
    sectors = {}
    count = 0
    for idx, row in rows.iterrows():
        if row.exclusion:
            continue
        if sectors.get(row.industry, 0) == 2:
            rows.at[idx, 'exclusion'] = 'industry_limit'
        elif count == 7:
            rows.at[idx, 'exclusion'] = 'below_top7'
        else:
            rows.at[idx, 'target_weight'] = min(.95 / 7, .15)
            sectors[row.industry] = sectors.get(row.industry, 0) + 1
            count += 1
    return rows.reset_index(drop=True)
