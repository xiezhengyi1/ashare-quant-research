"""Bind manually reviewed event facts to the prospectively observed document version."""
import hashlib
import sqlite3
from datetime import datetime

def bind_review(database,review):
    with sqlite3.connect(database) as connection:
        rows=connection.execute('''SELECT first_seen_utc,source_date,body FROM versions
            WHERE symbol=? AND source_id=? AND sha256=?''',
            (review['symbol'],review['source_id'],review['source_sha256'])).fetchall()
    assert len(rows)==1,'Reviewed source version is not in observation journal'
    seen,source_date,body=rows[0]
    assert hashlib.sha256(body).hexdigest()==review['source_sha256']
    assert datetime.fromisoformat(review['reviewed_at']).tzinfo is not None
    assert datetime.fromisoformat(review['reviewed_at'])>=datetime.fromisoformat(seen)
    assert review['period_checked'] and review['units_checked'] and review['prior_disclosures_checked']
    assert review['numeric_evidence'] and review['information_evidence']
    assert review['recurring_profit_low_cny']<=review['recurring_profit_high_cny']
    assert review['prior_year_recurring_profit_cny']>0,'Noncomparable prior profit cannot enter this candidate'
    event={key:review[key] for key in ['event_id','symbol','baseline','information_kind','new_information',
        'reviewed_at','recurring_profit_low_cny']}
    event.update(first_seen_at=seen,source_date=source_date,
        recurring_yoy_low=review['recurring_profit_low_cny']/review['prior_year_recurring_profit_cny']-1)
    return event
