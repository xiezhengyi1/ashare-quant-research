from datetime import datetime,timezone
import pytest
from quantlab.paper.news_journal import observe
from quantlab.paper.news_review import bind_review

def example(tmp_path):
    db=tmp_path/'journal.sqlite'
    source=dict(symbol='A',source_id='one',source_date='2026-07-11',title='synthetic',url='https://example.test')
    digest=observe(db,source,b'synthetic only',datetime(2026,10,10,8,tzinfo=timezone.utc))
    review=dict(event_id='event',symbol='A',source_id='one',source_sha256=digest,reviewed_at='2026-10-10T09:00:00+00:00',
        period_checked=True,units_checked=True,prior_disclosures_checked=True,numeric_evidence='synthetic test',
        information_evidence='synthetic test',recurring_profit_low_cny=110,recurring_profit_high_cny=120,
        prior_year_recurring_profit_cny=100,baseline=False,information_kind='initial_earnings',new_information=True,
        first_seen_at='2020-01-01T00:00:00+00:00')
    return db,review

def test_receipt_is_taken_from_journal_not_annotation(tmp_path):
    db,review=example(tmp_path)
    event=bind_review(db,review)
    assert event['first_seen_at']=='2026-10-10T08:00:00+00:00'
    assert event['recurring_yoy_low']==pytest.approx(.1)

def test_unobserved_version_and_backdated_review_rejected(tmp_path):
    db,review=example(tmp_path)
    with pytest.raises(AssertionError):bind_review(db,dict(review,source_sha256='wrong'))
    with pytest.raises(AssertionError):bind_review(db,dict(review,reviewed_at='2026-10-09T09:00:00+00:00'))
