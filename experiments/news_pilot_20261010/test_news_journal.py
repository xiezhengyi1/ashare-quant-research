from datetime import datetime,timezone
from quantlab.paper.news_journal import observe,visible_versions

R=dict(symbol='000938.SZ',source_id='example',source_date='2026-07-11',title='example',url='https://example.test/source')
def utc(day):return datetime(2026,10,day,12,tzinfo=timezone.utc)

def test_old_source_date_does_not_backdate_observation(tmp_path):
    db=tmp_path/'news.sqlite'
    observe(db,R,b'first',utc(10))
    assert visible_versions(db,utc(9))==[]
    assert len(visible_versions(db,utc(10)))==1

def test_repeated_content_preserves_first_seen(tmp_path):
    db=tmp_path/'news.sqlite'
    observe(db,R,b'first',utc(10))
    observe(db,R,b'first',utc(11))
    rows=visible_versions(db,utc(12))
    assert len(rows)==1 and rows[0]['first_seen_utc']==utc(10).isoformat()

def test_revision_is_not_visible_before_it_was_seen(tmp_path):
    db=tmp_path/'news.sqlite'
    observe(db,R,b'first',utc(10))
    observe(db,R,b'changed',utc(12))
    assert len(visible_versions(db,utc(11)))==1
    assert len(visible_versions(db,utc(12)))==2
