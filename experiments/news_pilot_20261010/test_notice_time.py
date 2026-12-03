from datetime import datetime,timezone
from experiments.news_pilot_20261010.normalise_notices import local_date

def test_china_midnight_is_not_previous_utc_date():
    stamp=int(datetime(2026,5,20,16,0,tzinfo=timezone.utc).timestamp()*1000)
    assert local_date(stamp)=='2026-05-21'
