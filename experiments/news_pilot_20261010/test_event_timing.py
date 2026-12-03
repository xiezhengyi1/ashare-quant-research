from experiments.news_pilot_20261010.event_timing import date_only_schedule

def test_date_only_friday_avoids_friday_and_waits_for_next_close():
    calendar=['2025-07-11','2025-07-14','2025-07-15']
    assert date_only_schedule('2025-07-11',calendar)==dict(signal_close_date='2025-07-14',earliest_order_open_date='2025-07-15')

def test_weekend_disclosure_uses_next_two_observed_sessions():
    calendar=['2025-08-29','2025-09-01','2025-09-02']
    assert date_only_schedule('2025-08-30',calendar)==dict(signal_close_date='2025-09-01',earliest_order_open_date='2025-09-02')
