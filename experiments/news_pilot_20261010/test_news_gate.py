import pandas as pd
from quantlab.paper.news_gate import event_permissions

DATES=pd.bdate_range('2026-10-12',periods=30)
REG='2026-10-10T08:00:00+00:00'
EVENT=dict(event_id='one',symbol='A',baseline=False,information_kind='initial_earnings',
           new_information=True,
           first_seen_at='2026-10-12T08:00:00+00:00',reviewed_at='2026-10-12T09:00:00+00:00',
           source_date='2026-10-12',recurring_profit_low_cny=100,recurring_yoy_low=.1)

def test_source_and_review_cannot_enter_prior_close():
    frame=event_permissions(DATES,['A'],REG,[EVENT])
    assert not frame.iloc[0,0] and frame.iloc[1,0]
    assert frame.A.sum()==20 and not frame.iloc[21,0]

def test_late_review_moves_signal_even_when_public_date_is_old():
    event=dict(EVENT,reviewed_at='2026-10-14T08:00:00+00:00')
    frame=event_permissions(DATES,['A'],REG,[event])
    assert not frame.iloc[:3,0].any() and frame.iloc[3,0]

def test_baseline_never_activates():
    assert not event_permissions(DATES,['A'],REG,[dict(EVENT,baseline=True)]).A.any()

def test_repeated_information_does_not_extend_holding_clock():
    repeat=dict(EVENT,event_id='duplicate_economics',new_information=False,
                first_seen_at='2026-10-20T08:00:00+00:00',reviewed_at='2026-10-20T09:00:00+00:00',source_date='2026-10-20')
    pd.testing.assert_frame_equal(event_permissions(DATES,['A'],REG,[EVENT]),
                                  event_permissions(DATES,['A'],REG,[EVENT,repeat]))

def test_negative_update_supersedes_positive_and_future_update_cannot_leak():
    later=dict(EVENT,event_id='two',first_seen_at='2026-10-14T08:00:00+00:00',
               reviewed_at='2026-10-14T09:00:00+00:00',source_date='2026-10-14',
               recurring_yoy_low=-.1,information_kind='earnings_revision')
    frame=event_permissions(DATES,['A'],REG,[EVENT,later])
    assert frame.iloc[1:3,0].all() and not frame.iloc[3:,0].any()
