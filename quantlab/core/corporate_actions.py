"""Explicit share-swap events; float entitlements follow the adjusted-share ledger."""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ShareConversion:
    source: str
    target: str
    ratio: float
    announced_at: str
    record_date: str
    listed_date: str
    source_factor_date: str


def prepare_conversions(events,dates,codes,factor):
    by_day={};seen=set()
    for event in events:
        day=pd.Timestamp(event.listed_date)
        if day<dates[0] or day>dates[-1]:
            continue
        assert pd.Timestamp(event.announced_at)<day
        assert pd.Timestamp(event.source_factor_date)<=pd.Timestamp(event.record_date)<day
        assert event.source!=event.target and np.isfinite(event.ratio) and event.ratio>0
        assert (event.source,day) not in seen
        seen.add((event.source,day))
        source_factor=float(np.float32(factor.loc[pd.Timestamp(event.source_factor_date),event.source]))
        target_factor=float(np.float32(factor.loc[day,event.target]))
        assert np.isfinite(source_factor) and source_factor>0
        assert np.isfinite(target_factor) and target_factor>0
        by_day.setdefault(dates.get_loc(day),[]).append((event,codes.index(event.source),codes.index(event.target),source_factor,target_factor))
    return by_day
