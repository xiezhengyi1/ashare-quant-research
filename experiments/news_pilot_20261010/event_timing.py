"""Conservative date-only timing preview; this does not admit historical features."""
from bisect import bisect_right
import json
from pathlib import Path

def date_only_schedule(disclosure_date, calendar):
    index=bisect_right(calendar,disclosure_date)
    return dict(signal_close_date=calendar[index],earliest_order_open_date=calendar[index+1])

def main():
    out=Path(__file__).resolve().parent
    root=out.parents[1]
    calendar=(root/'data/qlib/cn_data_v2/calendars/day.txt').read_text().splitlines()
    assert calendar==sorted(set(calendar))
    records=json.loads((out/'earnings_records.json').read_text(encoding='utf-8'))
    records+=json.loads((out/'historical_2025/numeric_records.json').read_text(encoding='utf-8'))
    preview=[]
    for row in records:
        timing=date_only_schedule(row['disclosure_date'],calendar)
        assert row['disclosure_date']<timing['signal_close_date']<timing['earliest_order_open_date']
        preview.append(dict(symbol=row['symbol'],source_id=row['source_id'],stage=row['stage'],
            disclosure_date=row['disclosure_date'],**timing,feature_admitted=False,
            exclusion_reason='Historical first version not yet verified'))
    (out/'event_timing_preview.json').write_text(json.dumps(preview,ensure_ascii=False,indent=2),encoding='utf-8')
    print(len(preview),'timing previews; zero admitted features')

if __name__=='__main__':main()
