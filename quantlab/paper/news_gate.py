"""Research-only, prospective earnings gate for the frozen seven-stock basket."""
import pandas as pd

def event_permissions(dates, codes, registered_at, events, lifetime=20):
    closes=pd.DatetimeIndex(dates).tz_localize('Asia/Shanghai')+pd.Timedelta(hours=15)
    registered=pd.Timestamp(registered_at)
    allowed=pd.DataFrame(False,index=dates,columns=codes)
    assert len({event['event_id'] for event in events})==len(events)
    prepared=[]
    for event in events:
        if event['baseline']:
            continue
        seen=pd.Timestamp(event['first_seen_at'])
        reviewed=pd.Timestamp(event['reviewed_at'])
        assert seen.tzinfo is not None and reviewed.tzinfo is not None and reviewed>=seen
        assert event['symbol'] in codes
        assert event['information_kind'] in ['initial_earnings','earnings_revision']
        if not event['new_information']:
            continue
        if seen<=registered:
            continue
        available=max(seen,reviewed,registered)
        valid=(closes>available)&(closes.date>pd.Timestamp(event['source_date']).date())
        positions=valid.nonzero()[0]
        if len(positions):
            prepared.append((int(positions[0]),reviewed,event))
    for start,reviewed,event in sorted(prepared,key=lambda item:(item[0],item[1])):
        column=codes.index(event['symbol'])
        # A later reviewed earnings update supersedes the earlier one immediately.
        allowed.iloc[start:,column]=False
        positive=event['recurring_profit_low_cny']>0 and event['recurring_yoy_low']>0
        if positive:
            allowed.iloc[start:start+lifetime,column]=True
    return allowed

def gated_weights(dates,codes,signal,events,rebalance_every=20,holding_sessions=60):
    registered=pd.Timestamp(signal['decision_at'])
    closes=pd.DatetimeIndex(dates).tz_localize('Asia/Shanghai')+pd.Timedelta(hours=15)
    active=closes>registered
    permissions=event_permissions(dates,codes,signal['decision_at'],events)
    targets={codes.index(row['symbol']):row['target_weight'] for row in signal['selections']}
    assert max(targets.values())<=.15 and sum(targets.values())<=.950000001
    def weights(i,scores,eligible,held,nav):
        if not active[i]:return {0:0.}
        age=int(active[:i+1].sum())-1
        if age>=holding_sessions:return {0:0.}
        changed=i==0 or not permissions.iloc[i].equals(permissions.iloc[i-1])
        if age%rebalance_every and not changed:return {}
        return {j:w if eligible[j] and permissions.iloc[i,j] else 0. for j,w in targets.items()}
    return weights
