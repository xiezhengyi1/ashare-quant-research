"""Build an observation-time snapshot from saved iFinD responses; never submit orders."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from quantlab.paper.quality_snapshot import asof_snapshot, rank_quality

ROOT = Path(__file__).resolve().parent
REG = json.loads((ROOT / 'registration.json').read_text(encoding='utf-8'))


def decode(path):
    wrapper = json.loads(path.read_text(encoding='utf-8'))
    payload = json.loads(wrapper['result']['content'][0]['text'])
    assert payload['code'] == 1
    tables = []
    for block in payload['data']['answer'].split('\n\n'):
        lines = [line.strip().strip('|').split('|') for line in block.splitlines()]
        headers = [s.strip() for s in lines[0]]
        rows = [dict(zip(headers, [v.strip() for v in line], strict=True)) for line in lines[2:]]
        tables.append({row['证券代码']: row for row in rows})
    capture = datetime.strptime(wrapper['captured_at'], '%Y-%m-%d %H:%M:%S UTC').replace(tzinfo=timezone.utc)
    return wrapper, payload['data']['indicators_params'], tables, capture


def number(value):
    if value.endswith('亿'):
        return float(value[:-1]) * 1e8
    if value.endswith('万'):
        return float(value[:-1]) * 1e4
    return float(value)


def main():
    records = []
    for batch in range(6):
        financial_path = ROOT / 'raw' / f'financial_{batch}.json'
        market_path = ROOT / 'raw' / f'market_{batch}.json'
        fw, fp, ft, fc = decode(financial_path)
        mw, mp, mt, mc = decode(market_path)
        assert fw['j']['symbols'] == mw['j']['symbols']
        assert fp['定期报告实际披露日期']['报告期'] == REG['financial_period']
        assert fp['净资产收益率ROE(加权,公布值)']['报告期'] == REG['financial_period']
        assert mp['收盘价']['交易日期'] == REG['market_snapshot_date']
        assert mp['收盘价']['复权方式'] == '不复权'
        assert mp['市净率(PB,最新)']['交易日期'] == REG['market_snapshot_date']
        assert mp['所属申万行业']['截止日期'] == REG['market_snapshot_date']
        for table in ft + mt:
            assert set(table) == set(fw['j']['symbols'])
        for symbol in fw['j']['symbols']:
            disclosure, financial = ft[0][symbol], ft[1][symbol]
            industry, market = mt[0][symbol], mt[1][symbol]
            assert financial['日期'] == REG['financial_period']
            assert disclosure['定期报告实际披露日期'] <= fc.strftime('%Y%m%d')
            assert len({x['证券简称'] for x in [disclosure, financial, industry, market]}) == 1
            records.append(dict(
                symbol=symbol, name=financial['证券简称'], financial_period=financial['日期'],
                disclosure_date=disclosure['定期报告实际披露日期'],
                roe=number(financial['净资产收益率ROE(加权,公布值)（单位：%）']),
                cfo=number(financial['经营活动产生的现金流量净额（单位：元）']),
                net_profit=number(financial['归属于母公司所有者的净利润（单位：元）']),
                pb=number(market['市净率(PB,最新)']), close_raw=number(market['收盘价']),
                industry=industry['所属申万行业'], market_date=REG['market_snapshot_date'],
                financial_observed_at=fc.isoformat(), market_observed_at=mc.isoformat(),
                available_at=max(fc, mc).isoformat(),
                original_filing_vintage_verified=False,
                vendor_period_metadata='MRQ_for_profit_and_cashflow; table_explicit_20251231',
                financial_source=str(financial_path.relative_to(ROOT)),
                market_source=str(market_path.relative_to(ROOT)),
            ))
    frame = pd.DataFrame(records)
    assert set(frame.symbol) == set(REG['symbols']) and len(frame) == 30
    decision_at = datetime.now(timezone.utc).isoformat()
    snapshot = asof_snapshot(frame, decision_at)
    assert len(snapshot) == 30
    assert asof_snapshot(frame, '2026-10-09T15:00:00+08:00').empty
    ranked = rank_quality(snapshot)
    frame.to_json(ROOT / 'snapshot.json', orient='records', indent=2, force_ascii=False)
    ranked.to_csv(ROOT / 'rankings.csv', index=False, encoding='utf-8-sig')
    selected = ranked[ranked.target_weight > 0]
    signal = dict(
        status='research_watchlist_not_promoted', decision_at=decision_at,
        available_at=max(frame.available_at),
        price_reference_date=REG['market_snapshot_date'],
        paper_orders_submitted=0, fills=0, realized_performance=None,
        earliest_execution='Only a future tradable quote observed after decision_at; reference close is not a fill',
        data_gate='Verify financial period metadata and selected original filings before paper activation',
        target_cash_weight=float(1-selected.target_weight.sum()),
        selections=selected[['symbol', 'name', 'industry', 'score', 'target_weight']].to_dict('records'),
    )
    (ROOT / 'signal.json').write_text(json.dumps(signal, ensure_ascii=False, indent=2), encoding='utf-8')
    paths = sorted((ROOT / 'raw').glob('*.json')) + [ROOT / 'registration.json', Path(__file__).resolve(),
        ROOT.parent.parent / 'quantlab/paper/quality_snapshot.py']
    provenance = {str(p.relative_to(ROOT.parent.parent)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (ROOT / 'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    print(json.dumps(signal, ensure_ascii=False, indent=2))
    print('exclusions:', ranked.exclusion.value_counts().to_dict())


if __name__ == '__main__':
    main()
