import json
from pathlib import Path

def number(value):
    for suffix,scale in [('万亿',1e12),('亿',1e8),('万',1e4)]:
        if value.endswith(suffix):return float(value[:-len(suffix)])*scale
    return float(value)

ROOT=Path(__file__).resolve().parent
reg=json.loads((ROOT/'registration.json').read_text(encoding='utf-8'))
def tables(path):
    data=json.loads(path.read_text(encoding='utf-8'))['payload']['data']
    out=[]
    for block in data['answer'].split('\n\n'):
        lines=[[s.strip() for s in l.strip().strip('|').split('|')] for l in block.splitlines()]
        out.append({r[0]:dict(zip(lines[0],r,strict=True)) for r in lines[2:]})
    return data,out
records=[]
for date in reg['cutoff_dates']:
    for batch in range(6):
        f,ft=tables(ROOT/'raw'/f'{date}_financial_{batch}.json')
        ind,it=tables(ROOT/'raw'/f'{date}_industry_{batch}.json')
        assert ind['indicators_params']['所属申万行业']['截止日期']==date.replace('-','')
        for symbol,row in ft[1].items():
            assert row['日期']==reg['annual_report_periods'][date]
            records.append(dict(cutoff=date,symbol=symbol,name=row['证券简称'],industry=it[0][symbol]['所属申万行业'],
                roe=number(row['净资产收益率ROE(加权,公布值)（单位：%）']),
                cfo=number(row['经营活动产生的现金流量净额（单位：元）']),
                net_profit=number(row['归属于母公司所有者的净利润（单位：元）']),
                vendor_disclosure=ft[0][symbol]['定期报告实际披露日期'],original_verified=False))
assert len(records)==30
(ROOT/'vendor_records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
print('30 discovery records; original verification required.')
