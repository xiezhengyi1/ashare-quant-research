"""Explicitly reviewed original2023 annual columns; vendor is comparison only."""
import json,hashlib
from datetime import datetime,timezone,timedelta
from pathlib import Path

OUT=Path(__file__).resolve().parent
# ROE percent, operating cash flow CNY, parent profit CNY, published monetary unit scale.
VALUES={
'000002.SZ':(4.91,3912323920.11,12162684368.86,1),
'000063.SZ':(15.19,17405700000,9325800000,1000000),
'000099.SZ':(4.77,583176759.44,239123149.46,1),
'000333.SZ':(22.23,57902611000,33719935000,1000),
'000625.SZ':(16.55,19861466237.56,11327463013.15,1),
'000628.SZ':(18.98,-527288751.94,365937536.58,1),
'000938.SZ':(6.39,-1857228065.80,2103017289.02,1),
'000977.SZ':(9.89,520383388.46,1782784322.91,1),
'000988.SZ':(11.59,1477900981.13,1006897166.90,1),
'002085.SZ':(11.41,2059821949.50,727001244.70,1),
'002130.SZ':(15.00,828072426.36,700483065.29,1),
'002230.SZ':(3.94,349757814.55,657312908.24,1),
'002281.SZ':(8.00,1050171264.84,619329416.51,1),
'002456.SZ':(2.32,-494701341.30,76905014.81,1),
'002463.SZ':(16.84,2243311100,1512538227,1),
'002475.SZ':(21.61,27605060411.16,10952656702.16,1),
'600150.SH':(6.29,18212879253,2957396962.72,1),
'600733.SH':(-83.23,-464897930.20,-5399783744.02,1),
'600900.SH':(13.52,64718720441.75,27238970860.70,1),
'600938.SH':(19.55,209743000000,123843000000,1000000),
'601012.SH':(16.20,8117363683.48,10751425556.38,1),
'601138.SH':(15.63,43083729000,21040193000,1000),
'601857.SH':(11.4,456596000000,161144000000,1000000),
'601888.SH':(13.12,15126419298.22,6713686688.57,1),
'601899.SH':(21.43,36860066015,21119419571,1),
'603019.SH':(10.30,3509828147.53,1835900702.06,1),
'603259.SH':(18.99,13386911778.77,9606749135.07,1),
'603993.SH':(15.00,15542003495.74,8249711872.51,1)
}

def main():
    vendor=json.loads((OUT/'vendor_records.json').read_text(encoding='utf-8'))
    records=[];diffs=[]
    assert set(VALUES)=={r['symbol'] for r in vendor if r['industry'] not in ['银行','非银金融']}
    for v in vendor:
        base=OUT/'filings'/f'{v["cutoff"]}_{v["symbol"][:6]}'
        meta=json.loads(base.with_suffix('.json').read_text(encoding='utf-8'))
        assert hashlib.sha256(base.with_suffix('.pdf').read_bytes()).hexdigest()==meta['pdf_sha256']
        pub=datetime.fromtimestamp(meta['selected']['announcementTime']/1000,timezone(timedelta(hours=8))).date().isoformat()
        assert pub<=v['cutoff']
        row=dict(cutoff=v['cutoff'],symbol=v['symbol'],name=v['name'],industry=v['industry'],source_url=meta['source_url'],publication_date=pub,pdf_sha256=meta['pdf_sha256'])
        if v['symbol'] in VALUES:
            roe,cfo,profit,unit=VALUES[v['symbol']]
            row.update(roe=roe,cfo=cfo,net_profit=profit,source_monetary_unit_scale=unit,extraction='reviewed_original_2023_current_year_Chinese_GAAP_column')
            row['vendor_comparison']={k:row[k]-v[k] for k in ['roe','cfo','net_profit']}
            for k,difference in row['vendor_comparison'].items():
                if abs(difference)>(.0051 if k=='roe' else max(10000,unit)):
                    diffs.append(dict(symbol=v['symbol'],field=k,original=row[k],vendor=v[k],difference=difference))
        else:row['extraction']='excluded_financial_sector'
        records.append(row)
    (OUT/'original_records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'vendor_discrepancies.json').write_text(json.dumps(diffs,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('28original records reviewed;2financial exclusions. Differences:',json.dumps(diffs,ensure_ascii=False))

if __name__=='__main__':main()
