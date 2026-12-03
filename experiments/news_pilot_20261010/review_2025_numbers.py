import json
from pathlib import Path

OUT=Path(__file__).resolve().parent/'historical_2025'
# Source ID: CNY unit, attributable profit, recurring profit, operating cash flow.
REPORTS={
 '1224583058':(1,'23,291,752,471','21,623,977,106','28,829,856,948'),
 '1224627985':(1,'13,056,352,473.55','13,190,192,509.73','23,991,186,511.61'),
 '1224317421':(1,'8,560,882,627.56','5,582,126,598.19','7,430,981,531.70'),
 '1224578618':(1,'758,005,980.61','656,799,943.31','2,500,118,021.28'),
 '1224626731':(1000,'26,013,690','26,235,399','37,281,015'),
 '1224612136':(1000,'5,057,571','4,103,900','1,299,408'),
}
EARLY={
 '1224157941':(100000000,'forecast_approximate','232','215'),
 '1224131011':(10000,'forecast_approximate','856,088','558,213'),
 '1224342028':(100000000,'preliminary_rounded','129.84','131.18'),
}

def main():
    sources={r['announcement_id']:r for r in json.loads((OUT/'earnings_archive.json').read_text(encoding='utf-8'))}
    complete={r['symbol']:r['complete'] for r in json.loads((OUT/'directory_coverage.json').read_text(encoding='utf-8'))}
    records=[]
    for source_id in list(REPORTS)+list(EARLY):
        source=sources[source_id]
        assert complete[source['symbol']]
        text=''.join((OUT/'earnings_originals'/f'{source_id}.txt').read_text(encoding='utf-8').split())
        if source_id in REPORTS:
            unit,*values=REPORTS[source_id]
            stage='reported'
            fields=['profit_cny','recurring_profit_cny','operating_cashflow_cny']
        else:
            unit,stage,*values=EARLY[source_id]
            fields=['profit_cny','recurring_profit_cny']
        assert all(value in text for value in values),source_id
        metrics={field:float(value.replace(',',''))*unit for field,value in zip(fields,values)}
        records.append(dict(symbol=source['symbol'],period='2025-H1',source_id=source_id,
            disclosure_date=source['source_reported_date'],stage=stage,source_unit_cny=unit,
            numeric_text_evidence=values,metrics=metrics,url=source['url'],
            first_version_verified=False,feature_admitted=False))
    comparisons=[]
    for earlier in [r for r in records if r['stage']!='reported']:
        report=next(r for r in records if r['stage']=='reported' and r['symbol']==earlier['symbol'])
        assert earlier['disclosure_date']<report['disclosure_date']
        comparisons.append(dict(symbol=report['symbol'],earlier_id=earlier['source_id'],report_id=report['source_id'],
            reference_type=earlier['stage'],
            profit_relative_revision=report['metrics']['profit_cny']/earlier['metrics']['profit_cny']-1,
            recurring_relative_revision=report['metrics']['recurring_profit_cny']/earlier['metrics']['recurring_profit_cny']-1,
            interpretation='Difference versus disclosed company estimate, not market-consensus surprise; earlier figures rounded.'))
    (OUT/'numeric_records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'guidance_comparisons.json').write_text(json.dumps(comparisons,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(records=len(records),numeric_fields=sum(len(r['metrics']) for r in records),comparisons=comparisons),ensure_ascii=False))

if __name__=='__main__':main()
