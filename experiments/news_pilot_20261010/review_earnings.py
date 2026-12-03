"""Manually reviewed original-table values, expressed in CNY after unit conversion."""
import json
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
# ID: source-unit multiplier, attributable profit, recurring profit, operating cash flow.
TABLES = {
    '1225493321': (1, '39,169,807,243', '38,034,770,076', '55,471,692,934'),
    '1225493173': (10000, '255,231.03', '267,342.03', '621,968.76'),
    '1225527098': (1, '1,717,458,597.00', '747,461,286.61', '2,932,766,961.74'),
    '1225510448': (1, '192,799,692.78', '188,039,294.05', '509,128,388.98'),
    '1225530924': (10000, '295,171.69', '241,879.97', '-749,277.12'),
    '1225482739': (1000, '16,152,187', '15,605,833', '16,333,691'),
    '1225524306': (1, '2,166,947,642.39', '1,873,566,302.98', '-4,208,607,982.16'),
}
# All forecast tables explicitly use CNY ten-thousands.
FORECASTS = {
    '1225423192': ('160,000', '180,000', '70,000', '80,000'),
    '1225414299': ('260,000', '310,000', '205,500', '255,500'),
    '1225420242': ('191,000', '232,000', '161,000', '202,000'),
}
EXTRA_FORECASTS = {
    '1225417751': (100000000, 'approximate_point', ['391', '379']),
    '1225419164': (100000000, 'range', ['155.00', '165.00', '150.00', '160.00']),
}

def number(value):
    return float(value.replace(',', ''))

def main():
    sources = json.loads((OUT/'earnings_archive.json').read_text(encoding='utf-8'))
    sources += [r for r in json.loads((OUT/'earnings_supplement.json').read_text(encoding='utf-8')) if r['announcement_id'] in EXTRA_FORECASTS]
    by_id = {r['announcement_id']: r for r in sources}
    groups = defaultdict(list)
    for row in sources:
        stage = 'forecast' if any(t in row['title'] for t in ['业绩预告', '业绩预增']) else 'reported'
        groups[(row['symbol'], row['source_reported_date'], stage)].append(row['announcement_id'])
    records = []
    for (symbol, disclosed, stage), ids in groups.items():
        chosen = [i for i in ids if i in TABLES or i in FORECASTS or i in EXTRA_FORECASTS]
        assert len(chosen) == 1
        selected = chosen[0]
        text = ''.join((OUT/'earnings_originals'/f'{selected}.txt').read_text(encoding='utf-8').split())
        if stage == 'reported':
            unit, profit, recurring, cfo = TABLES[selected]
            values = [profit, recurring, cfo]
            metrics = dict(zip(['profit_cny', 'recurring_profit_cny', 'operating_cashflow_cny'],
                               [number(v)*unit for v in values]))
            metrics['nonrecurring_share_of_profit'] = 1-metrics['recurring_profit_cny']/metrics['profit_cny']
        elif selected in EXTRA_FORECASTS:
            unit, forecast_type, values = EXTRA_FORECASTS[selected]
            fields = ['profit_approx_cny', 'recurring_approx_cny'] if forecast_type == 'approximate_point' else ['profit_low_cny', 'profit_high_cny', 'recurring_low_cny', 'recurring_high_cny']
            metrics = dict(zip(fields, [number(v)*unit for v in values]))
        else:
            unit = 10000
            values = FORECASTS[selected]
            metrics = dict(zip(['profit_low_cny', 'profit_high_cny', 'recurring_low_cny', 'recurring_high_cny'],
                               [number(v)*unit for v in values]))
        assert all(v in text for v in values), selected
        records.append(dict(symbol=symbol, period='2026-H1', disclosure_date=disclosed, stage=stage,
            source_id=selected, same_disclosure_documents=ids, source_unit_cny=unit,
            numeric_text_evidence=values, metrics=metrics, url=by_id[selected]['url'],
            first_version_verified=False, feature_admitted=False))
    comparisons = []
    for forecast in [r for r in records if r['stage']=='forecast']:
        report = next(r for r in records if r['symbol']==forecast['symbol'] and r['stage']=='reported')
        assert forecast['disclosure_date'] < report['disclosure_date']
        f, a = forecast['metrics'], report['metrics']
        if 'profit_approx_cny' in f:
            comparisons.append(dict(symbol=forecast['symbol'], forecast_id=forecast['source_id'], report_id=report['source_id'],
                report_profit_vs_approximate_guidance=a['profit_cny']/f['profit_approx_cny']-1,
                report_recurring_vs_approximate_guidance=a['recurring_profit_cny']/f['recurring_approx_cny']-1,
                interpretation='Approximate point guidance has no disclosed interval; do not invent range coverage.'))
            continue
        comparisons.append(dict(symbol=forecast['symbol'], forecast_id=forecast['source_id'], report_id=report['source_id'],
            profit_within_guidance=f['profit_low_cny'] <= a['profit_cny'] <= f['profit_high_cny'],
            recurring_profit_within_guidance=f['recurring_low_cny'] <= a['recurring_profit_cny'] <= f['recurring_high_cny'],
            report_profit_vs_guidance_midpoint=a['profit_cny']/((f['profit_low_cny']+f['profit_high_cny'])/2)-1,
            interpretation='Comparison to company guidance, not analyst consensus; available only at report disclosure.'))
    (OUT/'earnings_records.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT/'guidance_comparisons.json').write_text(json.dumps(comparisons, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(documents=len(sources), events=len(records), comparisons=comparisons), ensure_ascii=False))

if __name__ == '__main__':
    main()
