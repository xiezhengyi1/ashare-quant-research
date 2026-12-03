import json
import argparse
from collections import Counter
from pathlib import Path

OUT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--year', type=int, choices=[2025, 2026], required=True)
year = parser.parse_args().year
OUT = OUT if year == 2026 else OUT/'historical_2025'
rows = json.loads((OUT/'directory_candidates.json').read_text(encoding='utf-8'))
coverage = json.loads((OUT/'directory_coverage.json').read_text(encoding='utf-8'))
assert len(rows) == sum(item['count'] for item in coverage)
assert len({(r['symbol'], r['announcement_id']) for r in rows}) == len(rows)
keywords = {'earnings': ['业绩预告', '业绩预增', '业绩预减', '业绩快报', '半年度报告'],
            'correction': ['更正'],
            'orders': ['中标', '重大合同'], 'regulatory': ['立案', '处罚', '监管', '问询'],
            'financing': ['发行', '融资'], 'repurchase': ['回购'], 'guarantee': ['担保']}
queue = []
for row in rows:
    tags = [tag for tag, words in keywords.items() if any(word in row['title'] for word in words)]
    if tags:
        queue.append(dict(**row, title_screening_tags=tags, body_reviewed=False))
(OUT/'review_queue.json').write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding='utf-8')
counts = Counter(tag for row in queue for tag in row['title_screening_tags'])
result = dict(directory_entries=len(rows), securities=len(coverage), segments=sum(len(r['segments']) for r in coverage),
              period=[f'{year}-05-01', f'{year}-09-29'], title_screened_documents=len(queue), overlapping_tag_counts=dict(counts),
              caveat='Title tags only, not verified events or predictive features. No news performance computed.')
if year == 2025:
    result['coverage_gaps'] = [dict(symbol=r['symbol'], **segment) for r in coverage for segment in r['segments'] if not segment['complete']]
(OUT/'directory_summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(result, ensure_ascii=False))
