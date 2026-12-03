"""Compare independently read issuer filing numbers with the frozen vendor snapshot."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
ADDITIONAL = [
    ('000977.SZ', 'https://static.cninfo.com.cn/finalpage/2026-04-11/1225096638.PDF', [7,63,65], 2412866308.76, 5453052054.22, 11.55),
    ('603993.SH', 'https://static.cninfo.com.cn/finalpage/2026-03-28/1225047937.PDF', [21], 20338750797.53, 20843060708.78, 26.61),
    ('000021.SZ', 'https://static.cninfo.com.cn/finalpage/2026-04-29/1225227167.PDF', [8], 1135679007.05, 1764618556.72, 9.09),
    ('002475.SZ', 'https://static.cninfo.com.cn/finalpage/2026-04-15/1225104907.PDF', [3], 16599769785.64, 17325329533.97, 21.10),
    ('000938.SZ', 'https://static.cninfo.com.cn/finalpage/2026-04-15/1225101865.PDF', [3,4], 1685521754.82, 3486751492.84, 12.03),
]


def main():
    prior = json.loads((ROOT / 'filing_checks.json').read_text(encoding='utf-8'))
    checks = prior['checks'] + [dict(symbol=s, period='20251231', url=u, pages_one_based=p,
        filing_values=dict(net_profit=n, cfo=c, roe=r)) for s,u,p,n,c,r in ADDITIONAL]
    data = {r['symbol']: r for r in json.loads((ROOT / 'snapshot.json').read_text(encoding='utf-8'))}
    for c in checks:
        c['differences_vendor_minus_filing'] = {k:data[c['symbol']][k]-v for k,v in c['filing_values'].items()}
        for k,diff in c['differences_vendor_minus_filing'].items():
            assert abs(diff) <= (0.000001 if k == 'roe' else 5000), (c['symbol'],k,diff)
        c['result'] = 'matches_within_vendor_rounding'
    selected = json.loads((ROOT / 'signal.json').read_text(encoding='utf-8'))['selections']
    assert {c['symbol'] for c in checks} == {r['symbol'] for r in selected}
    folder = ROOT / 'filings'
    folder.mkdir(exist_ok=True)
    def archive(c):
        with urlopen(c['url'], timeout=30) as response:
            content = response.read()
        assert content.startswith(b'%PDF-')
        path = folder / (c['symbol'] + '_2025.pdf')
        path.write_bytes(content)
        c['pdf_sha256'] = hashlib.sha256(content).hexdigest()
        c['archive'] = str(path.relative_to(ROOT))
        return c
    with ThreadPoolExecutor(max_workers=4) as pool:
        archived = list(pool.map(archive, checks))
    result = dict(checked_at=datetime.now(timezone.utc).isoformat(), checks=archived,
        selected_names_pending_primary_filing_check=[],
        resolution='For the seven selected names, three annual numeric fields match issuer 2025 filings despite MRQ metadata. This resolves period meaning for these selected values only.',
        limits='Other 23 universe names not independently filing-checked; historical first-publication timestamps not proven; captured availability remains unchanged.',
        historical_backfill_authorized_by_this_check=False)
    (ROOT / 'filing_checks_complete.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print('7 selected issuers, 21 numeric fields matched; seven source PDFs archived.')


if __name__ == '__main__':
    main()
