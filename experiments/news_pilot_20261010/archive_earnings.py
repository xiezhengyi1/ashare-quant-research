import hashlib
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent

def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, choices=[2025, 2026], required=True)
    year = parser.parse_args().year
    OUT = OUT if year == 2026 else OUT/'historical_2025'
    queue = json.loads((OUT/'review_queue.json').read_text(encoding='utf-8'))
    selected = [r for r in queue if 'earnings' in r['title_screening_tags']]
    folder = OUT/'earnings_originals'
    folder.mkdir(exist_ok=True)
    def archive(row):
        body = subprocess.check_output(['curl.exe', '-fLsS', '--max-time', '45', row['url']])
        assert body.startswith(b'%PDF'), row['url']
        path = folder/f"{row['announcement_id']}.pdf"
        path.write_bytes(body)
        subprocess.run(['pdftotext', '-layout', str(path), str(path.with_suffix('.txt'))], check=True, capture_output=True)
        record = dict(**row, pdf_sha256=hashlib.sha256(body).hexdigest(),
                      original_captured_at=datetime.now(timezone.utc).isoformat(), first_version_verified=False)
        print(row['symbol'], row['announcement_id'], len(body), flush=True)
        return record
    with ThreadPoolExecutor(max_workers=3) as pool:
        archived = list(pool.map(archive, selected))
    (OUT/'earnings_archive.json').write_text(json.dumps(archived, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Archived', len(archived), 'original documents', flush=True)

if __name__ == '__main__':
    main()
