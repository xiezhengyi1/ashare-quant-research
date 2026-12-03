"""Download Binance USD-M 15-minute trade klines and verify continuous coverage."""

import csv
import hashlib
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from subprocess import check_output


BASE = 'https://data.binance.vision/data/futures/um'
LAUNCH = {
    'ZHONGJIUSDT': '2026-08-14T02:00:00+00:00',
    'CXMTUSDT': '2026-08-18T05:00:00+00:00',
}
END = '2026-11-30T16:00:00+00:00'
STEP = 15 * 60 * 1000


def milliseconds(iso):
    return int(datetime.fromisoformat(iso).timestamp() * 1000)


def fetch(task):
    symbol, frequency, date = task
    url = f'{BASE}/{frequency}/klines/{symbol}/15m/{symbol}-15m-{date}.zip'
    curl = ['curl.exe', '--fail', '--silent', '--show-error', '--max-time', '40',
            '--retry', '3', '--retry-all-errors']
    archive_bytes = check_output([*curl, url])
    expected_sha256 = check_output([*curl, url + '.CHECKSUM']).split()[0].decode()
    if hashlib.sha256(archive_bytes).hexdigest() != expected_sha256:
        raise ValueError(f'Checksum mismatch for {url}')
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        with archive.open(archive.namelist()[0]) as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding='utf-8'))
            return [(int(row[0]), row[4], row[5]) for row in reader if row[0] != 'open_time']


def main():
    partitions = [('monthly', f'2026-{month:02d}') for month in range(8, 11)]
    partitions += [('daily', f'2026-11-{day:02d}') for day in range(1, 31)]
    end = milliseconds(END)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for symbol, launch in LAUNCH.items():
            start = milliseconds(launch)
            chunks = pool.map(fetch, [(symbol, frequency, date) for frequency, date in partitions])
            rows = [row for chunk in chunks for row in chunk if start <= row[0] < end]
            expected = list(range(start, end, STEP))
            if [row[0] for row in rows] != expected:
                raise ValueError(f'{symbol}: expected {len(expected)} contiguous bars, got {len(rows)}')
            with Path(__file__).with_name(f'{symbol}.csv').open('w', newline='', encoding='utf-8') as file:
                writer = csv.writer(file)
                writer.writerow(('open_time', 'close', 'volume'))
                writer.writerows(rows)
            first = datetime.fromtimestamp(rows[0][0] / 1000, timezone.utc)
            last = datetime.fromtimestamp(rows[-1][0] / 1000, timezone.utc)
            print(f'{symbol}: {len(rows)} bars, {first} to {last} UTC', flush=True)


if __name__ == '__main__':
    main()
