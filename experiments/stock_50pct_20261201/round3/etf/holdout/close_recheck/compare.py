"""Revalue frozen phase0 positions against iFinD MCP daily closing marks."""

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HOLDOUT = ROOT.parent
SINA = ROOT.parents[4] / 'ifind_etf_200k_20261130/stability_v2_60pct/range_breakout_v5/raw_validation'
INITIAL = Decimal(200_000)
TOLERANCE = Decimal('0.0000001')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def write_csv(name, rows):
    with (ROOT / name).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def responses(paths):
    for path in paths:
        sources = json.loads(path.read_text(encoding='utf-8-sig'))
        for source in sources:
            if source['response'].get('isError'):
                continue
            response = json.loads(source['response']['content'][0]['text'])
            if response['code'] == 1:
                yield f'{path.name}/{source["id"]}', response['data']


def quote_rows(paths):
    for reference, data in responses(paths):
        if data['indicators_params'].get('收盘价', {}).get('复权方式') != '不复权':
            continue
        header = ['证券代码', '证券简称', '日期', '收盘价（单位：元）', '交易币种']
        columns = []
        for number, line in enumerate(data['answer'].splitlines(), 1):
            if not line.startswith('|'):
                continue
            cells = [cell.strip() for cell in line.strip('|').split('|')]
            if cells[0] == '证券代码':
                columns = cells
            if columns == header and len(cells) == 5 and cells[2].isdigit() and len(cells[2]) == 8 and cells[4] == '人民币元':
                code, _, date, close, _ = cells
                if close.replace('.', '', 1).isdigit() and Decimal(close) > 0:
                    yield (date, code), Decimal(close), f'{reference}:{number}'


def drawdown(dates, values):
    peak = INITIAL
    peak_date = dates[0]
    worst = Decimal(0)
    worst_peak = trough = dates[0]
    path = []
    for day, value in zip(dates, values, strict=True):
        if value > peak:
            peak, peak_date = value, day
        change = value / peak - 1
        path.append(change)
        if change < worst:
            worst, worst_peak, trough = change, peak_date, day
    return path, {'terminal_nav_cny': str(values[-1]), 'max_drawdown': str(worst),
                  'peak_date': worst_peak, 'trough_date': trough}


def main():
    paths = sorted(ROOT.glob('ifind_responses*.json'))
    cached_path = HOLDOUT / 'inputs/prices.csv'
    daily_path = HOLDOUT / 'phase0_daily.csv'
    positions_path = HOLDOUT / 'phase0_positions.csv'
    frozen = {(row['date'], row['code']): row for row in read_csv(cached_path)}
    daily = read_csv(daily_path)
    positions = read_csv(positions_path)
    dates = [row['date'] for row in daily]
    assert dates == [row['date'] for row in positions]
    assert len(set(dates)) == 219 and dates[0] == '2026-01-05' and dates[-1] == '2026-11-30'
    codes = sorted(set(positions[0]) - {'date'})
    sina_paths = [SINA / f'sina_{code}.json' for code in codes]
    sina = {}
    sina_urls = {}
    for code, path in zip(codes, sina_paths, strict=True):
        archive = json.loads(path.read_text(encoding='utf-8-sig'))
        assert dates == [row['day'] for row in archive['rows']], code
        sina_urls[code] = archive['source']
        sina.update({(row['day'].replace('-', ''), code): Decimal(row['close']) for row in archive['rows']})
    expected = {(day.replace('-', ''), code) for day in dates for code in codes}
    vendor = defaultdict(list)
    excluded = []
    for key, price, reference in quote_rows(paths):
        if key in expected:
            vendor[key].append((price, reference))
        else:
            excluded.append(dict(date=key[0], code=key[1], close_cny=price, response_line=reference))

    close_rows = []
    daily_rows = []
    for row, shares in zip(daily, positions, strict=True):
        day = row['date']
        base = Decimal(row['cash']) + Decimal(row['receivable'])
        frozen_nav = Decimal(row['nav'])
        replay = checked = sina_nav = base
        missing_held = []
        for code in codes:
            key = day.replace('-', ''), code
            qty = Decimal(shares[code])
            cached = frozen[key]
            raw_close = Decimal(cached['close'])
            replay += qty * raw_close
            sina_close = sina[key]
            sina_nav += qty * sina_close
            observations = vendor[key]
            prices = sorted({price for price, _ in observations})
            delta = prices[0] - raw_close if len(prices) == 1 else None
            if delta is not None:
                checked += qty * prices[0]
            elif qty:
                missing_held.append(code)
            if not prices:
                status = 'MISSING'
            elif len(prices) > 1:
                status = 'VENDOR_CONFLICT'
            else:
                status = 'DIFFERENT' if delta else 'MATCH'
            close_rows.append(dict(date=day, code=code, shares=qty, cached_close_cny=raw_close,
                                   cached_source=cached['source'], ifind_close_cny='|'.join(map(str, prices)),
                                   close_delta_cny=delta, position_value_delta_cny=None if delta is None else qty*delta,
                                   sina_close_cny=sina_close, sina_close_delta_cny=sina_close-raw_close,
                                   sina_position_value_delta_cny=qty*(sina_close-raw_close),
                                   ifind_minus_sina_cny=None if delta is None else prices[0]-sina_close,
                                   status=status, response_lines='|'.join(ref for _, ref in observations)))
        assert abs(replay - frozen_nav) <= TOLERANCE, (day, replay, frozen_nav)
        daily_rows.append(dict(date=day, cash_cny=row['cash'], receivable_cny=row['receivable'],
                               frozen_nav_cny=frozen_nav, cached_rebuilt_nav_cny=replay,
                               sina_nav_cny=sina_nav, sina_valuation_delta_cny=sina_nav-replay,
                               ifind_nav_cny=None if missing_held else checked,
                               valuation_delta_cny=None if missing_held else checked - replay,
                               unresolved_held='|'.join(missing_held)))

    frozen_path, old = drawdown(dates, [row['frozen_nav_cny'] for row in daily_rows])
    sina_path, sina_metrics = drawdown(dates, [row['sina_nav_cny'] for row in daily_rows])
    complete = all(row['ifind_nav_cny'] is not None for row in daily_rows)
    checked_path, new = (drawdown(dates, [row['ifind_nav_cny'] for row in daily_rows])
                         if complete else ([None] * len(dates), None))
    for row, old_dd, new_dd, sina_dd in zip(daily_rows, frozen_path, checked_path, sina_path, strict=True):
        row.update(frozen_drawdown=old_dd, ifind_drawdown=new_dd, sina_drawdown=sina_dd)
    counts = Counter(row['status'] for row in close_rows)
    by_source = {source: dict(Counter(row['status'] for row in close_rows if row['cached_source'] == source))
                 for source in sorted({row['cached_source'] for row in close_rows})}
    summary = dict(sessions=len(dates), quotes_expected=len(expected), by_status=dict(counts), by_cached_source=by_source,
                   fresh_ifind_quotes=counts['MATCH'] + counts['DIFFERENT'],
                   days_revalued=sum(row['ifind_nav_cny'] is not None for row in daily_rows),
                   days_changed=sum(bool(row['valuation_delta_cny']) for row in daily_rows),
                   excluded_vendor_rows=len(excluded), frozen=old, ifind=new, sina=sina_metrics,
                   sina_quotes=len(sina), sina_quote_differences=sum(bool(row['sina_close_delta_cny']) for row in close_rows),
                   sina_days_changed=sum(bool(row['sina_valuation_delta_cny']) for row in daily_rows),
                   sina_max_abs_nav_delta_cny=str(max(abs(row['sina_valuation_delta_cny']) for row in daily_rows)),
                   sina_max_abs_frozen_nav_delta_cny=str(max(abs(row['sina_nav_cny'] - row['frozen_nav_cny']) for row in daily_rows)),
                   ifind_sina_differences=sum(bool(row['ifind_minus_sina_cny']) for row in close_rows),
                   sina_urls=sina_urls,
                   sha256={os.path.relpath(path, ROOT).replace('\\', '/'): hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in [cached_path, daily_path, positions_path, *paths, *sina_paths]})

    write_csv('close_audit.csv', close_rows)
    write_csv('daily_nav_audit.csv', daily_rows)
    if excluded:
        write_csv('excluded_quotes.csv', excluded)
    (ROOT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
