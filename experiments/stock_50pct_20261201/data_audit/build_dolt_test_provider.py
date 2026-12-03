"""Preserve old bytes and append a same-source, scale-bridged Qlib test tail."""

from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import struct

import numpy as np

AUDIT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data/qlib/cn_data_v2"
MEMBERSHIP = AUDIT / "extended_membership_20261130"
MARKET = AUDIT / "marketwide_eod_tail"
TARGET = AUDIT / "test_csi800_2025_20261130_dolt"
CALENDAR = AUDIT / "investment_data_2026-11-30/partial_calendar_probe/day.txt"
FIELDS = ("open", "high", "low", "close", "volume", "vwap", "factor", "amount")
FAMILIES = ("csi300", "csi500", "csi800")
ANCHOR_DAYS = ("2026-09-29", "2026-09-28", "2026-09-18", "2026-09-11", "2026-08-28", "2026-07-31")
calendar = CALENDAR.read_text(encoding="utf-8").splitlines()
old_calendar = (SOURCE / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
assert calendar[:len(old_calendar)] == old_calendar
start = bisect_left(calendar, "2025-01-01")
cut = bisect_right(calendar, "2026-09-29")
stop = bisect_right(calendar, "2026-11-30")
days = calendar[start:stop]
tail_days = calendar[cut:stop]
assert len(tail_days) == 39 and days[-1] == "2026-11-30"
symbols = sorted({line.split("\t")[0] for line in (MEMBERSHIP / "csi800_pit.txt").read_text().splitlines()})
indices = {code: i for i, code in enumerate(symbols)}


def market_rows(day):
    source = json.loads((MARKET / f"{day}.json").read_bytes())
    assert source["date"] == day
    assert source["commit"] == "3tocqvrbtib9u60fg7cdrfo73huuldjl"
    return {row[0]: dict(zip(source["fields"], row)) for row in source["rows"]}


anchor_data = {day: market_rows(day) for day in ANCHOR_DAYS}


def old_close(code, day):
    path = SOURCE / "features" / code.lower() / "close.day.bin"
    index = bisect_left(old_calendar, day)
    with path.open("rb") as handle:
        first = int(struct.unpack("<f", handle.read(4))[0])
        if not first <= index < first + path.stat().st_size // 4 - 1:
            return np.nan
        handle.seek(4 + 4 * (index - first))
        return struct.unpack("<f", handle.read(4))[0]


scales = {}
anchor_rows = []
for code in symbols:
    candidates = []
    for day in ANCHOR_DAYS:
        row = anchor_data[day].get(code)
        if row is None or row["adjclose"] is None:
            continue
        adjusted = float(row["adjclose"])
        old = old_close(code, day)
        if np.isfinite(adjusted) and adjusted > 0 and np.isfinite(old) and old > 0:
            candidates.append((day, old / adjusted))
    if candidates:
        day, scale = candidates[0]
        scales[code] = scale
        comparison = abs(scale / candidates[1][1] - 1) if len(candidates) >= 2 else None
        anchor_rows.append({"code": code, "anchor_date": day, "scale": scale,
                            "next_anchor_relative_scale_difference": comparison})

membership = np.zeros((len(tail_days), len(symbols)), dtype=bool)
for line in (MEMBERSHIP / "csi800_pit.txt").read_text().splitlines():
    code, first, last = line.split("\t")
    membership[bisect_left(tail_days, first):bisect_right(tail_days, last), indices[code]] = True
assert np.all(membership.sum(axis=1) == 800)
unanchored = sorted(set(symbols) - set(scales))
assert not any(membership[:, indices[code]].any() for code in unanchored)
tail = {field: np.full((len(tail_days), len(symbols)), np.nan, dtype="<f4") for field in FIELDS}
present = np.zeros((len(tail_days), len(symbols)), dtype=bool)
json_hashes = {}
for i, day in enumerate(tail_days):
    path = MARKET / f"{day}.json"
    records = market_rows(day)
    json_hashes[day] = hashlib.sha256(path.read_bytes()).hexdigest()
    for code in symbols:
        row = records.get(code)
        if row is None:
            continue
        j = indices[code]
        present[i, j] = True
        assert code in scales
        if row["amount"] is not None:
            tail["amount"][i, j] = float(row["amount"])
        if row["close"] is None or row["adjclose"] is None:
            continue
        raw_close = float(row["close"])
        adjusted_close = float(row["adjclose"]) * scales[code]
        if not (np.isfinite(raw_close) and raw_close > 0 and np.isfinite(adjusted_close) and adjusted_close > 0):
            continue
        factor = adjusted_close / raw_close
        tail["close"][i, j] = adjusted_close
        tail["factor"][i, j] = factor
        for field in ("open", "high", "low"):
            if row[field] is not None:
                tail[field][i, j] = float(row[field]) * factor
        if row["volume"] is not None:
            volume = float(row["volume"]) / factor
            tail["volume"][i, j] = volume
            if np.isfinite(volume) and volume > 0 and row["amount"] is not None:
                tail["vwap"][i, j] = float(row["amount"]) * 10 / volume

for directory in (TARGET / "calendars", TARGET / "instruments", TARGET / "features"):
    directory.mkdir(parents=True, exist_ok=True)
(TARGET / "calendars/day.txt").write_text("\n".join(days) + "\n", encoding="utf-8")
for family in FAMILIES:
    (TARGET / "instruments" / f"{family}_pit.txt").write_bytes((MEMBERSHIP / f"{family}_pit.txt").read_bytes())
all_rows = []
for line in (SOURCE / "instruments/all.txt").read_text(encoding="utf-8").splitlines():
    code, first, last = line.split("\t")
    if code in indices and first <= days[-1] and last >= days[0]:
        all_rows.append((code, max(first, days[0]), days[-1] if last >= "2026-09-29" else last))
assert {row[0] for row in all_rows} == set(symbols)
all_rows.sort()
(TARGET / "instruments/all.txt").write_text("".join("\t".join(row) + "\n" for row in all_rows), encoding="utf-8")

provenance = []
for j, code in enumerate(symbols):
    for field in FIELDS:
        source = SOURCE / "features" / code.lower() / f"{field}.day.bin"
        with source.open("rb") as handle:
            source_first = int(struct.unpack("<f", handle.read(4))[0])
            first = max(start, source_first)
            end = min(cut, source_first + source.stat().st_size // 4 - 1)
            assert first < end
            handle.seek(4 + 4 * (first - source_first))
            old = handle.read(4 * (end - first))
        assert len(old) == 4 * (end - first)
        padding = np.full(cut - end, np.nan, dtype="<f4").tobytes()
        payload = struct.pack("<f", float(first - start)) + old + padding + tail[field][:, j].tobytes()
        path = TARGET / "features" / code.lower() / f"{field}.day.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        provenance.append({"code": code, "field": field, "old_first_day": calendar[first],
                           "old_last_day": calendar[end - 1], "old_sha256": hashlib.sha256(old).hexdigest(),
                           "old_padding_days": cut - end, "output_sha256": hashlib.sha256(payload).hexdigest()})
    if (j + 1) % 200 == 0 or j + 1 == len(symbols):
        print(f"materialized {j + 1}/{len(symbols)} symbols", flush=True)


def write_csv(path, rows, columns):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


write_csv(AUDIT / "dolt_bridge_calibration.csv", anchor_rows,
          ["code", "anchor_date", "scale", "next_anchor_relative_scale_difference"])
write_csv(AUDIT / "dolt_test_field_provenance.csv", provenance, list(provenance[0]))
coverage = []
for i, day in enumerate(tail_days):
    active = membership[i]
    row = {"date": day, "members": int(active.sum()), "source_rows": int((active & present[i]).sum())}
    for field in FIELDS:
        row[f"{field}_finite"] = int((active & np.isfinite(tail[field][i])).sum())
    row["all_eight_finite"] = int((active & np.stack([np.isfinite(tail[f][i]) for f in FIELDS]).all(axis=0)).sum())
    coverage.append(row)
write_csv(AUDIT / "dolt_test_daily_coverage.csv", coverage, list(coverage[0]))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

manifest = {
    "provider": str(TARGET), "warmup_first": days[0], "test_last": days[-1],
    "calendar_days": len(days), "tail_days": len(tail_days), "symbols": len(symbols),
    "fields": list(FIELDS), "field_files": len(provenance),
    "old_cutoff": "2026-09-29", "old_bytes_preserved": True,
    "tail_source": "DoltHub investment_data final_a_stock_eod_price, master snapshot",
    "tail_source_commit": "3tocqvrbtib9u60fg7cdrfo73huuldjl",
    "tail_source_sha256": json_hashes,
    "adjustment": "same-code same-day old close / Dolt adjclose, using latest available common anchor <=2026-09-29; adjusted close=adjclose*scale, factor=adjusted close/raw close, adjusted OHLC=raw OHLC*factor, volume=raw lots/factor, amount=thousand CNY, vwap=amount*10/adjusted volume",
    "anchor_counts": dict(Counter(row["anchor_date"] for row in anchor_rows)),
    "unanchored_codes_inactive_and_absent_in_tail": unanchored,
    "pit_source": str(MEMBERSHIP),
    "all_instrument_scope": "Storage/listing superset; old intervals ending at the old cutoff are extended, so use csi800_pit for daily eligibility.",
    "test_prices_or_returns_reported": False,
    "provenance_sha256": sha(AUDIT / "dolt_test_field_provenance.csv"),
    "calibration_sha256": sha(AUDIT / "dolt_bridge_calibration.csv"),
    "daily_coverage_sha256": sha(AUDIT / "dolt_test_daily_coverage.csv"),
    "builder_sha256": sha(Path(__file__).resolve()),
}
(AUDIT / "dolt_test_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, ensure_ascii=False, indent=2))
