"""Blind-copy the locally available test provider, with 2025 warmup.

Test-period field payloads are never decoded, printed, ranked, or summarized.
Only file headers, byte offsets, dates, instrument intervals, and hashes are used.
"""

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
TRAIN = AUDIT / "train_csi800_2023_2025"
TARGET = AUDIT / "test_csi800_2025_20260929"
FIRST = "2025-01-01"
REQUESTED_LAST = "2026-11-30"
FIELDS = ("open", "high", "low", "close", "volume", "vwap", "factor", "amount")
FAMILIES = ("csi300_pit", "csi500_pit", "csi800_pit")
SAMPLE_SYMBOLS = {"SH600000", "SH600519", "SZ000001"}

calendar = (SOURCE / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
start = bisect_left(calendar, FIRST)
stop = bisect_right(calendar, REQUESTED_LAST)
days = calendar[start:stop]
assert days[0] == "2025-01-02" and days[-1] == "2026-09-29"
assert all(a < b for a, b in zip(days, days[1:]))
train_days = (TRAIN / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
train_start = bisect_left(calendar, train_days[0])
train_stop = bisect_right(calendar, train_days[-1])
boundary_last_2025 = bisect_right(calendar, "2025-12-31") - 1
boundary_first_2026 = bisect_left(calendar, "2026-01-01")
assert calendar[boundary_last_2025] == "2025-12-31"
print(f"calendar {days[0]}..{days[-1]} ({len(days)} days)", flush=True)


def instruments(name):
    text = (SOURCE / "instruments" / f"{name}.txt").read_text(encoding="utf-8")
    return [line.split("\t") for line in text.splitlines()]


rows = {name: instruments(name) for name in (*FAMILIES, "all")}
symbols = sorted({code for code, lo, hi in rows["csi800_pit"] if lo <= days[-1] and hi >= days[0]})
index = {code: j for j, code in enumerate(symbols)}
for directory in (TARGET / "calendars", TARGET / "instruments", TARGET / "features"):
    directory.mkdir(parents=True, exist_ok=True)
(TARGET / "calendars/day.txt").write_text("\n".join(days) + "\n", encoding="utf-8")

membership = {}
instrument_counts = {}
for name in (*FAMILIES, "all"):
    selected = []
    matrix = np.zeros((len(days), len(symbols)), dtype=bool)
    for code, lo, hi in rows[name]:
        if code in index and lo <= days[-1] and hi >= days[0]:
            a, b = max(lo, days[0]), min(hi, days[-1])
            selected.append((code, a, b))
            matrix[bisect_left(days, a):bisect_right(days, b), index[code]] = True
    selected.sort()
    (TARGET / "instruments" / f"{name}.txt").write_text(
        "".join("\t".join(row) + "\n" for row in selected), encoding="utf-8"
    )
    membership[name] = matrix
    instrument_counts[name] = {"intervals": len(selected), "symbols": len({row[0] for row in selected})}
assert np.array_equal(membership["csi300_pit"] | membership["csi500_pit"], membership["csi800_pit"])

daily_rows = []
change_rows = []
for i, day in enumerate(days):
    for name in FAMILIES:
        current = membership[name][i]
        prev = membership[name][i - 1] if i else current
        added = np.flatnonzero(current & ~prev)
        removed = np.flatnonzero(prev & ~current)
        daily_rows.append({"date": day, "family": name, "members": int(current.sum()),
                           "added": len(added), "removed": len(removed)})
        for action, indices in (("add", added), ("remove", removed)):
            change_rows.extend({"date": day, "family": name, "action": action, "code": symbols[j]} for j in indices)
for filename, records, columns in (
    ("test_membership_daily.csv", daily_rows, ["date", "family", "members", "added", "removed"]),
    ("test_membership_changes.csv", change_rows, ["date", "family", "action", "code"]),
):
    with (AUDIT / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)

provenance = []
counts = Counter()
boundary_spanning_factor_files = 0
for j, code in enumerate(symbols):
    for field in FIELDS:
        source = SOURCE / "features" / code.lower() / f"{field}.day.bin"
        if not source.is_file():
            counts[f"missing_{field}"] += 1
            continue
        size = source.stat().st_size
        assert size >= 4 and size % 4 == 0
        with source.open("rb") as handle:
            source_first = int(struct.unpack("<f", handle.read(4))[0])
            first = max(start, source_first)
            end = min(stop, source_first + size // 4 - 1)
            if first >= end:
                counts[f"no_overlap_{field}"] += 1
                continue
            source_byte_start = 4 + 4 * (first - source_first)
            source_byte_end = 4 + 4 * (end - source_first)
            handle.seek(source_byte_start)
            payload = handle.read(source_byte_end - source_byte_start)
        assert len(payload) == source_byte_end - source_byte_start
        out = struct.pack("<f", float(first - start)) + payload
        destination = TARGET / "features" / code.lower() / f"{field}.day.bin"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(out)
        counts[f"copied_{field}"] += 1

        if field == "factor" and first <= boundary_last_2025 and end > boundary_first_2026:
            boundary_spanning_factor_files += 1
        train_file = TRAIN / "features" / code.lower() / f"{field}.day.bin"
        if (field == "factor" or code in SAMPLE_SYMBOLS) and train_file.is_file():
            with train_file.open("rb") as handle:
                old_offset = int(struct.unpack("<f", handle.read(4))[0])
                old_first = train_start + old_offset
                old_end = min(train_stop, old_first + train_file.stat().st_size // 4 - 1)
                overlap_first = max(first, old_first)
                overlap_end = min(end, old_end)
                if overlap_first < overlap_end:
                    handle.seek(4 + 4 * (overlap_first - old_first))
                    previous = handle.read(4 * (overlap_end - overlap_first))
                    current = payload[4 * (overlap_first - first):4 * (overlap_end - first)]
                    assert previous == current
                    counts[f"train_overlap_match_{field}"] += 1
        provenance.append({"code": code, "field": field, "source_size_bytes": size,
                           "source_start_index": source_first, "source_byte_start": source_byte_start,
                           "source_byte_stop_exclusive": source_byte_end, "copied_start": calendar[first],
                           "copied_end": calendar[end - 1], "copied_values": (end - first),
                           "output_sha256": hashlib.sha256(out).hexdigest()})
    if (j + 1) % 200 == 0 or j + 1 == len(symbols):
        print(f"blind-copied {j + 1}/{len(symbols)} symbols", flush=True)

prov_path = AUDIT / "test_field_provenance.csv"
with prov_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(provenance[0]))
    writer.writeheader()
    writer.writerows(provenance)

def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

metadata = [TARGET / "calendars/day.txt"] + [TARGET / "instruments" / f"{name}.txt" for name in (*FAMILIES, "all")]
manifest = {
    "source_provider": str(SOURCE), "test_provider": str(TARGET),
    "warmup_start": days[0], "test_start": calendar[boundary_first_2026],
    "last_locally_available": days[-1], "requested_last": REQUESTED_LAST,
    "local_gap": "2026-09-30 through 2026-11-30: no source calendar or data in this local provider",
    "calendar_days_including_warmup": len(days), "test_calendar_days": sum(day >= "2026-01-01" for day in days),
    "symbols_ever_csi800": len(symbols), "instruments": instrument_counts,
    "fields": list(FIELDS), "file_counts": dict(sorted(counts.items())),
    "factor_files_with_both_boundary_indices": boundary_spanning_factor_files,
    "boundary_dates": [calendar[boundary_last_2025], calendar[boundary_first_2026]],
    "adjustment_continuity": "Each copied factor file is one unrebased contiguous byte segment from the same vendor vintage; 2025 overlapping factor bytes were compared to the isolated training provider. A file spanning both dates does not prove finite data or economic consistency, and source factor anchoring and corporate-action cash/share terms remain unverified.",
    "units": "Project convention: amount in thousand CNY; stored volume = raw shares / (100 * factor); raw price = adjusted price / factor. See amount_units_audit.json and adjustment_sample_audit.json (2024-2025 only).",
    "membership_scope": "Reconstructed retrospective intervals, not verified announcement-time availability.",
    "test_prices_or_returns_inspected": False,
    "test_payload_method": "Blinded byte copy, SHA-256 and structural validation only; field values are not decoded.",
    "membership_daily_sha256": hash_file(AUDIT / "test_membership_daily.csv"),
    "membership_changes_sha256": hash_file(AUDIT / "test_membership_changes.csv"),
    "field_provenance_sha256": hash_file(prov_path),
    "target_metadata_sha256": {str(path.relative_to(TARGET)): hash_file(path) for path in metadata},
    "builder_sha256": hash_file(Path(__file__).resolve()),
}
(AUDIT / "test_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
