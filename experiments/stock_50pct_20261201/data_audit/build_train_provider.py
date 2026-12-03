"""Create a date-clipped Qlib provider without reading post-cutoff field bytes."""

from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import struct

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data/qlib/cn_data_v2"
AUDIT = Path(__file__).resolve().parent
TARGET = AUDIT / "train_csi800_2023_2025"
FIRST = "2023-01-01"
LAST = "2025-12-31"
TRAIN_START = "2024-01-01"
FIELDS = ("open", "high", "low", "close", "volume", "vwap", "factor")
FAMILIES = ("csi300_pit", "csi500_pit", "csi800_pit")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


calendar = (SOURCE / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
start = bisect_left(calendar, FIRST)
stop = bisect_right(calendar, LAST)
days = calendar[start:stop]
assert days[0] >= FIRST and days[-1] <= LAST
assert all(a < b for a, b in zip(days, days[1:]))
print(f"calendar {days[0]}..{days[-1]} ({len(days)} days)", flush=True)


def read_instruments(name):
    lines = (SOURCE / "instruments" / f"{name}.txt").read_text(encoding="utf-8").splitlines()
    return [line.split("\t") for line in lines]


rows = {name: read_instruments(name) for name in (*FAMILIES, "all")}
symbols = sorted({code for code, lo, hi in rows["csi800_pit"] if lo <= LAST and hi >= FIRST})
symbol_index = {code: i for i, code in enumerate(symbols)}
print(f"csi800 historical symbols {len(symbols)}", flush=True)

for directory in (TARGET / "calendars", TARGET / "instruments", TARGET / "features"):
    directory.mkdir(parents=True, exist_ok=True)
(TARGET / "calendars/day.txt").write_text("\n".join(days) + "\n", encoding="utf-8")

membership = {}
instrument_counts = {}
for name in (*FAMILIES, "all"):
    selected = []
    matrix = np.zeros((len(days), len(symbols)), dtype=bool)
    for code, lo, hi in rows[name]:
        if code in symbol_index and lo <= LAST and hi >= FIRST:
            a = max(lo, days[0])
            b = min(hi, days[-1])
            selected.append((code, a, b))
            matrix[bisect_left(days, a):bisect_right(days, b), symbol_index[code]] = True
    selected.sort()
    (TARGET / "instruments" / f"{name}.txt").write_text(
        "".join("\t".join(item) + "\n" for item in selected), encoding="utf-8"
    )
    membership[name] = matrix
    instrument_counts[name] = {"intervals": len(selected), "symbols": len({r[0] for r in selected})}

assert np.array_equal(membership["csi300_pit"] | membership["csi500_pit"], membership["csi800_pit"])
missing_from_all = sorted(set(symbols) - {code for code, _, _ in rows["all"]})
print(f"membership union verified; missing from all: {len(missing_from_all)}", flush=True)

finite = np.zeros((len(days), len(symbols), len(FIELDS)), dtype=bool)
positive_volume = np.zeros((len(days), len(symbols)), dtype=bool)
positive_close = np.zeros((len(days), len(symbols)), dtype=bool)
stats = Counter()
provenance = []
for j, code in enumerate(symbols):
    for k, field in enumerate(FIELDS):
        source_path = SOURCE / "features" / code.lower() / f"{field}.day.bin"
        if not source_path.is_file():
            stats[f"missing_file_{field}"] += 1
            continue
        size = source_path.stat().st_size
        assert size >= 4 and size % 4 == 0
        with source_path.open("rb") as handle:
            source_first = int(struct.unpack("<f", handle.read(4))[0])
            source_last_exclusive = source_first + size // 4 - 1
            copy_first = max(source_first, start)
            copy_last_exclusive = min(source_last_exclusive, stop)
            if copy_first >= copy_last_exclusive:
                stats[f"no_overlap_{field}"] += 1
                continue
            handle.seek(4 + 4 * (copy_first - source_first))
            payload = handle.read(4 * (copy_last_exclusive - copy_first))
        assert len(payload) == 4 * (copy_last_exclusive - copy_first)
        target_path = TARGET / "features" / code.lower() / f"{field}.day.bin"
        target_path.parent.mkdir(parents=True, exist_ok=True)
        out = struct.pack("<f", float(copy_first - start)) + payload
        target_path.write_bytes(out)
        values = np.frombuffer(payload, dtype="<f4")
        local_slice = slice(copy_first - start, copy_last_exclusive - start)
        finite[local_slice, j, k] = np.isfinite(values)
        if field == "volume":
            positive_volume[local_slice, j] = np.isfinite(values) & (values > 0)
        if field == "close":
            positive_close[local_slice, j] = np.isfinite(values) & (values > 0)
        provenance.append({
            "code": code, "field": field, "source_start_index": source_first,
            "source_size_bytes": size, "source_byte_start": 4 + 4 * (copy_first - source_first),
            "source_byte_stop_exclusive": 4 + 4 * (copy_last_exclusive - source_first),
            "copied_start": calendar[copy_first], "copied_end": calendar[copy_last_exclusive - 1],
            "copied_values": len(values), "output_sha256": hashlib.sha256(out).hexdigest(),
        })
        stats[f"copied_{field}"] += 1
    if (j + 1) % 200 == 0 or j + 1 == len(symbols):
        print(f"copied {j + 1}/{len(symbols)} symbols", flush=True)

provenance_path = AUDIT / "train_field_provenance.csv"
with provenance_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(provenance[0]))
    writer.writeheader()
    writer.writerows(provenance)

coverage_path = AUDIT / "train_daily_coverage.csv"
coverage_fields = ["date", "family", "members"] + [f"{field}_finite" for field in FIELDS] + [
    "ohlcv_finite", "all_seven_finite", "volume_positive", "close_positive"
]
with coverage_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=coverage_fields)
    writer.writeheader()
    for i, day in enumerate(days):
        if day < TRAIN_START:
            continue
        for name in FAMILIES:
            m = membership[name][i]
            row = {"date": day, "family": name, "members": int(m.sum())}
            row.update({f"{field}_finite": int((m & finite[i, :, k]).sum()) for k, field in enumerate(FIELDS)})
            row["ohlcv_finite"] = int((m & finite[i, :, :5].all(axis=1)).sum())
            row["all_seven_finite"] = int((m & finite[i].all(axis=1)).sum())
            row["volume_positive"] = int((m & positive_volume[i]).sum())
            row["close_positive"] = int((m & positive_close[i]).sum())
            writer.writerow(row)

meta_paths = [TARGET / "calendars/day.txt"] + [TARGET / "instruments" / f"{name}.txt" for name in (*FAMILIES, "all")]
source_meta = [SOURCE / "calendars/day.txt"] + [SOURCE / "instruments" / f"{name}.txt" for name in (*FAMILIES, "all")]
manifest = {
    "source_provider": str(SOURCE), "target_provider": str(TARGET),
    "first_warmup_day": days[0], "last_allowed_day": days[-1], "warmup_from": FIRST,
    "training_from": TRAIN_START, "calendar_days": len(days), "symbols_ever_in_csi800": len(symbols),
    "family_instrument_counts": instrument_counts, "missing_symbols_in_all": missing_from_all,
    "fields": list(FIELDS), "field_file_counts": dict(sorted(stats.items())),
    "union_verified_on_each_calendar_day": True,
    "source_byte_read_boundary": "Only header and overlapping 2023-2025 float32 bytes were read; no later price or volume bytes were read.",
    "membership_scope": "Retrospectively reconstructed PIT intervals; original publication/announcement availability is not established.",
    "field_provenance_sha256": sha256(provenance_path), "daily_coverage_sha256": sha256(coverage_path),
    "source_metadata_sha256": {str(p.relative_to(SOURCE)): sha256(p) for p in source_meta},
    "target_metadata_sha256": {str(p.relative_to(TARGET)): sha256(p) for p in meta_paths},
    "builder_sha256": sha256(Path(__file__).resolve()),
}
(AUDIT / "train_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
