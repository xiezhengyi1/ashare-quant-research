"""Add source amount to an already clipped provider using only pre-cutoff bytes."""

from bisect import bisect_left, bisect_right
from pathlib import Path
import csv
import hashlib
import json
import struct

import numpy as np

AUDIT = Path(__file__).resolve().parent
SOURCE = Path(__file__).resolve().parents[3] / "data/qlib/cn_data_v2"
TARGET = AUDIT / "train_csi800_2023_2025"
calendar = (SOURCE / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
days = (TARGET / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
start = bisect_left(calendar, days[0])
stop = bisect_right(calendar, days[-1])
assert days[-1] == "2025-12-31" and calendar[start:stop] == days

provenance_path = AUDIT / "train_field_provenance.csv"
with provenance_path.open(encoding="utf-8", newline="") as handle:
    provenance = list(csv.DictReader(handle))
symbols = sorted({row["code"] for row in provenance})
assert len(symbols) == 1080 and not any(row["field"] == "amount" for row in provenance)
symbol_index = {code: j for j, code in enumerate(symbols)}
finite = np.zeros((len(days), len(symbols)), dtype=bool)
positive = np.zeros_like(finite)
missing = []

for j, code in enumerate(symbols):
    source = SOURCE / "features" / code.lower() / "amount.day.bin"
    if not source.is_file():
        missing.append(code)
        continue
    size = source.stat().st_size
    assert size >= 4 and size % 4 == 0
    with source.open("rb") as handle:
        source_first = int(struct.unpack("<f", handle.read(4))[0])
        first = max(source_first, start)
        end = min(source_first + size // 4 - 1, stop)
        assert first < end
        byte_start = 4 + 4 * (first - source_first)
        byte_end = 4 + 4 * (end - source_first)
        handle.seek(byte_start)
        payload = handle.read(byte_end - byte_start)
    assert len(payload) == byte_end - byte_start
    data = struct.pack("<f", float(first - start)) + payload
    (TARGET / "features" / code.lower() / "amount.day.bin").write_bytes(data)
    values = np.frombuffer(payload, dtype="<f4")
    local = slice(first - start, end - start)
    finite[local, j] = np.isfinite(values)
    positive[local, j] = np.isfinite(values) & (values > 0)
    provenance.append({
        "code": code, "field": "amount", "source_start_index": source_first,
        "source_size_bytes": size, "source_byte_start": byte_start, "source_byte_stop_exclusive": byte_end,
        "copied_start": calendar[first], "copied_end": calendar[end - 1], "copied_values": len(values),
        "output_sha256": hashlib.sha256(data).hexdigest(),
    })
    if (j + 1) % 200 == 0 or j + 1 == len(symbols):
        print(f"amount copied {j + 1}/{len(symbols)}", flush=True)

with provenance_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(provenance[0]))
    writer.writeheader()
    writer.writerows(provenance)

membership = {}
for family in ("csi300_pit", "csi500_pit", "csi800_pit"):
    matrix = np.zeros_like(finite)
    for line in (TARGET / "instruments" / f"{family}.txt").read_text(encoding="utf-8").splitlines():
        code, first, end = line.split("\t")
        matrix[bisect_left(days, first):bisect_right(days, end), symbol_index[code]] = True
    membership[family] = matrix

coverage_path = AUDIT / "train_daily_coverage.csv"
with coverage_path.open(encoding="utf-8", newline="") as handle:
    coverage = list(csv.DictReader(handle))
for row in coverage:
    i = bisect_left(days, row["date"])
    active = membership[row["family"]][i]
    row["amount_finite"] = int((active & finite[i]).sum())
    row["amount_positive"] = int((active & positive[i]).sum())
with coverage_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(coverage[0]))
    writer.writeheader()
    writer.writerows(coverage)


def field_values(code, field):
    data = (TARGET / "features" / code.lower() / f"{field}.day.bin").read_bytes()
    offset = int(struct.unpack("<f", data[:4])[0])
    values = np.frombuffer(data[4:], dtype="<f4").astype(np.float64)
    aligned = np.full(len(days), np.nan)
    aligned[offset:offset + len(values)] = values
    return aligned


sample_codes = symbols[::45]
ratios = []
factor_changes = 0
for code in sample_codes:
    volume = field_values(code, "volume")
    amount = field_values(code, "amount")
    vwap = field_values(code, "vwap")
    factor = field_values(code, "factor")
    train = np.array([day >= "2024-01-01" for day in days])
    valid = train & np.isfinite(volume) & np.isfinite(amount) & np.isfinite(vwap) & np.isfinite(factor)
    valid &= (volume > 0) & (amount > 0) & (vwap > 0) & (factor > 0)
    ratios.extend((vwap[valid] * volume[valid] / (amount[valid] * 10)).tolist())
    factor_changes += int(np.count_nonzero(train[1:] & np.isfinite(factor[1:]) & np.isfinite(factor[:-1]) & (factor[1:] != factor[:-1])))
ratios = np.array(ratios)
assert len(ratios) > 0
amount_audit = {
    "sample_symbols": sample_codes, "valid_stock_days": len(ratios),
    "vwap_times_volume_div_amount_times_10_median": float(np.median(ratios)),
    "absolute_ratio_error_99pct": float(np.quantile(np.abs(ratios - 1), 0.99)),
    "absolute_ratio_error_max": float(np.max(np.abs(ratios - 1))),
    "within_relative_1e-4": int(np.count_nonzero(np.abs(ratios - 1) < 1e-4)),
    "sample_factor_change_observations": factor_changes,
    "unit_source": "quantlab/core/io.py volume_scale: amount in thousand CNY; volume is raw shares / (100 * factor)",
    "transform": "raw_price = adjusted_price / factor; raw_shares = stored_volume * 100 * factor; amount_thousand = adjusted_vwap * stored_volume / 10",
    "limits": "This internal consistency test is not independent proof of raw unit provenance or point-in-time adjustment anchoring; factor is not a cash dividend/split event ledger.",
    "missing_amount_files": missing,
}
amount_path = AUDIT / "amount_units_audit.json"
amount_path.write_text(json.dumps(amount_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

manifest_path = AUDIT / "train_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["fields"].append("amount")
manifest["field_file_counts"]["copied_amount"] = len(symbols) - len(missing)
manifest["field_file_counts"]["missing_file_amount"] = len(missing)
manifest["field_provenance_sha256"] = hashlib.sha256(provenance_path.read_bytes()).hexdigest()
manifest["daily_coverage_sha256"] = hashlib.sha256(coverage_path.read_bytes()).hexdigest()
manifest["amount_audit_sha256"] = hashlib.sha256(amount_path.read_bytes()).hexdigest()
manifest["amount_appender_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(amount_audit, ensure_ascii=False, indent=2), flush=True)
