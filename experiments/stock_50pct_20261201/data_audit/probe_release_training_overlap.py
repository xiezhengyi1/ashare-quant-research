"""Compare only 2025 bytes for fixed sample symbols from the release prefix."""

from bisect import bisect_left, bisect_right
from pathlib import Path
import hashlib
import json
import struct
import tarfile

import numpy as np

AUDIT = Path(__file__).resolve().parent
DIRECTORY = AUDIT / "investment_data_2026-11-30"
OLD = AUDIT / "train_csi800_2023_2025"
SOURCE = Path(__file__).resolve().parents[3] / "data/qlib/cn_data_v2"
SYMBOLS = ("SH600000", "SH600004", "SH600009", "SH600015", "SH600016", "SH600019")
FIELDS = ("open", "high", "low", "close", "volume", "vwap", "factor", "amount")
calendar = (SOURCE / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
train_calendar = (OLD / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
lo = bisect_left(calendar, "2025-01-01")
hi = bisect_right(calendar, "2025-12-31")
old_start = bisect_left(calendar, train_calendar[0])
size = hi - lo
wanted = {(code.lower(), f"{field}.day.bin") for code in SYMBOLS for field in FIELDS}
new = {}
with tarfile.open(DIRECTORY / "qlib_bin.tar.gz", mode="r|gz") as archive:
    for item in archive:
        parts = item.name.split("/")
        if len(parts) != 4 or parts[1] != "features" or (parts[2], parts[3]) not in wanted:
            continue
        handle = archive.extractfile(item)
        first = int(struct.unpack("<f", handle.read(4))[0])
        left = max(lo, first)
        right = min(hi, first + item.size // 4 - 1)
        assert left < right
        handle.read(4 * (left - first))
        payload = handle.read(4 * (right - left))
        assert len(payload) == 4 * (right - left)
        values = np.full(size, np.nan)
        values[left - lo:right - lo] = np.frombuffer(payload, dtype="<f4")
        new[parts[2].upper(), parts[3].split(".")[0]] = values
        wanted.remove((parts[2], parts[3]))
        if not wanted:
            break
assert not wanted


def old_values(code, field):
    path = OLD / "features" / code.lower() / f"{field}.day.bin"
    with path.open("rb") as handle:
        first = old_start + int(struct.unpack("<f", handle.read(4))[0])
        left = max(lo, first)
        right = min(hi, first + path.stat().st_size // 4 - 1)
        handle.seek(4 + 4 * (left - first))
        payload = handle.read(4 * (right - left))
    values = np.full(size, np.nan)
    values[left - lo:right - lo] = np.frombuffer(payload, dtype="<f4")
    return values


def ratio_summary(left, right):
    mask = np.isfinite(left) & np.isfinite(right) & (right != 0)
    values = left[mask] / right[mask]
    assert len(values) > 0
    median = float(np.median(values))
    return {"n": len(values), "median": median,
            "maximum_deviation_from_median": float(np.max(np.abs(values - median)))}


report = {}
for code in SYMBOLS:
    old = {field: old_values(code, field) for field in FIELDS}
    newer = {field: new[code, field] for field in FIELDS}
    report[code] = {
        "factor_old_over_new": ratio_summary(old["factor"], newer["factor"]),
        "adjusted_close_old_over_new": ratio_summary(old["close"], newer["close"]),
        "raw_close_old_over_new": ratio_summary(old["close"] / old["factor"], newer["close"] / newer["factor"]),
        "volume_new_over_old": ratio_summary(newer["volume"], old["volume"]),
        "amount_old_over_new": ratio_summary(old["amount"], newer["amount"]),
        "bit_identical_days_by_field": {field: int(np.count_nonzero(old[field] == newer[field])) for field in FIELDS},
    }
output = {
    "status": "provisional; official full-archive sha256 verification pending",
    "period": "2025-01-02 through 2025-12-31 only", "sample_selection": "six fixed earliest SH symbols, without test outcomes",
    "samples": report, "test_field_values_decoded": False,
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
path = DIRECTORY / "partial_training_overlap_2025.json"
path.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(output, ensure_ascii=False, indent=2))
