"""Audit vendor adjustment scale using 2025 and anonymous boundary aggregates."""

from bisect import bisect_left, bisect_right
from pathlib import Path
import hashlib
import json
import struct

import numpy as np

AUDIT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data/qlib/cn_data_v2"
RAW = AUDIT / "marketwide_eod_tail/2026-09-29.json"
calendar = (SOURCE / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
lo, hi = bisect_left(calendar, "2025-01-01"), bisect_right(calendar, "2025-12-31")
boundary = bisect_left(calendar, "2026-09-29")
symbols = sorted({line.split("\t")[0] for line in (AUDIT / "extended_membership_20261130/csi800_pit.txt").read_text().splitlines()})
data = json.loads(RAW.read_bytes())
records = {row[0]: dict(zip(data["fields"], row)) for row in data["rows"]}


def bounded(code, field, first, stop):
    path = SOURCE / "features" / code.lower() / f"{field}.day.bin"
    with path.open("rb") as handle:
        offset = int(struct.unpack("<f", handle.read(4))[0])
        left = max(first, offset)
        right = min(stop, offset + path.stat().st_size // 4 - 1)
        values = np.full(stop - first, np.nan)
        if left < right:
            handle.seek(4 + 4 * (left - offset))
            values[left - first:right - first] = np.frombuffer(handle.read(4 * (right - left)), dtype="<f4")
    return values


calibration = {}
drifts = []
boundary_adj_errors = []
boundary_scale_errors = []
for code in symbols:
    close = bounded(code, "close", lo, hi)
    adjclose = bounded(code, "adjclose", lo, hi)
    valid = np.isfinite(close) & np.isfinite(adjclose) & (close > 0) & (adjclose > 0)
    if valid.any():
        ratio = close[valid] / adjclose[valid]
        scale = float(np.median(ratio))
        calibration[code] = scale
        drifts.append(float(np.max(np.abs(ratio / scale - 1))))
    row = records.get(code)
    if row is not None and row["adjclose"] is not None and float(row["adjclose"]) > 0:
        old_adj = bounded(code, "adjclose", boundary, boundary + 1)[0]
        old_close = bounded(code, "close", boundary, boundary + 1)[0]
        if np.isfinite(old_adj) and old_adj > 0:
            boundary_adj_errors.append(abs(old_adj / float(row["adjclose"]) - 1))
        if code in calibration and np.isfinite(old_close) and old_close > 0:
            boundary_scale_errors.append(abs(old_close / (float(row["adjclose"]) * calibration[code]) - 1))


def summary(values):
    x = np.asarray(values)
    assert len(x) > 0
    return {"count": len(x), "p99": float(np.quantile(x, .99)), "max": float(np.max(x))}


report = {
    "symbols": len(symbols), "with_2025_scale": len(calibration),
    "without_2025_scale": len(symbols) - len(calibration),
    "2025_relative_scale_drift": summary(drifts),
    "boundary_old_adjclose_vs_dolt_adjclose_relative_error": summary(boundary_adj_errors),
    "boundary_old_close_vs_dolt_adjclose_times_2025_scale_relative_error": summary(boundary_scale_errors),
    "source_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
    "individual_2026_values_output": False,
    "formula": "k=median(old_2025_close/old_2025_adjclose); new_adj_close=dolt_adjclose*k; factor=new_adj_close/dolt_raw_close",
    "limits": "A scale observed in 2025 and a boundary comparison do not prove future values or corporate-action cash/share handling.",
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(AUDIT / "dolt_adjustment_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
