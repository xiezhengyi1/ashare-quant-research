"""Check the vendor's train-period adjustment identities without future data."""

from bisect import bisect_left, bisect_right
from pathlib import Path
import hashlib
import json
import struct

import numpy as np

AUDIT = Path(__file__).resolve().parent
SOURCE = Path(__file__).resolve().parents[3] / "data/qlib/cn_data_v2"
TARGET = AUDIT / "train_csi800_2023_2025"
calendar = (SOURCE / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
days = (TARGET / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
first = bisect_left(calendar, "2024-01-01")
stop = bisect_right(calendar, "2025-12-31")
local_first = bisect_left(days, "2024-01-01")
assert calendar[first:stop] == days[local_first:]


def clipped(code, field):
    data = (TARGET / "features" / code.lower() / f"{field}.day.bin").read_bytes()
    offset = int(struct.unpack("<f", data[:4])[0])
    values = np.frombuffer(data[4:], dtype="<f4").astype(float)
    result = np.full(len(days), np.nan)
    result[offset:offset + len(values)] = values
    return result


def source_train(code, field):
    path = SOURCE / "features" / code.lower() / f"{field}.day.bin"
    with path.open("rb") as handle:
        offset = int(struct.unpack("<f", handle.read(4))[0])
        assert offset <= first
        handle.seek(4 + 4 * (first - offset))
        payload = handle.read(4 * (stop - first))
    assert len(payload) == 4 * (stop - first)
    return np.frombuffer(payload, dtype="<f4").astype(float)


result = {}
for code in ("SH600000", "SH600519", "SZ000001"):
    close = clipped(code, "close")
    factor = clipped(code, "factor")
    raw = close / factor
    raw_change = (raw[1:] / raw[:-1] - 1)[local_first - 1:]
    stored_change = source_train(code, "change")
    error = np.abs(raw_change - stored_change)
    error = error[np.isfinite(error)]
    adjusted_close = source_train(code, "adjclose")
    normalization = adjusted_close / close[local_first:]
    normalization = normalization[np.isfinite(normalization)]
    factor_change = np.abs(factor[1:] / factor[:-1] - 1)[local_first - 1:]
    factor_change = factor_change[np.isfinite(factor_change)]
    result[code] = {
        "comparable_stock_days": len(error),
        "raw_return_vs_stored_change_abs_median": float(np.median(error)),
        "raw_return_vs_stored_change_abs_max": float(np.max(error)),
        "source_adjclose_div_clipped_close_min": float(np.min(normalization)),
        "source_adjclose_div_clipped_close_max": float(np.max(normalization)),
        "factor_relative_change_gt_1e-6": int(np.sum(factor_change > 1e-6)),
        "factor_relative_change_gt_1e-4": int(np.sum(factor_change > 1e-4)),
        "factor_relative_change_gt_1e-2": int(np.sum(factor_change > 1e-2)),
    }
    assert len(error) > 0 and np.max(error) < 2e-7

report = {
    "period": "2024-01-02 through 2025-12-31",
    "source_fields_read_as_bounded_bytes": ["change", "adjclose"],
    "convention_source": "quantlab/config.py and quantlab/core/io.py",
    "raw_price_formula": "adjusted_price / factor",
    "samples": result,
    "limits": "Comparisons use fields from the same vendor, not independent raw exchange observations. Factor fluctuations alone do not identify corporate actions or their cash/share terms. Adjustment anchoring may incorporate later vendor history and must be checked before using absolute adjusted levels as point-in-time information.",
}
path = AUDIT / "adjustment_sample_audit.json"
path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
manifest_path = AUDIT / "train_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
manifest["adjustment_sample_audit_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
manifest["adjustment_auditor_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
