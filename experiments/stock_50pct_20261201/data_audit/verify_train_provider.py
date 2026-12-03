"""Verify the physically clipped provider with the installed native Qlib."""

from pathlib import Path
import csv
import hashlib
import json
import struct
import sys

import numpy as np
import qlib
from qlib.constant import REG_CN
from qlib.contrib.data.loader import Alpha158DL
from qlib.data import D


AUDIT = Path(__file__).resolve().parent
PROVIDER = AUDIT / "train_csi800_2023_2025"
SOURCE = Path(__file__).resolve().parents[3] / "data/qlib/cn_data_v2"
days = (PROVIDER / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
assert days[0] >= "2023-01-01" and days[-1] <= "2025-12-31"
assert all(a < b for a, b in zip(days, days[1:]))

with (AUDIT / "train_field_provenance.csv").open(encoding="utf-8", newline="") as handle:
    provenance = list(csv.DictReader(handle))
for row in provenance:
    path = PROVIDER / "features" / row["code"].lower() / f"{row['field']}.day.bin"
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == row["output_sha256"]
    offset = int(struct.unpack("<f", data[:4])[0])
    assert 0 <= offset < len(days)
    assert offset + (len(data) - 4) // 4 <= len(days)
    assert row["copied_end"] <= "2025-12-31"

samples = [row for row in provenance if row["code"] in ("SH600000", "SZ000001")]
for row in samples:
    source = SOURCE / "features" / row["code"].lower() / f"{row['field']}.day.bin"
    with source.open("rb") as handle:
        handle.seek(int(row["source_byte_start"]))
        original = handle.read(int(row["source_byte_stop_exclusive"]) - int(row["source_byte_start"]))
    target = (PROVIDER / "features" / row["code"].lower() / f"{row['field']}.day.bin").read_bytes()[4:]
    assert original == target

qlib.init(provider_uri=str(PROVIDER), region=REG_CN, expression_cache=None, dataset_cache=None, kernels=1)
qlib_days = D.calendar(start_time="2023-01-01", end_time="2025-12-31", freq="day")
assert [str(day.date()) for day in qlib_days] == days
universe = D.instruments(market="csi800_pit")
membership_counts = {}
for day in ("2024-01-02", "2024-12-31", "2025-01-02", "2025-12-31"):
    members = D.list_instruments(universe, start_time=day, end_time=day, as_list=True)
    membership_counts[day] = len(members)
    assert len(members) == 800

symbols = ["SH600000", "SH600519", "SZ000001"]
fields = ["$open", "$high", "$low", "$close", "$volume", "$vwap", "$factor", "$amount"]
raw = D.features(symbols, fields, start_time="2024-01-02", end_time="2025-12-31", freq="day")
assert len(raw) > 0 and len(raw.columns) == len(fields)
assert raw.index.get_level_values("datetime").max().strftime("%Y-%m-%d") <= "2025-12-31"
expressions, names = Alpha158DL.get_feature_config()
assert len(expressions) == len(names) == 158
alpha = D.features(symbols, expressions, start_time="2024-05-20", end_time="2024-05-24", freq="day")
assert len(alpha) > 0 and len(alpha.columns) == 158
alpha_finite = np.isfinite(alpha.to_numpy(dtype=float)).any(axis=0)
result = {
    "python_executable": sys.executable,
    "python_version": sys.version,
    "qlib_module": str(Path(qlib.__file__).resolve()),
    "provider": str(PROVIDER),
    "calendar_start": days[0], "calendar_end": days[-1], "calendar_count": len(days),
    "verified_field_files": len(provenance),
    "verified_original_byte_samples": len(samples),
    "membership_count_samples": membership_counts,
    "raw_fields": fields, "raw_rows": len(raw), "raw_nonnull_by_field": raw.notna().sum().to_dict(),
    "alpha158_requested": len(names), "alpha158_rows": len(alpha),
    "alpha158_columns_with_at_least_one_finite_value": int(alpha_finite.sum()),
    "alpha158_without_finite_value_in_sample": [name for name, valid in zip(names, alpha_finite) if not valid],
    "alpha158_sample_start": "2024-05-20", "alpha158_sample_end": "2024-05-24",
    "sample_symbols": symbols,
    "verification_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(AUDIT / "qlib_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
