"""Verify bridged test storage and Qlib metadata without reporting test prices."""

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
SOURCE = Path(__file__).resolve().parents[3] / "data/qlib/cn_data_v2"
PROVIDER = AUDIT / "test_csi800_2025_20261130_dolt"
days = (PROVIDER / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
assert days[0] == "2025-01-02" and days[-1] == "2026-11-30" and len(days) == 462
with (AUDIT / "dolt_test_field_provenance.csv").open(encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))
for row in rows:
    path = PROVIDER / "features" / row["code"].lower() / f"{row['field']}.day.bin"
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == row["output_sha256"]
    offset = int(struct.unpack("<f", data[:4])[0])
    assert offset >= 0 and offset + (len(data) - 4) // 4 == len(days)
    old_count = days.index(row["old_last_day"]) - days.index(row["old_first_day"]) + 1
    assert hashlib.sha256(data[4:4 + 4 * old_count]).hexdigest() == row["old_sha256"]
actual = list((PROVIDER / "features").glob("*/*.day.bin"))
assert len(actual) == len(rows) == 932 * 8

calendar = (SOURCE / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
samples = [row for row in rows if row["code"] in ("SH600000", "SZ000001", "SH603083", "SZ301297")]
for row in samples:
    path = SOURCE / "features" / row["code"].lower() / f"{row['field']}.day.bin"
    first, last = calendar.index(row["old_first_day"]), calendar.index(row["old_last_day"])
    with path.open("rb") as handle:
        offset = int(struct.unpack("<f", handle.read(4))[0])
        handle.seek(4 + 4 * (first - offset))
        original = handle.read(4 * (last - first + 1))
    target = PROVIDER / "features" / row["code"].lower() / f"{row['field']}.day.bin"
    assert original == target.read_bytes()[4:4 + len(original)]

qlib.init(provider_uri=str(PROVIDER), region=REG_CN, expression_cache=None, dataset_cache=None, kernels=1)
assert [str(day.date()) for day in D.calendar(freq="day")] == days
membership = {}
for date in ("2026-09-29", "2026-09-30", "2026-10-12", "2026-10-19", "2026-11-30"):
    membership[date] = {}
    for name, expected in (("csi300_pit", 300), ("csi500_pit", 500), ("csi800_pit", 800)):
        members = D.list_instruments(D.instruments(market=name), start_time=date, end_time=date, as_list=True)
        membership[date][name] = len(members)
        assert len(members) == expected
symbols = ["SH600000", "SH600519", "SZ000001"]
fields = ["$open", "$high", "$low", "$close", "$volume", "$vwap", "$factor", "$amount"]
raw = D.features(symbols, fields, start_time="2025-05-19", end_time="2025-05-23", freq="day")
expressions, names = Alpha158DL.get_feature_config()
alpha = D.features(symbols, expressions, start_time="2025-05-19", end_time="2025-05-23", freq="day")
assert len(raw) > 0 and len(raw.columns) == 8 and len(alpha.columns) == len(names) == 158
assert raw.index.get_level_values("datetime").max().strftime("%Y-%m-%d") <= "2025-12-31"
assert alpha.index.get_level_values("datetime").max().strftime("%Y-%m-%d") <= "2025-12-31"
with (AUDIT / "dolt_test_daily_coverage.csv").open(encoding="utf-8", newline="") as handle:
    coverage = list(csv.DictReader(handle))
assert len(coverage) == 39 and all(int(row["members"]) == 800 for row in coverage)
result = {
    "provider": str(PROVIDER), "python_executable": sys.executable, "qlib_module": qlib.__file__,
    "calendar_first": days[0], "calendar_last": days[-1], "calendar_days": len(days),
    "field_files_verified": len(rows), "old_prefix_hashes_verified": len(rows),
    "original_byte_sample_comparisons": len(samples), "membership_metadata_checks": membership,
    "native_features_checked_in_2025_warmup_only": True,
    "warmup_raw_rows": len(raw), "warmup_raw_fields": len(raw.columns),
    "warmup_alpha158_columns": len(names),
    "warmup_alpha158_columns_with_finite_values": int(np.isfinite(alpha.to_numpy(dtype=float)).any(axis=0).sum()),
    "tail_coverage_range": {key: [min(int(r[key]) for r in coverage), max(int(r[key]) for r in coverage)]
                            for key in ("source_rows", "open_finite", "high_finite", "low_finite", "close_finite", "volume_finite", "vwap_finite", "factor_finite", "amount_finite", "all_eight_finite")},
    "individual_test_prices_or_returns_reported": False,
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(AUDIT / "dolt_test_qlib_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
