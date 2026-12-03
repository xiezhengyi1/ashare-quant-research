"""Check metadata/bytes and native Qlib on 2025 warmup; do not decode test prices."""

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
PROVIDER = AUDIT / "test_csi800_2025_20260929"
days = (PROVIDER / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
assert days[0] == "2025-01-02" and days[-1] == "2026-09-29"
with (AUDIT / "test_field_provenance.csv").open(encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))
for row in rows:
    path = PROVIDER / "features" / row["code"].lower() / f"{row['field']}.day.bin"
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == row["output_sha256"]
    offset = int(struct.unpack("<f", data[:4])[0])
    assert 0 <= offset < len(days)
    assert offset + (len(data) - 4) // 4 <= len(days)
    assert row["copied_end"] <= "2026-09-29"
actual_files = list((PROVIDER / "features").glob("*/*.day.bin"))
assert len(actual_files) == len(rows)

qlib.init(provider_uri=str(PROVIDER), region=REG_CN, expression_cache=None, dataset_cache=None, kernels=1)
assert [str(x.date()) for x in D.calendar(freq="day")] == days
membership = {}
for day in ("2026-01-05", "2026-01-12", "2026-06-15", "2026-09-29"):
    membership[day] = {}
    for market, expected in (("csi300_pit", 300), ("csi500_pit", 500), ("csi800_pit", 800)):
        items = D.list_instruments(D.instruments(market=market), start_time=day, end_time=day, as_list=True)
        membership[day][market] = len(items)
        assert len(items) == expected

symbols = ["SH600000", "SH600519", "SZ000001"]
raw_fields = ["$open", "$high", "$low", "$close", "$volume", "$vwap", "$factor", "$amount"]
raw = D.features(symbols, raw_fields, start_time="2025-05-19", end_time="2025-05-23", freq="day")
expressions, names = Alpha158DL.get_feature_config()
alpha = D.features(symbols, expressions, start_time="2025-05-19", end_time="2025-05-23", freq="day")
assert len(raw) > 0 and len(raw.columns) == 8
assert len(alpha.columns) == len(names) == 158
assert raw.index.get_level_values("datetime").max().strftime("%Y-%m-%d") <= "2025-12-31"
assert alpha.index.get_level_values("datetime").max().strftime("%Y-%m-%d") <= "2025-12-31"
valid = np.isfinite(alpha.to_numpy(dtype=float)).any(axis=0)
report = {
    "python_executable": sys.executable, "qlib_module": qlib.__file__, "provider": str(PROVIDER),
    "calendar_first": days[0], "calendar_last": days[-1], "calendar_days": len(days),
    "field_file_count_and_hashes_verified": len(rows), "membership_metadata_checks": membership,
    "native_d_features_checked_on_2025_warmup_only": True,
    "warmup_sample_start": "2025-05-19", "warmup_sample_end": "2025-05-23", "sample_symbols": symbols,
    "warmup_raw_rows": len(raw), "warmup_nonnull_by_field": raw.notna().sum().to_dict(),
    "warmup_alpha158_rows": len(alpha), "warmup_alpha158_columns": len(names),
    "warmup_alpha158_columns_with_finite_values": int(valid.sum()),
    "test_period_field_values_decoded": False,
    "verification_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
path = AUDIT / "test_qlib_validation.json"
path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
