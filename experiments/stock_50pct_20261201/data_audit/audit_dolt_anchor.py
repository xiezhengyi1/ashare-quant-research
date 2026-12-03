"""Compare the shared boundary anonymously; never print individual test prices."""

from bisect import bisect_left
from pathlib import Path
import hashlib
import json
import struct

import numpy as np

AUDIT = Path(__file__).resolve().parent
OLD = AUDIT / "test_csi800_2025_20260929"
SOURCE = AUDIT / "marketwide_eod_tail/2026-09-29.json"
DAY = "2026-09-29"
days = (OLD / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
i = bisect_left(days, DAY)
assert days[i] == DAY
members = set()
for line in (OLD / "instruments/csi800_pit.txt").read_text(encoding="utf-8").splitlines():
    code, first, last = line.split("\t")
    if first <= DAY <= last:
        members.add(code)
assert len(members) == 800
payload = SOURCE.read_bytes()
data = json.loads(payload)
assert data["date"] == DAY
rows = {row[0]: dict(zip(data["fields"], row)) for row in data["rows"]}


def value(code, field):
    path = OLD / "features" / code.lower() / f"{field}.day.bin"
    with path.open("rb") as handle:
        start = int(struct.unpack("<f", handle.read(4))[0])
        handle.seek(4 + 4 * (i - start))
        return struct.unpack("<f", handle.read(4))[0]


ratios = {key: [] for key in ("open", "high", "low", "close", "volume", "amount")}
source_present = 0
valid_fields = 0
for code in sorted(members):
    if code not in rows:
        continue
    source_present += 1
    source = rows[code]
    fields = ("open", "high", "low", "close", "volume", "amount", "adjclose")
    if not all(source[field] is not None for field in fields):
        continue
    local = {field: value(code, field) for field in ("open", "high", "low", "close", "volume", "amount", "factor")}
    if not all(np.isfinite(x) for x in local.values()) or local["factor"] <= 0:
        continue
    if not all(np.isfinite(float(source[field])) and float(source[field]) > 0 for field in fields):
        continue
    valid_fields += 1
    for field in ("open", "high", "low", "close"):
        ratios[field].append(local[field] / local["factor"] / float(source[field]))
    ratios["volume"].append(local["volume"] * local["factor"] / float(source["volume"]))
    ratios["amount"].append(local["amount"] / float(source["amount"]))

summary = {}
for field, values in ratios.items():
    a = np.array(values)
    assert len(a) > 0
    summary[field] = {"count": len(a), "median_ratio": float(np.median(a)),
                      "absolute_error_from_1_p99": float(np.quantile(np.abs(a - 1), .99)),
                      "absolute_error_from_1_max": float(np.max(np.abs(a - 1)))}
report = {
    "date": DAY, "members": len(members), "source_rows_for_members": source_present,
    "rows_with_all_fields": valid_fields,
    "source_file_sha256": hashlib.sha256(payload).hexdigest(), "source_commit": data["commit"],
    "ratios": summary,
    "price_output": "none; anonymous aggregate comparison only",
    "meaning": "raw OHLC=local adjusted OHLC/factor; source volume is expected local volume*factor; source amount is expected local amount",
    "limits": "One boundary date and one source cannot establish full history, future factors, cash dividends, or index announcement time.",
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(AUDIT / "dolt_anchor_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
