"""Extract calendar and instrument metadata only from the verified release."""

from collections import Counter
from pathlib import Path
import hashlib
import json
import re
import tarfile

DIRECTORY = Path(__file__).resolve().parent / "investment_data_2026-11-30"
ARCHIVE = DIRECTORY / "qlib_bin.verified.tar.gz"
OUT = DIRECTORY / "metadata"
OUT.mkdir(parents=True, exist_ok=True)
features = Counter()
symbols = set()
members = 0
with tarfile.open(ARCHIVE, mode="r|gz") as archive:
    for item in archive:
        members += 1
        if not item.isfile():
            continue
        parts = item.name.split("/")
        if len(parts) == 3 and parts[1] in ("calendars", "instruments") and re.fullmatch(r"[A-Za-z0-9_.-]+\.txt", parts[2]):
            dest = OUT / parts[1] / parts[2]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.extractfile(item).read())
        if len(parts) == 4 and parts[1] == "features" and parts[3].endswith(".day.bin"):
            symbols.add(parts[2])
            features[parts[3]] += 1

days = (OUT / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
assert days[-1] == "2026-11-30"
day_first_2026 = next(day for day in days if day >= "2026-01-01")
instrument_summary = {}
for path in sorted((OUT / "instruments").glob("*.txt")):
    rows = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]
    assert all(len(row) == 3 for row in rows)
    active_start = {code for code, first, last in rows if first <= day_first_2026 <= last}
    active_end = {code for code, first, last in rows if first <= days[-1] <= last}
    instrument_summary[path.name] = {
        "intervals": len(rows), "symbols": len({row[0] for row in rows}),
        "earliest_interval": min(row[1] for row in rows), "latest_interval": max(row[2] for row in rows),
        "active_first_2026": len(active_start), "active_last_day": len(active_end),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
report = {
    "release_tag": "2026-11-30",
    "release_page": "https://github.com/chenditc/investment_data/releases/tag/2026-11-30",
    "archive_expected_sha256": "7f67362c5f0bd6a23749107d622807516952f27ad575dca76e2635f49ea1bb7b",
    "archive_members": members, "feature_symbol_directories": len(symbols),
    "archive_field_file_counts": dict(sorted(features.items())),
    "calendar_first": days[0], "calendar_last": days[-1], "calendar_count": len(days),
    "instruments": instrument_summary,
    "test_values_decoded": False,
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(DIRECTORY / "metadata_inventory.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
