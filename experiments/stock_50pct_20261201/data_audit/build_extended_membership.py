"""Extend validated local membership with Baostock's daily metadata snapshots."""

from bisect import bisect_left, bisect_right
from pathlib import Path
import csv
import hashlib
import json

AUDIT = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data/raw/baostock/csi300_csi500_membership_20260930_20261130.json"
OLD = AUDIT / "test_csi800_2025_20260929"
CALENDAR = AUDIT / "investment_data_2026-11-30/partial_calendar_probe/day.txt"
OUT = AUDIT / "extended_membership_20261130"
OUT.mkdir(parents=True, exist_ok=True)
source_bytes = SOURCE.read_bytes()
source_sha = hashlib.sha256(source_bytes).hexdigest()
assert source_sha == "75e5487f09d2ee35f6cae95c35058426ad4701962f6025c196ef2bc1a4d3c59c"
source = json.loads(source_bytes)
old_days = (OLD / "calendars/day.txt").read_text(encoding="utf-8").splitlines()
all_days = [x for x in CALENDAR.read_text(encoding="utf-8").splitlines() if "2025-01-01" <= x <= "2026-11-30"]
assert all_days[:len(old_days)] == old_days
snapshots = source["snapshots"]
assert [x["date"] for x in snapshots] == all_days[len(old_days):]
assert len(snapshots) == 39

series = {name: [set() for _ in old_days] for name in ("csi300", "csi500")}
for family in series:
    lines = (OLD / "instruments" / f"{family}_pit.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        code, lo, hi = line.split("\t")
        for i in range(bisect_left(old_days, lo), bisect_right(old_days, hi)):
            series[family][i].add(code)
    for snapshot in snapshots:
        values = snapshot["indexes"][family]["codes"]
        assert len(values) == len(set(values))
        series[family].append(set(values))
    assert series[family][len(old_days) - 1] == series[family][len(old_days)]
series["csi800"] = [a | b for a, b in zip(series["csi300"], series["csi500"])]
assert all(len(x) == 300 for x in series["csi300"])
assert all(len(x) == 500 for x in series["csi500"])
assert all(len(x) == 800 for x in series["csi800"])

daily = []
changes = []
intervals_by_family = {}
for family, sets in series.items():
    active = {}
    intervals = []
    for i, (day, current) in enumerate(zip(all_days, sets)):
        previous = sets[i - 1] if i else set()
        added, removed = current - previous, previous - current
        for code in sorted(removed):
            intervals.append((code, active.pop(code), all_days[i - 1]))
            changes.append({"date": day, "family": family, "action": "remove", "code": code})
        for code in sorted(added):
            active[code] = day
            if i:
                changes.append({"date": day, "family": family, "action": "add", "code": code})
        daily.append({"date": day, "family": family, "members": len(current),
                      "added": len(added) if i else 0, "removed": len(removed),
                      "set_sha256": hashlib.sha256("\n".join(sorted(current)).encode()).hexdigest()})
    intervals.extend((code, start, all_days[-1]) for code, start in active.items())
    intervals.sort()
    intervals_by_family[family] = intervals
    (OUT / f"{family}_pit.txt").write_text("".join("\t".join(row) + "\n" for row in intervals), encoding="utf-8")

for filename, records, fields in (
    ("membership_daily.csv", daily, ["date", "family", "members", "added", "removed", "set_sha256"]),
    ("membership_changes.csv", changes, ["date", "family", "action", "code"]),
):
    with (OUT / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

outputs = sorted(OUT.glob("*.txt")) + sorted(OUT.glob("*.csv"))
manifest = {
    "source_snapshots_path": str(SOURCE), "source_snapshots_sha256": source_sha,
    "old_provider": str(OLD), "source_calendar_status": "release-prefix preliminary; archive digest pending",
    "first": all_days[0], "last": all_days[-1], "calendar_days": len(all_days),
    "old_days": len(old_days), "appended_daily_snapshots": len(snapshots),
    "boundary_sets_match": True, "daily_counts": {"csi300": 300, "csi500": 500, "csi800": 800},
    "family_symbols": {family: len({row[0] for row in rows}) for family, rows in intervals_by_family.items()},
    "outputs_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in outputs},
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
(OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(manifest, ensure_ascii=False, indent=2))
