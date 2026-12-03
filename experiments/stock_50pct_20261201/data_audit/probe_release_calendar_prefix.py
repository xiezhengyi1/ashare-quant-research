"""Read only the two calendar members at the start of a partial release."""

from pathlib import Path
import hashlib
import json
import tarfile

AUDIT = Path(__file__).resolve().parent
DIRECTORY = AUDIT / "investment_data_2026-11-30"
TARGET = DIRECTORY / "partial_calendar_probe"
TARGET.mkdir(parents=True, exist_ok=True)
wanted = {"qlib_bin/calendars/day.txt", "qlib_bin/calendars/day_future.txt"}
with tarfile.open(DIRECTORY / "qlib_bin.tar.gz", mode="r|gz") as archive:
    for item in archive:
        if item.name in wanted:
            (TARGET / Path(item.name).name).write_bytes(archive.extractfile(item).read())
            wanted.remove(item.name)
            if not wanted:
                break
assert not wanted
days = (TARGET / "day.txt").read_text(encoding="utf-8").splitlines()
local = (AUDIT / "test_csi800_2025_20260929/calendars/day.txt").read_text(encoding="utf-8").splitlines()
post = [day for day in days if "2026-09-29" < day <= "2026-11-30"]
report = {
    "status": "provisional; full archive digest verification pending",
    "calendar_first": days[0], "calendar_last": days[-1], "calendar_days": len(days),
    "overlap_exact": [day for day in days if local[0] <= day <= local[-1]] == local,
    "gap_calendar_days": len(post), "gap_first": post[0], "gap_last": post[-1],
    "day_file_sha256": hashlib.sha256((TARGET / "day.txt").read_bytes()).hexdigest(),
    "day_future_file_sha256": hashlib.sha256((TARGET / "day_future.txt").read_bytes()).hexdigest(),
}
(TARGET / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
