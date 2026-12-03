"""Assemble reused/new byte ranges and prove the canonical release SHA-256."""

from pathlib import Path
import hashlib
import json

DIRECTORY = Path(__file__).resolve().parent / "investment_data_2026-11-30"
manifest = json.loads((DIRECTORY / "qlib_bin.manifest.json").read_text(encoding="utf-8"))
plan = json.loads((DIRECTORY / "range_plan.json").read_text(encoding="utf-8"))
total = manifest["archive_size_bytes"]
sources = list(plan["sources"]) + list(plan["gaps"])
for source in sources:
    path = DIRECTORY / source["name"]
    assert path.stat().st_size == source["end"] - source["start"]

target = DIRECTORY / "qlib_bin.verified.tar.gz"
digest = hashlib.sha256()
used = []
cursor = 0
with target.open("wb") as output:
    while cursor < total:
        candidates = [x for x in sources if x["start"] <= cursor < x["end"]]
        source = max(candidates, key=lambda x: x["end"])
        end = min(source["end"], total)
        with (DIRECTORY / source["name"]).open("rb") as handle:
            handle.seek(cursor - source["start"])
            remaining = end - cursor
            while remaining:
                data = handle.read(min(8 << 20, remaining))
                assert data
                output.write(data)
                digest.update(data)
                remaining -= len(data)
        used.append({"name": source["name"], "start": cursor, "end": end})
        cursor = end
assert target.stat().st_size == total
actual = "sha256:" + digest.hexdigest()
assert actual == manifest["archive_sha256"]
result = {"archive": str(target), "size": total, "sha256": actual,
          "expected_sha256": manifest["archive_sha256"], "segments_used": used}
(DIRECTORY / "archive_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
