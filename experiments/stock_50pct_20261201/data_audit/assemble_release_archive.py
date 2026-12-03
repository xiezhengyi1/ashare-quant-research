"""Assemble the explicit HTTP ranges and verify the official release digest."""

from pathlib import Path
import hashlib
import json
import shutil

DIRECTORY = Path(__file__).resolve().parent / "investment_data_2026-11-30"
manifest = json.loads((DIRECTORY / "qlib_bin.manifest.json").read_text(encoding="utf-8"))
target = DIRECTORY / "qlib_bin.tar.gz"
initial = 71446528
total = manifest["archive_size_bytes"]
width = 10485760
first = initial + width
assert (DIRECTORY / "probe_10m.bin").stat().st_size == width
parts = [(i, lo, min(total, lo + width)) for i, lo in enumerate(range(first, total, width))]
assert target.stat().st_size == initial
for i, start, end in parts:
    assert (DIRECTORY / f"chunk_{i:03}.bin").stat().st_size == end - start
with target.open("ab") as dest:
    with (DIRECTORY / "probe_10m.bin").open("rb") as source:
        shutil.copyfileobj(source, dest, length=8 << 20)
    for i, _, _ in parts:
        with (DIRECTORY / f"chunk_{i:03}.bin").open("rb") as source:
            shutil.copyfileobj(source, dest, length=8 << 20)
assert target.stat().st_size == total
digest = hashlib.sha256()
with target.open("rb") as handle:
    while block := handle.read(8 << 20):
        digest.update(block)
actual = digest.hexdigest()
assert "sha256:" + actual == manifest["archive_sha256"]
print(f"archive bytes {total}; sha256 {actual}; verified", flush=True)
