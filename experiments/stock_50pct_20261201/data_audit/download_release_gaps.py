"""Reuse downloaded byte prefixes and fetch only uncovered archive ranges."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json

import requests

DIRECTORY = Path(__file__).resolve().parent / "investment_data_2026-11-30"
manifest = json.loads((DIRECTORY / "qlib_bin.manifest.json").read_text(encoding="utf-8"))
URL = "https://github.com/chenditc/investment_data/releases/download/2026-11-30/qlib_bin.tar.gz"
TOTAL = manifest["archive_size_bytes"]
WIDTH = 10485760
sources = [{"name": "qlib_bin.tar.gz", "start": 0}, {"name": "probe_10m.bin", "start": 71446528}]
for i, start in enumerate((71446528, 196961803, 322477078, 447992353)):
    sources.append({"name": f"part_{i}.bin", "start": start})
for path in sorted(DIRECTORY.glob("chunk_*.bin")):
    i = int(path.stem.split("_")[1])
    sources.append({"name": path.name, "start": 81932288 + i * WIDTH})
for source in sources:
    source["size"] = (DIRECTORY / source["name"]).stat().st_size
    source["end"] = source["start"] + source["size"]
    assert source["end"] <= TOTAL

with (DIRECTORY / "part_0.bin").open("rb") as a, (DIRECTORY / "probe_10m.bin").open("rb") as b:
    assert a.read(WIDTH) == b.read(WIDTH)

ordered = sorted(sources, key=lambda x: (x["start"], x["end"]))
gaps = []
cursor = 0
for source in ordered:
    if source["start"] > cursor:
        gaps.append((cursor, source["start"]))
    cursor = max(cursor, source["end"])
if cursor < TOTAL:
    gaps.append((cursor, TOTAL))
jobs = []
for first, end in gaps:
    for start in range(first, end, WIDTH):
        jobs.append({"name": f"gap_{len(jobs):03}.bin", "start": start, "end": min(end, start + WIDTH)})
plan = {"total": TOTAL, "sources": sources, "gaps": jobs}
(DIRECTORY / "range_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def download(job):
    lo, end = job["start"], job["end"]
    hi = end - 1
    response = requests.get(URL, headers={"Range": f"bytes={lo}-{hi}"}, stream=True, timeout=(30, 120))
    response.raise_for_status()
    assert response.status_code == 206
    assert response.headers["Content-Range"] == f"bytes {lo}-{hi}/{TOTAL}"
    path = DIRECTORY / job["name"]
    with path.open("wb") as handle:
        for block in response.iter_content(chunk_size=1 << 20):
            handle.write(block)
    assert path.stat().st_size == end - lo
    return job["name"], end - lo


print(f"saved bytes {TOTAL - sum(x['end'] - x['start'] for x in jobs)}; downloading {len(jobs)} missing ranges", flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(download, job) for job in jobs]
    for number, future in enumerate(as_completed(futures), 1):
        name, size = future.result()
        print(f"completed {number}/{len(jobs)}; {name} bytes {size}", flush=True)
