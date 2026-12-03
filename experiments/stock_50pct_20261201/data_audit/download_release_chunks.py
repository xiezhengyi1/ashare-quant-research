"""Download the remainder of one public archive as explicit 10 MiB ranges."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import json

import requests

DIRECTORY = Path(__file__).resolve().parent / "investment_data_2026-11-30"
manifest = json.loads((DIRECTORY / "qlib_bin.manifest.json").read_text(encoding="utf-8"))
URL = "https://github.com/chenditc/investment_data/releases/download/2026-11-30/qlib_bin.tar.gz"
FIRST = 71446528 + 10485760
TOTAL = manifest["archive_size_bytes"]
WIDTH = 10485760
parts = [(i, lo, min(TOTAL - 1, lo + WIDTH - 1)) for i, lo in enumerate(range(FIRST, TOTAL, WIDTH))]


def download(part):
    i, lo, hi = part
    response = requests.get(URL, headers={"Range": f"bytes={lo}-{hi}"}, stream=True, timeout=(30, 120))
    response.raise_for_status()
    assert response.status_code == 206
    assert response.headers["Content-Range"] == f"bytes {lo}-{hi}/{TOTAL}"
    path = DIRECTORY / f"chunk_{i:03}.bin"
    with path.open("wb") as handle:
        for block in response.iter_content(chunk_size=1 << 20):
            handle.write(block)
    assert path.stat().st_size == hi - lo + 1
    return i, path.stat().st_size


print(f"downloading {len(parts)} ranges using 4 workers", flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(download, part) for part in parts]
    for number, future in enumerate(as_completed(futures), 1):
        i, size = future.result()
        print(f"completed {number}/{len(parts)}; chunk {i:03} bytes {size}", flush=True)
