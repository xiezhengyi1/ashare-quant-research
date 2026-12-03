# -*- coding: utf-8 -*-
"""下载 chenditc/investment_data 的 qlib_bin.tar.gz 到 ASCII 临时目录，支持断点续传 + sha256 校验。

用法: python download_qlib_bin.py [TAG] [--dir C:\\Temp\\dl]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import requests

H = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"}
BASE = "https://github.com/chenditc/investment_data/releases/download"


def sha256_file(path: str, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(url: str, dest: str, expected_size: int | None = None, retries: int = 6) -> None:
    for attempt in range(retries):
        try:
            have = os.path.getsize(dest) if os.path.exists(dest) else 0
            if expected_size and have == expected_size:
                print(f"[dl] already complete: {dest} ({have:,} bytes)")
                return
            headers = dict(H)
            if have:
                headers["Range"] = f"bytes={have}-"
            r = requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True)
            if r.status_code == 416:
                print("[dl] server says range unsatisfiable; restarting from 0")
                os.remove(dest)
                continue
            if have and r.status_code == 200:
                print("[dl] server ignored Range; restarting from 0")
                have = 0
            elif have and r.status_code != 206:
                raise RuntimeError(f"unexpected status {r.status_code} for ranged request")
            elif not have and r.status_code != 200:
                raise RuntimeError(f"unexpected status {r.status_code}")

            total = expected_size or (have + int(r.headers.get("content-length", 0) or 0))
            mode = "ab" if have else "wb"
            done = have
            t0 = time.time()
            last = t0
            with open(dest, mode) as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if not chunk:
                        continue
                    f.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    if now - last > 5:
                        spd = (done - have) / max(now - t0, 1e-6) / 1e6
                        pct = 100.0 * done / total if total else 0
                        print(f"[dl] {done:,}/{total:,} ({pct:.1f}%) {spd:.1f} MB/s", flush=True)
                        last = now
            print(f"[dl] finished: {dest} {os.path.getsize(dest):,} bytes in {time.time()-t0:.0f}s")
            if expected_size and os.path.getsize(dest) != expected_size:
                raise RuntimeError(f"size mismatch: got {os.path.getsize(dest):,} expected {expected_size:,}")
            return
        except Exception as e:  # noqa: BLE001
            wait = min(30, 2 ** attempt)
            print(f"[dl] attempt {attempt+1}/{retries} failed: {type(e).__name__}: {e}; retry in {wait}s", flush=True)
            time.sleep(wait)
    raise RuntimeError("download failed after retries")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tag", nargs="?", default="2026-09-29")
    ap.add_argument("--dir", default=r"C:\Temp\dl")
    args = ap.parse_args()

    outdir = os.path.join(args.dir, f"investment_data_{args.tag}")
    os.makedirs(outdir, exist_ok=True)

    man_url = f"{BASE}/{args.tag}/qlib_bin.manifest.json"
    man_path = os.path.join(outdir, "qlib_bin.manifest.json")
    r = requests.get(man_url, headers=H, timeout=60)
    r.raise_for_status()
    with open(man_path, "wb") as f:
        f.write(r.content)
    manifest = json.loads(r.content.decode("utf-8"))
    print("[manifest]", json.dumps(manifest, indent=2, ensure_ascii=False))

    tar_url = f"{BASE}/{args.tag}/qlib_bin.tar.gz"
    tar_path = os.path.join(outdir, "qlib_bin.tar.gz")
    download(tar_url, tar_path, expected_size=566_855_613)

    expected_sha = (
        manifest.get("sha256")
        or manifest.get("qlib_bin.tar.gz", {}).get("sha256")
        or (manifest.get("assets") or {}).get("qlib_bin.tar.gz", {}).get("sha256")
    )
    actual = sha256_file(tar_path)
    print(f"[sha256] actual  = {actual}")
    print(f"[sha256] expected= {expected_sha}")
    if expected_sha and actual.lower() != str(expected_sha).lower():
        print("!! SHA256 MISMATCH")
        return 2
    print("[sha256] OK" if expected_sha else "[sha256] manifest has no sha256 field; skipped")
    with open(os.path.join(outdir, "DOWNLOAD_INFO.json"), "w", encoding="utf-8") as f:
        json.dump({"tag": args.tag, "tar": tar_path, "sha256": actual, "manifest": manifest,
                   "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
