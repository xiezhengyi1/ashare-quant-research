import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import requests

ROOT = Path(__file__).parent


SOURCE = "央视财经《经济信息联播》"
URL = "https://api.cntv.cn/NewVideo/getVideoListByColumn?id=TOPC1451533782742171&n=100&sort=desc&p=1&bd={day:%Y%m%d}&mode=2&serviceId=tvcctv"
PREFIX = "[经济信息联播]"


def collect(day, raw_dir):
    url = URL.format(day=day)
    path = raw_dir / f"{day}.json"
    if not path.exists():
        with requests.Session() as session:
            session.trust_env = False
            try:
                response = session.get(url, timeout=12)
                response.raise_for_status()
                raw = response.content
                entries = json.loads(raw)["data"]["list"]
            except (requests.RequestException, ValueError, KeyError) as error:
                return [], (day, url, "request_failed", 0, "", str(error))
        if not entries:
            return [], (day, url, "empty_response", 0, "", "")
        path.write_bytes(raw)
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    entries = json.loads(raw)["data"]["list"]
    rows_by_url = {
        row["url"]: (day, row["title"].removeprefix(PREFIX).strip(), SOURCE, row["url"])
        for row in entries
        if row["time"][:10] == day.isoformat()
        and row["url"].startswith(f"https://tv.cctv.com/{day:%Y/%m/%d}/")
        and row["mode"] == 1
        and row["title"].startswith(PREFIX)
    }
    rows = list(rows_by_url.values())
    status = "page_limit" if len(entries) >= 100 else "covered" if rows else "no_segments"
    return rows, (day, url, status, len(rows), digest, "")


def write(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(headers)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "test"))
    parser.add_argument("start", type=date.fromisoformat)
    parser.add_argument("end", type=date.fromisoformat)
    args = parser.parse_args()
    if (args.stage == "train" and args.end.year >= 2026) or (args.stage == "test" and args.start.year != 2026):
        parser.error("training ends by 2025 and test begins in 2026")
    raw_dir = ROOT / f"finance_raw_{args.stage}"
    raw_dir.mkdir(exist_ok=True)
    days = [args.start + timedelta(days=n) for n in range((args.end - args.start).days + 1)]
    with ThreadPoolExecutor(max_workers=24) as executor:
        records = list(executor.map(lambda day: collect(day, raw_dir), days))
    articles = [row for rows, status in records if status[2] == "covered" for row in rows]
    write(ROOT / f"media_{args.stage}.csv", ("published", "headline", "source"), (row[:3] for row in articles))
    write(ROOT / f"article_links_{args.stage}.csv", ("published", "headline", "source", "url"), articles)
    write(ROOT / f"coverage_{args.stage}.csv", ("published", "archive_url", "status", "count", "sha256", "error"), (status for _, status in records))
    print(f"{sum(status[2] == 'covered' for _, status in records)}/{len(days)} covered days, {len(articles)} segments")


if __name__ == "__main__":
    main()


