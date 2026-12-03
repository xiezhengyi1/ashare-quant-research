"""Check actual second-page behavior and batched versus individual queries."""

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/"}
CASES = (("SH600022", "2024-07", "forecast"), ("SH600129", "2025-01", "forecast"),
         ("SH600129", "2025-03", "forecast"), ("SZ000728", "2025-01", "flash"),
         ("SZ000729", "2025-07", "forecast"))


def day(row):
    return datetime.fromtimestamp(row["announcementTime"]/1000, timezone(timedelta(hours=8))).strftime("%Y-%m-%d")


def post(query):
    with urlopen(Request(URL, data=urlencode(query).encode(), headers=HEADERS), timeout=30) as response:
        return json.load(response)


def individual(case):
    code, month, kind = case
    with (HERE / "page_log.csv").open(encoding="utf-8", newline="") as file:
        page_rows = [row for row in csv.DictReader(file) if row["month"] == month and row["query_kind"] == kind]
    batches = {}
    for page in page_rows:
        saved = json.loads((HERE/"pages"/page["file"]).read_text(encoding="utf-8"))
        stocks = saved["request"]["stock"].split(";")
        matches = [x for x in stocks if x.split(",")[0] == code[2:]]
        if matches:
            batches[page["batch"]] = (matches[0], saved["request"])
    assert len(batches) == 1
    batch, (stock, request) = next(iter(batches.items()))
    batch_ids = set()
    for page in page_rows:
        if page["batch"] == batch:
            saved = json.loads((HERE/"pages"/page["file"]).read_text(encoding="utf-8"))
            batch_ids.update(row["announcementId"] for row in (saved["response"]["announcements"] or [])
                             if row["secCode"] == code[2:])
    request["stock"], request["pageNum"] = stock, 1
    data = post(request)
    rows = data["announcements"] or []
    assert not data["hasMore"] and len(rows) == data["totalAnnouncement"]
    assert all(row["secCode"] == code[2:] and request["seDate"][:10] <= day(row) <= request["seDate"][-10:] for row in rows)
    single_ids = {row["announcementId"] for row in rows}
    assert single_ids == batch_ids
    return dict(code=code, month=month, kind=kind, batch=batch, count=len(rows),
                announcement_ids=sorted(single_ids), request=request, matches_batch=True)


def main():
    query = dict(pageNum=1, pageSize=30, column="sse", tabName="fulltext", stock="",
                 searchkey="业绩预", seDate="2025-01-01~2025-01-31", isHLtitle="false")
    results = []
    for page in (1, 2):
        query["pageNum"] = page
        data = post(query)
        rows = data["announcements"] or []
        assert len(rows) == 30 and data["hasMore"]
        assert all("2025-01-01" <= day(row) <= "2025-01-31" for row in rows)
        results.append(dict(page=page, total=data["totalAnnouncement"], count=len(rows),
                            has_more=data["hasMore"], announcement_ids=[row["announcementId"] for row in rows]))
    assert results[0]["total"] == results[1]["total"]
    assert not set(results[0]["announcement_ids"]) & set(results[1]["announcement_ids"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks = list(pool.map(individual, CASES))
    result = dict(all_market_pagination=dict(query={**query, "pageNum":"1 and 2"}, pages=results,
                                             counted_in_sample=False), individual_batch_checks=checks)
    target = HERE / "pagination_probe.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("all-market page counts", [(x["page"], x["count"], x["total"]) for x in results])
    print("individual vs batch", [(x["code"], x["month"], x["count"]) for x in checks])
    print("sha256", hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
