"""Query all same-day CNINFO notices for fixed 2025 source differences."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from experiments.ifind_etf_200k_20261130.pm_collect_earnings_v37 import day_of, params, post


OUT = Path(__file__).resolve().parent
CATALOGUE = OUT.parent/"official_catalogue_2025_v39"
COMPARISON = CATALOGUE/"source_comparison.csv"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def differences():
    table = pd.read_csv(COMPARISON, dtype=str)
    rows = table.loc[table.source_presence.eq("right_only")].sort_values(
        ["publication_date", "code", "kind"], kind="stable")
    assert len(rows) == 37 and rows.publication_date.between("2025-01-01", "2025-12-31").all()
    return rows


def save_response(path, query, response):
    path.write_text(json.dumps(dict(request=query, response=response), ensure_ascii=False, indent=2), encoding="utf-8")


def resolve():
    rows = differences()
    rows.to_csv(OUT/"fixed_differences.csv", index=False)
    wanted = set(rows.code)
    found = {code: {} for code in wanted}
    for path in sorted((CATALOGUE/"pages").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))["response"]
        for item in data["announcements"] or []:
            code = item["secCode"]
            if code in wanted and item["orgId"]:
                found[code].setdefault(item["orgId"], path.name)
    folder = OUT/"resolve_pages"
    folder.mkdir(exist_ok=True)
    for code in sorted(wanted):
        if not found[code]:
            query = {**params("2024-01-01", "2024-06-28"), "searchkey": code,
                     "column": "sse" if code.startswith("6") else "szse"}
            path = folder/f"{code}_001.json"
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))["response"]
            else:
                payload = post(query)
                save_response(path, query, payload)
            for item in payload["announcements"] or []:
                assert "2024-01-01" <= day_of(item) <= "2024-06-28"
                if item["secCode"] == code and item["orgId"]:
                    found[code].setdefault(item["orgId"], f"resolve_pages/{code}_001.json")
        if not found[code]:
            endpoint = "https://www.cninfo.com.cn/new/information/topSearch/query"
            query = dict(keyWord=code, maxNum=10)
            request = Request(endpoint, data=urlencode(query).encode(),
                              headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/"})
            with urlopen(request, timeout=35) as response:
                payload = json.load(response)
            save_response(folder/f"{code}_topsearch.json", dict(endpoint=endpoint, **query), payload)
            for item in payload:
                if item["code"] == code and item["orgId"]:
                    found[code].setdefault(item["orgId"], f"resolve_pages/{code}_topsearch.json")
        assert len(found[code]) == 1, (code, found[code])
    records = [dict(code=code, org_id=next(iter(ids)), origin=next(iter(ids.values())))
               for code, ids in sorted(found.items())]
    (OUT/"org_resolution.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print("resolved", len(records), "companies; differences", len(rows), flush=True)


def query_pair(pair, org_id):
    day, code = pair
    folder = OUT/"query_pages"
    folder.mkdir(exist_ok=True)
    rows, page = [], 1
    while True:
        query = {**params(day, day, page), "column": "sse" if code.startswith("6") else "szse",
                 "stock": f"{code},{org_id}", "searchkey": ""}
        path = folder/f"{code}_{day}_{page:03d}.json"
        if path.exists():
            cached = json.loads(path.read_text(encoding="utf-8"))
            assert cached["request"] == query
            response = cached["response"]
        else:
            response = post(query)
            save_response(path, query, response)
        items = response["announcements"] or []
        assert all(day_of(item) == day and item["secCode"] == code for item in items)
        rows.extend(items)
        if not response["hasMore"]:
            break
        assert items
        page += 1
    assert len(rows) == response["totalAnnouncement"] == len({x["announcementId"] for x in rows})
    return dict(code=code, publication_date=day, query_status="complete", pages=page,
                announcements=len(rows), announcement_ids=[x["announcementId"] for x in rows])


def query(limit):
    rows = differences()
    pairs = list(rows[["publication_date", "code"]].drop_duplicates().itertuples(index=False, name=None))
    if limit:
        pairs = pairs[:limit]
    orgs = {x["code"]: x["org_id"] for x in json.loads((OUT/"org_resolution.json").read_text(encoding="utf-8"))}
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(query_pair, pair, orgs[pair[1]]): pair for pair in pairs}
        for job in as_completed(jobs):
            day, code = jobs[job]
            try:
                result = job.result()
            except Exception as error:
                result = dict(code=code, publication_date=day, query_status="failed", error=repr(error))
            results.append(result)
            print(code, day, result["query_status"], result.get("announcements", ""), flush=True)
    results.sort(key=lambda x: (x["publication_date"], x["code"]))
    name = "query_first10.json" if limit == 10 else "query_all.json"
    (OUT/name).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("completed", sum(x["query_status"] == "complete" for x in results), "of", len(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("resolve", "query"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    {"resolve": resolve, "query": lambda: query(args.limit)}[args.stage]()
