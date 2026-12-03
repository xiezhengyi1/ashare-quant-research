"""Collect date-bounded CNINFO announcement metadata for a fixed historical sample."""

import argparse
import calendar
import csv
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from .stability import FOLDS


BASE = Path(__file__).resolve().parent
REPO = BASE.parents[1]
OUT = BASE / "stability_v2_60pct" / "earnings_events_v37"
MEMBERSHIP = REPO / "data/qlib/cn_data_v2/instruments/csi500_pit.txt"
TRAIN_BARS = BASE / "stability_v2_60pct/listed_2024_2025_v12/train_bars.csv"
ANCHOR = "2024-06-28"
START, END = "2024-07-12", "2025-12-31"
URL = "https://www.cninfo.com.cn/new/hisAnnouncement/query"
HEADERS = {"User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/"}
TERMS = {"forecast": "业绩预", "flash": "业绩快报"}
EXCLUDE = ("问询", "回复", "监管", "风险提示", "进展", "核查意见", "说明", "审核", "关注函")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def post(params):
    request = Request(URL, data=urlencode(params).encode(), headers=HEADERS)
    with urlopen(request, timeout=35) as response:
        return json.load(response)


def day_of(item):
    return datetime.fromtimestamp(item["announcementTime"] / 1000,
                                  timezone(timedelta(hours=8))).strftime("%Y-%m-%d")


def params(start, end, page=1):
    return dict(pageNum=page, pageSize=30, column="sse", tabName="fulltext", stock="", searchkey="",
                seDate=f"{start}~{end}", isHLtitle="false")


def intervals():
    result = []
    with MEMBERSHIP.open(encoding="utf-8") as file:
        for line in file:
            code, start, end = line.rstrip().split("\t")
            if start <= END and end >= "2024-01-01":
                result.append((code, max(start, "2024-01-01"), min(end, END)))
    return result


def fixed_universe(ranges):
    active = {code for code, start, end in ranges if start <= ANCHOR <= end}
    selected = sorted(code for code in active if code.startswith("SH"))[:50]
    selected += sorted(code for code in active if code.startswith("SZ"))[:50]
    assert len(selected) == 100
    return selected


def resolve(code):
    digits = code[2:]
    request = {**params("2024-01-01", ANCHOR), "searchkey": digits}
    data = post(request)
    rows = data["announcements"] or []
    for row in rows:
        assert "2024-01-01" <= day_of(row) <= ANCHOR
    ids = sorted({row["orgId"] for row in rows if row["secCode"] == digits})
    return dict(code=code, org_id=ids[0] if len(ids) == 1 else None,
                page=1, returned=len(rows), total=data["totalAnnouncement"], has_more=data["hasMore"],
                matching_rows=sum(row["secCode"] == digits for row in rows), matching_org_ids=ids)


def month_windows():
    for year in (2024, 2025):
        for month in range(7 if year == 2024 else 1, 13):
            first = f"{year}-{month:02d}-{12 if (year, month) == (2024, 7) else 1:02d}"
            last = f"{year}-{month:02d}-{calendar.monthrange(year, month)[1]:02d}"
            yield first, last


def retrieve(job):
    batch_name, batch, first, last, kind = job
    stocks = ";".join(f"{item['code'][2:]},{item['org_id']}" for item in batch)
    expected = {item["code"][2:] for item in batch}
    exchange = batch[0]["code"][:2]
    query = {**params(first, last), "column": "sse" if exchange == "SH" else "szse",
             "stock": stocks, "searchkey": TERMS[kind]}
    rows, pages = [], []
    page = 1
    while True:
        query["pageNum"] = page
        payload = post(query)
        items = payload["announcements"] or []
        for row in items:
            assert first <= day_of(row) <= last and row["secCode"] in expected
        archive = OUT / "pages" / f"{batch_name}_{first[:7]}_{kind}_{page:03d}.json"
        archive.write_text(json.dumps(dict(request=query.copy(), response=payload), ensure_ascii=False), encoding="utf-8")
        rows.extend(items)
        pages.append(dict(batch=batch_name, month=first[:7], query_kind=kind, page=page,
                          first=first, last=last, returned=len(items), total=payload["totalAnnouncement"],
                          has_more=payload["hasMore"], file=archive.name, sha256=sha(archive)))
        if not payload["hasMore"]:
            break
        assert items
        page += 1
    ids = [row["announcementId"] for row in rows]
    complete = len(rows) == payload["totalAnnouncement"] and len(set(ids)) == len(ids)
    return rows, pages, dict(batch=batch_name, month=first[:7], query_kind=kind, first=first, last=last,
                             stock_count=len(batch), pages=page, returned=len(rows),
                             api_total=payload["totalAnnouncement"], complete=complete)


def title_period(title):
    pattern = r"(202[45])年?(第一季度|一季度|半年度|上半年|半年|前三季度|第三季度|三季度|年度|全年)"
    match = re.search(pattern, re.sub(r"\s+", "", title))
    if not match:
        return None
    period = match.group(2)
    label = "H1" if period in ("半年度", "上半年", "半年") else "Q1" if "一季度" in period else "Q3" if "三季度" in period else "FY"
    return f"{match.group(1)}{label}"


def metadata(use_saved_orgs, use_saved_pages):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pages").mkdir(exist_ok=True)
    ranges = intervals()
    selected = fixed_universe(ranges)
    if use_saved_orgs:
        lookups = json.loads((OUT / "org_lookup.json").read_text(encoding="utf-8"))
        assert [row["code"] for row in lookups] == selected
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            lookups = list(pool.map(resolve, selected))
    resolved = [x for x in lookups if x["org_id"]]
    pd.DataFrame(lookups).to_json(OUT / "org_lookup.json", orient="records", force_ascii=False, indent=2)
    pd.DataFrame([dict(code=code, anchor=ANCHOR, org_id=next(x["org_id"] for x in lookups if x["code"] == code))
                  for code in selected]).to_csv(OUT / "fixed_universe.csv", index=False)
    print(f"ORGS selected={len(selected)} resolved={len(resolved)} unresolved={len(selected)-len(resolved)}", flush=True)
    batches = []
    for exchange in ("SH", "SZ"):
        group = [x for x in resolved if x["code"].startswith(exchange)]
        batches += [(f"{exchange}{i//25+1}", group[i:i+25]) for i in range(0, len(group), 25)]
    jobs = [(name, group, first, last, kind) for name, group in batches
            for first, last in month_windows() for kind in TERMS]
    rows, pages, segments = [], [], []
    if use_saved_pages:
        pages = pd.read_csv(OUT / "page_log.csv").to_dict("records")
        segments = pd.read_csv(OUT / "segment_log.csv").to_dict("records")
        assert len(segments) == len(jobs)
        for item in pages:
            archive = OUT / "pages" / item["file"]
            assert sha(archive) == item["sha256"]
            saved = json.loads(archive.read_text(encoding="utf-8"))
            assert saved["request"]["seDate"] == f"{item['first']}~{item['last']}"
            found = saved["response"]["announcements"] or []
            assert len(found) == item["returned"]
            assert all(item["first"] <= day_of(row) <= item["last"] for row in found)
            rows.extend(found)
        print(f"PAGES reused={len(pages)} segments={len(segments)} rows={len(rows)}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(retrieve, job) for job in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                found, evidence, segment = future.result()
                rows.extend(found)
                pages.extend(evidence)
                segments.append(segment)
                if i % 20 == 0 or i == len(jobs):
                    print(f"PAGES completed={i}/{len(jobs)} rows={len(rows)} pages={len(pages)}", flush=True)
    assert all(row["complete"] for row in segments)
    pd.DataFrame(pages).sort_values(["batch", "month", "query_kind", "page"]).to_csv(OUT/"page_log.csv", index=False)
    pd.DataFrame(segments).sort_values(["batch", "month", "query_kind"]).to_csv(OUT/"segment_log.csv", index=False)
    dates = []
    with TRAIN_BARS.open(encoding="utf-8", newline="") as file:
        for row in csv.reader(file):
            if row and row[0].startswith(("2024-", "2025-")):
                dates.append(row[0])
    after = {day: dates[i+1] if i+1 < len(dates) else None for i, day in enumerate(dates)}
    events = {}
    for row in rows:
        title = re.sub(r"\s+|<[^>]+>", "", row["announcementTitle"])
        if any(word in title for word in EXCLUDE):
            continue
        if re.search(r"业绩预(告|增|亏|盈|降|减|升|喜)", title):
            kind = "forecast"
        elif "业绩快报" in title:
            kind = "flash"
        else:
            continue
        pub = day_of(row)
        signal = next((x for x in dates if x > pub), None)
        execute = after.get(signal)
        fold = next((k for k, (a, b) in FOLDS.items() if signal and a <= signal <= b), None)
        exchange = next(x[:2] for x in selected if x[2:] == row["secCode"])
        symbol = exchange + row["secCode"]
        key = row["announcementId"]
        events[key] = dict(announcement_id=key, code=symbol, title=title, disclosure_date=pub,
                           timestamp_precision="date_only", first_allowed_close_signal=signal,
                           earliest_simulated_open=execute, signal_fold=fold,
                           kind=kind, version="correction" if any(v in title for v in ("更正", "修正")) else "initial_or_other",
                           title_report_period=title_period(title),
                           retrospective_member_on_disclosure=any(c == symbol and a <= pub <= b for c, a, b in ranges),
                           source_url="https://static.cninfo.com.cn/"+row["adjunctUrl"])
    data = pd.DataFrame(events.values()).sort_values(["disclosure_date", "code", "announcement_id"])
    data.to_csv(OUT/"announcement_metadata.csv", index=False)
    summary = []
    for fold in FOLDS:
        sub = data.loc[data.signal_fold.eq(fold)]
        known = sub.dropna(subset=["title_report_period"])
        pairs = known.drop_duplicates(["code", "title_report_period"])
        unknown = sub.title_report_period.isna().sum()
        summary.append(dict(fold=fold, metadata_documents=len(sub), companies=sub.code.nunique(),
                            corrections=int(sub.version.eq("correction").sum()),
                            explicit_company_period=len(pairs), unknown_period_documents=int(unknown),
                            optimistic_company_period_upper=len(pairs)+int(unknown),
                            retrospectively_member_documents=int(sub.retrospective_member_on_disclosure.sum())))
    pd.DataFrame(summary).to_csv(OUT/"metadata_by_fold.csv", index=False)
    known = data.loc[data.signal_fold.notna() & data.title_report_period.notna()]
    unknown_total = int((data.signal_fold.notna() & data.title_report_period.isna()).sum())
    explicit_total = len(known.drop_duplicates(["code", "title_report_period"]))
    record = dict(anchor=ANCHOR, selected=len(selected), resolved=len(resolved), unresolved=len(selected)-len(resolved),
                  batch_count=len(batches), jobs=len(jobs), pages=len(pages), segments=len(segments),
                  incomplete_segments=sum(not x["complete"] for x in segments),
                  raw_records=len(rows), distinct_metadata_documents=len(data),
                  title_explicit_company_period=explicit_total,
                  optimistic_company_period_upper=explicit_total+unknown_total,
                  signal_folds=FOLDS,
                  source_hashes={str(MEMBERSHIP.relative_to(REPO)):sha(MEMBERSHIP),
                                 str(TRAIN_BARS.relative_to(REPO)):sha(TRAIN_BARS),
                                 str(Path(__file__).relative_to(REPO)):sha(Path(__file__))},
                  caveats=["The fixed sample uses reconstructed historical CSI500 membership, not independently verified publication-time constituent notices.",
                           "No later constituent labels are used to select the fixed sample; retrospective membership is only an audit field.",
                           "The endpoint search category was empirically ineffective; titles and exact security code were filtered explicitly.",
                           "Unresolved org IDs are missing coverage, not zero announcements.",
                           "Title-derived report period is unverified metadata; raw documents require manual parsing.",
                           "PDF-parsable company-period counts are not established by metadata."])
    (OUT/"metadata_manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False), flush=True)
    print(json.dumps(record, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-saved-orgs", action="store_true")
    parser.add_argument("--use-saved-pages", action="store_true")
    args = parser.parse_args()
    metadata(args.use_saved_orgs, args.use_saved_pages)
