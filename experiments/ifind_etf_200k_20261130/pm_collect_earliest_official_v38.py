"""Cross-check the earliest training fold using the public announcement catalogue."""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .pm_collect_earnings_panel_v38 import UNIVERSE, universe
from .pm_collect_earnings_v37 import TERMS, day_of, month_windows, params, post
from .stability import digest
from .stability_new_listings_v12 import OUT as ARCHIVE, inputs


OUT = ARCHIVE.parent/"earliest_official_v38"


def fetch_segment(job):
    first, last, kind = job
    query = {**params(first, last), "searchkey":TERMS[kind]}
    rows, evidence = [], []
    page_num = 1
    while True:
        query["pageNum"] = page_num
        file = OUT/"pages"/f"{first[:7]}_{kind}_{page_num:03d}.json"
        if file.exists():
            saved = json.loads(file.read_text(encoding="utf-8"))
            assert saved["request"] == query
            payload = saved["response"]
        else:
            payload = post(query)
        items = payload["announcements"] or []
        assert all(first <= day_of(item) <= last for item in items)
        if not file.exists():
            file.write_text(json.dumps(dict(request=query, response=payload), ensure_ascii=False), encoding="utf-8")
        evidence.append(dict(window_start=first, window_end=last, query_kind=kind, page=page_num,
                             platform_total=payload["totalAnnouncement"], rows=len(items),
                             file=file.relative_to(OUT).as_posix(), sha256=digest(file)))
        rows.extend(items)
        if not payload["hasMore"]:
            break
        assert items
        page_num += 1
    assert len(rows) == payload["totalAnnouncement"] == len({entry["announcementId"] for entry in rows})
    assert len({item["platform_total"] for item in evidence}) == 1
    return rows, evidence


def main():
    (OUT/"pages").mkdir(parents=True, exist_ok=True)
    holdings = {name[2:]:name for name in universe()}
    jobs = [(a,b,k) for a,b in month_windows() if a.startswith("2024-") for k in TERMS]
    evidence, selected = [], {}
    with ThreadPoolExecutor(max_workers=2) as workers:
        running = {workers.submit(fetch_segment, job):job for job in jobs}
        for complete in as_completed(running):
            items, meta = complete.result()
            evidence.extend(meta)
            for item in items:
                code = item["secCode"]
                if code in holdings:
                    selected[item["announcementId"]] = item
            print(running[complete], f"pages={len(meta)} raw_rows={len(items)}", flush=True)
    days = inputs("train")[0].index
    notes = []
    for item in selected.values():
        title = re.sub(r"\s+|<[^>]+>", "", item["announcementTitle"])
        dates = day_of(item)
        signal_loc = days.searchsorted(pd.Timestamp(dates), side="right")
        signal, opened = days[signal_loc:signal_loc+2].strftime("%Y-%m-%d")
        document = ("forecast" if re.search(r"业绩预(告|增|亏|盈|降|减|升|喜)", title)
                    else "flash" if "业绩快报" in title else "other_title")
        review = any(flag in title for flag in ("问询", "回复", "核查意见", "风险提示", "关注函"))
        notes.append(dict(code=holdings[item["secCode"]], publication_date=dates, signal_date=signal,
                          first_open=opened, announcement_id=item["announcementId"], title=title,
                          kind=document, review_title=review,
                          source_url="https://static.cninfo.com.cn/"+item["adjunctUrl"].lstrip("/")))
    notices = OUT/"held_universe_metadata.csv"
    pd.DataFrame(notes).sort_values(["publication_date", "code", "announcement_id"]).to_csv(notices, index=False)
    page_log = OUT/"page_log.csv"
    pd.DataFrame(evidence).sort_values(["window_start", "query_kind", "page"]).to_csv(page_log, index=False)
    proof = dict(publication_window=["2024-07-12", "2024-12-31"], segments=len(jobs), pages=len(evidence),
                 portfolio_scope=len(holdings), matched_catalogue_documents=len(notes),
                 scope="Catalogue candidate titles only; archive does not establish fiscal period or numeric direction.",
                 input_sha256={p.name:digest(p) for p in (UNIVERSE, ARCHIVE/"train_bars.csv", Path(__file__))},
                 outputs={file.name:digest(file) for file in (notices, page_log)})
    (OUT/"manifest.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print({k:v for k,v in proof.items() if k not in ("input_sha256", "outputs")}, flush=True)


if __name__ == "__main__":
    main()
