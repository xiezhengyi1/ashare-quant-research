"""Archive the two later training folds' original public catalogue pages."""

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .pm_collect_earnings_panel_v38 import UNIVERSE, universe
from .pm_collect_earnings_v37 import TERMS, day_of, month_windows, params, post
from .pm_earnings_panel_readiness_v38 import contemporaneous, weights
from .stability import FOLDS, TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE, inputs


OUT = ARCHIVE.parent/"official_catalogue_2025_v39"
APRIL_FLASH = [(f"2025-04-{first:02}", f"2025-04-{last:02}", "flash")
               for first, last in ((1, 7), (8, 14), (15, 21), (22, 27), (28, 30))]


def fetch(job):
    first,last,kind = job
    query = {**params(first,last), "searchkey":TERMS[kind]}
    rows, pages = [], []
    number = 1
    while True:
        query["pageNum"] = number
        scope = f"{first}_{last}" if job in APRIL_FLASH else first[:7]
        path = OUT/"pages"/f"{scope}_{kind}_{number:03}.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            assert data["request"] == query
            reply = data["response"]
        else:
            reply = post(query)
        items = reply["announcements"] or []
        assert all(first <= day_of(item) <= last for item in items)
        if not path.exists():
            partial = path.with_suffix(".tmp")
            partial.write_text(json.dumps(dict(request=query, response=reply),ensure_ascii=False),encoding="utf-8")
            partial.replace(path)
        rows.extend(items)
        pages.append(dict(window_start=first,window_end=last,query_kind=kind,page=number,
                          reported_total=reply["totalAnnouncement"],records=len(items),
                          file=path.relative_to(OUT).as_posix(),sha256=digest(path)))
        if not reply["hasMore"]:
            break
        assert items
        number += 1
    assert len(rows) == reply["totalAnnouncement"] == len({row["announcementId"] for row in rows}), job
    assert len({row["reported_total"] for row in pages}) == 1, job
    return rows,pages


def catalogue(selected, bars, held):
    records = []
    dates = bars.index
    for item in selected.values():
        title = re.sub(r"\s+|<[^>]+>","",item["announcementTitle"])
        day = day_of(item)
        next_day = dates.searchsorted(pd.Timestamp(day),side="right")
        feasible = dates[next_day:next_day+2].strftime("%Y-%m-%d").tolist()
        signal = feasible[0] if feasible else ""
        opening = feasible[1] if len(feasible)>1 else ""
        kind = ("forecast" if re.search(r"业绩预(告|增|亏|盈|降|减|升|喜)",title)
                else "flash" if "业绩快报" in title else "other_title")
        code = item["secCode"]
        review = any(word in title for word in ("问询","回复","核查意见","风险提示","关注函"))
        records.append(dict(code=code,publication_date=day,signal_date=signal,first_open=opening,
                            announcement_id=item["announcementId"],kind=kind,title=title,review_title=review,
                            held_at_signal=code in held.get(signal,{}),
                            source_url="https://static.cninfo.com.cn/"+item["adjunctUrl"].lstrip("/")))
    return pd.DataFrame(records).sort_values(["publication_date","code","announcement_id"])


def main():
    (OUT/"pages").mkdir(parents=True,exist_ok=True)
    holdings = {name[2:] for name in universe()}
    jobs = [(a,b,kind) for a,b in month_windows() if a.startswith("2025-") for kind in TERMS
            if (a, kind) != ("2025-04-01", "flash")] + APRIL_FLASH
    selected, logs = {}, []
    with ThreadPoolExecutor(max_workers=3) as executor:
        pending = {executor.submit(fetch,job):job for job in jobs}
        for finished in as_completed(pending):
            items,pages = finished.result()
            logs.extend(pages)
            for item in items:
                if item["secCode"] in holdings:
                    selected[item["announcementId"]] = item
            print(pending[finished], f"{len(pages)} pages, {len(items)} entries",flush=True)

    bars, _, _ = inputs("train")
    positions = weights()
    _, held = contemporaneous(positions,bars,{})
    table = catalogue(selected,bars,held)
    actual = table.loc[table.held_at_signal & table.kind.isin(["forecast","flash"]) & ~table.review_title]
    reports = []
    for fold in ("2025H1","2025H2"):
        first,last = FOLDS[fold]
        found = actual.loc[actual.signal_date.between(first,last)]
        reports.append(dict(fold=fold,candidate_documents=len(found),distinct_companies=found.code.nunique(),
                            distinct_publication_dates=found.publication_date.nunique()))
    files = tuple(OUT/name for name in ("held_union_metadata.csv","held_candidate_documents.csv","page_log.csv","by_fold.csv"))
    for path,frame in zip(files,(table,actual,pd.DataFrame(logs).sort_values(["window_start","query_kind","page"]),pd.DataFrame(reports))):
        frame.to_csv(path,index=False)
    assert table.publication_date.between("2025-01-01",TRAIN_END).all()
    proof = dict(publication_dates=["2025-01-01",TRAIN_END],segments=len(jobs),page_count=len(logs),
        all_title_rows=sum(item["records"] for item in logs),matched_union_rows=len(table),
        candidate_documents=len(actual),
        inputs={p.name:digest(p) for p in (UNIVERSE, ARCHIVE/"train_bars.csv", Path(__file__).resolve())},
        outputs={p.name:digest(p) for p in files})
    (OUT/"manifest.json").write_text(json.dumps(proof,indent=2),encoding="utf-8")
    print(pd.DataFrame(reports).to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
