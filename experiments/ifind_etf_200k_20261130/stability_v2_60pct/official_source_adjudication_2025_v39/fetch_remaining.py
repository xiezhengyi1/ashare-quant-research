"""Preserve other same-day potentially relevant 2025 official notices."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from .fetch_first10 import OUT, fetch


IDS = (
    "1223031694", "1223030617", "1223028898", "1223100670", "1223100668", "1223490711",
    "1223899681", "1224163675", "1224164710", "1224164709", "1224162011", "1224237182",
    "1224236983", "1224316627", "1224342847", "1224353303", "1224366426", "1224386105",
    "1224414282", "1224414281", "1224504867", "1224519335", "1224518934", "1224518946",
    "1224613794", "1224697547", "1224721680", "1224744089", "1224770104", "1224791580", "1224791490",
)


def main():
    selected = {}
    for path in (OUT/"query_pages").glob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))["response"]
        for notice in payload["announcements"] or []:
            ident = notice["announcementId"]
            if ident in IDS:
                selected[ident] = dict(code=notice["secCode"], title=notice["announcementTitle"],
                                       url="https://static.cninfo.com.cn/"+notice["adjunctUrl"], query_page=path.name)
    assert set(selected) == set(IDS)
    result = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {pool.submit(fetch, item): item[0] for item in selected.items()}
        for job in as_completed(jobs):
            ident = jobs[job]
            try:
                record = dict(status="complete", **job.result())
            except Exception as error:
                record = dict(status="failed", announcement_id=ident, **selected[ident], error=repr(error))
            result.append(record)
            print(ident, record["status"], flush=True)
    (OUT/"remaining_pdf_sources.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("complete", sum(r["status"] == "complete" for r in result), "of", len(result), flush=True)


if __name__ == "__main__":
    main()
