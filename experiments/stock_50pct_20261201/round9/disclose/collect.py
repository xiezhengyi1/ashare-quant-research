"""Collect dated earnings forecast classifications from Eastmoney."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import requests

URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
FIELDS = "SECUCODE,NOTICE_DATE,REPORT_DATE,PREDICT_TYPE,PREDICT_FINANCE,PREDICT_FINANCE_CODE"


def collect(first, end, output):
    def fetch(page):
        response = requests.get(URL, params=dict(
            reportName="RPT_PUBLIC_OP_NEWPREDICT",
            columns=FIELDS, sortColumns="NOTICE_DATE,SECUCODE,REPORT_DATE,PREDICT_FINANCE_CODE",
            sortTypes="-1,1,1,1", pageSize=500, pageNumber=page, source="WEB", client="WEB",
            filter=f"(NOTICE_DATE>='{first}')(NOTICE_DATE<'{end}')",
        ), timeout=30)
        response.raise_for_status()
        return json.loads(response.content)["result"]

    initial = fetch(1)
    with ThreadPoolExecutor(max_workers=5) as executor:
        pages = [initial, *executor.map(fetch, range(2, initial["pages"] + 1))]
    records = [row for page in pages for row in page["data"]]
    assert len(records) == initial["count"]
    assert all(page["count"] == initial["count"] for page in pages)
    assert all(first.isoformat() <= row["NOTICE_DATE"][:10] < end.isoformat() for row in records)
    output.write_text(json.dumps(dict(
        source=URL, report="RPT_PUBLIC_OP_NEWPREDICT", start=str(first),
        end_exclusive=str(end), pages=len(pages), count=len(records), records=records,
    ), indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(records)} rows from {len(pages)} pages")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat)
    parser.add_argument("end_exclusive", type=date.fromisoformat)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.start, args.end_exclusive, args.output)
