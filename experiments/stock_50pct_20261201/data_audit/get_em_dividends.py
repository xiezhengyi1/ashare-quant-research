"""Download implemented cash/bonus-share terms for all ex dates in the test window."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests


OUT = Path(__file__).resolve().parent
URL = "https://datacenter-web.eastmoney.com/api/data/v1/get"
FIELDS = ("SECUCODE,SECURITY_NAME_ABBR,BONUS_RATIO,IT_RATIO,PRETAX_BONUS_RMB,PLAN_NOTICE_DATE,"
          "EQUITY_RECORD_DATE,EX_DIVIDEND_DATE,REPORT_DATE,ASSIGN_PROGRESS,IMPL_PLAN_PROFILE,NOTICE_DATE,PUBLISH_DATE")


def main():
    params = dict(reportName="RPT_SHAREBONUS_DET", columns=FIELDS, pageSize=500,
                  sortColumns="EX_DIVIDEND_DATE,SECURITY_CODE", sortTypes="1,1",
                  filter="(EX_DIVIDEND_DATE>='2026-01-01')(EX_DIVIDEND_DATE<='2026-11-30')")
    rows, page = [], 1
    session = requests.Session()
    while True:
        response = session.get(URL, params={**params,"pageNumber":page}, timeout=30)
        response.raise_for_status()
        payload = response.json()
        assert payload["success"], payload["message"]
        result = payload["result"]
        rows.extend(result["data"])
        if page == result["pages"]:
            break
        page += 1
    assert len(rows) == result["count"]
    frame = pd.DataFrame(rows)
    dest = OUT / "eastmoney_ex_dividends_20261130.csv"
    frame.to_csv(dest, index=False,encoding="utf-8-sig")
    meta = {"url":URL, "params":params, "retrieved_utc":datetime.now(timezone.utc).isoformat(),
            "rows":len(frame), "pages":page, "sha256":hashlib.sha256(dest.read_bytes()).hexdigest(),
            "cash_unit":"yuan per 10 shares", "stock_units":"per 10 shares",
            "limits":"Payment and bonus-share tradability dates are not present in this endpoint."}
    (OUT / "eastmoney_ex_dividends_20261130.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta["rows"], "rows", page, "pages")


if __name__ == "__main__":
    main()
