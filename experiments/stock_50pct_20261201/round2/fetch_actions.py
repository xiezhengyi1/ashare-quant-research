"""Fetch the market-wide corporate distributions applicable to the training windows."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests

from experiments.stock_50pct_20261201.data_audit.get_em_dividends import FIELDS, URL


def main():
    out = Path(__file__).resolve().parent / "data"
    out.mkdir(exist_ok=True)
    params = dict(reportName="RPT_SHAREBONUS_DET", columns=FIELDS, pageSize=500,
                  sortColumns="EX_DIVIDEND_DATE,SECURITY_CODE",sortTypes="1,1",
                  filter="(EX_DIVIDEND_DATE>='2024-01-01')(EX_DIVIDEND_DATE<='2025-12-31')")
    rows = []
    with requests.Session() as session:
        page = 1
        while True:
            response = session.get(URL,params={**params,"pageNumber":page},timeout=45)
            response.raise_for_status()
            data = response.json()
            assert data["success"], data["message"]
            result = data["result"]
            rows.extend(result["data"])
            if page == result["pages"]:
                break
            page += 1
    assert len(rows) == result["count"]
    dest = out / "dividends_2024_2025.csv"
    pd.DataFrame(rows).to_csv(dest,index=False,encoding="utf-8-sig")
    meta = {"source":URL,"params":params,"rows":len(rows),"pages":page,"sha256":hashlib.sha256(dest.read_bytes()).hexdigest()}
    dest.with_suffix(".json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(len(rows),page,flush=True)


if __name__ == "__main__":
    main()
