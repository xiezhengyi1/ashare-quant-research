"""Build a historical Shanghai ETF candidate catalogue from listing disclosures."""

import calendar
import itertools
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .stability_notice_train import fetch
from .stability_v2_data import ROOT


OUT = ROOT / "sse_listing_archive"
QUARTERS = tuple(itertools.product(range(2021,2026), (1,4,7,10)))


def collect(period):
    year, month = period
    left = f"{year}-{month:02d}-01"
    right = f"{year}-{month+2:02d}-{calendar.monthrange(year,month+2)[1]}"
    p = fetch("",1,left,right,archive=OUT/"raw_quarterly",title="上市交易公告书",bulletin_types="fund02",size=150)
    rows = p["result"]
    assert len(rows) == p["pageHelp"]["total"] == len({e["URL"] for e in rows}), (period,p["pageHelp"]["total"])
    assert all(left <= e["SSEDATE"] <= right for e in rows)
    return rows


def main():
    (OUT/"raw_quarterly").mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        entries = pd.DataFrame(e for quarter in pool.map(collect,QUARTERS) for e in quarter)
    entries = entries.loc[entries.TITLE.str.contains("交易型开放式") & entries.TITLE.str.contains("指数")
                          & ~entries.TITLE.str.contains("联接")].copy()
    entries = entries.sort_values(["SSEDATE","SECURITY_CODE","URL"])
    assert entries.SECURITY_CODE.str.fullmatch(r"5\d{5}").all()
    entries["code"] = entries.SECURITY_CODE + ".SH"
    entries["publication"] = entries.SSEDATE
    entries["link"] = "https://www.sse.com.cn" + entries.URL
    columns = ["code","publication","TITLE","FUND_EXPANSION_ABBR","link"]
    entries[columns].to_csv(OUT/"listing_disclosures.csv",index=False)
    catalog = entries.drop_duplicates("code")
    catalog[columns].to_csv(OUT/"first_listing_disclosures.csv",index=False)
    print(catalog.groupby(catalog.publication.str[:4]).size().to_string())
    print(f"{len(entries)} ETF disclosures for {len(catalog)} unique codes")


if __name__ == "__main__":
    main()
