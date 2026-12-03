"""Check validation-period actions without changing the frozen training or strategy."""

import json
import re
import subprocess
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

import pandas as pd

from .stability_broad_cash import DATE, KEYWORDS, extract
from .stability_broad_data import OUT, official_notices
from .stability_broad_v7 import read_lock
from .stability_v2 import load
from .stability_v2_data import ASSETS, ROOT, SPAN, request


def split_record(jump, source, calendar, archive):
    code,date = jump["code"],jump["date"]
    reported, = [e for e in source["provider_splits"] if e["code"]==code and
                 calendar[calendar.searchsorted(e["record_date"],side="right")]==pd.Timestamp(date)]
    notice, = [n for n in source["official_split_notices"] if n["code"]==code and "拆分结果" in n["title"]
               and reported["record_date"]<=n["published"]<=date]
    pdf_path = archive/PurePosixPath(notice["source"]).name
    if not pdf_path.exists():
        pdf = request(notice["source"])
        assert pdf.startswith(b"%PDF")
        pdf_path.write_bytes(pdf)
    text = subprocess.run(["pdftotext","-layout","-enc","UTF-8",str(pdf_path),"-"],check=True,
                          capture_output=True).stdout.decode("utf-8")
    flat = re.sub(r"\s+","",unicodedata.normalize("NFKC",text))
    dates = {f"{int(y):04d}-{int(m):02d}-{int(d):02d}" for y,m,d in re.findall(DATE,flat)}
    ratio = int(reported["ratio"])
    assert reported["record_date"] in dates
    declared = rf"按1:{ratio}的?拆分比例|拆分比例(?:确定)?(?:为|是|:)(?:1:)?{ratio}(?![\d.])"
    assert re.search(declared,flat), (code,notice["source"])
    assert abs(jump["ratio"]/ratio-1)<.08
    return dict(code=code,date=date,ratio=ratio,source=notice["source"])


def check_dividends(source, pool, raw):
    left,right = SPAN["validation"]
    with ThreadPoolExecutor(max_workers=4) as queue:
        notices = [row for title,folder in KEYWORDS
                   for row in official_notices(title,raw/folder,left,right,queue) if row["code"] in pool]
    publication = pd.DataFrame(notices).drop_duplicates("source")
    publication.to_csv(OUT/"validation_distribution_disclosures.csv",index=False)
    vendor = pd.DataFrame(source["dividends"])
    joined = vendor.merge(publication,on="code",how="left")
    lag = (pd.to_datetime(joined.ex_date)-pd.to_datetime(joined.published)).dt.days
    recent = joined.loc[lag.between(0,7)]
    confirmed = set(zip(recent.code,recent.ex_date))
    vendor_rows = {(row["code"],row["ex_date"]):row for row in source["dividends"]}
    archive = raw/"exchange_dividend_pdfs"
    archive.mkdir(exist_ok=True)
    pdfs = [extract(row,archive) for row in publication.loc[~publication.source.isin(recent.source)].itertuples()]
    links = recent.to_dict("records")
    supplements = []
    for row in pdfs:
        if not left<=row["ex_date"]<=right:
            continue
        key = (row["code"],row["ex_date"])
        if key in vendor_rows:
            record = vendor_rows[key]
            assert all(abs(row[k]-v)<1e-10 if k=="per_share" else row[k]==v for k,v in record.items())
            confirmed.add(key)
            links.append(row)
        else:
            supplements.append(row)
    assert confirmed == set(vendor_rows)
    pd.DataFrame(links).to_csv(OUT/"validation_distribution_links.csv",index=False)
    (OUT/"validation_official_dividends.json").write_text(json.dumps(supplements,indent=2),encoding="utf-8")
    print(f"{len(confirmed)} validation cash distributions linked to notices, {len(pdfs)} PDF date checks")


def main():
    lock = read_lock()
    raw = OUT/"raw_validation"
    source = json.loads((OUT/"validation_corporate_candidates.json").read_text(encoding="utf-8"))
    prior = json.loads((ROOT/"validation_verified_new_splits.json").read_text(encoding="utf-8"))
    baseline, legacy = load("validation",prior)
    already = {(item["code"],item["date"]) for item in legacy["splits"]}
    archive = raw/"exchange_split_pdfs"
    archive.mkdir(exist_ok=True)
    unresolved = [jump for jump in source["observed_jumps"] if (jump["code"],jump["date"]) not in already]
    splits = [split_record(jump,source,baseline.index,archive) for jump in unresolved]
    (OUT/"validation_new_splits.json").write_text(json.dumps(splits,indent=2),encoding="utf-8")
    print(f"{len(splits)} validation splits verified from original result notices")
    check_dividends(source,set(lock["codes"])-set(ASSETS),raw)


if __name__=="__main__":
    main()
