"""Reconcile dividend histories against original exchange notices."""

import argparse
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from urllib.parse import urlparse

import pandas as pd

from .stability_broad_data import OUT, official_notices
from .stability_v2_data import ASSETS, SPAN, request


DATE = r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日"
KEYWORDS = (("分红公告","dividends"),("收益分配公告","cash_distributions"))


def extract(notice, folder):
    assert urlparse(notice.source).netloc == "www.sse.com.cn"
    path = folder / PurePosixPath(urlparse(notice.source).path).name
    if not path.exists():
        pdf = request(notice.source)
        assert pdf.startswith(b"%PDF")
        path.write_bytes(pdf)
    body = subprocess.run(["pdftotext","-layout","-enc","UTF-8",str(path),"-"],
                          capture_output=True,check=True).stdout.decode("utf-8")
    amount = re.search(r"本次分红方案\s*[（(]\s*单位[：:]\s*元\s*/\s*10\s*份基金份额\s*[）)]\s*(\d+(?:\.\d+)?)",body)
    assert amount is not None, notice.source
    event = {"code":notice.code,"per_share":float(amount[1])/10,"source":notice.source,
             "published":notice.published}
    for label,key in (("权益登记日","record_date"),("除息日","ex_date"),("现金红利发放日","payment_date")):
        match = re.search(label+r"\s*"+DATE,body)
        assert match is not None, (notice.source,label)
        y,m,d = map(int,match.groups())
        event[key] = f"{y:04d}-{m:02d}-{d:02d}"
    assert event["published"]<=event["record_date"]<event["ex_date"]<=event["payment_date"]
    return event


def collect(stage):
    if stage=="validation":
        from .stability_broad_v7 import read_lock

        read_lock()
    pool = set(json.loads((OUT/"train_codes.json").read_text(encoding="utf-8"))) - set(ASSETS)
    source = OUT/f"raw_{stage}"
    start,end = SPAN[stage]
    notices = []
    with ThreadPoolExecutor(max_workers=4) as queue:
        for words,key in KEYWORDS:
            notices.extend(official_notices(words,source/key,start,end,queue))
    data = pd.DataFrame(n for n in notices if n["code"] in pool).drop_duplicates("source")
    data.to_csv(OUT/f"{stage}_distribution_disclosures.csv",index=False)
    payload = json.loads((OUT/f"{stage}_corporate_candidates.json").read_text(encoding="utf-8"))
    events = pd.DataFrame(payload["dividends"])
    matches = events.merge(data,on="code",how="left")
    near = (pd.to_datetime(matches.ex_date)-pd.to_datetime(matches.published)).dt.days
    matched = matches.loc[near.between(0,7)]
    assert len(events) == len(matched.drop_duplicates(["code","ex_date"]))
    matched.to_csv(OUT/f"{stage}_distribution_links.csv",index=False)
    folder = source/"exchange_dividend_pdfs"
    folder.mkdir(exist_ok=True)
    missing = [extract(n,folder) for n in data.loc[~data.source.isin(matched.source)].itertuples()]
    missing = [row for row in missing if start<=row["ex_date"]<=end]
    keys = {(row["code"],row["ex_date"]) for row in missing}
    assert len(keys)==len(missing) and keys.isdisjoint(zip(events.code,events.ex_date))
    (OUT/f"{stage}_official_dividends.json").write_text(json.dumps(missing,indent=2),encoding="utf-8")
    print(f"{stage}: {len(events)} vendor records matched to exchange notices, {len(missing)} recovered from PDFs")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=tuple(SPAN))
    collect(cli.parse_args().stage)
