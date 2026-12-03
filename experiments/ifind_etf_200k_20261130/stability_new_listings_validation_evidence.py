"""Apply verified validation-period company actions to the fixed expanded universe."""

import argparse
import json
from pathlib import PurePosixPath

import pandas as pd

from .stability_broad_cash import extract
from .stability_broad_validation_actions import split_record
from .stability_new_listings_actions import assemble
from .stability_new_listings_regime_v13 import read_lock
from .stability_new_listings_v12 import OUT
from .stability_v2_data import request


FRACTIONAL = {
    "code":"589100.SH","date":"2026-06-24","ratio":2.5,
    "source":"https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-06-24/589100_20260624_3ZPP.pdf",
}
CASH = {
    "code":"520990.SH","published":"2026-06-18","record_date":"2026-06-23","ex_date":"2026-06-24",
    "payment_date":"2026-06-29","per_share":.0072,
    "source":"https://www.sse.com.cn/disclosure/fund/announcement/c/new/2026-06-18/520990_20260618_RW35.pdf",
}


def archive_pdf(url,directory):
    file = directory/PurePosixPath(url).name
    if not file.exists():
        data = request(url)
        assert data.startswith(b"%PDF")
        file.write_bytes(data)


def main(collect):
    lock = read_lock()
    if collect:
        assemble("validation",lock["new_codes"])
    directory = OUT/"raw_validation"
    raw = json.loads((OUT/"validation_corporate_candidates.json").read_text(encoding="utf-8"))
    bars = pd.read_csv(OUT/"validation_bars.csv",header=[0,1],index_col=0,parse_dates=True)
    jumps = raw["observed_jumps"]
    match, = [j for j in jumps if j["code"]==FRACTIONAL["code"] and j["date"]==FRACTIONAL["date"]]
    assert abs(match["ratio"]/FRACTIONAL["ratio"]-1)<.08
    report, = [r for r in raw["provider_splits"] if r["code"]==FRACTIONAL["code"]]
    assert report["ratio"]==FRACTIONAL["ratio"] and report["record_date"]=="2026-06-23"
    assert any(x["source"]==FRACTIONAL["source"] for x in raw["official_split_notices"])
    archive = directory/"audited_split_pdfs"
    archive.mkdir(exist_ok=True)
    archive_pdf(FRACTIONAL["source"],archive)
    splits = [split_record(j,raw,bars.index,archive) for j in jumps if j is not match]+[FRACTIONAL]
    notices = pd.read_csv(OUT/"validation_cash_notices.csv")
    payouts = pd.DataFrame(raw["dividends"])
    joined = payouts.merge(notices,on="code",how="left")
    lag = (pd.to_datetime(joined.ex_date)-pd.to_datetime(joined.published)).dt.days
    links = joined.assign(lag=lag).loc[lag.between(0,20)].sort_values("lag").drop_duplicates(["code","ex_date"])
    assert len(links)==len(payouts)==links.source.nunique()
    cash_archive = directory/"audited_cash_pdfs"
    cash_archive.mkdir(exist_ok=True)
    unmatched = notices.loc[~notices.source.isin(links.source)]
    assert unmatched.source.eq(CASH["source"]).sum()==1
    archive_pdf(CASH["source"],cash_archive)
    supplemental = [extract(row,cash_archive) for row in unmatched.loc[unmatched.source.ne(CASH["source"])].itertuples()]
    supplemental.append(CASH)
    prior = set(zip(payouts.code,payouts.ex_date))
    assert prior.isdisjoint((row["code"],row["ex_date"]) for row in supplemental)
    days = set(bars.index.strftime("%Y-%m-%d"))
    assert all(row["record_date"] in days and row["ex_date"] in days and
               (row["payment_date"] in days or row["payment_date"]>max(days)) for row in supplemental)
    pd.concat([links,pd.DataFrame(supplemental)],ignore_index=True).to_csv(
        OUT/"validation_cash_reconciliation.csv",index=False)
    events = dict(splits=splits,dividends=raw["dividends"]+
                  [{k:v for k,v in e.items() if k not in ("source","published")} for e in supplemental])
    (OUT/"validation_extra_events.json").write_text(json.dumps(events,indent=2),encoding="utf-8")
    print(f"{len(splits)} verified splits; {len(links)} source-matched payouts; {len(supplemental)} payouts from PDFs")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect",action="store_true")
    main(parser.parse_args().collect)
