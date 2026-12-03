"""Collect training-period raw prices for ETF codes disclosed before 2024."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .stability_listings_sse import OUT
from .stability_notice_train import dated_notices
from .stability_v2_data import ROOT, SPAN, request


def collect(job):
    code, archive, start, end = job
    ticker, exchange = code.split(".")
    symbol = f"{exchange.lower()}{ticker}"
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={symbol},day,{start},{end},640,"
    dest = archive/f"{code}_raw.json"
    if not dest.exists():
        payload = json.loads(request(url))
        assert payload["code"] == 0
        dest.write_text(json.dumps({"source":url,"payload":payload}),encoding="utf-8")
    raw = json.loads(dest.read_text(encoding="utf-8"))
    assert raw["source"] == url
    lines = raw["payload"]["data"][symbol]["day"]
    frame = pd.DataFrame([row[:6] for row in lines],columns=["date","open","close","high","low","lots"])
    assert frame.date.between(start,end).all() and frame.date.is_unique
    frame = frame.set_index(pd.to_datetime(frame.pop("date"))).sort_index().astype(float)
    assert (frame[["open","close","high","low"]] > 0).all().all() and frame.lots.ge(0).all()
    return code, frame.loc[frame.lots.gt(0)]


def quotes():
    catalogue = pd.read_csv(OUT/"first_listing_disclosures.csv",dtype={"code":str})
    universe = catalogue.loc[catalogue.publication.lt("2024-01-01"),"code"].tolist()
    start,end = SPAN["train"]
    archive = OUT/"raw_quotes_train"
    archive.mkdir(exist_ok=True)
    jobs = [(code,archive,start,end) for code in universe]
    calendar = pd.read_csv(ROOT/"train_bars.csv",header=[0,1],index_col=0,parse_dates=True).index
    with ThreadPoolExecutor(max_workers=6) as pool:
        frames = dict(pool.map(collect,jobs))
    assert all(frame.index.difference(calendar).empty for frame in frames.values())
    prices = pd.concat(frames,names=["code","date"]).reset_index()
    prices["volume"] = prices.pop("lots")*100
    prices.to_csv(OUT/"candidate_quotes_2024_2025.csv",index=False)
    prices["notional_proxy"] = prices.close*prices.volume
    coverage = prices.groupby("code").agg(
        sessions=("date","size"),first=("date","min"),last=("date","max"),
        median_close_times_volume=("notional_proxy","median"))
    coverage = coverage.reindex(universe)
    coverage["sessions"] = coverage.sessions.fillna(0).astype(int)
    coverage.to_csv(OUT/"candidate_quote_coverage.csv")
    print(f"{len(prices)} traded dates across {coverage.sessions.gt(0).sum()} of {len(coverage)} candidate ETFs",flush=True)
    print(coverage.sessions.describe().to_string())


def collect_termination(code):
    entries = dated_notices(code,"2021-01-01",SPAN["train"][1],archive=OUT/"raw_termination",title="终止上市",
                            bulletin_types="fund02,fund04,fund05,fund06")
    assert all(e["SECURITY_CODE"] == code.split(".")[0] for e in entries)
    return [(code,e["SSEDATE"],e["TITLE"],"https://www.sse.com.cn"+e["URL"]) for e in entries]


def terminations():
    coverage = pd.read_csv(OUT/"candidate_quote_coverage.csv")
    suspects = coverage.loc[coverage.sessions.eq(0) | coverage["last"].lt(SPAN["train"][1]),"code"]
    (OUT/"raw_termination").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        notices = [row for entries in pool.map(collect_termination,suspects) for row in entries]
    data = pd.DataFrame(notices,columns=["code","disclosed","title","link"]).sort_values(["code","disclosed"])
    data.to_csv(OUT/"termination_disclosures.csv",index=False)
    print(f"{len(data)} notices across {data.code.nunique()} candidate ETFs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("quotes","terminations"))
    {"quotes":quotes,"terminations":terminations}[parser.parse_args().stage]()
