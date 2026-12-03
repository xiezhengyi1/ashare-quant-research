"""Assemble auditable price and corporate-action panels for the 157-ETF rotation study."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

import pandas as pd

from .stability_listings_sse import OUT as CATALOGUE
from .stability_notice_train import fetch
from .stability_range_data import fetch as sina_bars
from .stability_v2 import TRAIN_SPLITS, load
from .stability_v2_data import ASSETS, ROOT, SPAN, distribution


OUT = ROOT / "broad_rotation_v7"
MIN_NOTIONAL = 50_000_000


def training_pools(calendar):
    quotes = pd.read_csv(CATALOGUE/"candidate_quotes_2024_2025.csv",parse_dates=["date"])
    assert quotes.date.between(*SPAN["train"]).all()
    raw = quotes.pivot(index="date",columns="code",values=["open","close","volume"]).reindex(calendar)
    notional = raw["close"] * raw["volume"]
    traded = notional.rolling(20,min_periods=18).median().ge(MIN_NOTIONAL)
    pool = sorted(set(ASSETS) | set(traded.columns[traded.any()]))
    assert set(pool) - set(ASSETS) <= set(quotes.code)
    return raw,pool


def official_notices(title, archive, start, end, queue):
    archive.mkdir(exist_ok=True)
    jobs = []
    for month in pd.period_range(start,end,freq="M"):
        left = max(start,str(month.start_time.date()))
        right = min(end,str(month.end_time.date()))
        jobs.append((left,right,queue.submit(fetch,"",1,left,right,archive=archive,title=title,
                                             bulletin_types="fund04,fund05,fund06",size=150)))
    rows = []
    for left,right,request in jobs:
        result = request.result()
        notices = result["result"]
        assert result["pageHelp"]["total"] == len(notices) == len({n["URL"] for n in notices})
        assert all(left<=n["SSEDATE"]<=right for n in notices)
        rows.extend(dict(code=n["SECURITY_CODE"]+".SH",published=n["SSEDATE"],title=n["TITLE"],
                         source="https://www.sse.com.cn"+n["URL"]) for n in notices)
    return rows


def collect(stage):
    if stage == "validation":
        from .stability_broad_v7 import read_lock

        lock = read_lock()
        codes = lock["codes"]
        splits = json.loads((ROOT/"validation_verified_new_splits.json").read_text(encoding="utf-8"))
        baseline, _ = load(stage,splits)
    else:
        baseline, _ = load(stage,TRAIN_SPLITS)
        stored,codes = training_pools(baseline.index)
    open_, close, volume = (baseline[field].reindex(columns=codes).copy() for field in ("open","close","volume"))
    panels = {"open":open_, "close":close, "volume":volume}
    archive = OUT / f"raw_{stage}"
    archive.mkdir(parents=True,exist_ok=True)
    start,end = SPAN[stage]
    new = sorted(set(codes) - set(ASSETS))
    if stage == "train":
        for field,table in panels.items():
            table[new] = stored[field][new]
    with ThreadPoolExecutor(max_workers=5) as queue:
        raw = [queue.submit(sina_bars,(code,archive,start,end)) for code in new] if stage=="validation" else []
        actions = [queue.submit(distribution,(code,archive,start,end)) for code in new]
        notices = official_notices("拆分",archive/"official_splits",start,end,queue)
        for task in raw:
            code,table = task.result()
            assert table.index.difference(baseline.index).empty
            table = table.loc[table.volume.gt(0)]
            for field in ("open","close"):
                panels[field][code] = table[field].reindex(baseline.index)
            volume[code] = table.volume.reindex(baseline.index)
        actions = [task.result() for task in actions]
    payouts = [p for dividends,_ in actions for p in dividends]
    announced = [p for _,splits in actions for p in splits]
    jumps = []
    for code in codes:
        ratio = close[code].ffill().shift().div(open_[code])
        for day,value in ratio.loc[ratio.gt(1.30) | ratio.lt(.77)].items():
            jumps.append(dict(code=code,date=str(day.date()),ratio=float(value)))
    pd.concat(panels,axis=1).to_csv(OUT/f"{stage}_bars.csv")
    data = dict(dividends=payouts,provider_splits=announced,observed_jumps=jumps,
                official_split_notices=[n for n in notices if n["code"] in codes])
    (OUT/f"{stage}_corporate_candidates.json").write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf-8")
    if stage=="train":
        (OUT/"train_codes.json").write_text(json.dumps(codes,indent=2),encoding="utf-8")
    print(f"{stage}: {len(codes)} ETFs, {close.notna().sum().sum()} traded closes, {len(payouts)} dividends")
    print(json.dumps({k:v for k,v in data.items() if k!="dividends"},indent=2))


def corporate(stage, calendar):
    start,end = SPAN[stage]
    _, legacy = load(stage,TRAIN_SPLITS if stage=="train" else
                     json.loads((ROOT/"validation_verified_new_splits.json").read_text(encoding="utf-8")))
    observed = json.loads((OUT/f"{stage}_corporate_candidates.json").read_text(encoding="utf-8"))
    verified = json.loads((OUT/f"{stage}_new_splits.json").read_text(encoding="utf-8"))
    assert all(urlparse(e["source"]).netloc in {"www.sse.com.cn","etf.sse.com.cn"} for e in verified)
    assert len({(e["code"],e["date"]) for e in verified}) == len(verified)
    assert {e["code"] for e in verified} <= {n["code"] for n in observed["official_split_notices"]}
    supplemental = json.loads((OUT/f"{stage}_official_dividends.json").read_text(encoding="utf-8"))
    assert all(urlparse(event["source"]).netloc=="www.sse.com.cn" and event["published"]<=event["record_date"]
               for event in supplemental)
    payouts = legacy["dividends"] + observed["dividends"] + [
        {k:v for k,v in event.items() if k not in ("source","published")} for event in supplemental]
    splits = legacy["splits"] + verified
    for event in payouts:
        assert start <= event["record_date"] < event["ex_date"] <= end and event["payment_date"] >= event["ex_date"]
        assert event["record_date"] in calendar and event["ex_date"] in calendar
        assert event["payment_date"] > end or event["payment_date"] in calendar
        assert event["per_share"] > 0
    assert all(start<=e["date"]<=end and e["date"] in calendar for e in splits)
    payouts_by_day = {(e["code"],e["ex_date"]) for e in payouts}
    split_days = {(e["code"],e["date"]) for e in splits}
    assert len(payouts_by_day) == len(payouts) and len(split_days) == len(splits)
    unmatched = [e for e in observed["observed_jumps"]
                 if (e["code"],e["date"]) not in payouts_by_day | split_days]
    return dict(dividends=payouts,splits=splits),unmatched


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage",choices=tuple(SPAN))
    collect(cli.parse_args().stage)
