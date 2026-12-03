"""Collect a broader ETF pool from pre-2026 listings, with separated archives."""

import argparse
import itertools
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from experiments.multiasset_etf_20261010.collect_distributions import Text

from .collect import OUT
from .stability import GROUP, ROOT as PRIOR


ROOT = OUT / "stability_v2_60pct"
NEW = {
    "513310.SH": "semiconductors", "159516.SZ": "semiconductors", "562590.SH": "semiconductors",
    "515070.SH": "domestic tech", "513290.SH": "US equity", "513090.SH": "HK technology",
    "159985.SZ": "agricultural commodities", "159980.SZ": "industrial commodity futures",
    "159981.SZ": "industrial commodity futures", "159930.SZ": "resources equity",
    "515790.SH": "new energy", "516010.SH": "domestic tech", "512800.SH": "domestic broad",
    "513800.SH": "Japanese equity", "513730.SH": "ASEAN equity", "517400.SH": "precious metals",
}
OVERRIDES = {
    "510300.SH": "domestic broad", "510500.SH": "domestic broad", "512100.SH": "domestic broad",
    "512890.SH": "domestic broad", "512880.SH": "domestic broad", "159928.SZ": "domestic broad",
    "512480.SH": "semiconductors", "515880.SH": "domestic tech", "516510.SH": "domestic tech",
    "588000.SH": "domestic tech", "159915.SZ": "domestic tech", "562500.SH": "domestic tech",
    "512400.SH": "resources equity", "516780.SH": "resources equity", "515220.SH": "resources equity",
    "518880.SH": "precious metals",
}
ASSETS = {**GROUP, **OVERRIDES, **NEW}
SPAN = {"train": ("2024-01-01", "2025-12-31"), "validation": ("2026-01-01", "2026-11-30")}


def request(url):
    return subprocess.run(["curl.exe", "-fsS", "--max-time", "25", url], check=True, capture_output=True).stdout


def bars(job):
    code, raw, start, end, adjust = job
    ticker, exchange = code.split(".")
    symbol = f"{exchange.lower()}{ticker}"
    url = f"https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={symbol},day,{start},{end},640,{adjust}"
    dest = raw / f"{code}_{adjust or 'raw'}.json"
    if not dest.exists():
        payload = json.loads(request(url))
        assert payload["code"] == 0
        dest.write_text(json.dumps({"source": url, "payload": payload}, ensure_ascii=False), encoding="utf-8")
    data = json.loads(dest.read_text(encoding="utf-8"))["payload"]["data"][symbol]
    key = "hfqday" if adjust and "hfqday" in data else "day"
    frame = pd.DataFrame([row[:6] for row in data[key]], columns=["date","open","close","high","low","lots"])
    assert frame.date.between(start, end).all() and frame.date.is_unique
    frame = frame.set_index(pd.to_datetime(frame.pop("date"))).sort_index().astype(float)
    assert (frame > 0).all().all() and not frame.empty
    return code, adjust, frame


def distribution(job):
    code, raw, start, end = job
    ticker = code.split(".")[0]
    url = f"https://fundf10.eastmoney.com/fhsp_{ticker}.html"
    dest = raw / f"{code}_dividends.html"
    if not dest.exists():
        dest.write_bytes(request(url))
    parser = Text()
    parser.feed(dest.read_text(encoding="utf-8"))
    div, split = "\n".join(parser.parts).split("拆分详情", 1)
    rows = re.findall(r"(20\d{2})年\n(\d{4}-\d{2}-\d{2})\n(\d{4}-\d{2}-\d{2})\n每10份派现金([\d.]+)元\n(\d{4}-\d{2}-\d{2})", div)
    dividends = [dict(code=code, record_date=record, ex_date=ex, per_share=float(value)/10, payment_date=pay)
                 for _, record, ex, value, pay in rows if start <= ex <= end]
    splits = [dict(code=code, record_date=day, ratio=float(ratio), source=url)
              for _, day, kind, ratio in re.findall(r"(20\d{2})年\n(\d{4}-\d{2}-\d{2})\n([^\n]+)\n1:([\d.]+)", split)
              if start <= day <= end]
    return dividends, splits


def main(stage):
    start, end = SPAN[stage]
    raw = ROOT / f"raw_{stage}"
    raw.mkdir(parents=True, exist_ok=True)
    previous = pd.read_csv(PRIOR/f"{stage}_bars.csv", index_col=0, header=[0,1], parse_dates=True)
    timeframe = previous.index
    with ThreadPoolExecutor(max_workers=6) as pool:
        requests = [pool.submit(bars, (code, raw, start, end, adj))
                    for code, adj in itertools.product(NEW, ("", "hfq"))]
        actions = [pool.submit(distribution, (code, raw, start, end)) for code in NEW]
        bar_table = {(code, adj): frame for task in requests for code, adj, frame in [task.result()]}
        corporate = [task.result() for task in actions]
    base = json.loads((PRIOR/f"{stage}_actions.json").read_text(encoding="utf-8"))
    base["dividends"].extend(item for div, _ in corporate for item in div)
    candidates = [item for _, split in corporate for item in split]
    summary, observations = [], []
    matrix = {name: previous[name].copy() for name in ("open", "close", "volume")}
    for code in NEW:
        unadjusted, adjusted = bar_table[code,""], bar_table[code,"hfq"]
        latest = unadjusted.index[-1].date()
        assert timeframe[-1].date() == latest and unadjusted.index.difference(timeframe).empty
        check = (adjusted.close / unadjusted.close).dropna()
        jumps = (check / check.shift()).dropna()
        found = jumps[(jumps > 1.25) | (jumps < .8)]
        observations.extend(dict(code=code, date=str(day.date()), implied_ratio=float(value))
                            for day, value in found.items())
        summary.append(dict(code=code, observations=len(unadjusted), missing=len(timeframe.difference(unadjusted.index)),
                            first=str(unadjusted.index[0].date()), last=str(latest), split_jumps=len(found)))
        for name in ("open", "close"):
            matrix[name][code] = unadjusted[name].reindex(timeframe)
        matrix["volume"][code] = unadjusted.lots.reindex(timeframe)*100
    pd.concat(matrix,axis=1).sort_index(axis=1).to_csv(ROOT/f"{stage}_bars.csv")
    (ROOT/f"{stage}_events_candidates.json").write_text(json.dumps(
        {**base,"provider_split_candidates":candidates,"detected_split_jumps":observations},indent=2,ensure_ascii=False),encoding="utf-8")
    pd.DataFrame(summary).to_csv(ROOT/f"{stage}_coverage.csv",index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print(json.dumps({"provider_splits":candidates,"large_jumps":observations},indent=2,ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=SPAN)
    main(parser.parse_args().stage)
