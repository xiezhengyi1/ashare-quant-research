"""Collect daily iFinD IOPV without reading the validation archive during training."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd

from quantlab.paper.ifind import query

from .collect_iopv import CROSS_BORDER, RAW as PRIOR_RAW, jobs_for, rows
from .stability_v2_data import ROOT, SPAN


OUT = ROOT / "reference_basis_v6"
CODES = tuple(sorted((*CROSS_BORDER, "513090.SH", "513180.SH", "513290.SH",
                      "513310.SH", "513730.SH", "513800.SH")))


def get(job, archive):
    code, start, end = job
    name = f"{code}_{start}_{end}.json"
    prior = PRIOR_RAW / name
    path = archive / name
    if not path.exists():
        if prior.exists():
            raw = prior.read_text(encoding="utf-8")
        else:
            result = query("get_security_indicators", {"market": "基金", "query":
                           f"{code} {start}至{end}逐日不复权收盘价、IOPV、IOPV溢价率，返回完整日线"})
            raw = json.dumps(result, ensure_ascii=False)
        rows(json.loads(raw), *job)
        path.write_text(raw, encoding="utf-8")
    return rows(json.loads(path.read_text(encoding="utf-8")), *job)


def collect(stage):
    if stage == "validation":
        from .stability_basis_v6 import read_lock

        read_lock()
    left, right = map(date.fromisoformat, SPAN[stage])
    spans = sorted({(start, end) for _,start,end in jobs_for(range(left.year,right.year+1))
                    if left <= start <= end <= right})
    jobs = [(code, start, end) for start,end in spans for code in CODES]
    assert spans[0][0] == left and spans[-1][-1] == right
    archive = OUT / f"raw_{stage}"
    archive.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        requests = [pool.submit(get, job, archive) for job in jobs]
        data = pd.DataFrame(row for request in requests for row in request.result())
    data.date = pd.to_datetime(data.date, format="%Y%m%d")
    bars = pd.read_csv(ROOT / f"{stage}_bars.csv", index_col=0, header=[0,1], parse_dates=True)
    market = bars["close"][list(CODES)].rename_axis(index="date", columns="code").stack().dropna()
    market = market.rename("market_close")
    joined = market.reset_index().merge(data, on=["date","code"], how="left", validate="one_to_one")
    for field in ("close", "iopv", "provider_percent"):
        joined[field] = pd.to_numeric(joined[field].replace({"": None, "--": None}), errors="raise")
    assert joined.market_close.equals(joined.close), joined.loc[joined.market_close.ne(joined.close)].head(12)
    assert joined.iopv.dropna().gt(0).all()
    calculated = joined.close / joined.iopv - 1
    disagrees = calculated.mul(100).sub(joined.provider_percent).abs().gt(.001)
    missing = calculated.isna() | joined.provider_percent.isna()
    joined["basis_error_pp"] = calculated.mul(100) - joined.provider_percent
    joined["usable_reference"] = ~(disagrees | missing)
    # The fund manager disclosed a reference-value error on this trading day.
    if stage == "validation":
        joined.loc[joined.code.eq("513520.SH") & joined.date.eq("2026-10-08"), "usable_reference"] = False
    joined["basis"] = calculated.where(joined.usable_reference)
    joined.to_csv(OUT / f"{stage}_basis.csv", index=False)
    summary = joined.groupby("code").basis.agg(sessions="size", observed="count", median="median",
                                              above_five_percent=lambda x: x.gt(.05).sum(),
                                              unchanged_price_as_iopv=lambda x: x.eq(0).sum())
    summary.to_csv(OUT / f"{stage}_coverage.csv")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("train", "validation"))
    collect(parser.parse_args().stage)
