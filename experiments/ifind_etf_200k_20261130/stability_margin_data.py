"""Archive individual exchange margin balances inside the requested partitions."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from .stability import TRAIN_END, VALIDATION
from .stability_new_listings_v12 import inputs
from .stability_v2_data import ROOT


OUT = ROOT / "margin_flow_v20"
ENDPOINT = "https://datacenter-web.eastmoney.com/api/data/v1/get"
FIELDS = {"DATE": "date", "SECUCODE": "code", "RZYE": "balance", "RZMRE": "purchase", "RZCHE": "repayment"}
LABELS = {"融资余额": "balance", "融资买入额": "purchase", "融资偿还额": "repayment"}


def parse(payload, code, span):
    if payload["result"] is None:
        assert payload["code"] == 9201
        return []
    result = payload["result"]
    rows = result["data"]
    assert payload["success"] and result["count"] == len(rows) and result["pages"] == 1
    assert all(row["SECUCODE"] == code and span[0] <= row["DATE"][:10] <= span[1] for row in rows)
    values = [{alias: row[key] for key, alias in FIELDS.items()} for row in rows]
    for value in values:
        value["date"] = value["date"][:10]
    return values


def archive(code, span, directory):
    path = directory / f"{code}.json"
    if path.exists():
        return parse(json.loads(path.read_bytes()), code, span)
    form = dict(reportName="RPTA_WEB_RZRQ_GGMX", columns=",".join(FIELDS), pageSize=500, pageNumber=1,
                sortColumns="DATE", sortTypes="1", source="WEB", client="WEB",
                filter=f'(SECUCODE="{code}")(DATE>=\'{span[0]}\')(DATE<=\'{span[1]}\')')
    request = Request(f"{ENDPOINT}?{urlencode(form)}", headers={"Referer": "https://data.eastmoney.com/"})
    with urlopen(request, timeout=25) as response:
        raw = response.read()
    rows = parse(json.loads(raw), code, span)
    path.write_bytes(raw)
    return rows


def reconcile(data):
    expected = data.set_index(["date", "code"])
    rows = []
    for market in ("sse", "szse"):
        p = OUT / f"training_ifind_{market}_sample.json"
        answer = json.loads(p.read_text(encoding="utf-8"))["data"]["answer"]
        head, _, *lines = answer.splitlines()
        columns = head.strip("|").split("|")
        keys = {name: next(i for i, value in enumerate(columns) if value.startswith(name)) for name in LABELS}
        assert all("亿元" in columns[i] for i in keys.values())
        for line in lines:
            fields = line.strip("|").split("|")
            code, _, day = fields[:3]
            stamp = pd.to_datetime(day, format="%Y%m%d").strftime("%Y-%m-%d")
            for name, idx in keys.items():
                api = float(fields[idx]) * 100_000_000
                web = expected.at[(stamp, code), LABELS[name]]
                rows.append(dict(date=stamp, code=code, field=LABELS[name],
                                 ifind_yuan=api, vendor_yuan=web, difference=web-api))
    check = pd.DataFrame(rows)
    assert len(check) == 54 and not check.duplicated(["date", "code", "field"]).any()
    assert check.difference.abs().max() <= 5001
    check.to_csv(OUT / "training_ifind_reconciliation.csv", index=False)


def collect(stage):
    bars, _, _ = inputs("train")
    span = ("2024-01-01", TRAIN_END)
    codes = list(bars["close"])
    if stage == "validation":
        from .stability_margin_v20 import read_lock
        lock = read_lock()
        span, codes = VALIDATION, lock["margin_codes"]
    folder = OUT / f"raw_{stage}"
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(archive, code, span, folder) for code in codes]
        values = [row for job in jobs for row in job.result()]
    frame = pd.DataFrame(values, columns=list(FIELDS.values())).sort_values(["date", "code"])
    assert frame.date.between(*span).all() and not frame.duplicated(["date", "code"]).any()
    assert frame[["balance", "purchase", "repayment"]].notna().all().all()
    assert frame[["balance", "purchase", "repayment"]].ge(0).all().all()
    if stage == "train":
        samples = OUT / "raw_train_samples"
        samples.mkdir(exist_ok=True)
        extra = archive("159949.SZ", ("2025-02-05", "2025-02-07"), samples)
        reconcile(pd.concat([frame, pd.DataFrame(extra)], ignore_index=True))
    counts = frame.groupby("code").date.agg(["size", "min", "max"]).reindex(codes)
    counts.to_csv(OUT / f"{stage}_coverage.csv")
    frame.to_csv(OUT / f"{stage}_margin_rows.csv", index=False)
    print(f"{stage}: {len(frame)} ETF sessions across {frame.code.nunique()} funds", flush=True)


def load(stage):
    return pd.read_csv(OUT / f"{stage}_margin_rows.csv", parse_dates=["date"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("train", "validation"))
    collect(cli.parse_args().stage)
