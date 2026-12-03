"""Archive publication-dated earnings records for a fixed ETF holdings universe."""

import argparse
import json
import socket
import sys
from pathlib import Path

import pandas as pd

from .pm_normalized_earnings_v37 import START, disclosures
from .stability import TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE


OUT = ARCHIVE.parent/"earnings_panel_v38"
UNIVERSE = ARCHIVE.parent/"holdings_earnings_scope_v37/stock_universe_train.csv"
PILOT = ARCHIVE.parent/"earnings_normalized_v37"
SHARDS = 6


def universe():
    stocks = pd.read_csv(UNIVERSE, dtype={"security_code": str})
    assert len(stocks) == 1311 and stocks.security_code.is_unique
    assert stocks.market.isin(["SH", "SZ"]).all() and stocks.first_disclosed_signal.le(TRAIN_END).all()
    return sorted((stocks.market+stocks.security_code).tolist())


def company_record(path, name):
    item = json.loads(path.read_text(encoding="utf-8"))
    code = f"{name[:2].lower()}.{name[2:]}"
    assert {record["kind"] for record in item["queries"]} == {"forecast", "express"}
    assert len(item["queries"]) == 2
    for row in item["events"]:
        assert row["code"] == code and START <= row["publication_date"] <= TRAIN_END
    for outcome in item["queries"]:
        assert outcome["code"] == code
        assert outcome["archived"] == sum(row["kind"] == outcome["kind"] for row in item["events"])
    return item


def collect(shard):
    root = Path(__file__).resolve().parents[2]
    library = root/"research/_probe/libs"
    sys.path.insert(0, str(library))
    import baostock as vendor

    names = universe()[shard::SHARDS]
    archive = OUT/f"shard_{shard}"
    store = archive/"companies"
    store.mkdir(parents=True, exist_ok=True)
    pilot_proof = json.loads((PILOT/"manifest.json").read_text(encoding="utf-8"))
    handles = (("forecast", vendor.query_forecast_report, "profitForcastExpPubDate", "profitForcastExpStatDate"),
               ("express", vendor.query_performance_express_report, "performanceExpPubDate", "performanceExpStatDate"))
    online = False
    socket.setdefaulttimeout(12)
    counts, rows = [], []
    for i, name in enumerate(names, 1):
        file = store/f"{name}.json"
        if not file.exists():
            prior = PILOT/"provider_by_company"/file.name
            if prior.exists():
                assert digest(prior) == pilot_proof["output_sha256"][f"provider_by_company/{prior.name}"]
                original = company_record(prior, name)
                row = dict(**original, source="v37_archived")
            else:
                if not online:
                    login = vendor.login()
                    assert login.error_code == "0", login.error_msg
                    online = True
                code = f"{name[:2].lower()}.{name[2:]}"
                events, queries = [], []
                for kind, fetch, pub, period in handles:
                    records, outside = disclosures(fetch, code, pub, period)
                    events.extend(dict(kind=kind, **entry) for entry in records)
                    queries.append(dict(kind=kind, code=code, archived=len(records), excluded_later_disclosure=outside))
                row = dict(events=events, queries=queries, source="provider_v38")
            temp = file.with_suffix(".tmp")
            temp.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
            temp.replace(file)
        state = company_record(file, name)
        counts.extend(state["queries"])
        rows.extend(state["events"])
        if i % 20 == 0 or i == len(names):
            print(f"shard {shard}: {i}/{len(names)} companies complete", flush=True)
    if online:
        vendor.logout()
    events = archive/"events_train.json"
    enquiries = archive/"successful_queries.csv"
    events.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(counts).to_csv(enquiries, index=False)
    proof = dict(shard=shard, names=names, events=len(rows), successful_calls=len(counts),
                 publication_window=[START, TRAIN_END], vendor_version=vendor.__version__,
                 inputs={p.relative_to(root).as_posix():digest(p) for p in (
                     UNIVERSE, Path(__file__).resolve(), Path(__file__).with_name("pm_normalized_earnings_v37.py"),
                     PILOT/"manifest.json", library/"baostock/corpreport/corp_performance.py")},
                 outputs={p.relative_to(archive).as_posix():digest(p) for p in
                          (events, enquiries, *sorted(store.glob("*.json")))})
    (archive/"manifest.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    collect(parser.parse_args().shard)
