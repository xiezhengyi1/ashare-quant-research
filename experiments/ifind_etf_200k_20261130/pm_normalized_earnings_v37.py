"""Collect a fixed training-only publication sample for provider cross-checking."""

import json
import socket
import sys
from pathlib import Path

import pandas as pd

from .stability import FOLDS, TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE


OUT = ARCHIVE.parent / "earnings_normalized_v37"
START = "2024-01-01"
UNIVERSE_DATE = "2024-06-28"
OFFICIAL_EXAMPLES = ("SH603398", "SH600983", "SZ300476")


def research_universe(path):
    ranges = pd.read_csv(path, sep="\t", header=None, names=["code", "start", "end"], dtype=str)
    active = ranges.loc[ranges.start.le(UNIVERSE_DATE) & ranges.end.ge(UNIVERSE_DATE), "code"]
    sample = [code for exchange in ("SH", "SZ") for code in sorted(active[active.str.startswith(exchange)])[:50]]
    assert len(set(sample)) == 100
    return sorted(set(sample) | set(OFFICIAL_EXAMPLES))


def disclosures(call, code, pub_field, period_field):
    data = call(code=code, start_date=START, end_date=TRAIN_END)
    assert data.error_code == "0", (code, data.error_code, data.error_msg)
    date_column = data.fields.index(pub_field)
    kept = []
    after_cutoff = 0
    while data.next():
        row = data.get_row_data()
        published = row[date_column]
        if not START <= published <= TRAIN_END:
            after_cutoff += int(published>TRAIN_END)
            continue
        values = dict(zip(data.fields, row))
        assert values["code"] == code
        kept.append(dict(code=code, publication_date=published, period_end=values[period_field], fields=values))
    assert data.error_code == "0", (code, data.error_code, data.error_msg)
    return kept, after_cutoff


def main():
    root = Path(__file__).resolve().parents[2]
    library = root/"research/_probe/libs"
    sys.path.insert(0, str(library))
    import baostock as vendor

    membership = root/"data/qlib/cn_data_v2/instruments/csi500_pit.txt"
    names = research_universe(membership)
    socket.setdefaulttimeout(12)
    assert vendor.login().error_code == "0"
    handles = (("forecast", vendor.query_forecast_report, "profitForcastExpPubDate", "profitForcastExpStatDate"),
               ("express", vendor.query_performance_express_report, "performanceExpPubDate", "performanceExpStatDate"))
    archive = OUT/"provider_by_company"
    archive.mkdir(parents=True, exist_ok=True)
    rows, counts = [], []
    for idx, name in enumerate(names, 1):
        code = f"{name[:2].lower()}.{name[2:]}"
        cached = archive/f"{name}.json"
        if not cached.exists():
            company_events, outcomes = [], []
            for kind, fetch, pub, period in handles:
                records, outside = disclosures(fetch, code, pub, period)
                company_events.extend(dict(kind=kind, **record) for record in records)
                outcomes.append(dict(code=code, kind=kind, archived=len(records), excluded_later_disclosure=outside))
            ready = cached.with_suffix(".tmp")
            ready.write_text(json.dumps(dict(events=company_events, queries=outcomes), ensure_ascii=False), encoding="utf-8")
            ready.replace(cached)
        batch = json.loads(cached.read_text(encoding="utf-8"))
        rows.extend(batch["events"])
        counts.extend(batch["queries"])
        if idx % 20 == 0:
            print(f"queried {idx}/{len(names)} companies", flush=True)
    assert vendor.logout().error_code == "0"

    events = OUT/"provider_events_train.json"
    events.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    count_file = OUT/"successful_queries.csv"
    pd.DataFrame(counts).to_csv(count_file, index=False)
    frame = pd.DataFrame(rows)
    summaries = []
    for fold, (left, right) in FOLDS.items():
        part = frame.loc[frame.publication_date.between(left, right)]
        summaries.append(dict(fold=fold, provider_rows=len(part), companies=part.code.nunique(),
            company_periods=len(part.drop_duplicates(["code", "period_end"])),
            publication_days=part.publication_date.nunique()))
    summary_file = OUT/"counts_by_publication_fold.csv"
    pd.DataFrame(summaries).to_csv(summary_file, index=False)
    script = Path(__file__).resolve()
    manifest = dict(provider="Baostock", source_version=vendor.__version__,
                    sampled_codes=len(names), snapshot_date=UNIVERSE_DATE, official_examples=OFFICIAL_EXAMPLES,
                    publication_window=[START, TRAIN_END],
                    input_sha256={p.relative_to(root).as_posix():digest(p) for p in
                                  (script, membership, library/"baostock/corpreport/corp_performance.py")},
                    output_sha256={p.relative_to(OUT).as_posix():digest(p) for p in
                                   (events, count_file, summary_file, *sorted(archive.glob("*.json")))})
    (OUT/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
