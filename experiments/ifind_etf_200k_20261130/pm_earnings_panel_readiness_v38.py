"""Audit complete provider queries, contemporaneous holdings, and document gaps."""

import json
from pathlib import Path

import pandas as pd

from .pm_collect_earnings_panel_v38 import OUT, SHARDS, UNIVERSE, company_record, universe
from .stability import FOLDS, TRAIN_END, digest
from .stability_new_listings_v12 import OUT as ARCHIVE, inputs
from .stability_sector_map import BENCHMARKS


SECTOR_HOLDINGS = ARCHIVE.parent/"sector_holdings_v37/reported_holdings.csv"
BROAD_HOLDINGS = ARCHIVE.parent/"earnings_holdings_v37/training_reported_stock_holdings.csv"
OFFICIAL_PROBE = ARCHIVE.parent/"earnings_events_v37/manual_field_review.json"
OFFICIAL_KEYS = ARCHIVE.parent/"earnings_events_v37/announcement_metadata.csv"
PERIODS = {"FY":"12-31", "H1":"06-30", "Q1":"03-31", "Q3":"09-30"}


def archived_companies():
    root = Path(__file__).resolve().parents[2]
    names = universe()
    records, digests = {}, {}
    for shard in range(SHARDS):
        folder = OUT/f"shard_{shard}"
        manifest = folder/"manifest.json"
        proof = json.loads(manifest.read_text(encoding="utf-8"))
        expected = names[shard::SHARDS]
        assert proof["names"] == expected and proof["successful_calls"] == 2*len(expected)
        assert all(digest(root/f) == value for f, value in proof["inputs"].items())
        assert all(digest(folder/f) == value for f, value in proof["outputs"].items())
        for name in expected:
            records[name[2:]] = company_record(folder/"companies"/f"{name}.json", name)
        digests[manifest.relative_to(root).as_posix()] = digest(manifest)
    assert len(records) == 1311
    return records, digests


def weights():
    sector = pd.read_csv(SECTOR_HOLDINGS, dtype={"security_code":str}).rename(columns={"fund_nav_weight":"weight"})
    broad = pd.read_csv(BROAD_HOLDINGS, dtype={"security_code":str}).query("group == 'index'").rename(
        columns={"usable_signal_date":"first_signal", "nav_weight":"weight"})
    columns = ["fund", "first_signal", "disclosed_on", "holdings_as_of", "security_code", "weight"]
    p = pd.concat([sector[columns], broad[columns]], ignore_index=True)
    assert len(p) == 5498 and p.disclosed_on.lt(p.first_signal).all()
    assert p.first_signal.le(TRAIN_END).all() and p.weight.gt(0).all()
    return p


def contemporaneous(p, bars, records):
    mapped, held = [], {}
    names = {c.split(".")[0]:c for c in bars["open"]}
    group = {}
    for category in BENCHMARKS.values():
        members = [names[item] for codes in category.values() for item in codes.split() if item in names]
        group.update({fund:[peer for peer in members if peer != fund] for fund in members})
    for fund, portfolio in p.groupby("fund"):
        schedules = sorted(portfolio.first_signal.unique())
        sets = {t:part for t,part in portfolio.groupby("first_signal")}
        for fold,(start,end) in FOLDS.items():
            dates = bars.loc[start:end].index
            for i, stamp in enumerate(dates):
                day = stamp.strftime("%Y-%m-%d")
                visible = sets[max(t for t in schedules if t <= day)]
                match = visible.security_code.isin(records)
                share = visible.loc[match,"weight"].sum()/visible.weight.sum()
                label_room = i+6 < len(dates)
                quoted = label_room and bars["open"].loc[dates[[i+1,i+6]],fund].notna().all()
                peers = int(bars["open"].loc[dates[[i+1,i+6]],group[fund]].notna().all().sum()) if label_room else 0
                mapped.append(dict(fold=fold,fund=fund,signal_date=day,query_weight_fraction=share,
                                   passes_90pct_queries=share>=.90,open_pair_present=bool(quoted),
                                   peer_open_pairs=peers))
                day_map = held.setdefault(day, {})
                for code in visible.security_code:
                    day_map.setdefault(code,[]).append((fund, bool(quoted), peers))
    return pd.DataFrame(mapped), held


def calendar_candidates(records, bars, membership):
    days = bars.index
    manual = json.loads(OFFICIAL_PROBE.read_text(encoding="utf-8"))
    kinds = pd.read_csv(OFFICIAL_KEYS,dtype={"announcement_id":str}).set_index("announcement_id").kind
    linked = {(item["code"][2:], item["disclosure_date"], item["period"][:4]+"-"+PERIODS[item["period"][4:]],
               kinds.loc[str(item["announcement_id"])]) for item in manual}
    rows = []
    for code, state in records.items():
        for event in state["events"]:
            published = event["publication_date"]
            i = days.searchsorted(pd.Timestamp(published), side="right")
            if i == len(days):
                continue
            signal = days[i].strftime("%Y-%m-%d")
            if signal not in membership or code not in membership[signal]:
                continue
            expos = membership[signal][code]
            fields = event["fields"]
            norm_yoy = (fields["profitForcastChgPctUp"], fields["profitForcastChgPctDwn"]) if event["kind"] == "forecast" else (None,None)
            both_numeric = pd.to_numeric(pd.Series(norm_yoy),errors="coerce").notna().all()
            lookup_kind = "flash" if event["kind"] == "express" else "forecast"
            rows.append(dict(code=code,kind=event["kind"],publication_date=published,signal_date=signal,
                period_end=event["period_end"], funds=len(expos),
                funds_with_open_pair=sum(int(q) for _,q,_ in expos),
                funds_with_at_least_5_peers=sum(int(q and peers>=5) for _,q,peers in expos),
                provider_numeric_forecast_pair=bool(both_numeric),
                original_pdf_sample_available=(code,published,event["period_end"],lookup_kind) in linked))
    return pd.DataFrame(rows)


def main():
    root = Path(__file__).resolve().parents[2]
    companies, shard_hashes = archived_companies()
    bars, _, _ = inputs("train")
    positions = weights()
    coverage, held = contemporaneous(positions,bars,companies)
    events = calendar_candidates(companies,bars,held)
    counts = []
    for fold,(first,last) in FOLDS.items():
        raw = events.loc[events.signal_date.between(first,last)]
        usable = raw.loc[raw.funds_with_at_least_5_peers.gt(0)]
        counts.append(dict(fold=fold, provider_held_docs=len(raw),
                           provider_company_periods=len(raw.drop_duplicates(["code","period_end"])),
                           provider_disclosure_days=raw.publication_date.nunique(),
                           provider_trigger_days_with_5_peers=usable.signal_date.nunique(),
                           original_sample_matches=int(raw.original_pdf_sample_available.sum())))
    counts = pd.DataFrame(counts)
    files = tuple(OUT/f for f in ("query_weight_coverage.csv", "held_provider_candidates.csv", "readiness_by_fold.csv"))
    for file,table in zip(files,(coverage,events,counts)):
        table.to_csv(file,index=False)
    proof = dict(companies=len(companies), successful_queries=2*len(companies),
                 companies_reporting_any_event=sum(bool(record["events"]) for record in companies.values()),
                 raw_announcement_rows=sum(len(row["events"]) for row in companies.values()),
                 discarded_later_disclosure_rows=sum(log["excluded_later_disclosure"] for item in companies.values() for log in item["queries"]),
                 fund_days=len(coverage), fund_days_queries_90pct=int(coverage.passes_90pct_queries.sum()),
                 held_candidate_docs=len(events), original_pdf_sample_matches=int(events.original_pdf_sample_available.sum()),
                 provider_candidate_company_periods=len(events.drop_duplicates(["code","period_end"])),
                 original_document_gate="not established by provider queries; current matches are limited to audited PDF samples",
                 input_sha256={**shard_hashes, **{f.relative_to(root).as_posix():digest(f) for f in (
                     UNIVERSE, SECTOR_HOLDINGS, BROAD_HOLDINGS, OFFICIAL_PROBE, OFFICIAL_KEYS, ARCHIVE/"train_bars.csv",
                     Path(__file__).resolve(),Path(__file__).with_name("stability_sector_map.py"))}},
                 output_sha256={f.name:digest(f) for f in files})
    (OUT/"readiness_manifest.json").write_text(json.dumps(proof, indent=2),encoding="utf-8")
    print(counts.to_string(index=False),flush=True)
    print({k:v for k,v in proof.items() if k not in ("input_sha256","output_sha256")},flush=True)


if __name__ == "__main__":
    main()
