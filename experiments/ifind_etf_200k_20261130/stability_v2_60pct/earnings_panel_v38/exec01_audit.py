"""Audit only executor 01's training-only earnings cache shards."""

import csv
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
STABILITY = HERE.parent
BASE = STABILITY.parent
SCOPE = STABILITY / "holdings_earnings_scope_v37" / "stock_universe_train.csv"
OFFICIAL = STABILITY / "earnings_events_v37"
SHARDS = (0, 1, 2)
OBSERVED_FAILURES = {0: ("SZ002408", "SZ301510"), 1: (), 2: ("SH601012",)}
FIELDS = {"forecast": ("profitForcastExpPubDate", "profitForcastExpStatDate"),
          "express": ("performanceExpPubDate", "performanceExpStatDate")}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    with SCOPE.open(encoding="utf-8", newline="") as file:
        records = list(csv.DictReader(file))
    universe = sorted(row["market"] + row["security_code"] for row in records)
    assert len(universe) == len(set(universe)) == 1311
    company_status, summaries, data_by_code, hashes = [], [], {}, {}
    for shard in SHARDS:
        names = universe[shard::6]
        archive = HERE / f"shard_{shard}"
        store = archive / "companies"
        files = {file.stem: file for file in store.glob("*.json")}
        assert set(files).issubset(names)
        stats = dict(shard=shard, expected=len(names), cached=len(files), pending=len(names)-len(files),
                     forecast_success=0, express_success=0, forecast_zero=0, express_zero=0,
                     events=0, forecast_events=0, express_events=0, discarded_late_rows=0,
                     copied_v37=0, collected_v38=0, official_manifest=(archive/"manifest.json").is_file())
        for name in names:
            if name not in files:
                company_status.append(dict(shard=shard, code=name, status="pending"))
                continue
            item = json.loads(files[name].read_text(encoding="utf-8"))
            code = name[:2].lower() + "." + name[2:]
            assert len(item["queries"]) == 2 and {x["kind"] for x in item["queries"]} == set(FIELDS)
            assert item["source"] in ("v37_archived", "provider_v38")
            for row in item["events"]:
                pub, period = FIELDS[row["kind"]]
                assert row["code"] == code and row["fields"]["code"] == code
                assert "2024-01-01" <= row["publication_date"] <= "2025-12-31"
                assert row["fields"][pub] == row["publication_date"]
                assert row["fields"][period] == row["period_end"]
            for query in item["queries"]:
                kind = query["kind"]
                assert query["code"] == code and query["archived"] == sum(row["kind"] == kind for row in item["events"])
                stats[f"{kind}_success"] += 1
                stats[f"{kind}_zero"] += int(query["archived"] == 0)
                stats[f"{kind}_events"] += query["archived"]
                stats["discarded_late_rows"] += query["excluded_later_disclosure"]
            stats["events"] += len(item["events"])
            stats["copied_v37" if item["source"] == "v37_archived" else "collected_v38"] += 1
            data_by_code[name] = item
            hashes[f"shard_{shard}/companies/{name}.json"] = sha(files[name])
            company_status.append(dict(shard=shard, code=name, status="complete", source=item["source"],
                                       forecast_rows=next(x["archived"] for x in item["queries"] if x["kind"] == "forecast"),
                                       express_rows=next(x["archived"] for x in item["queries"] if x["kind"] == "express")))
        stats["observed_failures_still_pending"] = [x for x in OBSERVED_FAILURES[shard] if x not in files]
        stats["all_cached_code_unique"] = len(files) == len(set(files))
        if stats["official_manifest"]:
            manifest = json.loads((archive/"manifest.json").read_text(encoding="utf-8"))
            assert manifest["shard"] == shard and manifest["names"] == names
            assert len(files) == len(names) and manifest["successful_calls"] == 2*len(names)
            assert all(sha(archive/path) == expected for path, expected in manifest["outputs"].items())
            stats["manifest_sha256"] = sha(archive/"manifest.json")
        summaries.append(stats)

    with (OFFICIAL/"announcement_metadata.csv").open(encoding="utf-8", newline="") as file:
        official = {row["announcement_id"]: row for row in csv.DictReader(file)}
    samples = json.loads((OFFICIAL/"manual_field_review.json").read_text(encoding="utf-8"))
    exact = []
    owned = set(name for shard in SHARDS for name in universe[shard::6])
    for sample in samples:
        code = sample["code"]
        row = official[sample["announcement_id"]]
        kind = "forecast" if row["kind"] == "forecast" else "express"
        matches = ([event for event in data_by_code[code]["events"]
                    if event["kind"] == kind and event["publication_date"] == sample["disclosure_date"]]
                   if code in data_by_code else None)
        scope = "cached" if matches is not None else "pending" if code in owned else "other_shard" if code in universe else "outside_universe"
        exact.append(dict(code=code, disclosure_date=sample["disclosure_date"], kind=kind,
                          scope=scope, matched_provider_records=len(matches) if matches is not None else None))
    audit = dict(scope_sha256=sha(SCOPE), module_sha256=sha(BASE/"pm_collect_earnings_panel_v38.py"),
                 training_disclosure_window=["2024-01-01", "2025-12-31"], shards=summaries,
                 official_sample_checks=exact, cache_sha256=hashes,
                 notes=["Absent cache means incomplete or unattempted, not a successful empty result.",
                        "Provider data are compared with official documents by code, date and kind only; field equivalence is not established."])
    (HERE/"exec01_progress.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    with (HERE/"exec01_companies.csv").open("w", encoding="utf-8", newline="") as file:
        fields = ("shard", "code", "status", "source", "forecast_rows", "express_rows")
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(company_status)
    print(json.dumps({"shards": summaries, "official_sample_checks": exact}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
