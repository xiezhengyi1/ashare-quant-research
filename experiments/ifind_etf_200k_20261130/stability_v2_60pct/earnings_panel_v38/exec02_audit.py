"""Independent point-in-time and cache audit of assigned shards 3, 4 and 5."""

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from experiments.ifind_etf_200k_20261130.stability import TRAIN_END, digest
from experiments.ifind_etf_200k_20261130.stability_new_listings_v12 import inputs


OUT = Path(__file__).resolve().parent
BASE = OUT.parent
START = "2024-01-01"
SHARDS = (3, 4, 5)


def expected_universe():
    broad_path = BASE/"earnings_holdings_v37/training_reported_stock_holdings.csv"
    sector_path = BASE/"sector_holdings_v37/reported_holdings.csv"
    scope_path = BASE/"holdings_earnings_scope_v37/stock_universe_train.csv"
    broad = pd.read_csv(broad_path, dtype={"security_code": str})
    sector = pd.read_csv(sector_path, dtype={"security_code": str})
    scope = pd.read_csv(scope_path, dtype={"security_code": str})
    broad = broad.loc[broad.group.eq("index") & broad.exchange.isin(["SH", "SZ"]),
                      ["security_code", "fund", "usable_signal_date"]].rename(columns={"usable_signal_date": "date"})
    sector = sector.loc[sector.security_code.str.startswith(("6", "0", "2", "3")),
                        ["security_code", "fund", "first_signal"]].rename(columns={"first_signal": "date"})
    holdings = pd.concat([broad, sector])
    rebuilt = holdings.groupby("security_code").agg(first=("date", "min"), fund_count=("fund", "nunique"))
    formal = scope.set_index("security_code")
    assert len(rebuilt) == len(formal) == 1311 and set(rebuilt.index) == set(formal.index)
    compare = rebuilt.join(formal)
    assert compare["first"].eq(compare.first_disclosed_signal).all()
    assert compare.fund_count.eq(compare.funds).all()
    assert scope.first_disclosed_signal.between(START, TRAIN_END).all()
    names = sorted((scope.market+scope.security_code).tolist())
    return names, {str(path): digest(path) for path in (broad_path, sector_path, scope_path)}


def verify_shard(number, names, sessions):
    root = Path(__file__).resolve().parents[4]
    folder = OUT/f"shard_{number}"
    manifest = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    expected = names[number::6]
    assert manifest["names"] == expected and len(expected) == 218
    assert manifest["publication_window"] == [START, TRAIN_END]
    assert all(digest(root/path) == checksum for path, checksum in manifest["inputs"].items())
    assert all(digest(folder/path) == checksum for path, checksum in manifest["outputs"].items())
    files = {path.stem for path in (folder/"companies").glob("*.json")}
    assert files == set(expected) and not list((folder/"companies").glob("*.tmp"))
    events, queries, sources = [], [], Counter()
    pilot = BASE/"earnings_normalized_v37"
    pilot_manifest = json.loads((pilot/"manifest.json").read_text(encoding="utf-8"))
    for name in expected:
        data = json.loads((folder/"companies"/f"{name}.json").read_text(encoding="utf-8"))
        code = f"{name[:2].lower()}.{name[2:]}"
        sources[data["source"]] += 1
        if data["source"] == "v37_archived":
            original_path = pilot/"provider_by_company"/f"{name}.json"
            assert digest(original_path) == pilot_manifest["output_sha256"][f"provider_by_company/{name}.json"]
            original = json.loads(original_path.read_text(encoding="utf-8"))
            assert original["queries"] == data["queries"] and original["events"] == data["events"]
        assert len(data["queries"]) == 2 and {item["kind"] for item in data["queries"]} == {"forecast", "express"}
        for query in data["queries"]:
            assert query["code"] == code and query["excluded_later_disclosure"] >= 0
            assert query["archived"] == sum(row["kind"] == query["kind"] for row in data["events"])
        for row in data["events"]:
            assert row["code"] == code and START <= row["publication_date"] <= TRAIN_END
            fields = row["fields"]
            prefix = "profitForcast" if row["kind"] == "forecast" else "performanceExp"
            assert fields["code"] == code
            assert fields[prefix+"ExpPubDate" if row["kind"] == "forecast" else prefix+"PubDate"] == row["publication_date"]
            assert fields[prefix+"ExpStatDate" if row["kind"] == "forecast" else prefix+"StatDate"] == row["period_end"]
        events.extend(data["events"])
        queries.extend(data["queries"])
    assert events == json.loads((folder/"events_train.json").read_text(encoding="utf-8"))
    table = pd.read_csv(folder/"successful_queries.csv")
    assert table.to_dict("records") == queries
    assert len(events) == manifest["events"] and len(queries) == manifest["successful_calls"] == 436
    first_signal, no_training_session = [], 0
    for event in events:
        pos = sessions.searchsorted(pd.Timestamp(event["publication_date"]), side="right")
        if pos < len(sessions):
            signal = sessions[pos].strftime("%Y-%m-%d")
            assert signal > event["publication_date"]
            first_signal.append(signal)
        else:
            no_training_session += 1
    kinds = {}
    for kind in ("forecast", "express"):
        subset = [q for q in queries if q["kind"] == kind]
        kinds[kind] = dict(successful_queries=len(subset), zero_record_queries=sum(q["archived"] == 0 for q in subset),
                           retained_events=sum(q["archived"] for q in subset),
                           excluded_after_cutoff=sum(q["excluded_later_disclosure"] for q in subset))
    samples = [dict(code=q["code"], kind=q["kind"], retained=q["archived"],
                    excluded_after_cutoff=q["excluded_later_disclosure"])
               for q in queries if q["excluded_later_disclosure"] > 0][:5]
    return dict(shard=number, companies=len(expected), sources=dict(sources), events=len(events),
                successful_queries=len(queries), kinds=kinds, cutoff_exclusion_samples=samples,
                eligible_next_session=len(first_signal), no_next_session_in_training=no_training_session,
                last_publication=max(row["publication_date"] for row in events),
                manifest_sha256=digest(folder/"manifest.json"))


def main():
    names, inputs_ = expected_universe()
    sessions = inputs("train")[0].index
    records = [verify_shard(number, names, sessions) for number in SHARDS]
    result = dict(total_universe=len(names), market_counts=dict(Counter(name[:2] for name in names)),
                  independent_source_hashes=inputs_, shards=records,
                  time_rule="First training session strictly after the publication date; same-day disclosure is not assumed available.",
                  status_rule="A zero count is accepted only in a completed successful company query; missing company files are not zero.")
    (OUT/"exec02_audit_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
